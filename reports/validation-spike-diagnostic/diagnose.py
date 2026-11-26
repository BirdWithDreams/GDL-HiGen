"""Bounded checkpoint forwards with process-local, reversible observation hooks.

Never changes model/loss source, invokes backward/optimizer, or generates graphs.
All saved outputs must be inside this new diagnostic directory.
"""
import argparse
import copy
import csv
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import pickle
import random
import sys
import types

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.matplotlib'))
import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict
import model_higen as mh
from utils.higen_data import HigenData
from scripts.extended_training import seed_all,rng_state,restore_rng,trusted_load,digest

MODES=['eval','batch_all','batch_parent_signnet','batch_except_parent_signnet']


def safe(value):
    if torch.is_tensor(value):return safe(value.detach().cpu().tolist())
    if isinstance(value,np.ndarray):return safe(value.tolist())
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not math.isfinite(value):return 'NaN' if math.isnan(value) else 'Infinity' if value>0 else '-Infinity'
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    return value


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(safe(value),indent=2,allow_nan=False)+'\n')


def fingerprint(value):
    h=hashlib.sha256();seen={}
    def visit(v):
        if torch.is_tensor(v):
            if isinstance(v,torch.nn.parameter.UninitializedParameter):h.update(b'UNINITIALIZED');return
            h.update(str((str(v.dtype),tuple(v.shape))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes());return
        if isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes());return
        if isinstance(v,(dict,list,tuple)) or hasattr(v,'to_dict'):
            if id(v) in seen:h.update(f'REF:{seen[id(v)][0]}'.encode());return
            seen[id(v)]=(len(seen),v)  # retain objects: temporary dict IDs cannot be recycled
            if hasattr(v,'to_dict'):
                visit(v.to_dict())
                for key in ['_slice_dict','_inc_dict']:
                    if hasattr(v,key):visit(getattr(v,key))
            elif isinstance(v,dict):
                for k in sorted(v,key=str):h.update(str(k).encode());visit(v[k])
            else:
                for item in v:visit(item)
            return
        h.update(repr(v).encode())
    visit(value);return h.hexdigest()


def stats(value):
    t=torch.as_tensor(value).detach().double();finite=t[torch.isfinite(t)]
    return dict(shape=list(t.shape),count=t.numel(),nan=int(torch.isnan(t).sum()),
                positive_inf=int(torch.isposinf(t).sum()),negative_inf=int(torch.isneginf(t).sum()),
                finite_min=float(finite.min()) if finite.numel() else None,
                finite_max=float(finite.max()) if finite.numel() else None,
                finite_mean=float(finite.mean()) if finite.numel() else None)


def module_gradient_norms(model):
    """Optional recorder for already-existing grads; NEVER computes gradients."""
    sums={};present=0
    for name,p in model.named_parameters():
        group='.'.join(name.split('.')[:-1]);sums.setdefault(group,None)
        if p.grad is not None:
            sums[group]=(sums[group] or 0.)+float(p.grad.detach().double().square().sum());present+=1
    return dict(status='available_existing_gradients' if present else 'unavailable_forward_only_no_backward',
                norms={k:math.sqrt(v) if v is not None else None for k,v in sums.items()})


def shadow_multinomial(logits,target,trials,mask):
    """Independent FP64 masked-logsumexp, no EPS added to probability sums.

    Empty support with zero count is the explicit degenerate zero-count case.
    Invalid support/positive targets produce nonfinite values, never sanitized.
    """
    z=logits.detach().double();y=target.detach().double();n=trials.detach().double()
    valid=mask.bool().unsqueeze(1).expand_as(z)
    masked=z.masked_fill(~valid,-torch.inf);logp=masked-torch.logsumexp(masked,dim=2,keepdim=True)
    terms=torch.where(y.unsqueeze(1)>0,y.unsqueeze(1)*logp,torch.zeros_like(logp))
    coefficient=torch.lgamma(n+1)-torch.lgamma(y+1).sum(dim=1)
    nll=-terms.sum(dim=2)-coefficient.unsqueeze(1)
    empty=~valid.any(dim=2)
    degenerate=empty & (n.unsqueeze(1)==0) & (y.sum(dim=1).unsqueeze(1)==0)
    nll=torch.where(degenerate,torch.zeros_like(nll),nll)
    return nll,logp


class Observe:
    def __init__(self,model,mode,batch_id,source_ids):
        if mode not in MODES:raise ValueError('Unknown diagnostic mode')
        self.model=model;self.mode=mode;self.batch_id=batch_id;self.source_ids=source_ids
        self.scopes=[];self.events=[];self.bn=[];self.normalizations=[];self.levels=[]
        self.patches=[];self.hooks=[];self.bn_overrides=[]

    def patch(self,obj,key,value):
        self.patches.append((obj,key,getattr(obj,key)));setattr(obj,key,value)

    @property
    def scope(self):return self.scopes[-1] if self.scopes else None

    def owner(self,original,kind):
        def wrapped(module,*args,**kwargs):
            scope=dict(level=module.level,kind=kind,components=[],binomial_calls=0,mixture=None)
            self.scopes.append(scope)
            try:return original(module,*args,**kwargs)
            finally:self.scopes.pop()
        return wrapped

    def binomial(self,original):
        def wrapped(logit,target,n_trials,reduction,mode='logit'):
            out=original(logit,target,n_trials,reduction,mode=mode)
            scope=self.scope
            if scope:
                name='binomial_cutset' if scope['binomial_calls']==0 else 'binomial_self'
                scope['binomial_calls']+=1;scope['components'].append((name,out.detach().clone()))
                event=dict(operation=name,level=scope['level'],kind=scope['kind'],logits=stats(logit),
                           trials=stats(n_trials),target=stats(target),nll=stats(out),raw_nll=out.detach().clone(),mode=mode)
                if mode=='logit':
                    x=logit.detach().double();y=target.detach().double();n=n_trials.detach().double()
                    logp=F.logsigmoid(x);logq=F.logsigmoid(-x)
                    terms=torch.where(y>0,y*logp,torch.zeros_like(logp))+torch.where(n-y>0,(n-y)*logq,torch.zeros_like(logq))
                    prob=torch.sigmoid(logit.detach())
                    event.update(target_log_probability_without_coefficient=stats(terms),
                                 sigmoid_exact_zero=int((prob==0).sum()),sigmoid_exact_one=int((prob==1).sum()))
                self.events.append(event)
            return out
        return wrapped

    def multinomial(self,original):
        def wrapped(logit,target,n_trials,reduction,mask,mode='logit'):
            before=logit.detach().clone()
            out=original(logit,target,n_trials,reduction,mask,mode=mode)
            scope=self.scope
            if scope:
                scope['components'].append(('multinomial',out.detach().clone()))
                event=dict(operation='multinomial',level=scope['level'],kind=scope['kind'],mode=mode,
                           logits=stats(before),trials=stats(n_trials),target=stats(target),nll=stats(out),raw_nll=out.detach().clone())
                if mode=='logit':
                    valid=mask.bool().unsqueeze(1).expand_as(before)
                    shifted=before-before.max(dim=2,keepdim=True).values
                    mass=(shifted.exp()*valid).sum(dim=2)
                    positive=n_trials.unsqueeze(1).expand_as(mass)>0
                    maximum_valid=before.masked_fill(~valid,-torch.inf).max(dim=2).values
                    maximum_invalid=before.masked_fill(valid,-torch.inf).max(dim=2).values
                    shadow,logp=shadow_multinomial(before,target,n_trials,mask)
                    active_target=(target.unsqueeze(1)>0).expand_as(before)
                    event.update(masked_probability_sum=stats(mass),
                        positive_count_probability_sums_below_eps=int(((mass<mh.EPS)&positive).sum()),
                        zero_count_rows=int((n_trials==0).sum()),
                        padding_dominates_valid_max=int(((maximum_invalid>maximum_valid)&valid.any(dim=2)).sum()),
                        positive_target_exp_underflow=int(((shifted.exp()==0)&active_target).sum()),
                        positive_target_outside_mask=int((active_target&~valid).sum()),
                        target_log_probability_fp64=stats(logp[active_target]),
                        fp64_masked_logsumexp_nll=shadow,shadow_difference=stats(shadow-out.double()))
                    scope.setdefault('shadow_components',[]).append(('multinomial',shadow))
                self.events.append(event)
            return out
        return wrapped

    def before_sanitize(self,locals_,raw):
        scope=self.scope
        if not scope:return
        scope['raw_normalized']=raw.detach().clone()
        self.events.append(dict(operation='before_nan_to_num',level=scope['level'],kind=scope['kind'],
                                raw=raw.detach().clone(),statistics=stats(raw)))

    def capture_mixture(self,locals_):
        scope=self.scope
        if not scope:return
        nlls=locals_['nlls'].detach().double();logalpha=locals_['log_alpha_reduced'].detach().double()
        posterior_log=F.log_softmax(logalpha-nlls,dim=1);r=posterior_log.exp()
        terms={name:(r*value.double()).sum(dim=1) for name,value in scope['components']}
        terms['mixture_KL']=(r*(posterior_log-logalpha)).sum(dim=1)
        original=locals_['nll_mixture'].detach().double()
        reconstructed=sum(terms.values())
        scope['mixture']=dict(terms=terms,nll=original,
                              reconstruction_error=stats(reconstructed-original),
                              posterior=r,logalpha=logalpha,
                              nonfinite=stats(nlls))
        shadow=scope.get('shadow_components',[])
        if shadow:
            delta=shadow[0][1]-dict(scope['components'])['multinomial'].double()
            scope['shadow_mixture_nll']=-torch.logsumexp(logalpha-(nlls+delta),dim=1)

    def capture_normalization(self,locals_,returned):
        scope=self.scope
        if not scope:return
        batch=locals_['g_batch'];nll=scope['mixture']['nll'];n=nll.numel()
        graph_values=locals_['NLL_bch_avgbp'].detach().double()
        graph_den=float((mh.EPS+torch.count_nonzero(locals_['NLL_bch_avgbp'])).item())
        if scope['kind']=='part':
            graph=batch.bch_hg.long();part=batch.part_id.long()
            sample_counts=locals_['num_smpl_perpart'].detach().double()
            part_den=torch.count_nonzero(locals_['NLL_bch_smplparts'],dim=1).double()
            weight=batch.num_nodes_of_part.double()*locals_['num_parts_inlevel'].double()/batch.num_leafedges.double()
            weight=weight/(mh.EPS+sample_counts[graph,part])/(mh.EPS+part_den[graph])
        else:
            aug=batch.num_aug_edges_batch.long() if not locals_['post_mixture'] else torch.arange(n)
            graph=batch.bch_hg.long()[aug]
            weight=.5/(mh.EPS+batch.num_leafedges.double()[aug]);part_den=None;sample_counts=None
        terms=scope['mixture']['terms'];per_graph={}
        for key,value in terms.items():
            per_graph[key]=torch.zeros_like(graph_values).scatter_add(0,graph,weight*value)
        reconstructed=sum(per_graph.values());scalar=reconstructed.sum()/graph_den
        rec=dict(level=scope['level'],kind=scope['kind'],source_ids=self.source_ids,
                 per_graph_loss=graph_values,per_graph_terms=per_graph,scalar_loss=returned.detach().clone(),
                 raw_normalized=scope.get('raw_normalized'),graph_denominator=graph_den,
                 nonzero_part_counts=part_den,sampled_targets_per_part=sample_counts,
                 leaf_edge_denominators=batch.num_leafedges.detach().clone(),
                 target_weights_before_graph_average=weight,part_counts=locals_['num_parts_inlevel'].detach().clone(),
                 mixture_decomposition_error=scope['mixture']['reconstruction_error'],
                 normalized_decomposition_error=float(scalar-float(returned)),
                 normalized_graph_reconstruction_error=stats(reconstructed-graph_values),
                 per_graph_contribution_to_model_loss={key:value/graph_den/2 for key,value in per_graph.items()})
        if 'shadow_mixture_nll' in scope:
            rec['shadow_fp64_multinomial_scalar_loss']=float((weight*scope['shadow_mixture_nll']).sum()/graph_den)
            rec['shadow_comparison_note']='Same logits and fixed original denominators; shadow only, never fed into model forward'
        self.normalizations.append(rec)

    def bn_hook(self,name):
        def hook(module,args):
            x=args[0].detach().double();dims=(0,) if x.ndim==2 else (0,2)
            mean=x.mean(dim=dims);var=x.var(dim=dims,unbiased=False)
            running_var=module.running_var.detach().double();running_mean=module.running_mean.detach().double()
            self.bn.append(dict(module=name,input=stats(x),input_mean=mean,input_variance_biased=var,
                                running_mean=running_mean.clone(),running_variance=running_var.clone(),
                                tracked=int(module.num_batches_tracked),eps=module.eps,
                                standardized_mean_mismatch=(mean-running_mean)/torch.sqrt(running_var+module.eps),
                                variance_ratio=var/(running_var+module.eps),
                                statistics_behavior='batch_without_buffer_updates' if self.select_bn(name) else 'stored_running'))
        return hook

    def select_bn(self,name):
        parent_signnet='gnn_parent_mdl' in name and 'sign_inv_net' in name
        return self.mode=='batch_all' or self.mode=='batch_parent_signnet' and parent_signnet or self.mode=='batch_except_parent_signnet' and not parent_signnet

    def __enter__(self):
        self.saved_state=copy.deepcopy(self.model.state_dict());self.before=fingerprint(self.saved_state)
        self.saved_rng=rng_state();self.modes={name:m.training for name,m in self.model.named_modules()}
        self.profile=sys.getprofile()
        if self.profile is not None:raise RuntimeError('Refuse to override an existing profiler')
        self.model.eval()
        original_avg=mh.Edge_Link_Prediction.get_nll_avg_level
        original_mixture=mh.get_mixture_nll
        def profile(frame,event,arg):
            if event!='return':return
            if frame.f_code is original_avg.__code__:self.capture_normalization(frame.f_locals,arg)
            elif frame.f_code is original_mixture.__code__:self.capture_mixture(frame.f_locals)
            elif frame.f_code is mh.Conditional_Graph_Gen.forward.__code__ and arg is not None:
                self.levels.append(dict(level=frame.f_locals['self'].level,total=float(arg[0]),community=float(arg[1]),bipartite=float(arg[2])))
        self.patch(mh.Edge_Link_Prediction,'get_loss_gen_part',self.owner(mh.Edge_Link_Prediction.get_loss_gen_part,'part'))
        self.patch(mh.Edge_Link_Prediction,'get_loss_gen_bipart',self.owner(mh.Edge_Link_Prediction.get_loss_gen_bipart,'bipart'))
        self.patch(mh,'get_nll_binomial',self.binomial(mh.get_nll_binomial))
        self.patch(mh,'get_nll_multinomial',self.multinomial(mh.get_nll_multinomial))
        nan_original=torch.nan_to_num
        def nan_to_num(input,*args,**kwargs):
            caller=inspect.currentframe().f_back
            if caller.f_code is original_avg.__code__:self.before_sanitize(caller.f_locals,input)
            return nan_original(input,*args,**kwargs)
        self.patch(torch,'nan_to_num',nan_to_num)
        def reject_lazy(module,args):raise RuntimeError('Diagnostic would initialize a checkpoint parameter')
        for name,module in self.model.named_modules():
            if any(isinstance(p,torch.nn.parameter.UninitializedParameter) for p in module.parameters(recurse=False)):
                self.hooks.append(module.register_forward_pre_hook(reject_lazy,prepend=True))
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
                if 'sign_inv_net' in name:self.hooks.append(module.register_forward_pre_hook(self.bn_hook(name)))
                if self.select_bn(name):
                    existed='forward' in module.__dict__;old=module.__dict__.get('forward')
                    self.bn_overrides.append((module,existed,old))
                    def forward(module,x):return F.batch_norm(x,None,None,module.weight,module.bias,True,0.,module.eps)
                    module.forward=types.MethodType(forward,module)
        if any(isinstance(m,torch.nn.Dropout) and m.training for m in self.model.modules()):raise AssertionError('Dropout enabled')
        sys.setprofile(profile);return self

    def __exit__(self,exc_type,exc,tb):
        sys.setprofile(self.profile)
        for hook in self.hooks:hook.remove()
        for module,existed,old in reversed(self.bn_overrides):
            if existed:module.forward=old
            else:del module.__dict__['forward']
        for obj,key,old in reversed(self.patches):setattr(obj,key,old)
        self.after=fingerprint(self.model.state_dict());self.unchanged=self.after==self.before
        # Restore even on errors, but never hide a mutation behind restoration.
        if not self.unchanged:self.model.load_state_dict(self.saved_state)
        for name,module in self.model.named_modules():module.training=self.modes[name]
        restore_rng(self.saved_rng)
        if not self.unchanged:raise AssertionError('Weights or running buffers changed during diagnostic')

    def report(self):
        return dict(batch_id=self.batch_id,source_ids=self.source_ids,mode=self.mode,
                    loss_components=self.normalizations,levels=self.levels,operations=self.events,
                    signnet_batchnorm=self.bn,parameters_buffers_unchanged=self.unchanged,
                    existing_gradient_norms=module_gradient_norms(self.model))


def build_bank(run):
    identity=json.loads((run/'identity.json').read_text());c=EasyDict(json.loads((run/'resolved-config.json').read_text()))
    c.logger=logging.getLogger('diagnostic');c.logger.setLevel(logging.WARNING);c.model.stat_HG_pmf=None
    cache=identity['validation_cache'];files=cache['paths']['dev'];ids=cache['split_source_ids']['dev']
    for path,sha in identity['code'].items():
        if digest(ROOT/path)!=sha:raise ValueError(f'Run source changed: {path}')
    for path,sha in cache['hashes'].items():
        if digest(Path(cache['folder'])/path)!=sha:raise ValueError(f'Cache changed: {path}')
    data=HigenData(c,files,len(files),tag='dev');seed=identity['validation_seed'];saved=rng_state(data)
    batches=[];hashes=[];source_ids=[]
    try:
        seed_all(seed);data.np_rand=np.random.RandomState(seed)
        for start in range(0,len(data),c.train.batch_size):
            batch=data.collate_fn([data[i] for i in range(start,min(start+c.train.batch_size,len(data)))])
            batches.append(batch);hashes.append(fingerprint(batch));source_ids.append(ids[start:start+c.train.batch_size])
    finally:restore_rng(saved,data)
    return c,batches,dict(validation_seed=seed,source_ids=ids,batch_source_ids=source_ids,
                          batch_numeric_fingerprints=hashes,bank_fingerprint=fingerprint(batches),
                          note='One bank cloned before each forward; eval reproduction checks against historical recorded losses.')


def run_pass(model,bank,bank_meta,mode,instrument=True):
    losses=[];reports=[];saved=rng_state();seed_all(bank_meta['validation_seed']);start_rng=fingerprint(rng_state())
    saved_modes={name:module.training for name,module in model.named_modules()}
    try:
        model.eval()
        with torch.no_grad():
            for index,original in enumerate(bank):
                batch=copy.deepcopy(original)
                if fingerprint(batch)!=bank_meta['batch_numeric_fingerprints'][index]:raise AssertionError('Targets/features changed')
                if instrument:
                    with Observe(model,mode,index,bank_meta['batch_source_ids'][index]) as recorder:
                        value=model(batch)
                    reports.append(recorder.report())
                else:value=model(batch)
                losses.append(float(value))
        if fingerprint(bank)!=bank_meta['bank_fingerprint']:raise AssertionError('Target bank mutated')
        end_rng=fingerprint(rng_state())
    finally:
        restore_rng(saved)
        for name,module in model.named_modules():module.training=saved_modes[name]
    return dict(mode=mode,validation_loss=float(np.mean(losses)),batch_losses=losses,batches=reports,
                start_rng_sha256=start_rng,end_rng_sha256=end_rng,dropout_disabled=True,
                target_bank_sha256=bank_meta['bank_fingerprint'])


def flatten_pass(step,report):
    rows=[]
    for batch in report['batches']:
        for norm in batch['loss_components']:
            for index,source in enumerate(batch['source_ids']):
                row=dict(step=step,mode=report['mode'],batch=batch['batch_id'],source_id=source,
                         level=norm['level'],kind=norm['kind'],normalized_graph_loss=float(norm['per_graph_loss'][index]),
                         graph_denominator=norm['graph_denominator'])
                for name,value in norm['per_graph_contribution_to_model_loss'].items():
                    row[name+'_contribution_to_validation_mean']=float(value[index])/len(report['batches'])
                rows.append(row)
    return rows


def save_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(safe(rows))


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='exp/protocol-engineering/ws0-width64-smoke100')
    p.add_argument('--output',default=str(HERE/'results'))
    args=p.parse_args();run=Path(args.run);run=run.resolve() if run.is_absolute() else (ROOT/run).resolve()
    output=Path(args.output).resolve()
    if not output.is_relative_to(HERE) or output==HERE:p.error('Output must be a new subdirectory here')
    if output.exists():raise FileExistsError('Never overwrite a diagnostic run')
    guards={str(path):digest(path) for path in run.rglob('*') if path.is_file()}
    c,bank,metadata=build_bank(run);output.mkdir(parents=True);write_json(output/'target-bank.json',metadata)
    history=trusted_load(run/'checkpoints/latest.pt')['history']
    recorded={r['optimizer_step']:r['validation_loss'] for r in history if r['validation_loss'] is not None}
    summary=[];per_graph=[];start_rngs=[];model=mh.Graph_Gen_MultiLevels(c)
    for step in [25,50,75,100]:
        state=trusted_load(run/f'checkpoints/step_{step:08d}.pt');model.load_state_dict(state['model'])
        baseline_state=fingerprint(model.state_dict())
        for mode in MODES:
            report=run_pass(model,bank,metadata,mode);start_rngs.append(report['start_rng_sha256'])
            if fingerprint(model.state_dict())!=baseline_state:raise AssertionError('Checkpoint tensors changed')
            if mode=='eval' and abs(report['validation_loss']-recorded[step])>1e-6:raise AssertionError(f'Original eval not reproduced at {step}')
            write_json(output/f'step-{step:03d}-{mode}.json',report)
            summary.append(dict(step=step,mode=mode,validation_loss=report['validation_loss'],historical_validation_loss=recorded[step]))
            per_graph.extend(flatten_pass(step,report))
            print(step,mode,report['validation_loss'],flush=True)
        if step==50:
            plain=run_pass(model,bank,metadata,'eval',instrument=False)
            observed=next(r['validation_loss'] for r in summary if r['step']==50 and r['mode']=='eval')
            if plain['validation_loss']!=observed:raise AssertionError('Instrumentation changed original result')
            repeat=run_pass(model,bank,metadata,'eval')
            if repeat['validation_loss']!=observed:raise AssertionError('Diagnostic not reproducible')
    if len(set(start_rngs))!=1:raise AssertionError('RNG starts differ across comparisons')
    changed=[path for path,sha in guards.items() if digest(path)!=sha]
    if changed:raise AssertionError(f'Historical artifacts changed: {changed}')
    save_csv(output/'summary.csv',summary);save_csv(output/'per-graph-level-components.csv',per_graph)
    write_json(output/'summary.json',summary)
    write_json(output/'verification.json',dict(all_historical_files_unchanged=True,guarded_files=guards,
               identical_input_bank=True,identical_rng_starts=True,eval_reproduced=True,
               instrumentation_parity_at_step50=True,repeatability_at_step50=True,
               checkpoints=[25,50,75,100],modes=MODES,diagnostic_forward_count=108,
               training_updates=0,backward_calls=0,generated_graphs=0,
               script_sha256=digest(Path(__file__))))


if __name__=='__main__':main()
