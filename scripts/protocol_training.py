"""Versioned fixed-update successor to extended_training; CPU, explicit archives.

No dataset preparation, graph generation, or test-reference evaluation is invoked
by training. Historical runner/configuration/checkpoint identities remain intact.
"""
import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import pickle
import random
import signal
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import torch
import yaml
from easydict import EasyDict
from scripts.extended_training import (ROOT, atomic_json, atomic_torch, canonical_hash,
                                      digest, environment, rng_state, restore_rng,
                                      seed_all, trusted_load, run_lock)

FORMAT = 'higen-fixed-updates-v1'
PROTECTED = [ROOT/'reports', ROOT/'data', ROOT/'configs']
EXPECTED_MODEL = dict(embedding_dim=64, hidden_dim=64, hidden_dim_gps=64,
                      num_GNN_layers=2, num_GNN_prop=1, layers_gps=8,
                      layer_type_gps='CustomGatedGCN+Transformer', num_mix_component=6,
                      dist='mix_multinomial')


def path_from_root(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def primitive(value):
    if isinstance(value, dict):return {str(k):primitive(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):return [primitive(v) for v in value]
    if isinstance(value, np.generic):return value.item()
    return value


def parameter_inventory(model):
    groups = {}; lazy = []; h = hashlib.sha256(); total = 0
    for name,p in model.named_parameters():
        if isinstance(p, torch.nn.parameter.UninitializedParameter):
            lazy.append(name);continue
        group = 'embedding' if name.startswith('node_pre') else '.'.join(name.split('.')[:3])
        groups[group] = groups.get(group,0)+p.numel();total += p.numel()
        h.update(name.encode());h.update(str(tuple(p.shape)).encode());h.update(p.detach().cpu().numpy().tobytes())
    return dict(initialized_trainable_parameters=total, by_component=groups,
                uninitialized_parameter_tensors=lazy, initialized_parameter_sha256=h.hexdigest(),
                counting='Unique registered parameters; unused initialized branches included; lazy tensors excluded.')


class BatchStream:
    """No worker/iterator reconstruction; permutation and cursor are durable."""
    def __init__(self, size, batch_size, seed, state=None):
        if size < 1 or batch_size < 1:raise ValueError('Positive sizes required')
        self.size=size;self.batch_size=batch_size;self.generator=torch.Generator().manual_seed(seed)
        self.epoch=0;self.cursor=0;self.permutation=None
        if state is not None:
            if (state['size'],state['batch_size'])!=(size,batch_size):raise ValueError('Sampler dimensions changed')
            self.generator.set_state(state['generator']);self.epoch=state['epoch'];self.cursor=state['cursor']
            self.permutation=state['permutation']
            if self.permutation is not None and sorted(self.permutation)!=list(range(size)):raise ValueError('Invalid saved permutation')
            if not 0<=self.cursor<=size:raise ValueError('Invalid saved cursor')

    def indices(self):
        if self.permutation is None or self.cursor==self.size:
            if self.permutation is not None:self.epoch+=1
            self.permutation=torch.randperm(self.size,generator=self.generator).tolist();self.cursor=0
        return self.permutation[self.cursor:self.cursor+self.batch_size]

    def commit(self, count):self.cursor+=count

    def state_dict(self):
        return dict(size=self.size,batch_size=self.batch_size,epoch=self.epoch,cursor=self.cursor,
                    permutation=copy.deepcopy(self.permutation),generator=self.generator.get_state())


class UpdateSchedule:
    """LR for update k (one-indexed); independent of epoch length."""
    def __init__(self, optimizer, settings, total):
        self.optimizer=optimizer;self.settings=copy.deepcopy(settings);self.total=total;self.completed=0
        self.base=[g['lr'] for g in optimizer.param_groups]
        name=settings['name']
        if name not in ['constant','warmup_cosine']:raise ValueError('Unknown schedule')
        warm=settings.get('warmup_updates',0);ratio=settings.get('min_lr_ratio',0.)
        if not 0<=warm<total or not 0<=ratio<=1:raise ValueError('Invalid warmup or minimum LR')

    def apply(self, update):
        if not 1<=update<=self.total:raise ValueError('Update outside configured budget')
        warm=self.settings.get('warmup_updates',0);ratio=self.settings.get('min_lr_ratio',0.)
        if self.settings['name']=='constant':factor=1.
        elif warm and update<=warm:factor=update/warm
        else:factor=ratio+(1-ratio)*.5*(1+math.cos(math.pi*(update-warm)/(self.total-warm)))
        for group,base in zip(self.optimizer.param_groups,self.base):group['lr']=base*factor
        self.completed=update
        return self.optimizer.param_groups[0]['lr']

    def state_dict(self):return dict(settings=self.settings,total=self.total,completed=self.completed,base=self.base)

    def load_state_dict(self,state):
        if state['settings']!=self.settings or state['total']!=self.total:raise ValueError('Scheduler contract changed')
        self.completed=state['completed'];self.base=state['base']


def validate_loss(model, dataset, batch_size, seed):
    """Constant target-bank RNG, no sampler/parameter/buffer/RNG contamination."""
    saved_rng=rng_state(dataset);state=copy.deepcopy(model.state_dict())
    modes={name:module.training for name,module in model.named_modules()};hooks=[]
    def reject_new_lazy(module, args):
        if any(isinstance(p,torch.nn.parameter.UninitializedParameter) for p in module.parameters(recurse=False)):
            raise RuntimeError('Validation attempted to initialize an unused parameter; expand TRAIN-only initialization coverage')
    try:
        for module in model.modules():
            if any(isinstance(p,torch.nn.parameter.UninitializedParameter) for p in module.parameters(recurse=False)):
                hooks.append(module.register_forward_pre_hook(reject_new_lazy,prepend=True))
        seed_all(seed);dataset.np_rand=np.random.RandomState(seed);model.eval();values=[]
        with torch.no_grad():
            for start in range(0,len(dataset),batch_size):
                batch=dataset.collate_fn([dataset[i] for i in range(start,min(start+batch_size,len(dataset)))])
                loss=model(dataset.to_device(batch,'cpu'))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite validation loss')
                values.append(float(loss))
        return float(np.mean(values))
    finally:
        for hook in hooks:hook.remove()
        model.load_state_dict(state)
        for name,module in model.named_modules():module.training=modes[name]
        restore_rng(saved_rng,dataset)


def gradient_norm(model):
    gradients=[p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not gradients:return 0.
    if any(not torch.isfinite(g).all() for g in gradients):raise FloatingPointError('Nonfinite gradient')
    value=float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients])))
    if not math.isfinite(value):raise FloatingPointError('Nonfinite gradient norm')
    return value


def training_settings(settings):
    s=copy.deepcopy(settings)
    defaults=dict(batch_size=2,lr=.0005,weight_decay=0.,validation_every_updates=25,
                  checkpoint_every_updates=10,checkpoint_steps=[],gradient_clip_norm=None,
                  schedule={'name':'constant'},seed=1101,validation_seed=9000001)
    for key,value in defaults.items():s.setdefault(key,value)
    if not isinstance(s.get('max_updates'),int) or s['max_updates']<1:raise ValueError('Explicit positive max_updates required')
    for key in ['batch_size','checkpoint_every_updates']:
        if not isinstance(s[key],int) or s[key]<1:raise ValueError(f'Invalid {key}')
    if not isinstance(s['validation_every_updates'],int) or s['validation_every_updates']<0:raise ValueError('Invalid validation interval')
    if any(not isinstance(k,int) or not 0<=k<=s['max_updates'] for k in s['checkpoint_steps']):raise ValueError('Checkpoint step outside budget')
    if s['gradient_clip_norm'] is not None and (not math.isfinite(s['gradient_clip_norm']) or s['gradient_clip_norm']<=0):raise ValueError('Invalid clipping threshold')
    if not math.isfinite(s['lr']) or s['lr']<=0 or not math.isfinite(s['weight_decay']) or s['weight_decay']<0:raise ValueError('Invalid optimizer setting')
    schedule=s['schedule']
    if not isinstance(schedule,dict) or schedule.get('name') not in ['constant','warmup_cosine']:raise ValueError('Select constant or warmup_cosine explicitly')
    warm=schedule.get('warmup_updates',0);minimum=schedule.get('min_lr_ratio',0.)
    if not isinstance(warm,int) or not 0<=warm<s['max_updates'] or not isinstance(minimum,(int,float)) or not math.isfinite(minimum) or not 0<=minimum<=1:raise ValueError('Invalid warmup/cosine settings')
    s.setdefault('training_rng_seed',s['seed']+1000000);s.setdefault('order_seed',s['seed']+2000000)
    s.setdefault('target_seed',s['seed']+3000000)
    s['early_stopping']=False;s['mode']='fixed_optimizer_updates'
    return s


def write_history(output, history):
    temporary=output/'history.csv.tmp'
    fields=list(history[0]) if history else ['optimizer_step','loss']
    with temporary.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(history)
    os.replace(temporary,output/'history.csv')


def train_fixed(model, train, dev, settings, output, identity, *, resume=False,
                initialization=None, interrupt_after=None, metadata=None):
    """Generic engine; interrupt_after is test-only, never a scientific budget."""
    settings=training_settings(settings);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(identity);latest=output/'checkpoints/latest.pt'
    with run_lock(output):
        if latest.exists() and not resume:raise FileExistsError('Run exists; use --resume, never overwrite')
        if resume and not latest.exists():raise FileNotFoundError('No durable checkpoint to resume')
        if (output/'identity.json').exists() and json.loads((output/'identity.json').read_text())!=identity:raise ValueError('Run identity changed')
        atomic_json(output/'identity.json',identity)
        if not resume:
            for name,value in (metadata or {}).items():
                if name not in ['resolved-config.json','protocol.json','initialization.json']:raise ValueError('Unexpected run metadata filename')
                if (output/name).exists():raise FileExistsError('Run metadata already exists')
                atomic_json(output/name,value)
        state=trusted_load(latest) if resume else None
        if state:
            if state['format']!=FORMAT or state['identity_sha256']!=fingerprint or state['training']!=settings:raise ValueError('Checkpoint contract mismatch')
            model.load_state_dict(state['model'])
        optimizer=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
        scheduler=UpdateSchedule(optimizer,settings['schedule'],settings['max_updates'])
        history=[];step=0;initialization=initialization or parameter_inventory(model)
        stream=BatchStream(len(train),settings['batch_size'],settings['order_seed'],state['sampler'] if state else None)
        if state:
            optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
            history=state['history'];step=state['optimizer_step'];initialization=state['initialization']
            restore_rng(state['rng'],train)
            if scheduler.completed!=step:raise ValueError('Scheduler and optimizer positions disagree')
            # Any rows logged beyond the last durable state are not committed.
            if (output/'history.csv').exists():
                with (output/'history.csv').open() as f:logged=list(csv.DictReader(f))
                if len(logged)>len(history):
                    with (output/'events.jsonl').open('a') as f:f.write(json.dumps({'event':'rollback_uncommitted_log_tail','rows':len(logged)-len(history),'checkpoint_step':step})+'\n')
            write_history(output,history)
            # A crash can occur between atomic latest replacement and writing a
            # designated/final alias. Restore missing aliases without an update.
            if step in settings['checkpoint_steps']:
                designated=output/f'checkpoints/step_{step:08d}.pt'
                if not designated.exists():atomic_torch(designated,state)
            if step==settings['max_updates']:
                if not (output/'checkpoints/final.pt').exists():atomic_torch(output/'checkpoints/final.pt',state)
                if not (output/'completion.json').exists():
                    atomic_json(output/'completion.json',dict(optimizer_step=step,reason='fixed_update_budget',
                        sampler_epoch=stream.epoch,next_graph_cursor=stream.cursor,
                        completed_epochs=stream.epoch+int(stream.cursor==stream.size),early_stopping=False))
                return dict(reason='already_complete',optimizer_step=step)
        else:
            seed_all(settings['training_rng_seed']);train.np_rand=np.random.RandomState(settings['target_seed'])
        requested=[False]
        def request_stop(signum,frame):requested[0]=True
        handlers={sig:signal.getsignal(sig) for sig in [signal.SIGINT,signal.SIGTERM]}
        for sig in handlers:signal.signal(sig,request_stop)

        def checkpoint(reason=None):
            payload=dict(format=FORMAT,identity_sha256=fingerprint,training=settings,
                         optimizer_step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(),rng=rng_state(train),sampler=stream.state_dict(),
                         history=history,initialization=initialization,parameters=parameter_inventory(model),
                         early_stopping=False,reason=reason)
            atomic_torch(latest,payload)
            if step in settings['checkpoint_steps']:
                target=output/f'checkpoints/step_{step:08d}.pt'
                if not target.exists():atomic_torch(target,payload)
            if reason:
                atomic_torch(output/'checkpoints/final.pt',payload)
                atomic_json(output/'completion.json',dict(optimizer_step=step,reason=reason,
                            sampler_epoch=stream.epoch,next_graph_cursor=stream.cursor,
                            completed_epochs=stream.epoch+int(stream.cursor==stream.size),early_stopping=False))
            write_history(output,history)

        phase='initial_checkpoint'
        try:
            if not state:checkpoint()
            while step<settings['max_updates']:
                if requested[0]:checkpoint('interrupted');return dict(reason='interrupted',optimizer_step=step)
                phase='fetch_training_batch'
                started=time.perf_counter();indices=stream.indices()
                batch=train.collate_fn([train[i] for i in indices]);model.train();optimizer.zero_grad(set_to_none=True)
                phase='training_forward'
                lr=scheduler.apply(step+1);loss=model(train.to_device(batch,'cpu'))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                phase='backward'
                loss.backward();norm=gradient_norm(model)
                if settings['gradient_clip_norm'] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip_norm'],error_if_nonfinite=True)
                post_norm=gradient_norm(model);phase='optimizer_update';optimizer.step()
                if any(not torch.isfinite(p).all() for p in model.parameters() if not isinstance(p,torch.nn.parameter.UninitializedParameter)):
                    raise FloatingPointError('Nonfinite parameter after optimizer update')
                step+=1;stream.commit(len(indices))
                update_seconds=time.perf_counter()-started;val=None;val_seconds=0.
                if settings['validation_every_updates'] and step%settings['validation_every_updates']==0:
                    phase='validation'
                    t=time.perf_counter();val=validate_loss(model,dev,settings['batch_size'],settings['validation_seed']);val_seconds=time.perf_counter()-t
                row=dict(optimizer_step=step,epoch_index=stream.epoch,next_graph_cursor=stream.cursor,
                         source_indices=','.join(map(str,indices)),train_loss=float(loss.detach()),validation_loss=val,
                         learning_rate=lr,gradient_norm_pre_clip=norm,gradient_norm_post_clip=post_norm,
                         update_seconds=update_seconds,validation_seconds=val_seconds)
                history.append(row);write_history(output,history)
                final=step==settings['max_updates'];interrupted=requested[0] or interrupt_after==step
                reason='fixed_update_budget' if final else 'interrupted' if interrupted else None
                phase='checkpoint'
                if reason or step%settings['checkpoint_every_updates']==0 or step in settings['checkpoint_steps']:checkpoint(reason)
                print(f'UPDATE {step}/{settings["max_updates"]} loss={row["train_loss"]:.6f} val={val} lr={lr:.7g} grad={norm:.5g} seconds={update_seconds:.3f}',flush=True)
                if reason:return dict(reason=reason,optimizer_step=step)
        except BaseException as error:
            with (output/'failures.jsonl').open('a') as f:
                f.write(json.dumps(dict(last_completed_in_memory=step,attempted_update=step if phase in ['validation','checkpoint'] else step+1,
                                        phase=phase,error=str(error),traceback=traceback.format_exc()))+'\n')
            raise
        finally:
            for sig,handler in handlers.items():signal.signal(sig,handler)


def cache_spec(folder):
    folder=path_from_root(folder);manifest_path=folder/'manifest.json'
    if not manifest_path.is_file():raise FileNotFoundError(f'Missing archived cache {folder}; no regeneration')
    manifest=json.loads(manifest_path.read_text());splits=manifest['splits'];count=len(manifest['graphs'])
    if set(splits)!={'train','dev','test'} or any(not splits[s] for s in splits):raise ValueError('Require nonempty train/dev/test')
    flattened=sum([splits[k] for k in ['train','dev','test']],[])
    if sorted(flattened)!=list(range(count)):raise ValueError('Overlapping/incomplete split')
    ids=manifest.get('source_ids',list(range(count)))
    if len(ids)!=count or len(set(ids))!=count:raise ValueError('Duplicate/misaligned source IDs')
    policy=manifest['identity']
    if policy['coarsening_alg']!='SC0' or policy['num_levels']!=2 or policy['node_order']!='BFSDC':raise ValueError('Primary protocol requires SC0/two levels/BFSDC')
    name=policy['name'];paths={};hashes={'manifest.json':digest(manifest_path),'raw_graphs.pickle':digest(folder/'raw_graphs.pickle')}
    for split,positions in splits.items():
        paths[split]=[]
        for rank,index in enumerate(positions):
            path=folder/name/f'model_higen_{split}_BFSDC_precompute'/f'{split}_{rank}.p'
            if not path.is_file():raise FileNotFoundError(path)
            paths[split].append(str(path))
            hashes[str(path.relative_to(folder))]=digest(path)
    return dict(folder=str(folder),manifest=manifest,paths=paths,hashes=hashes,
                source_ids=ids,split_source_ids={k:[ids[i] for i in v] for k,v in splits.items()})


def resolve_protocol(path, overrides=None):
    path=path_from_root(path);protocol=yaml.safe_load(path.read_text())
    if protocol.get('schema')!=1:raise ValueError('Unsupported protocol schema')
    protocol=copy.deepcopy(protocol)
    if overrides:
        for k,v in overrides.items():
            if v is not None:protocol['training'][k]=v
    protocol['training']=training_settings(protocol['training'])
    cache=cache_spec(protocol['source_cache']);dev_cache=cache_spec(protocol.get('validation_cache',protocol['source_cache']))
    if (cache['source_ids'],cache['manifest']['splits'],cache['hashes']['raw_graphs.pickle'])!=(dev_cache['source_ids'],dev_cache['manifest']['splits'],dev_cache['hashes']['raw_graphs.pickle']):raise ValueError('Validation cache changes source cohort/split')
    base_path=path_from_root(protocol['base_config']);base=yaml.safe_load(base_path.read_text())
    from utils.arg_helper import update_config_with_defaults
    from utils.graph_helper import PMF_stat_HG
    c=EasyDict(copy.deepcopy(base));c.model.update(protocol['model']);update_config_with_defaults(c)
    # The base YAML supplies model/sampling defaults, not a second competing
    # dataset identity. The pinned archived manifest is authoritative.
    policy=cache['manifest']['identity']
    for key in ['ws','ba','imdb','cache_root']:
        c.dataset.pop(key,None)
    for key in ['name','num_levels','coarsening_alg','coarsening_seed','node_order','level_startFromRoot',
                'train_ratio','dev_ratio','split_seed','split_shuffle','generator','ws','ba','imdb']:
        if key in policy:c.dataset[key]=copy.deepcopy(policy[key])
    c.dataset.cache_id=cache['manifest']['cache_id'];c.dataset.cache_identity=copy.deepcopy(policy)
    for key,value in EXPECTED_MODEL.items():
        if c.model[key]!=value:raise ValueError(f'Option A mismatch: {key}')
    if (c.gt.dim_hidden,c.gt.dim_inner,c.gt.layers,c.gt.n_heads,c.gt.layer_type)!=(64,64,8,4,'CustomGatedGCN+Transformer'):raise ValueError('Resolved GPS differs from Option A')
    # Other architecture, PE, dropout, and decoder controls must remain baseline values.
    allowed=set(EXPECTED_MODEL)
    for k,v in protocol['model'].items():
        if k not in allowed and v!=base['model'].get(k):raise ValueError(f'Unexpected architecture override {k}')
    if c.gt.attn_dropout!=base['gt']['attn_dropout']:raise ValueError('Attention dropout changed')
    fixed=dict(gnn_aug_part='GATgran',gnn_aug_bipart='GPSModel',context_parent='GPSModel',context_part='aug',
               postMixBP=False,edge_feat_dim=12,use_gran_feat='only',to_joint_aug_bp='all',
               LP_model='b10_m12_s1',link_cntx_type='cat72',link_cntx_type_bp='cat3',NLL_avg='adv')
    if any(c.model.get(k)!=v for k,v in fixed.items()):raise ValueError('Baseline model/decoder contract changed')
    if (c.gt.dropout,c.gt.attn_dropout,c.gt.batch_norm,c.gt.layer_norm)!=(0.,.5,True,False):raise ValueError('Baseline dropout/normalization changed')
    if c.model.node_feat_types!=['SignNet','RWSE','Cycles']:raise ValueError('Baseline encodings changed')
    train_graphs=[]
    for index,path_ in zip(cache['manifest']['splits']['train'],cache['paths']['train']):
        with open(path_,'rb') as f:orders=pickle.load(f)
        if len(orders)!=1:raise ValueError('One canonical order required')
        name=cache['manifest']['identity']['name'];sid=cache['source_ids'][index]
        expected=f'{name}_source{sid:04d}' if 'source_ids' in cache['manifest'] else f'{name}_{index:04d}'
        if orders[0].hg_name!=expected:raise ValueError('Training source-ID mismatch')
        props=cache['manifest']['graphs'][index]
        if (orders[0].num_leafnodes,orders[0].sum_leafedges)!=(props['nodes'],props['edges']):raise ValueError('Cached training graph statistics mismatch')
        train_graphs.append(orders)
    for index,path_ in zip(dev_cache['manifest']['splits']['dev'],dev_cache['paths']['dev']):
        with open(path_,'rb') as f:orders=pickle.load(f)
        name=dev_cache['manifest']['identity']['name'];sid=dev_cache['source_ids'][index]
        expected=f'{name}_source{sid:04d}' if 'source_ids' in dev_cache['manifest'] else f'{name}_{index:04d}'
        if len(orders)!=1 or orders[0].hg_name!=expected:raise ValueError('Validation source-ID mismatch')
    max_nodes=max(orders[0].num_leafnodes for orders in train_graphs)
    width=protocol.get('input_width','train_max');width=max_nodes if width=='train_max' else int(width)
    if width<max_nodes:raise ValueError('Input projection smaller than training maximum')
    c.dataset.max_num_nodes_all=width;c.dataset.data_path=cache['folder'];c.model.num_levels=2;c.model.temperature=1
    c.dataset.num_levels=2;c.dataset.coarsening_alg='SC0';c.dataset.node_order='BFSDC';c.model.num_canonical_order=1
    if c.model.get('node_order','BFSDC')!='BFSDC':raise ValueError('Conflicting ordering controls')
    c.seed=protocol['training']['target_seed'];c.device='cpu';c.use_gpu=False;c.use_amp=False;c.verbose=0;c._verbose=0
    c.logger=logging.getLogger('protocol.model');c.logger.setLevel(logging.WARNING)
    c.train=EasyDict(optimizer='Adam',lr=protocol['training']['lr'],wd=protocol['training']['weight_decay'],
                     batch_size=protocol['training']['batch_size'],num_workers=0,shuffle=True)
    pmf=PMF_stat_HG(train_graphs);c.model.max_num_nodes=pmf.max_num_nodes;c.model.stat_HG_pmf=pmf
    c.dataset.sparse_ratio=[]
    for level in range(2):
        edges=sum(orders[0][level].num_edges for orders in train_graphs)
        possible=sum(orders[0][level].num_nodes**2 for orders in train_graphs)
        c.dataset.sparse_ratio.append((possible-edges)/edges)
    evaluation=protocol['evaluation']
    if evaluation!=dict(kernel='laplacian_tv',bandwidth=1.,clustering_bins=100,projection='positive_weight_binary',baseline_attempts_per_edge=20):raise ValueError('Evaluation contract must use predefined settings')
    resolved=primitive({k:v for k,v in c.items() if k!='logger'})
    resolved['model'].pop('stat_HG_pmf',None)
    code=[ROOT/'model_higen.py',Path(__file__),ROOT/'scripts/protocol_metrics.py']+sorted((ROOT/'utils').rglob('*.py'))
    code.append(ROOT/'scripts/extended_training.py')
    code_hash={str(p.relative_to(ROOT)):digest(p) for p in code}
    runtime=environment();runtime['igraph']=importlib.metadata.version('igraph')
    identity=primitive(dict(format=FORMAT,protocol=protocol,resolved_model=resolved,
                           base_config_sha256=digest(base_path),code=code_hash,environment=runtime,
                           source_cache=cache,validation_cache=dev_cache,
                           fitting=dict(rule='training_hierarchies_only',source_ids=cache['split_source_ids']['train'],
                                        root_statistics=[[int(levels),int(nodes),int(mass),int(edges)]
                                                         for nodes,mass,edges,levels in pmf.graph_stat_list],
                                        root_tuple_order=['levels','nodes','mass','directed_edges']),
                           hierarchy_statistics=dict(max_num_nodes=list(map(int,pmf.max_num_nodes)),
                                                     max_num_nodes_part=list(map(int,pmf.max_num_nodes_part)),
                                                     part_node_count_pmf=[p.tolist() for p in pmf.num_nodes_parts_pmf_train]),
                           model_seed=protocol['training']['seed'],validation_seed=protocol['training']['validation_seed']))
    return dict(protocol=protocol,config=c,cache=cache,validation_cache=dev_cache,identity=identity,
                resolved=resolved,pmf=pmf)


def datasets(context):
    from utils.higen_data import HigenData
    c=context['config'];a=context['cache'];b=context['validation_cache']
    return (HigenData(c,a['paths']['train'],len(a['paths']['train']),tag='train'),
            HigenData(c,b['paths']['dev'],len(b['paths']['dev']),tag='dev'))


def construct_model(context, resume=False):
    from model_higen import Graph_Gen_MultiLevels
    from utils.higen_data import HigenData
    settings=context['protocol']['training'];seed_all(settings['seed'])
    model=Graph_Gen_MultiLevels(context['config']).to('cpu');before=parameter_inventory(model)
    if resume:return model,None
    # Training-only, evaluation-mode shape initialization; no optimizer update,
    # no validation/test fitting, and no BN running-stat updates.
    paths=context['cache']['paths']['train'][:settings['batch_size']]
    c=copy.deepcopy(context['config']);c.seed=8000001
    calibration=HigenData(c,paths,len(paths),tag='train')
    model.eval()
    with torch.no_grad():
        batch=calibration.collate_fn([calibration[i] for i in range(len(calibration))])
        value=model(calibration.to_device(batch,'cpu'))
        if not torch.isfinite(value):raise FloatingPointError('Nonfinite TRAIN-only initialization loss')
    after=parameter_inventory(model)
    return model,dict(constructor=before,materialized_before_updates=after,
                      calibration_source_ids=context['cache']['split_source_ids']['train'][:len(paths)],
                      calibration_target_seed=8000001,
                      note='Independent training RNG starts after shape initialization; no historical trajectory claim.')


def assert_matched(contexts, same_cohort=True):
    first=contexts[0]
    for other in contexts[1:]:
        for key in ['model','gt','posenc_SignNet','posenc_RWSE','posenc_Cycles']:
            left=copy.deepcopy(first['resolved'][key]);right=copy.deepcopy(other['resolved'][key])
            if key=='model':left.pop('max_num_nodes',None);right.pop('max_num_nodes',None)
            if left!=right:raise ValueError(f'Unmatched architecture/encoding: {key}')
        for key in ['coarsening_alg','num_levels','node_order','num_subgraph_batch','num_bigraph_batch','no_self_edge']:
            if first['resolved']['dataset'][key]!=other['resolved']['dataset'][key]:raise ValueError(f'Unmatched hierarchy/target policy: {key}')
        if first['protocol']['evaluation']!=other['protocol']['evaluation']:raise ValueError('Unmatched evaluation contract')
        a=copy.deepcopy(first['protocol']['training']);b=copy.deepcopy(other['protocol']['training'])
        for s in ['seed','training_rng_seed','order_seed','target_seed']:a.pop(s,None);b.pop(s,None)
        if a!=b:raise ValueError('Unmatched training/validation protocol')
        if same_cohort:
            for key in ['source_ids','split_source_ids']:
                if first['cache'][key]!=other['cache'][key]:raise ValueError('Unmatched source cohort/split')
            if first['cache']['hashes']['raw_graphs.pickle']!=other['cache']['hashes']['raw_graphs.pickle']:raise ValueError('Unmatched original graphs')
            if first['validation_cache']['hashes']!=other['validation_cache']['hashes']:raise ValueError('Validation representations differ')
            if first['identity']['fitting']!=other['identity']['fitting']:raise ValueError('Root fitting sources/statistics differ')
            if first['config'].dataset.max_num_nodes_all!=other['config'].dataset.max_num_nodes_all:raise ValueError('Input capacity differs')
    return dict(matched=True,same_cohort=same_cohort,root_fitting='training_only',evaluation=first['protocol']['evaluation'])


def safe_run_directory(path):
    path=path_from_root(path);parent=ROOT/'exp/protocol-engineering'
    if not path.is_relative_to(parent) or path==parent:raise ValueError('Runs must be inside exp/protocol-engineering/<new-run>')
    return path


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    inspect=sub.add_parser('inspect');inspect.add_argument('--config',required=True)
    match=sub.add_parser('check-match');match.add_argument('--configs',nargs='+',required=True);match.add_argument('--different-cohorts',action='store_true')
    train=sub.add_parser('train');train.add_argument('--config',required=True);train.add_argument('--run-dir',required=True)
    train.add_argument('--updates',type=int);train.add_argument('--seed',type=int);train.add_argument('--validation-every',type=int)
    train.add_argument('--checkpoint-steps',type=int,nargs='+');train.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.command=='check-match':
        print(json.dumps(assert_matched([resolve_protocol(x) for x in args.configs],not args.different_cohorts),indent=2));return
    overrides={}
    if args.command=='train':overrides=dict(max_updates=args.updates,seed=args.seed,validation_every_updates=args.validation_every,checkpoint_steps=args.checkpoint_steps)
    context=resolve_protocol(args.config,overrides)
    if args.command=='inspect':
        print(json.dumps(dict(protocol=context['protocol'],resolved=context['resolved'],identity_sha256=canonical_hash(context['identity'])),indent=2));return
    output=safe_run_directory(args.run_dir)
    if (output/'identity.json').exists() and json.loads((output/'identity.json').read_text())!=context['identity']:raise ValueError('Configuration/cache/code/environment changed; create a new run')
    if not args.resume and output.exists() and any(output.iterdir()):raise FileExistsError('Nonempty run directory; no overwrite')
    model,initialization=construct_model(context,args.resume);train_data,dev_data=datasets(context)
    metadata={'resolved-config.json':context['resolved'],'protocol.json':context['protocol'],'initialization.json':initialization}
    result=train_fixed(model,train_data,dev_data,context['protocol']['training'],output,context['identity'],resume=args.resume,
                       initialization=initialization,metadata=metadata)
    print(json.dumps(result))


if __name__=='__main__':main()
