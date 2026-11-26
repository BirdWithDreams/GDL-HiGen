"""Final opt-in likelihood-v2 + training-only BN calibration protocol.

Training state is never recalibrated. Validation/generation use disposable
training-only calibrated copies, ordinary eval semantics, and frozen buffers.
"""
import argparse
import copy
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import time
import torch
from scripts import protocol_training as t
from scripts.protocol_numerics import numerical_protocol, VERSION
from scripts.protocol_bn_calibration import calibrated_copy,POLICY,CALIBRATION_SEED,select_parent_gps

NUMERICS=dict(likelihood=VERSION,batchnorm_validation=POLICY,
              calibration_seed=CALIBRATION_SEED,calibration_passes=1,
              nonfinite='fail_before_sanitization')


def bn_hash(model):
    h=hashlib.sha256()
    for name,module in model.named_modules():
        if select_parent_gps(name,module):
            for key,value in module.named_buffers():
                h.update((name+'.'+key).encode());h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def resolve(path):
    c=t.resolve_protocol(path)
    if c['protocol'].get('numerics')!=NUMERICS:raise ValueError('Explicit final numerical policy required')
    c['identity']['numerics']=copy.deepcopy(NUMERICS)
    for file in [Path(__file__).resolve(),t.ROOT/'scripts/protocol_numerics.py',t.ROOT/'scripts/protocol_bn_calibration.py']:
        c['identity']['code'][str(file.relative_to(t.ROOT))]=t.digest(file)
    c['identity']['calibration']=dict(policy=POLICY,source_ids=c['cache']['split_source_ids']['train'],
        source_cache_hashes=c['cache']['hashes'],target_seed=CALIBRATION_SEED,
        batch_size=c['protocol']['training']['batch_size'],order='canonical training cache order',passes=1,
        dropout=False,buffer_scope='disposable inference copy only',statistic='equal-batch cumulative BN averages')
    return c


def train(c,out,resume=False,interrupt_after=None):
    if not resume and out.exists() and any(out.iterdir()):raise FileExistsError('Never overwrite a run')
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=c['identity']:raise ValueError('Identity changed')
    events={};records=[];ordinary=t.validate_loss
    with numerical_protocol(events):
        model,init=t.construct_model(c,resume);train_data,dev=t.datasets(c)
        def validate(model,dataset,batch_size,seed):
            original=ordinary(model,dataset,batch_size,seed)
            calibrated,metadata=calibrated_copy(model,train_data,batch_size)
            before=bn_hash(calibrated)
            value=ordinary(calibrated,dataset,batch_size,seed)
            if before!=bn_hash(calibrated):raise RuntimeError('Validation mutated calibrated BN buffers')
            records.append(dict(ordinary_eval_loss=original,calibrated_eval_loss=value,
                                calibrated_bn_sha256=before,metadata=metadata,
                                fit_source_ids=c['cache']['split_source_ids']['train']))
            return value
        t.validate_loss=validate
        try:
            result=t.train_fixed(model,train_data,dev,c['protocol']['training'],out,c['identity'],resume=resume,
                initialization=init,interrupt_after=interrupt_after,
                metadata={'resolved-config.json':c['resolved'],'protocol.json':c['protocol'],'initialization.json':init})
        finally:t.validate_loss=ordinary
    dest=out/f'numerics-through-{result["optimizer_step"]:08d}.json'
    if not dest.exists():t.atomic_json(dest,dict(policy=NUMERICS,validation=records,**events))
    return result


def generate(c,out,step,count,seed):
    """Bounded engineering generation using the SAME frozen inference policy."""
    from scripts import protocol_metrics as m
    from utils.graph_helper import HG
    if not 1<=count<=3:raise ValueError('Engineering command limited to 1..3 samples')
    identity=json.loads((out/'identity.json').read_text())
    if identity!=c['identity']:raise ValueError('Run identity differs from resolved protocol')
    checkpoint=out/f'checkpoints/step_{step:08d}.pt';state=t.trusted_load(checkpoint)
    if state['identity_sha256']!=t.canonical_hash(identity):raise ValueError('Checkpoint identity mismatch')
    dest=out/f'generation-step-{step:08d}'
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir();events={};graphs=[];rng=[];started=time.perf_counter()
    saved_rng=t.rng_state()
    try:
        with numerical_protocol(events):
            model,_=t.construct_model(c,True);model.load_state_dict(state['model']);train_data,_=t.datasets(c)
            inference,meta=calibrated_copy(model,train_data,c['protocol']['training']['batch_size'])
            weights=t.parameter_inventory(inference);buffers=bn_hash(inference)
            training_graphs=[]
            for path in c['cache']['paths']['train']:
                with open(path,'rb') as f:training_graphs.append(pickle.load(f))
            c['pmf'].compute_stat_of_degree(training_graphs)
            t.seed_all(seed);roots=c['pmf'].sample2(count,leaf_edge_weight=1)
            for i,(levels,nodes,mass,edges) in enumerate(roots):
                root=HG.make_root_graph(n_levels=levels,num_leafnodes=nodes,sum_leafedges=mass,num_leafedges=edges,hg_name=f'HG{i}').to('cpu')
                before=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
                with torch.no_grad():hg=inference.generate([root])[0]
                graphs.append(hg.to_networkx(level='all',add_child_cluster=True,add_node_parts=False))
                rng.append(dict(sample=i,torch_before=before,torch_after=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()))
            if weights!=t.parameter_inventory(inference) or buffers!=bn_hash(inference):raise RuntimeError('Generation changed inference parameters/BN buffers')
            t.atomic_torch(dest/'inference-bn-buffers.pt',{n:mod.state_dict() for n,mod in inference.named_modules() if select_parent_gps(n,mod)})
        generated=dest/'generated.pickle.xz'
        with lzma.open(generated,'wb') as f:pickle.dump(graphs,f)
        t.atomic_json(dest/'sampling.json',dict(seed=seed,resets_inside_loop=0,root_statistics=[list(map(int,row)) for row in roots],rng=rng,
            inference_policy=NUMERICS,calibration=meta,fit_source_ids=c['cache']['split_source_ids']['train'],
            calibrated_bn_sha256=buffers,inference_bn_artifact_sha256=t.digest(dest/'inference-bn-buffers.pt'),
            seconds=time.perf_counter()-started,**events))
        m.record_samples(out,checkpoint,generated,dest/'sampling.json',dest/'provenance.json')
        result=m.evaluate_artifact(c,generated,dest/'provenance.json','validation','development',dest/'validation-evaluation')
        return dict(samples=len(graphs),metrics=result['metrics'],output=str(dest))
    except BaseException as error:
        with lzma.open(dest/'partial-generated.pickle.xz','wb') as f:pickle.dump(graphs,f)
        t.atomic_json(dest/'failure.json',dict(error=str(error),completed_samples=len(graphs),requested=count))
        raise
    finally:t.restore_rng(saved_rng)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['train','generate-smoke'])
    p.add_argument('--config',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--interrupt-after',type=int);p.add_argument('--step',type=int,default=100)
    p.add_argument('--count',type=int,default=3);p.add_argument('--sampling-seed',type=int,default=501101)
    a=p.parse_args();c=resolve(a.config);out=t.safe_run_directory(a.run_dir)
    result=train(c,out,a.resume,a.interrupt_after) if a.command=='train' else generate(c,out,a.step,a.count,a.sampling_seed)
    print(json.dumps(result))


if __name__=='__main__':main()
