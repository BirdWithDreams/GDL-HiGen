"""Frozen main research v1. No experiment runs on import or readiness checks."""
import argparse
import hashlib
import json
import lzma
import os
import pickle
import time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import torch
from scripts import protocol_training as t, protocol_calibrated as corrected
from scripts.lr_pilot_phase_a import horizon_engine

ROOT=t.ROOT
MATRIX=ROOT/'configs/main_v1/matrix.json'
MANIFEST=ROOT/'reports/main-experiments-v1/manifest.json'
STEPS=[5000,10000,15000]


def matrix():return json.loads(MATRIX.read_text())


def job_named(name):
    return next(j for j in matrix()['jobs'] if j['job']==name)


def contract(c,job):
    p=c['protocol'];s=p['training'];v=p['main']
    if (s['seed'],s['max_updates'],s['lr'],s['batch_size'],s['weight_decay'],s['gradient_clip_norm'])!=(job['training_seed'],15000,.0001,2,0.,None):raise ValueError('Frozen training contract changed')
    if (s['schedule'],s['validation_every_updates'],s['checkpoint_every_updates'],s['checkpoint_steps'])!=({'name':'constant','horizon_updates':30000},250,250,STEPS):raise ValueError('Frozen schedule/checkpoints changed')
    expected=dict(version='higen-main-v1',job=job['job'],condition=job['condition'],question=job['question'],cohort=job['cohort'],seed_rank=v['seed_rank'],sampling_seed=job['sampling_seed'],samples=60,primary_step=15000,secondary_steps=[5000,10000])
    if v!=expected:raise ValueError('Main experiment metadata changed')
    if job['sampling_seed']!=job['training_seed']+500000:raise ValueError('Sampling seed mapping changed')


def resolve(job,seal=True):
    c=corrected.resolve(job['config']);contract(c,job)
    for name in ['main_research_v1.py','main_calibration_v1.py','lr_pilot_phase_a.py','phase_b_records.py']:
        path=ROOT/'scripts'/name;c['identity']['code'][str(path.relative_to(ROOT))]=t.digest(path)
    if seal:
        frozen=json.loads(MANIFEST.read_text())
        if frozen['matrix_sha256']!=t.digest(MATRIX):raise ValueError('Matrix changed after readiness seal')
        entry=frozen['jobs'][job['job']]
        if entry['config_sha256']!=t.digest(ROOT/job['config']) or entry['identity_sha256']!=t.canonical_hash(c['identity']):raise ValueError('Frozen provenance changed; investigate before running')
    return c


def run_path(job):
    p=(ROOT/job['run_dir']).resolve()
    if not p.is_relative_to(ROOT/'exp/main-research-v1'):raise ValueError('Main output must be isolated')
    return p


def verify_run(c,out):
    if json.loads((out/'identity.json').read_text())!=c['identity']:raise ValueError('Run identity mismatch')


def train(job,c,resume=False):
    out=run_path(job);latest=out/'checkpoints/latest.pt'
    exists=out.exists() and any(out.iterdir())
    if exists and not resume:raise FileExistsError('Use --resume for an existing main run')
    if exists and not latest.exists():raise RuntimeError('Nonempty run has no durable checkpoint; preserve and investigate')
    if latest.exists():
        verify_run(c,out)
        if (out/'failures.jsonl').exists():raise RuntimeError('Recorded numerical/implementation failure: investigate; no silent retry')
        state=t.trusted_load(latest)
        if state['identity_sha256']!=t.canonical_hash(c['identity']):raise ValueError('Checkpoint identity mismatch')
        if state['optimizer_step']==15000 and all((out/f'checkpoints/{name}').exists() for name in ['step_00015000.pt','final.pt']) and (out/'completion.json').exists():return dict(reason='already_complete',optimizer_step=15000)
    with horizon_engine():result=corrected.train(c,out,resume=latest.exists())
    # A graceful signal is not a successful completed batch job.
    if result['optimizer_step']!=15000:raise InterruptedError('Durable interruption saved; rerun with --resume')
    return result


def save_pickle(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    with lzma.open(temp,'wb') as f:pickle.dump(value,f)
    os.replace(temp,path)


def torch_hash():return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def completion_trace(hg):
    rows=[]
    for level,graph in enumerate(hg):
        if graph is None:continue
        for index,part in enumerate(getattr(graph,'part_ls',[]) or []):
            row=dict(level=level,community=index)
            for attr in ['num_nodes','is_completed','remaining_weight','all_weight']:
                value=getattr(part,attr,None)
                if torch.is_tensor(value):value=value.detach().cpu().tolist()
                row[attr]=value
            rows.append(row)
    return rows


def generate(job,c,step,resume=False):
    """Unchanged decoder; commit each draw and RNG at its sample boundary.

    Completed invalid/incomplete hierarchies are kept. Exceptions stop the batch;
    failed draws are never silently retried or replaced.
    """
    from scripts import protocol_metrics as m
    from scripts.protocol_numerics import numerical_protocol
    from scripts.protocol_bn_calibration import calibrated_copy,select_parent_gps
    from scripts.phase_b_records import record_existing,record_cached_references
    from utils.graph_helper import HG
    if step not in STEPS:raise ValueError('Predefined checkpoints only')
    out=run_path(job);verify_run(c,out);checkpoint=out/f'checkpoints/step_{step:08d}.pt'
    state=t.trusted_load(checkpoint)
    if state['optimizer_step']!=step or state['identity_sha256']!=t.canonical_hash(c['identity']):raise ValueError('Wrong checkpoint')
    dest=out/f'generation-step-{step:08d}';binding=dict(checkpoint_sha256=t.digest(checkpoint),identity_sha256=t.canonical_hash(c['identity']),seed=job['sampling_seed'],count=60)
    if dest.exists() and not resume:raise FileExistsError('Preserve existing generation; use --resume')
    dest.mkdir(exist_ok=True)
    if (dest/'failure.json').exists():raise RuntimeError('Failed sample retained; inspect failure before any recovery')
    if (dest/'generation-complete.json').exists():
        done=json.loads((dest/'generation-complete.json').read_text())
        if done['binding']!=binding or done['hashes']!={name:t.digest(dest/name) for name in done['hashes']}:raise ValueError('Completed generation changed')
        return dict(reason='already_generated',samples=60)
    saved=t.rng_state();events={};started=time.perf_counter();hg=None
    try:
        with numerical_protocol(events):
            model,_=t.construct_model(c,True);model.load_state_dict(state['model']);training,_=t.datasets(c)
            inference,calibration=calibrated_copy(model,training,2)
            weights=t.parameter_inventory(inference);buffers=corrected.bn_hash(inference)
            training_graphs=[]
            for path in c['cache']['paths']['train']:
                with open(path,'rb') as f:training_graphs.append(pickle.load(f))
            c['pmf'].compute_stat_of_degree(training_graphs)
            initial=dest/'sampling-start.pt'
            if initial.exists():
                start=t.trusted_load(initial)
                if start['binding']!=binding or start['bn_hash']!=buffers:raise ValueError('Sampling resume identity/BN changed')
            else:
                if any(dest.iterdir()):raise RuntimeError('Unjournaled generation directory; preserve and inspect')
                t.seed_all(job['sampling_seed']);roots=c['pmf'].sample2(60,leaf_edge_weight=1)
                start=dict(binding=binding,roots=[list(map(int,r)) for r in roots],rng=t.rng_state(),bn_hash=buffers)
                t.atomic_torch(initial,start)
            roots=start['roots'];draws=[]
            for i in range(60):
                path=dest/f'sample-{i:03d}.pt'
                if path.exists():draws.append(t.trusted_load(path))
                else:break
            if len(list(dest.glob('sample-*.pt')))!=len(draws):raise ValueError('Noncontiguous sample journal')
            if any(d['sample']!=i or d['binding']!=binding for i,d in enumerate(draws)):raise ValueError('Sample journal identity changed')
            t.restore_rng(draws[-1]['rng_after'] if draws else start['rng'])
            for i in range(len(draws),60):
                levels,nodes,mass,edges=roots[i]
                root=HG.make_root_graph(n_levels=levels,num_leafnodes=nodes,sum_leafedges=mass,num_leafedges=edges,hg_name=f'HG{i}').to('cpu')
                before=torch_hash();hg=None
                with torch.no_grad():hg=inference.generate([root])[0]
                graph=hg.to_networkx(level='all',add_child_cluster=True,add_node_parts=False)
                if weights!=t.parameter_inventory(inference) or buffers!=corrected.bn_hash(inference):raise RuntimeError('Inference state mutated')
                draw=dict(sample=i,binding=binding,graph=graph,completion=completion_trace(hg),torch_before=before,torch_after=torch_hash(),rng_after=t.rng_state())
                t.atomic_torch(dest/f'sample-{i:03d}.pt',draw);draws.append(draw);hg=None
            if not (dest/'inference-bn-buffers.pt').exists():t.atomic_torch(dest/'inference-bn-buffers.pt',{n:mod.state_dict() for n,mod in inference.named_modules() if select_parent_gps(n,mod)})
        # Export is recoverable from the immutable per-sample journal.
        if not (dest/'generated.pickle.xz').exists():save_pickle(dest/'generated.pickle.xz',[d['graph'] for d in draws])
        if not (dest/'sampling.json').exists():t.atomic_json(dest/'sampling.json',dict(seed=job['sampling_seed'],resets_inside_loop=0,root_statistics=roots,rng=[{k:d[k] for k in ['sample','torch_before','torch_after']} for d in draws],inference_policy=corrected.NUMERICS,calibration=calibration,fit_source_ids=c['cache']['split_source_ids']['train'],calibrated_bn_sha256=buffers,inference_bn_artifact_sha256=t.digest(dest/'inference-bn-buffers.pt'),seconds=time.perf_counter()-started,**events))
        t.atomic_json(dest/'completion-diagnostics.json',dict(samples=[dict(sample=d['sample'],root=roots[d['sample']],communities=d['completion']) for d in draws]))
        if not (dest/'provenance.json').exists():m.record_samples(out,checkpoint,dest/'generated.pickle.xz',dest/'sampling.json',dest/'provenance.json')
        if not (dest/'community-diagnostics.json').exists():record_existing(dest/'generated.pickle.xz',dest/'community-diagnostics.json')
        record_cached_references(c,out/'community-references.json')
        names=['generated.pickle.xz','sampling.json','provenance.json','completion-diagnostics.json','community-diagnostics.json','inference-bn-buffers.pt']
        t.atomic_json(dest/'generation-complete.json',dict(binding=binding,hashes={n:t.digest(dest/n) for n in names}))
        return dict(samples=60,output=str(dest))
    except (KeyboardInterrupt,SystemExit):
        # Last committed boundary is resumable without resampling earlier draws.
        raise
    except BaseException as error:
        if hg is not None:t.atomic_torch(dest/'failed-returned-hierarchy.pt',hg)
        t.atomic_json(dest/'failure.json',dict(error=repr(error),committed_samples=len(list(dest.glob('sample-*.pt'))),requested=60))
        raise
    finally:t.restore_rng(saved)


def evaluate(job,c,step,split,resume=False):
    from scripts import protocol_metrics as m
    if step not in STEPS or split not in ['validation','test'] or (split=='test' and step!=15000):raise ValueError('Test reporting is terminal-checkpoint only')
    out=run_path(job);verify_run(c,out);dest=out/f'generation-step-{step:08d}'
    done=json.loads((dest/'generation-complete.json').read_text())
    if done['hashes']!={name:t.digest(dest/name) for name in done['hashes']}:raise ValueError('Generation artifacts changed')
    target=dest/('validation-evaluation' if split=='validation' else 'test-final-evaluation')
    if target.exists():
        if not resume:raise FileExistsError(target)
        old=json.loads((target/'metrics.json').read_text())
        if old['reference_split']!=split or old['protocol_sha256']!=t.canonical_hash(c['protocol']) or old['sample_provenance_sha256']!=t.digest(dest/'provenance.json') or old['sample_provenance']['generated_sha256']!=t.digest(dest/'generated.pickle.xz'):raise ValueError('Existing evaluation changed')
        return dict(reason='already_evaluated',output=str(target))
    return m.evaluate_artifact(c,dest/'generated.pickle.xz',dest/'provenance.json',split,'development' if split=='validation' else 'final',target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['jobs','status','train','generate-validation','evaluate-validation','evaluate-final']);p.add_argument('--job');p.add_argument('--resume',action='store_true');p.add_argument('--steps',nargs='+',type=int,choices=STEPS,default=STEPS)
    a=p.parse_args()
    if a.action=='jobs':
        print('\n'.join(j['job'] for j in matrix()['jobs']));return
    jobs=[job_named(a.job)] if a.job else matrix()['jobs']
    if a.action=='status':
        for j in jobs:
            out=run_path(j);f=out/'completion.json';print(j['job'],f.read_text().strip() if f.exists() else ('started' if out.exists() else 'not_started'))
        return
    if not a.job:p.error('--job required; use batch shell script for all runs')
    torch.set_num_threads(1);j=jobs[0];c=resolve(j)
    if a.action=='train':
        try:result=train(j,c,a.resume)
        except InterruptedError as exc:raise SystemExit(130) from exc
    else:
        steps=[15000] if a.action=='evaluate-final' else a.steps
        # Serialize all generation/evaluation mutations per run.
        verify_run(c,run_path(j))
        with t.run_lock(run_path(j)):
            result=[generate(j,c,s,a.resume) if a.action=='generate-validation' else evaluate(j,c,s,'test' if a.action=='evaluate-final' else 'validation',a.resume) for s in steps]
    print(json.dumps(result,default=str))


if __name__=='__main__':main()
