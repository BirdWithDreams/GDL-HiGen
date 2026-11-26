"""Explicit stage continuation, corrected IMDB development, no automatic Phase C."""
import argparse,copy,json,os,tempfile,hashlib
from contextlib import contextmanager
from pathlib import Path
import torch
from scripts import protocol_training as t
from scripts import protocol_calibrated as corrected
from scripts import lr_pilot_phase_a as phase_a

STEPS=[5000,10000,15000]


def state_digest(value):
    """Stable fingerprint of nested checkpoint state, including unused lazy tensors."""
    h=hashlib.sha256()
    def walk(x):
        if isinstance(x,torch.Tensor):
            if torch.nn.parameter.is_lazy(x):h.update(b'lazy');return
            h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.detach().cpu().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda k:str(k)):h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(str(type(x)).encode())
            for item in x:walk(item)
        elif hasattr(x,'dtype') and hasattr(x,'tobytes'):
            h.update(str((x.dtype,x.shape)).encode());h.update(x.tobytes())
        else:h.update(repr(x).encode())
    walk(value);return h.hexdigest()


def resolve(path):
    c=corrected.resolve(path);s=c['protocol']['training'];phase=c['protocol'].get('phase_b',{})
    case=phase.get('condition')
    if case not in ['ws0','imdb-a'] or phase!=dict(condition=case,stage='B',generated_count=60,sampling_seed=601101,reference_split='validation',provisional_research_updates=30000):raise ValueError('Explicit Phase B contract required')
    if (s['max_updates'],s['lr'],s['weight_decay'],s['batch_size'],s['gradient_clip_norm'],s['schedule'])!=(15000,.0005,0.,2,None,{'name':'constant','horizon_updates':30000}):raise ValueError('Phase B optimizer contract changed')
    if (s['checkpoint_steps'],s['validation_every_updates'],s['checkpoint_every_updates'])!=(STEPS,250,250):raise ValueError('Checkpoint/validation policy changed')
    if s['seed']!=(1101 if case=='ws0' else 51101):raise ValueError('Unexpected model seed')
    expected_cache='data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b' if case=='ws0' else 'data/imdb/cache/imdb_binary120/156e72e4b6362d89'
    if c['protocol']['source_cache']!=expected_cache:raise ValueError('Unexpected archived cohort/hierarchy')
    if case=='ws0' and 'continuation' not in c['protocol']:raise ValueError('WS requires explicit source lineage')
    if case=='imdb-a' and 'continuation' in c['protocol']:raise ValueError('IMDB starts fresh')
    for file in [Path(__file__).resolve(),t.ROOT/'scripts/phase_b_records.py',t.ROOT/'scripts/lr_pilot_phase_a.py']:
        c['identity']['code'][str(file.relative_to(t.ROOT))]=t.digest(file)
    c['identity']['stage_contract']=dict(stage='B',total_updates=15000,provisional_research_updates=30000,
        continuation=c['protocol'].get('continuation'),schedule_horizon=30000)
    return c


def source_state(context):
    """Verify the parent against its own unmodified Phase A identity first."""
    lineage=context['protocol']['continuation'];source=t.path_from_root(lineage['checkpoint'])
    if t.digest(source)!=lineage['checkpoint_sha256']:raise ValueError('Parent checkpoint bytes changed')
    folder=source.parent.parent;identity=json.loads((folder/'identity.json').read_text())
    if t.canonical_hash(identity)!=lineage['identity_sha256']:raise ValueError('Parent identity changed')
    original=phase_a.resolve('configs/protocol/lr_phase_a_ws0_a.yaml')
    if original['identity']!=identity:raise ValueError('Parent no longer matches its own original contract')
    state=t.trusted_load(source)
    if state['format']!=t.FORMAT or state['identity_sha256']!=t.canonical_hash(identity):raise ValueError('Invalid parent checkpoint identity')
    if state['training']!=identity['protocol']['training']:raise ValueError('Parent training metadata mismatch')
    if state['optimizer_step']!=5000 or len(state['history'])!=5000 or state['scheduler']['completed']!=5000:raise ValueError('Parent must be completed update 5000')
    if [r['optimizer_step'] for r in state['history']]!=list(range(1,5001)):raise ValueError('Parent history discontinuity')
    for key in ['resolved_model','source_cache','validation_cache','fitting','hierarchy_statistics','numerics','calibration']:
        if identity[key]!=context['identity'][key]:raise ValueError('Continuation changed '+key)
    old=copy.deepcopy(identity['protocol']);new=copy.deepcopy(context['protocol'])
    old.pop('phase_a');new.pop('phase_b');new.pop('continuation')
    for p in [old,new]:
        p['training'].pop('max_updates');p['training'].pop('checkpoint_steps')
    if old!=new:raise ValueError('Continuation changed settings beyond stage budget/checkpoint list')
    if state['scheduler']['settings']!=context['protocol']['training']['schedule'] or state['scheduler']['total']!=30000 or state['scheduler']['stage_budget']!=5000:raise ValueError('Parent schedule contract mismatch')
    return state


def stage_payload(source,identity):
    """Declared contract migration only; model/Adam/RNG/sampler/history preserved."""
    if source['optimizer_step']!=5000:raise ValueError('Only the declared boundary is importable')
    payload=copy.deepcopy(source)
    payload['identity_sha256']=t.canonical_hash(identity)
    payload['training']=copy.deepcopy(identity['protocol']['training'])
    payload['scheduler']['stage_budget']=15000
    payload['reason']='declared_stage_continuation'
    payload['lineage']=copy.deepcopy(identity['stage_contract']['continuation'])
    for key in ['model','optimizer','rng','sampler','history','initialization','parameters']:
        if state_digest(payload[key])!=state_digest(source[key]):raise RuntimeError('Continuation altered '+key)
    return payload


def bootstrap(context,out):
    """Publish an isolated imported state atomically; never write the parent."""
    if out.exists():raise FileExistsError('New continuation directory must not exist')
    state=source_state(context);payload=stage_payload(state,context['identity'])
    parent=t.path_from_root(context['protocol']['continuation']['checkpoint']);before=t.digest(parent)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=out.name+'.bootstrap-',dir=out.parent) as tmp:
        temp=Path(tmp)
        t.atomic_json(temp/'identity.json',context['identity']);t.atomic_json(temp/'protocol.json',context['protocol'])
        t.atomic_json(temp/'resolved-config.json',context['resolved']);t.atomic_json(temp/'initialization.json',state['initialization'])
        t.atomic_json(temp/'lineage.json',dict(source=context['protocol']['continuation'],imported_step=5000,
            target_budget=15000,changed_contract_fields=['identity_sha256','training.max_updates','training.checkpoint_steps','scheduler.stage_budget','reason','lineage'],
            preserved=['model','optimizer','rng','sampler','history','initialization','parameters','scheduler.completed','scheduler.base','scheduler.settings','scheduler.total']))
        t.atomic_torch(temp/'checkpoints/latest.pt',payload);t.atomic_torch(temp/'checkpoints/step_00005000.pt',payload)
        t.write_history(temp,state['history'])
        if out.exists():raise FileExistsError('Destination appeared during bootstrap')
        os.rename(temp,out)
    if t.digest(parent)!=before:raise RuntimeError('Parent checkpoint mutated')


@contextmanager
def generation_steps():
    previous=phase_a.STEPS;phase_a.STEPS=STEPS
    try:yield
    finally:phase_a.STEPS=previous


def inherited_evaluation(c,out):
    """Reference the existing A/5000 evaluation instead of generating it twice."""
    lineage=c['protocol']['continuation'];parent=t.path_from_root(lineage['checkpoint']).parent.parent
    directory=parent/'generation-step-00005000';p=directory/'provenance.json';metrics=directory/'validation-evaluation/metrics.json'
    provenance=json.loads(p.read_text());evaluation=json.loads(metrics.read_text());sampling=json.loads((directory/'sampling.json').read_text())
    imported=t.trusted_load(out/'checkpoints/step_00005000.pt');source=source_state(c)
    if imported['identity_sha256']!=t.canonical_hash(c['identity']) or imported['optimizer_step']!=5000:raise ValueError('Imported checkpoint identity mismatch')
    if state_digest(imported['model'])!=state_digest(source['model']):raise ValueError('Imported weights differ from evaluated parent')
    if provenance['checkpoint_sha256']!=lineage['checkpoint_sha256'] or provenance['run_identity_sha256']!=lineage['identity_sha256']:raise ValueError('Parent generation does not bind to source checkpoint')
    for key in ['generated','checkpoint','sampling_metadata']:
        if t.digest(provenance[key+'_path'])!=provenance[key+'_sha256']:raise ValueError('Parent artifact changed')
    if evaluation['sample_provenance_sha256']!=t.digest(p) or evaluation['sample_provenance']!=provenance:raise ValueError('Parent evaluation provenance mismatch')
    if evaluation['reference_split']!='validation' or evaluation['stage']!='development' or evaluation['reference_source_ids']!=c['validation_cache']['split_source_ids']['dev']:raise ValueError('Parent evaluation reference mismatch')
    if sampling['inference_policy']!=corrected.NUMERICS or sampling['seed']!=601101 or provenance['sample_count']!=60:raise ValueError('Parent sampling policy mismatch')
    from scripts.phase_b_records import record_existing
    dest=out/'inherited-evaluations';dest.mkdir(exist_ok=True)
    pointer=dest/'step_00005000.json'
    if pointer.exists():raise FileExistsError('Inherited evaluation already recorded')
    record_existing(directory/'generated.pickle.xz',dest/'communities_00005000.json')
    t.atomic_json(pointer,dict(step=5000,source_metrics=str(metrics),source_metrics_sha256=t.digest(metrics),
        source_generated=provenance['generated_path'],source_generated_sha256=provenance['generated_sha256'],
        lineage=c['protocol']['continuation'],note='Existing Phase A evaluation reused; no new sampling or metric substitution'))
    return dict(step=5000,reused=True,source_metrics=str(metrics))


def generate(c,out,step):
    if step not in STEPS:raise ValueError('Undeclared checkpoint')
    if json.loads((out/'identity.json').read_text())!=c['identity']:raise ValueError('Run identity changed')
    from scripts.phase_b_records import record_existing,record_cached_references
    record_cached_references(c,out/'community-references.json')
    if step==5000 and c['protocol']['phase_b']['condition']=='ws0':return inherited_evaluation(c,out)
    with generation_steps():result=phase_a.generate(c,out,step,60,601101)
    directory=out/f'generation-step-{step:08d}'
    result['communities']=record_existing(directory/'generated.pickle.xz',directory/'community-diagnostics.json')
    return result


def main():
    torch.set_num_threads(1);p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    check=sub.add_parser('check');check.add_argument('--configs',nargs=2,required=True)
    for name in ['train','generate-evaluate']:
        cmd=sub.add_parser(name);cmd.add_argument('--config',required=True);cmd.add_argument('--run-dir',required=True)
        if name=='train':cmd.add_argument('--resume',action='store_true')
        else:
            cmd.add_argument('--steps',nargs='+',type=int,choices=STEPS,default=STEPS)
            cmd.add_argument('--count',type=int,choices=[60],default=60)
            cmd.add_argument('--sampling-seed',type=int,choices=[601101],default=601101)
    a=p.parse_args()
    if a.command=='check':
        contexts=[resolve(f) for f in a.configs]
        state=source_state(contexts[0]);print(json.dumps(dict(stage='B',source_step=state['optimizer_step'],target_updates=15000,
            cases=[c['protocol']['phase_b'] for c in contexts],checkpoint_steps=STEPS,source_cohort_counts=[{k:len(v) for k,v in c['cache']['split_source_ids'].items()} for c in contexts],no_training=True),indent=2));return
    c=resolve(a.config);out=t.safe_run_directory(a.run_dir)
    if a.command=='train':
        resume=a.resume
        if 'continuation' in c['protocol'] and not resume:bootstrap(c,out);resume=True
        with phase_a.horizon_engine():result=corrected.train(c,out,resume)
    else:result=[generate(c,out,s) for s in a.steps]
    print(json.dumps(result))

if __name__=='__main__':main()
