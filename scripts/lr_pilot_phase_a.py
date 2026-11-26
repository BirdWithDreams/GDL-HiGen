"""Phase A preparation/execution: exact 5k budget, separate 30k LR horizon.

No experiments execute on import or check. Historical runner files stay intact.
"""
import argparse
import copy
import json
from pathlib import Path
from contextlib import contextmanager
import torch
from scripts import protocol_training as t
from scripts import protocol_calibrated as corrected

STEPS=[1000,2500,5000]


class HorizonSchedule(t.UpdateSchedule):
    """Schedule horizon is independent of this stage's optimizer-update budget."""
    def __init__(self,optimizer,settings,total):
        horizon=settings.get('horizon_updates',total)
        if type(horizon) is not int or horizon<total:raise ValueError('Schedule horizon must cover stage budget')
        self.stage_budget=total
        super().__init__(optimizer,settings,horizon)

    def state_dict(self):return dict(super().state_dict(),stage_budget=self.stage_budget)

    def load_state_dict(self,state):
        if state.get('stage_budget')!=self.stage_budget:raise ValueError('Stage budget changed')
        super().load_state_dict(state)


@contextmanager
def horizon_engine():
    previous=t.UpdateSchedule;t.UpdateSchedule=HorizonSchedule
    try:yield
    finally:t.UpdateSchedule=previous


def resolve(path):
    c=corrected.resolve(path);s=c['protocol']['training'];phase=c['protocol'].get('phase_a')
    if phase!=dict(stage='A',candidate=phase.get('candidate') if isinstance(phase,dict) else None,
                   generated_count=60,sampling_seed=601101,reference_split='validation'):raise ValueError('Explicit Phase A contract required')
    candidate=phase['candidate']
    expected=({'name':'constant','horizon_updates':30000} if candidate=='A' else
              {'name':'warmup_cosine','warmup_updates':250,'min_lr_ratio':0.1,'horizon_updates':30000})
    if candidate not in ['A','B'] or s['schedule']!=expected:raise ValueError('Unexpected candidate/schedule')
    if (s['seed'],s['max_updates'],s['lr'],s['batch_size'],s['weight_decay'],s['gradient_clip_norm'])!=(1101,5000,.0005,2,0.,None):raise ValueError('Phase A training contract changed')
    if (s['validation_every_updates'],s['checkpoint_every_updates'],s['checkpoint_steps'])!=(250,250,STEPS):raise ValueError('Phase A checkpoint/validation contract changed')
    if Path(c['protocol']['source_cache']).as_posix()!='data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b':raise ValueError('Phase A requires archived WS p=0 cohort')
    c['identity']['code'][str(Path(__file__).resolve().relative_to(t.ROOT))]=t.digest(Path(__file__))
    c['identity']['schedule_contract']=dict(stage_updates=5000,schedule_horizon=30000,formula='existing one-indexed warmup+cosine; cosine denominator horizon-warmup',phase_b_started=False)
    return c


def compare_contracts(contexts):
    a,b=contexts
    left=copy.deepcopy(a['protocol']);right=copy.deepcopy(b['protocol'])
    for p in [left,right]:p['phase_a'].pop('candidate');p['training'].pop('schedule')
    if left!=right:raise ValueError('Candidates differ outside schedule/label')
    aa,bb=copy.deepcopy(a),copy.deepcopy(b)
    bb['protocol']['training']['schedule']=copy.deepcopy(aa['protocol']['training']['schedule'])
    t.assert_matched([aa,bb])
    return True


def generate(c,out,step,count=60,seed=601101):
    """Same corrected inference/decoder as engineering smoke, extended to 60.

    All samples retained. Failure preserves completed samples and explicit count;
    evaluation never substitutes a valid-only subset. References are validation.
    """
    import hashlib,lzma,pickle,time
    from scripts import protocol_metrics as m
    from scripts.protocol_numerics import numerical_protocol
    from scripts.protocol_bn_calibration import calibrated_copy,select_parent_gps
    from utils.graph_helper import HG
    if step not in STEPS or count!=60 or seed!=601101:raise ValueError('Predefined checkpoints/count/seed required')
    identity=json.loads((out/'identity.json').read_text())
    if identity!=c['identity']:raise ValueError('Run identity differs from current config/code')
    checkpoint=out/f'checkpoints/step_{step:08d}.pt';state=t.trusted_load(checkpoint)
    if state['optimizer_step']!=step or state['identity_sha256']!=t.canonical_hash(identity):raise ValueError('Checkpoint identity/step mismatch')
    dest=out/f'generation-step-{step:08d}'
    if dest.exists():raise FileExistsError('Existing generation retained; do not overwrite')
    dest.mkdir();graphs=[];rng=[];events={};saved=t.rng_state();started=time.perf_counter()
    try:
        with numerical_protocol(events):
            model,_=t.construct_model(c,True);model.load_state_dict(state['model']);training,_=t.datasets(c)
            inference,calibration=calibrated_copy(model,training,c['protocol']['training']['batch_size'])
            weights=t.parameter_inventory(inference);buffers=corrected.bn_hash(inference)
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
            if weights!=t.parameter_inventory(inference) or buffers!=corrected.bn_hash(inference):raise RuntimeError('Inference state mutated')
            t.atomic_torch(dest/'inference-bn-buffers.pt',{n:mod.state_dict() for n,mod in inference.named_modules() if select_parent_gps(n,mod)})
        with lzma.open(dest/'generated.pickle.xz','wb') as f:pickle.dump(graphs,f)
        t.atomic_json(dest/'sampling.json',dict(seed=seed,resets_inside_loop=0,root_statistics=[list(map(int,row)) for row in roots],rng=rng,
            inference_policy=corrected.NUMERICS,calibration=calibration,fit_source_ids=c['cache']['split_source_ids']['train'],
            calibrated_bn_sha256=buffers,inference_bn_artifact_sha256=t.digest(dest/'inference-bn-buffers.pt'),seconds=time.perf_counter()-started,**events))
        m.record_samples(out,checkpoint,dest/'generated.pickle.xz',dest/'sampling.json',dest/'provenance.json')
        result=m.evaluate_artifact(c,dest/'generated.pickle.xz',dest/'provenance.json','validation','development',dest/'validation-evaluation')
        return dict(step=step,samples=count,output=str(dest),basic_valid=result['metrics']['basic_valid_count'],hierarchy_valid=result['metrics']['hierarchy_valid_count'])
    except BaseException as error:
        with lzma.open(dest/'partial-generated.pickle.xz','wb') as f:pickle.dump(graphs,f)
        t.atomic_json(dest/'failure.json',dict(error=str(error),completed_samples=len(graphs),requested=count))
        raise
    finally:t.restore_rng(saved)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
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
        contexts=[resolve(f) for f in a.configs];compare_contracts(contexts)
        result={}
        for c in contexts:
            opt=torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))],lr=.0005)
            schedule=HorizonSchedule(opt,c['protocol']['training']['schedule'],5000)
            result[c['protocol']['phase_a']['candidate']]={str(k):schedule.apply(k) for k in [1,250,1000,2500,5000,30000]}
        print(json.dumps(dict(matched_except_schedule=True,learning_rates=result,checkpoints=STEPS,validation_only=True,no_models_constructed=True),indent=2));return
    c=resolve(a.config);out=t.safe_run_directory(a.run_dir)
    if a.command=='train':
        with horizon_engine():result=corrected.train(c,out,a.resume)
    else:result=[generate(c,out,step,a.count,a.sampling_seed) for step in a.steps]
    print(json.dumps(result))


if __name__=='__main__':main()
