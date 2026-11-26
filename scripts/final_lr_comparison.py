"""Fresh 1e-4 controls matched to archived Phase B 5e-4 trajectories.

check is configuration/metadata only: no model, optimizer, generation, or eval.
Historical runners and decoder remain unchanged.
"""
import argparse,copy,json
from pathlib import Path
import torch
from scripts import protocol_training as t
from scripts import protocol_calibrated as corrected
from scripts import development_phase_b as phase_b
from scripts import lr_pilot_phase_a as phase_a

STEPS=[5000,10000,15000]


def matched_to_baseline(context,baseline):
    old=copy.deepcopy(baseline['protocol']);new=copy.deepcopy(context['protocol'])
    old.pop('phase_b');old.pop('continuation',None);new.pop('lr_comparison')
    if old['training']['lr']!=.0005 or new['training']['lr']!=.0001:raise ValueError('Unexpected comparison LRs')
    new['training']['lr']=old['training']['lr']
    if old!=new:raise ValueError('Training/config differences beyond learning rate and stage provenance')
    old_res=copy.deepcopy(baseline['resolved']);new_res=copy.deepcopy(context['resolved'])
    new_res['train']['lr']=old_res['train']['lr']
    if old_res!=new_res:raise ValueError('Resolved model/data settings differ beyond LR')
    for key in ['source_cache','validation_cache','fitting','hierarchy_statistics','numerics','calibration']:
        if baseline['identity'][key]!=context['identity'][key]:raise ValueError('Unmatched '+key)
    return True


def resolve(path):
    c=corrected.resolve(path);s=c['protocol']['training'];comparison=c['protocol'].get('lr_comparison',{})
    case=comparison.get('condition')
    if case not in ['ws0','imdb_a'] or comparison.get('fresh_initialization') is not True:raise ValueError('Fresh explicit comparator required')
    if 'continuation' in c['protocol'] or 'phase_b' in c['protocol'] or 'phase_a' in c['protocol']:raise ValueError('Continuation/stage config forbidden')
    if (s['max_updates'],s['lr'],s['batch_size'],s['weight_decay'],s['gradient_clip_norm'])!=(15000,.0001,2,0.,None):raise ValueError('Lower-LR contract changed')
    if (s['seed'],s['checkpoint_steps'],s['validation_every_updates'],s['checkpoint_every_updates'])!=(1101 if case=='ws0' else 51101,STEPS,250,250):raise ValueError('Seed/checkpoint/validation changed')
    if s['schedule']!={'name':'constant','horizon_updates':30000}:raise ValueError('Constant schedule required')
    if comparison.get('generated_count')!=60 or comparison.get('sampling_seed')!=601101 or comparison.get('reference_split')!='validation':raise ValueError('Evaluation contract changed')
    folder=t.path_from_root(comparison['baseline_run']);saved=json.loads((folder/'identity.json').read_text())
    expected=t.ROOT/('exp/protocol-engineering/phase-b-ws0-a' if case=='ws0' else 'exp/protocol-engineering/phase-b-imdb-a')
    if folder!=expected:raise ValueError('Unexpected baseline run')
    if t.canonical_hash(saved)!=comparison['baseline_identity_sha256']:raise ValueError('Baseline identity changed')
    if t.digest(folder/'checkpoints/step_00015000.pt')!=comparison['baseline_final_checkpoint_sha256']:raise ValueError('Baseline final checkpoint changed')
    baseline=phase_b.resolve('configs/protocol/phase_b_'+case+'.yaml')
    if saved!=baseline['identity']:raise ValueError('Baseline no longer matches its original identity/code/cache/environment')
    matched_to_baseline(c,baseline)
    for file in [Path(__file__).resolve(),t.ROOT/'scripts/development_phase_b.py',t.ROOT/'scripts/lr_pilot_phase_a.py',t.ROOT/'scripts/phase_b_records.py']:
        c['identity']['code'][str(file.relative_to(t.ROOT))]=t.digest(file)
    c['identity']['lr_comparison']=copy.deepcopy(comparison)
    c['identity']['comparison_control']='Fresh initialization; only Adam LR differs; baseline WS is a verified state-preserving staged trajectory'
    return c


def generate(context,out,step):
    if step not in STEPS:raise ValueError('Undeclared checkpoint')
    from scripts.phase_b_records import record_cached_references,record_existing
    if json.loads((out/'identity.json').read_text())!=context['identity']:raise ValueError('New run identity changed')
    # Always generate NEW lower-LR samples, including at 5000. Never inherit
    # baseline evaluation: those checkpoint weights belong to the other LR.
    record_cached_references(context,out/'community-references.json')
    with phase_b.generation_steps():result=phase_a.generate(context,out,step,60,601101)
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
        print(json.dumps(dict(verified=True,models_constructed=0,optimizer_updates=0,fresh_initialization=True,
            matched_beyond_lr=True,cases=[dict(condition=c['protocol']['lr_comparison']['condition'],seed=c['protocol']['training']['seed'],
            lr=c['protocol']['training']['lr'],updates=15000,baseline=c['protocol']['lr_comparison']['baseline_run'],
            generation_loop_limits=c['resolved']['model']['max_num_nodes']) for c in contexts]),indent=2));return
    c=resolve(a.config);out=t.safe_run_directory(a.run_dir)
    if a.command=='train':
        with phase_a.horizon_engine():result=corrected.train(c,out,a.resume)
    else:result=[generate(c,out,step) for step in a.steps]
    print(json.dumps(result))

if __name__=='__main__':main()
