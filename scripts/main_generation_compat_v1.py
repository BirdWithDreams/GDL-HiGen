"""Root-statistic type adapter for frozen main v1; no trained-source edits.

The journal preserves integer VALUES. HG.make_root_graph historically expects
a scalar Tensor for edge mass. This adapter restores that input representation
without changing any decoder, model, RNG, root draw, or checkpoint identity.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import torch
from scripts import main_research_v1 as base

VERSION='root-mass-tensor-compat-v1'
ERROR='AttributeError("\'int\' object has no attribute \'long\'")'


@contextmanager
def root_type_adapter():
    from utils.graph_helper import HG
    descriptor=HG.__dict__['make_root_graph'];original=HG.make_root_graph
    def adapted(cls,*args,**kwargs):
        args=list(args)
        if len(args)>1:
            mass=args[1]
            if type(mass) is int:args[1]=torch.tensor(mass,dtype=torch.long)
        elif type(kwargs.get('sum_leafedges')) is int:
            kwargs['sum_leafedges']=torch.tensor(kwargs['sum_leafedges'],dtype=torch.long)
        return original(*args,**kwargs)
    HG.make_root_graph=classmethod(adapted)
    try:yield
    finally:HG.make_root_graph=descriptor


def recover(job,step):
    """Only the verified constructor failure before the first decoder call."""
    c=base.resolve(job);out=base.run_path(job);base.verify_run(c,out)
    dest=out/f'generation-step-{step:08d}'
    with base.t.run_lock(out):
        failure=dest/'failure.json';record=json.loads(failure.read_text())
        if record!={'error':ERROR,'committed_samples':0,'requested':60}:raise ValueError('Not the reviewed pre-decoder type failure')
        if set(p.name for p in dest.iterdir())!={'failure.json','sampling-start.pt'}:raise ValueError('Other artifacts require individual review; no automatic sample replacement')
        start=base.t.trusted_load(dest/'sampling-start.pt');checkpoint=out/f'checkpoints/step_{step:08d}.pt'
        expected=dict(checkpoint_sha256=base.t.digest(checkpoint),identity_sha256=base.t.canonical_hash(c['identity']),seed=job['sampling_seed'],count=60)
        if start['binding']!=expected or len(start['roots'])!=60:raise ValueError('Sampling journal identity mismatch')
        archive=dest/'reviewed-root-type-failure-v1';archive.mkdir()
        digest=base.t.digest(failure);journal_hash=base.t.digest(dest/'sampling-start.pt')
        base.t.atomic_json(archive/'recovery.json',dict(version=VERSION,error=record,original_failure_sha256=digest,sampling_start_sha256=journal_hash,binding=expected,reason='Constructor type failure before decoder call; continue same saved root draws and RNG; no samples replaced',adapter_sha256=base.t.digest(Path(__file__))))
        failure.rename(archive/'failure.json')
        if base.t.digest(archive/'failure.json')!=digest or base.t.digest(dest/'sampling-start.pt')!=journal_hash:raise RuntimeError('Recovery preservation check failed')
        return dict(archived_failure=str(archive/'failure.json'),saved_roots_and_rng_unchanged=True)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='recover-root-type-failure':
        p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--job',required=True);p.add_argument('--step',type=int,choices=base.STEPS,required=True);a=p.parse_args()
        base.torch.set_num_threads(1);print(json.dumps(recover(base.job_named(a.job),a.step),indent=2));return
    if len(sys.argv)<2 or sys.argv[1] not in ['jobs','status','generate-validation','evaluate-validation','evaluate-final']:raise SystemExit('Compatibility runner supports generation/evaluation/status only; never training')
    # Record execution provenance outside sample folders, so an empty folder
    # still has the original journal-before-generation creation semantics.
    if sys.argv[1]=='generate-validation':
        if '--job' not in sys.argv:raise SystemExit('--job required')
        job=base.job_named(sys.argv[sys.argv.index('--job')+1]);out=base.run_path(job)
        if not (out/'identity.json').exists():raise FileNotFoundError('Training run missing')
        record=dict(version=VERSION,adapter_sha256=base.t.digest(Path(__file__)),frozen_runner_sha256=base.t.digest(Path(base.__file__)),change='Python integer edge mass restored to scalar torch.long at root-constructor boundary only',rng_consumed_by_adapter=False,checkpoint_and_training_identity_unchanged=True)
        with base.t.run_lock(out):
            path=out/'generation-compatibility-v1.json'
            if path.exists():
                if json.loads(path.read_text())!=record:raise ValueError('Generation adapter changed')
            else:base.t.atomic_json(path,record)
    with root_type_adapter():base.main()


if __name__=='__main__':main()
