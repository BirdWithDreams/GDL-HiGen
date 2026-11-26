"""Explicit v2 runner; reuses fixed-update engine without editing v1 sources."""
import argparse
import copy
import json
from pathlib import Path
import torch
import yaml
from scripts import protocol_training as t
from scripts.protocol_numerics import numerical_protocol, VERSION

NUMERICS=dict(likelihood=VERSION,batchnorm_validation='ordinary_eval_v1',nonfinite='fail_before_sanitization')


def resolve(path,overrides=None):
    c=t.resolve_protocol(path,overrides)
    if c['protocol'].get('numerics')!=NUMERICS:raise ValueError('Explicit versioned numerical policy required')
    c['identity']['numerics']=copy.deepcopy(NUMERICS)
    c['identity']['code'].update({str(Path(p).relative_to(t.ROOT)):t.digest(p) for p in [Path(__file__).resolve(),t.ROOT/'scripts/protocol_numerics.py']})
    return c


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--interrupt-after',type=int,help='Bounded engineering restoration test only')
    a=p.parse_args();c=resolve(a.config);out=t.safe_run_directory(a.run_dir)
    if not a.resume and out.exists() and any(out.iterdir()):raise FileExistsError('Never overwrite a run')
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=c['identity']:raise ValueError('Identity changed')
    events={}
    with numerical_protocol(events):
        model,init=t.construct_model(c,a.resume);train,dev=t.datasets(c)
        result=t.train_fixed(model,train,dev,c['protocol']['training'],out,c['identity'],resume=a.resume,
            initialization=init,interrupt_after=a.interrupt_after,
            metadata={'resolved-config.json':c['resolved'],'protocol.json':c['protocol'],'initialization.json':init})
    # Each invocation has a distinct event file; existing data is never replaced.
    dest=out/f'numerics-through-{result["optimizer_step"]:08d}.json'
    if not dest.exists():t.atomic_json(dest,dict(policy=NUMERICS,**events))
    print(json.dumps(result))


if __name__=='__main__':main()
