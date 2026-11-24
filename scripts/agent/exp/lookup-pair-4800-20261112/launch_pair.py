"""One allocation, two matched workers; bounded source verification and safe peer failure."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path.cwd()
manifest = json.loads((root/'deployment_manifest.json').read_text())
for name,expected in manifest['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
import torch
import wandb
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert wandb.Api(timeout=30).project(os.environ['WANDB_PROJECT'],entity=os.environ['WANDB_ENTITY']).name==os.environ['WANDB_PROJECT']
print('SOURCE_AND_WANDB_VERIFIED',torch.cuda.get_device_name(),flush=True)
output = root/'results'
output.mkdir(exist_ok=True)
arms = ['original','corrected']
complete = [(output/a/'complete.json').exists() and json.loads((output/a/'complete.json').read_text())['step']>=4800 for a in arms]
if all(complete):
    sys.exit(0)
saved = [{int(p.stem.split('_')[-1]) for p in (output/a).glob('step_*.pth')} for a in arms]
if any(saved):
    common = saved[0]&saved[1]
    assert common or set.union(*saved)=={0},'No common checkpoint; preserve outputs and reconcile initialization'
    step = max(common) if common else 0
    for arm,finished in zip(arms,complete):
        if finished or not (output/arm/'latest.json').exists():
            continue
        path = output/arm
        latest = json.loads((path/'latest.json').read_text())
        latest.update(optimizer_step=step,checkpoint=str(path/f'step_{step:09d}.pth'))
        (path/'latest.json').write_text(json.dumps(latest))
    print('COMMON_RESUME_STEP',step,flush=True)
processes,handles = {},[]
def stop(*_):
    for p in processes.values():
        if p.poll() is None:
            p.terminate()
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
try:
    for arm in arms:
        handle = (output/f'{arm}.log').open('a')
        handles.append(handle)
        processes[arm] = subprocess.Popen([sys.executable,'-u','run_lookup_pair.py','--arm',arm,
            '--output',str(output),'--data','/home/zhuraa/projects/GDL-HiGen/data/scaling-v1/small',
            '--steps','4800','--group','sbm-lookup-pair-seed1234-20261111'],stdout=handle,stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in processes.values()):
        failures = {a:p.returncode for a,p in processes.items() if p.poll() not in (None,0)}
        if failures:
            stop()
            raise RuntimeError(f'Peer failure; saved checkpoints retained: {failures}')
        time.sleep(2)
    assert all(p.returncode==0 for p in processes.values())
    (output/'complete.json').write_text(json.dumps({'steps':4800,'arms':arms}))
    print('MATCHED_PAIR_COMPLETE',flush=True)
finally:
    stop()
    for p in processes.values():
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
    for handle in handles:
        handle.close()
