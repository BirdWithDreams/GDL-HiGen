import concurrent.futures
import os
from pathlib import Path
import subprocess
import time
import yaml

root = Path('/workspace/higen-reproduction')
out = root / 'exp/capacity_check'
out.mkdir(parents=True, exist_ok=True)

def job(dataset):
    config = yaml.safe_load((root / f'configs/reproduce_{dataset}_higen_m.yaml').read_text())
    config['exp_dir'] = 'exp/capacity_check'
    config['train']['max_epoch'] = 1
    config['train']['snapshot_epoch'] = 1
    path = out / f'{dataset}.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '2'
    start = time.monotonic()
    with (out / f'{dataset}.log').open('w') as log:
        p = subprocess.run([str(root / '.venv/bin/python'), '-u', 'main.py', '-c', str(path), '--tag', 'capacity'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f'{dataset}: exit={p.returncode} seconds={time.monotonic()-start:.1f}', flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(job, ['enzyme', 'SBM']))
