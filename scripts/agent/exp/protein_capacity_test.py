import csv
import datetime
import os
from pathlib import Path
import subprocess
import threading
import time
import zipfile
import hashlib
import yaml

root = Path('/workspace/higen-reproduction')
os.chdir(root)
archive = root / 'data/DD2.zip'
expected = 'fa3fb03cc8643ad05e7f1df9856810e78458c774def937f9d8936a33cb033d74'
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise RuntimeError('Protein archive hash mismatch')
if (root / 'data/DD2').exists():
    raise RuntimeError('Refusing to overwrite an existing DD2 directory')
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        p = Path(info.filename)
        if p.parts and p.parts[0] == 'DD2' and not info.is_dir():
            if p.is_absolute() or '..' in p.parts:
                raise RuntimeError('Unsafe archive path')
            target = root / 'data' / p
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as out, z.open(info) as src:
                import shutil
                shutil.copyfileobj(src, out)
outdir = root / 'exp/protein-capacity'
outdir.mkdir(parents=True, exist_ok=False)
config = yaml.safe_load((root / 'configs/higen_DD2.yaml').read_text())
config['exp_dir'] = 'exp/protein-capacity'
config['train']['max_epoch'] = 1
config['train']['snapshot_epoch'] = 1
config['train']['num_workers'] = 0
config['test']['is_vis'] = False
config_path = outdir / 'config.yaml'
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
stop = threading.Event()

def sample():
    with (outdir / 'gpu.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('utc', 'memory_used_MiB', 'gpu_util_percent'))
        while not stop.is_set():
            p = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True)
            if p.returncode == 0:
                writer.writerow((datetime.datetime.now(datetime.timezone.utc).isoformat(), *p.stdout.strip().split(', ')))
                f.flush()
            stop.wait(0.5)

env = os.environ.copy()
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    env[key] = '2'
t = threading.Thread(target=sample)
t.start()
start = time.monotonic()
try:
    with (outdir / 'train.log').open('w') as log:
        result = subprocess.run([str(root / '.venv/bin/python'), '-u', 'main.py', '-c', str(config_path), '--tag', 'capacity'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
finally:
    stop.set()
    t.join()
duration = time.monotonic() - start
print(f'exit={result.returncode} elapsed_seconds={duration:.1f}', flush=True)
raise SystemExit(result.returncode)
