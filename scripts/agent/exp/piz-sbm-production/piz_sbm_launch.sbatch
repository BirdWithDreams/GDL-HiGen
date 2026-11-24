#!/bin/bash
set -euo pipefail

project=$PWD
output="$project/exp/piz/$SLURM_JOB_ID"
mkdir "$output"
py="$project/.venv/bin/python"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HIGEN_ORCA="$project/exp/piz/73590/orca"
export WANDB_MODE=online
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
export WANDB_SILENT=true
export UV_CACHE_DIR="$project/.uv-cache"
test -x "$HIGEN_ORCA"

printf 'job=%s node=%s partition=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$SLURM_JOB_PARTITION"
nvidia-smi -L
"$py" - <<'PY'
import hashlib
import json
from pathlib import Path, PureWindowsPath
import torch

assert torch.cuda.is_available() and torch.cuda.device_count() == 1
device = torch.cuda.get_device_properties(0)
assert "MIG 1g.24gb" in device.name, device
assert torch.ones(1, device='cuda').item() == 1
print(device.name)
manifest = json.loads(Path('source_manifest.json').read_text())
assert hashlib.sha256(Path('source_bundle.tar.gz').read_bytes()).hexdigest() == manifest['archive_sha256']
for filename, digest in manifest['files'].items():
    path = Path(*PureWindowsPath(filename).parts)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
print('Verified frozen source bundle and extracted files.')
PY

uv pip install --python "$py" --target "$output/wandb-sdk" 'wandb==0.23.1'
export PYTHONPATH="$output/wandb-sdk"
"$py" - <<'PY'
import os
import wandb

entity = os.environ["WANDB_ENTITY"]
project = os.environ["WANDB_PROJECT"]
assert wandb.Api(timeout=30).project(project, entity=entity).name == project
print(f'W&B project verified: {entity}/{project}')
PY

suite="sbm-scaling-piz-1g-$SLURM_JOB_ID"
"$py" -u run_sbm_suite.py prepare --data-root "$project/data/scaling-v1" \
    --output "$output/production" --base-epochs 1500 --suite "$suite"
"$py" - "$output/production/plan.json" <<'PY'
import json
from pathlib import Path
import sys

from run_sbm_suite import write_json

plan_path = Path(sys.argv[1])
plan = json.loads(plan_path.read_text())
expected = {
    'R1': (0., 1, 'small', [('R1', 96000)]),
    'R2': (0.0001, 1, 'small', [('R2', 96000)]),
    'R10': (0., 10, 'large', [('R10', 96000)]),
    'R5_R9': (0., 1, 'large', [('R5', 96000), ('R9', 960000)]),
}
assert plan['dataset_verified'] and not plan['smoke'] and plan['S'] == 96000
plan['jobs'] = {worker: plan['jobs'][worker] for worker in expected}
for worker, (weight_decay, accumulation, data, phases) in expected.items():
    spec = json.loads(Path(plan['jobs'][worker]).read_text())
    assert spec['worker'] == worker and not spec['smoke']
    assert (spec['width'], spec['physical_batch_size'], spec['seed']) == (128, 2, 1234)
    assert (spec['weight_decay'], spec['accumulation'], Path(spec['train_root']).name) == (
        weight_decay, accumulation, data)
    assert [(phase['id'], phase['target_steps']) for phase in spec['phases']] == phases
    assert spec['evaluate_every_steps'] == 4800 and spec['log_every_steps'] == 64
    assert spec['early_evaluation_steps'] == [64, 320, 1280]
plan.update(queue=list(expected), max_parallel=4,
            selected_logical_runs=['R1', 'R2', 'R10', 'R5', 'R9'],
            queue_reason='Start the four requested workers together on one 1g slice.')
write_json(plan_path, plan)
print(json.dumps(plan), flush=True)
PY

exec "$py" -u run_sbm_suite.py launch --plan "$output/production/plan.json"
