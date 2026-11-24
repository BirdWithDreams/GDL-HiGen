#!/bin/bash
set -euo pipefail

root=$PWD
output="$root/exp/piz/$SLURM_JOB_ID"
mkdir -p "$output"

export WANDB_MODE=disabled
unset WANDB_API_KEY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export UV_CACHE_DIR="$root/.uv-cache" UV_PYTHON_INSTALL_DIR="$root/.uv-python"

printf 'job=%s node=%s partition=%s gpu=%s\n' \
    "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$SLURM_JOB_PARTITION" "$SLURM_JOB_GPUS"
[[ "$SLURM_JOB_GPUS" != *,* ]]
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv || true
uv --version
uv sync --locked --no-install-project --python 3.10
py="$root/.venv/bin/python"
"$py" -u -c 'import torch, torch_geometric; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.__version__, torch.version.cuda, torch_geometric.__version__, torch.cuda.get_device_name(0)); print(torch.ones(2, device="cuda").sum().item())'
gpu=$("$py" -c 'import torch; print(torch.cuda.get_device_properties(0).uuid)')
if [[ "$gpu" != GPU-* ]]; then
    gpu="GPU-$gpu"
fi
nvidia-smi -i "$gpu" --query-gpu=name,memory.total --format=csv || true

if ! test -x utils/orca/orca || ldd utils/orca/orca | grep -q 'not found'; then
    g++ -O2 -std=c++11 utils/orca/orca.cpp -o "$output/orca"
    export HIGEN_ORCA="$output/orca"
fi

data_root="$root/data/scaling-v1"
if ! test -d "$data_root"; then
    staging="$root/data/scaling-v1-job-$SLURM_JOB_ID"
    # Keep the canonical path in the manifest for subsequent verification and reuse.
    "$py" -u prepare_sbm_scaling.py --output "data/scaling-v1-job-$SLURM_JOB_ID"
    "$py" - "$staging/manifest.json" "$SLURM_JOB_ID" <<'PY'
import json
from pathlib import Path
import sys

manifest = Path(sys.argv[1])
data = json.loads(manifest.read_text())
for graph in data['new_graphs']:
    graph['cache'] = graph['cache'].replace(
        f'data/scaling-v1-job-{sys.argv[2]}/', 'data/scaling-v1/', 1)
manifest.write_text(json.dumps(data, indent=2) + '\n')
PY
    mv -T "$staging" "$data_root"
fi
"$py" -u run_sbm_suite.py prepare --data-root "$data_root" --output "$output/prepared" \
    --base-epochs 1500 --suite piz-sbm-throughput --smoke
"$py" -u piz_benchmark.py "$output/prepared/plan.json" "$output/benchmark" --gpu "$gpu"
