#!/bin/bash
set -euo pipefail

project=$PWD
output="$project/exp/piz/$SLURM_JOB_ID"
mkdir -p "$output"
export WANDB_MODE=disabled
unset WANDB_API_KEY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HIGEN_ORCA="$project/exp/piz/73590/orca"
test -x "$HIGEN_ORCA"
nvidia-smi -L
"$project/.venv/bin/python" -u "$project/.piz-slurm/mig-probe-v1/piz_mig_probe.py" "$output"
