#!/bin/bash
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
stage="$base/exp/defence-continue-20261124"
source_dir="$base/exp/defence-baselines-20261115/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$source_dir"
export WANDB_MODE=online WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
exec "$base/.venv/bin/python" -u "$stage/launch_continue.py"
