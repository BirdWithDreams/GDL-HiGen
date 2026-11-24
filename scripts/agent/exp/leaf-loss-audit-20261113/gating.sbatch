#!/bin/bash
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export WANDB_MODE=disabled
exec "$base/.venv/bin/python" -u "$base/exp/leaf-loss-audit-20261113/gating_probe.py"
