#!/bin/bash
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
stage=$base/exp/protocol-diagnostics-20261116
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export WANDB_MODE=disabled
export PYTHONPATH="$base/exp/defence-baselines-20261115/source"
exec "$base/.venv/bin/python" -u "$stage/diagnose.py" "$stage/results"
