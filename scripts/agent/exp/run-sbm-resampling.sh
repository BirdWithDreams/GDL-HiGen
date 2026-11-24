#!/bin/bash
set -euo pipefail
cd /workspace/higen-sbm-repro-next
export PYTHONPATH="$PWD/sdk"
export WANDB_MODE=offline
export WANDB_RUN_GROUP=sbm-attempt1-resampling
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec .venv/bin/python -u diagnose_sbm_checkpoints.py --output exp/attempt1-resampling
