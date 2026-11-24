#!/bin/bash
# SBM backbone ablation (GraphGPS / GRIT / GatedGCN+), three concurrent arms in one allocation.
# Submitted from the deployed source directory; resources are given on the sbatch command line
# (see docs/ablation-backbone/PROTOCOL.md, "Running").
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$PWD"
export WANDB_MODE=online WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
exec "$base/.venv/bin/python" -u scripts/agent/exp/backbone-ablation/launch_all.py
