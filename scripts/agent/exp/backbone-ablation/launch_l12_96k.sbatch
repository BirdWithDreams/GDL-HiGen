#!/bin/bash
# Continue gatedgcnplus_l12 from 32,000 -> 96,000 updates on job 75398's exact data stream
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
source_tune="$base/exp/backbone-ablation-tuning-20261124/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$source_tune"
export WANDB_MODE=online WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
rm -f "$source_tune/results/gatedgcnplus_l12/complete.json"
cd "$source_tune"
exec "$base/.venv/bin/python" -u scripts/agent/exp/backbone-ablation/launch_all.py \
  --data "$base/data/scaling-v1/small" \
  --steps 96000 \
  --arms gatedgcnplus_l12 \
  --complete-name "complete-gatedgcnplus_l12-96k.json" \
  --reference-matching "$base/exp/backbone-ablation-20261117/source/results/matching" \
  --group sbm-backbone-tuning-seed1234-20261124 \
  --run-prefix tune
