#!/bin/bash
# Control arm for the SBM backbone ablation (job 75398): GraphGPS with the community attention mask
# disabled, otherwise identical to the GraphGPS baseline. It runs alone in this allocation, but every
# 64-step data barrier is checked against job 75398's recorded data stream (MATCH_REFERENCE_VERIFIED),
# so it sees exactly the batches and prefix samples of the original three arms.
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$PWD"
export WANDB_MODE=online WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
exec "$base/.venv/bin/python" -u scripts/agent/exp/backbone-ablation/launch_all.py \
  --data "$base/data/scaling-v1/small" --arms graphgps_nomask \
  --reference-matching "$base/exp/backbone-ablation-20261117/source/results/matching" \
  --group sbm-backbone-ablation-seed1234-20261117 --run-prefix backbone
