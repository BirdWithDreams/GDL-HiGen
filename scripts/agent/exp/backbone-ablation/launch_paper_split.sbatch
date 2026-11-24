#!/bin/bash
# SBM backbone ablation on the authors' released split (train sbm0-159, validation sbm0-39 inside
# train, test sbm160-199); otherwise identical to launch.sbatch. Three concurrent arms, one allocation.
# Data: data/paper-split-v1 from prepare_paper_split.py (docs/ablation-backbone/PROTOCOL.md).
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
  --data "$base/data/paper-split-v1" --data-manifest "$base/data/paper-split-v1/manifest.json" \
  --group sbm-backbone-ablation-paper-split-seed1234-20261122 \
  --expected-split 160 40 40 --split-name released-unshuffled-80-20 --validation-overlaps-train \
  --run-prefix backbone-papersplit
