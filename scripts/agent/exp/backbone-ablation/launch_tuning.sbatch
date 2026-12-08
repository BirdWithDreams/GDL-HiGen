#!/bin/bash
# Tuning screen (2026-11-24, docs/ablation-backbone/TUNING_PLAN.md), one job per backbone on one 1g slice:
#   sbatch ... launch_tuning.sbatch grit          -> grit_l12 grit_do01 grit_attn02
#   sbatch ... launch_tuning.sbatch gatedgcnplus  -> gatedgcnplus_l12 gatedgcnplus_do02 gatedgcnplus_l16_do02
# 32,000 updates each; the three variants run in lockstep, and every 64-step data barrier is also checked against
# job 75398's recorded stream (MATCH_REFERENCE_VERIFIED). Filler QoS: on preemption Slurm requeues the job and
# every arm resumes from its own latest checkpoint and W&B run.
set -euo pipefail
base=/home/zhuraa/projects/GDL-HiGen
case "${1:?backbone}" in
  grit) arms=(grit_l12 grit_do01 grit_attn02) ;;
  gatedgcnplus) arms=(gatedgcnplus_l12 gatedgcnplus_do02 gatedgcnplus_l16_do02) ;;
  *) echo "unknown backbone $1"; exit 2 ;;
esac
echo "TUNING $1 ${arms[*]} RESTART_COUNT=${SLURM_RESTART_COUNT:-0}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$PWD"
export WANDB_MODE=online WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
exec "$base/.venv/bin/python" -u scripts/agent/exp/backbone-ablation/launch_all.py \
  --data "$base/data/scaling-v1/small" --steps 32000 --arms "${arms[@]}" --complete-name "complete-$1.json" \
  --reference-matching "$base/exp/backbone-ablation-20261117/source/results/matching" \
  --group sbm-backbone-tuning-seed1234-20261124 --run-prefix tune
