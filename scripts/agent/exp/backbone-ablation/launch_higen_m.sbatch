#!/bin/bash
# SBM follow-up job (2026-11-24), one 1g slice, two processes:
# 1. HiGen-m arm: the paper's multinomial-leaf variant (mix_multinomial, LP_model b10_m142_s1 = normalised
#    sigmoid at the leaf level), GraphGPS backbone, otherwise identical to the GraphGPS baseline of job 75398.
#    Every 64-step data barrier is checked against job 75398's recorded data stream (MATCH_REFERENCE_VERIFIED).
# 2. Generation-seed stability of existing checkpoints (analysis only, no W&B): 20 sampling seeds x 40 graphs
#    for the selected and final checkpoints of the three 75398 arms and the no-mask control.
# A failure of the analysis does not stop training; the job exits non-zero if either process failed.
set -uo pipefail
base=/home/zhuraa/projects/GDL-HiGen
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$PWD"
export WANDB_SILENT=true
export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
export WANDB_PROJECT=higen-reproducibility
python="$base/.venv/bin/python"
stability="$base/exp/backbone-ablation-higenm-20261124/seed-stability"
mkdir -p "$stability"
(
  export WANDB_MODE=disabled
  for spec in "graphgps 60800 96000" "grit 64000 96000" "gatedgcnplus 25600 96000"; do
    set -- $spec
    "$python" -u scripts/agent/exp/backbone-ablation/analysis/seed_stability.py \
      --piz "$base/exp/backbone-ablation-20261117/source/results" --data "$base/data/scaling-v1/small" \
      --output "$stability" --arm "$1" --steps "$2" "$3" || exit 1
  done
  "$python" -u scripts/agent/exp/backbone-ablation/analysis/seed_stability.py \
    --piz "$base/exp/backbone-ablation-nomask-20261122/source/results" --data "$base/data/scaling-v1/small" \
    --output "$stability" --arm graphgps_nomask --steps 96000 || exit 1
  echo SEED_STABILITY_COMPLETE
) > "$stability/run.log" 2>&1 &
analysis=$!
WANDB_MODE=online "$python" -u scripts/agent/exp/backbone-ablation/launch_all.py \
  --data "$base/data/scaling-v1/small" --arms higen_m \
  --reference-matching "$base/exp/backbone-ablation-20261117/source/results/matching" \
  --group sbm-backbone-ablation-seed1234-20261117 --run-prefix backbone
training=$?
wait "$analysis"
analysis_code=$?
echo "EXIT_CODES training=$training seed_stability=$analysis_code"
[ "$training" -eq 0 ] && [ "$analysis_code" -eq 0 ]
