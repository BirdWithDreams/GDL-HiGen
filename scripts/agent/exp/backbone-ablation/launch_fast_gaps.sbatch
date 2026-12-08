#!/bin/bash
# Unified gap-closing & 96k continuation job on blas (1 x 2g slice, filler QoS):
# Phase 1 (Fast gap evaluations, ~25 min):
#   - DD2 (Protein) test-set evaluation on all 65 saved evaluations (CPU)
#   - HiGen-m without-replacement leaf sampling fixes on 32k & 96k checkpoints (GPU)
#   - Generation-time fidelity fixes (stop, stop_block, all_fixes) on 60.8k & 96k GraphGPS (GPU)
#   - Ego2 test-set evaluation on key + strided saved evaluations (CPU, runs alongside Phase 2)
# Phase 2 (Longer continuation, ~7-9 hours):
#   - Continue gatedgcnplus_l12 (12-layer GatedGCN+) from step 32,000 -> 96,000 updates on the
#     exact data stream of job 75398 (verified every 64 steps). Resumable on filler preemption.
set -uo pipefail
base=/home/zhuraa/projects/GDL-HiGen
stage="$base/exp/fast-gaps-20261129"
source_hm="$base/exp/backbone-ablation-higenm-20261124/source"
source_tune="$base/exp/backbone-ablation-tuning-20261124/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HIGEN_ORCA="$base/exp/piz/73590/orca"
python="$base/.venv/bin/python"

mkdir -p "$stage/results"

# 1. CPU worker A: DD2 (Protein) test-set evaluation on all 65 saved evaluations
if [ ! -f "$stage/results/dd2-test/DD2-test-summary.json" ]; then
  (
    export CUDA_VISIBLE_DEVICES=""
    export WANDB_MODE=disabled
    export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$base/exp/defence-baselines-20261115/source"
    "$python" -u "$stage/ego_dd_test_eval.py" \
      --output "$stage/results/dd2-test" \
      --workers 8 \
      --max-steps 65 \
      --cases DD2
  ) >> "$stage/results/dd2-test.log" 2>&1 &
  pid_dd2=$!
else
  pid_dd2=""
fi

# 2. GPU worker A: HiGen-m without-replacement leaf sampling fixes on 32k & 96k checkpoints
(
  export WANDB_MODE=disabled
  export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$source_hm:$source_hm/scripts/agent/exp/backbone-ablation/analysis"
  cd "$source_hm"
  "$python" -u "$stage/eval_higen_m_fix.py" \
    --piz "$source_hm/results" \
    --data "$base/data/scaling-v1/small" \
    --output "$stage/results/higen-m-fix" \
    --steps 32000 96000
) >> "$stage/results/higen-m-fix.log" 2>&1
code_hm=$?

# 3. GPU worker B: Generation-time fidelity fixes (stop, stop_block, all_fixes) on 60.8k & 96k GraphGPS
(
  export WANDB_MODE=disabled
  export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$source_hm:$source_hm/scripts/agent/exp/backbone-ablation/analysis"
  cd "$source_hm"
  "$python" -u "$stage/eval_gen_fixes_96k.py" \
    --piz "$base/exp/backbone-ablation-20261117/source/results" \
    --data "$base/data/scaling-v1/small" \
    --output "$stage/results/gen-fixes-96k" \
    --steps 60800 96000
) >> "$stage/results/gen-fixes-96k.log" 2>&1
code_gf=$?

if [ -n "$pid_dd2" ]; then
  wait "$pid_dd2"
  code_dd2=$?
else
  code_dd2=0
fi

# 4. CPU worker B: Ego2 test-set evaluation (runs in background on CPUs while GPU runs gatedgcnplus_l12)
if [ ! -f "$stage/results/ego2-test/Ego2-test-summary.json" ]; then
  (
    export CUDA_VISIBLE_DEVICES=""
    export WANDB_MODE=disabled
    export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$base/exp/defence-baselines-20261115/source"
    "$python" -u "$stage/ego_dd_test_eval.py" \
      --output "$stage/results/ego2-test" \
      --workers 8 \
      --max-steps 20 \
      --cases Ego2
  ) >> "$stage/results/ego2-test.log" 2>&1 &
  pid_ego2=$!
else
  pid_ego2=""
fi

echo "FAST_GAPS_GPU_DONE higen_m=$code_hm gen_fixes=$code_gf dd2=$code_dd2"

# 5. Phase 2 GPU worker: Continue gatedgcnplus_l12 from 32,000 -> 96,000 updates
rm -f "$source_tune/results/gatedgcnplus_l12/complete.json"
(
  cd "$source_tune"
  export PYTHONPATH="$base/exp/piz/73651/wandb-sdk:$source_tune"
  export WANDB_MODE=online WANDB_SILENT=true
  export WANDB_ENTITY=zhuraa-usi-universit-della-svizzera-italiana
  export WANDB_PROJECT=higen-reproducibility
  "$python" -u scripts/agent/exp/backbone-ablation/launch_all.py \
    --data "$base/data/scaling-v1/small" \
    --steps 96000 \
    --arms gatedgcnplus_l12 \
    --complete-name "complete-gatedgcnplus_l12-96k.json" \
    --reference-matching "$base/exp/backbone-ablation-20261117/source/results/matching" \
    --group sbm-backbone-tuning-seed1234-20261124 \
    --run-prefix tune
)
code_tune=$?

if [ -n "$pid_ego2" ]; then
  wait "$pid_ego2"
  code_ego2=$?
else
  code_ego2=0
fi

echo "ALL_EXIT_CODES higen_m=$code_hm gen_fixes=$code_gf dd2=$code_dd2 ego2=$code_ego2 tune_l12=$code_tune"
[ "$code_hm" -eq 0 ] && [ "$code_gf" -eq 0 ] && [ "$code_dd2" -eq 0 ] && [ "$code_ego2" -eq 0 ] && [ "$code_tune" -eq 0 ]
