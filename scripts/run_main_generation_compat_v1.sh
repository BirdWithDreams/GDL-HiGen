#!/bin/bash
# Generation compatibility batch; original trainer/identity code unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="${HIGEN_PYTHON:-.venv/bin/python}"
action="${1:-}"
if [ -z "$action" ]; then
  echo 'Usage: bash scripts/run_main_v1.sh {generate-validation|evaluate-validation|evaluate-final|calibrate-validation|calibrate-final|status} [--resume] [--continue-on-error] [job ...]' >&2
  exit 2
fi
shift
resume=(); jobs=(); keep_going=0
for arg in "$@"; do
  case "$arg" in
    --resume) resume=(--resume);;
    --continue-on-error) keep_going=1;;
    --*) echo "Unknown option: $arg" >&2; exit 2;;
    *) jobs+=("$arg");;
  esac
done
case "$action" in generate-validation|evaluate-validation|evaluate-final|calibrate-validation|calibrate-final|status) ;; *) echo 'Unknown action' >&2; exit 2;; esac
if [ "$action" = status ]; then
  "$PYTHON" -u -B -m scripts.main_generation_compat_v1 status
  exit
fi
mkdir -p exp/main-research-v1/logs
stamp="$(date +%Y%m%d-%H%M%S)-$$"
failed=0
run_logged() {
  local label="$1"; shift
  set +e
  "$@" 2>&1 | tee "exp/main-research-v1/logs/${stamp}-${label}.log"
  local statuses=("${PIPESTATUS[@]}")
  set -e
  local rc="${statuses[0]}"
  if [ "$rc" -eq 0 ] && [ "${statuses[1]}" -ne 0 ]; then rc="${statuses[1]}"; fi
  printf '%s\t%s\t%s\n' "$action" "$label" "$rc" >> "exp/main-research-v1/logs/${stamp}-status.tsv"
  if [ "$rc" -ne 0 ]; then
    failed=1
    echo "FAILED: $label (exit $rc); artifacts and log retained" >&2
    if [ "$keep_going" -eq 0 ] || [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then exit "$rc"; fi
  fi
}
if [[ "$action" = calibrate-* ]]; then
  if [ "${#jobs[@]}" -gt 0 ]; then echo 'Calibration runs five cohorts once; no job arguments allowed' >&2; exit 2; fi
  split=validation; [ "$action" != calibrate-final ] || split=test
  run_logged "$action" "$PYTHON" -u -B -m scripts.main_calibration_v1 --split "$split" "${resume[@]}"
else
  if [ "${#jobs[@]}" -eq 0 ]; then
    # Process substitution status must not hide a failed inventory command.
    inventory="$("$PYTHON" -B -m scripts.main_generation_compat_v1 jobs)"
    while IFS= read -r job; do jobs+=("$job"); done <<< "$inventory"
  fi
  for job in "${jobs[@]}"; do
    run_logged "$job-$action" "$PYTHON" -u -B -m scripts.main_generation_compat_v1 "$action" --job "$job" "${resume[@]}"
  done
fi
exit "$failed"
