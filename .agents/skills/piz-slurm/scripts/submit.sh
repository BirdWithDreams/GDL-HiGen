#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# -ge 4 ]] || fail 'Usage: submit.sh HOST REMOTE_ROOT BATCH_FILE RECEIPT_DIR [--sync-receipt DIR] [-- SBATCH_OPTIONS...]'
host=$1 root=$2 batch=$3 state=$4; shift 4
host_ok "$host"; absolute "$root"; relative "$batch"; absolute "$state"
# A literal '-' means "no digest to verify". remote() rejects empty arguments,
# and a verified digest is 64 hex characters, so the sentinel cannot collide.
expected_digest=-
if [[ ${1:-} == --sync-receipt ]]; then
    [[ $# -ge 2 ]] || fail 'Missing sync receipt'
    sync_state=$2; shift 2
    [[ $(cat "$sync_state/state") == VERIFIED && $(cat "$sync_state/host") == "$host" && $(cat "$sync_state/remote-root") == "$root" ]] || fail 'Sync receipt is not verified for this destination'
    awk -F '\t' -v f="$batch" '$2 == f {found=1} END {exit !found}' "$sync_state/manifest.tsv" || fail 'Batch file is absent from verified source manifest'
    expected_digest=$(awk -F '\t' -v f="$batch" '$2 == f {print $1; exit}' "$sync_state/manifest.tsv")
    [[ "$expected_digest" =~ ^[0-9a-f]{64}$ ]] || fail 'Sync receipt has an invalid batch-file digest'
fi
if [[ $# -gt 0 ]]; then [[ $1 == -- ]] || fail 'Put Slurm options after --'; shift; fi
for arg in "$@"; do
    clean "$arg"
    # Long equals-form only: no alternate command/wrap or output/identity overrides.
    [[ "$arg" == --*=* ]] || fail 'Use --option=value Slurm options'
    key=${arg%%=*}
    for owned in --wrap --chdir --output --error --parsable --job-name --workdir; do
        [[ "$owned" != "$key"* ]] || fail 'Submission helper owns command, directory, logs and job identity (including abbreviated flags)'
    done
done
receipt "$state"; printf 'SUBMITTING\n' > "$state/state"; stamp > "$state/started-at"
printf '%s\n' "$host" > "$state/host"; printf '%s\n' "$root" > "$state/remote-root"
printf '%s\n' "$batch" > "$state/batch-file"; printf '%s\n' "$@" > "$state/options"
tag="piz-$(date -u +%Y%m%dT%H%M%S)-$$-$RANDOM"; printf '%s\n' "$tag" > "$state/job-name"
# A pre-written receipt survives disconnection; never automatically retry sbatch.
if ! remote "$host" "$root" "$batch" "$tag" "$expected_digest" "$@" > "$state/submission.out" 2> "$state/submission.err" <<'REMOTE'
set -euo pipefail
root=$1 batch=$2 tag=$3 expected_digest=$4; shift 4
cd -- "$root"
rest=$batch; parent=
while [[ "$rest" == */* ]]; do
    part=${rest%%/*}; rest=${rest#*/}; parent="${parent:+$parent/}$part"
    test ! -L "$parent"
done
test -f "$batch"; test ! -L "$batch"
if [[ "$expected_digest" != - ]]; then
    actual=$(sha256sum < "$batch")
    test "${actual%% *}" = "$expected_digest"
fi
mkdir -p -- "$root/.piz-slurm/logs"
job=$(sbatch --parsable --chdir="$root" --job-name="$tag" --output="$root/.piz-slurm/logs/%j.out" --error="$root/.piz-slurm/logs/%j.err" "$@" "$batch")
printf 'PIZ_JOB_ID=%s\n' "$job"
REMOTE
then
    printf 'UNCONFIRMED\n' > "$state/state"
    fail "Submission unconfirmed. Inspect $state and reconcile job name $tag on $host before any retry"
fi
job=$(sed -n 's/^PIZ_JOB_ID=//p' "$state/submission.out")
[[ "$job" =~ ^[0-9]+(\;[a-zA-Z0-9._-]+)?$ ]] || { printf 'UNCONFIRMED\n' > "$state/state"; fail "Unrecognized response; reconcile $state"; }
printf '%s\n' "$job" > "$state/job-id"
printf 'SUBMITTED\n' > "$state/state"; stamp > "$state/finished-at"
printf 'SUBMITTED job=%s host=%s\nstdout=%s/.piz-slurm/logs/%s.out\nstderr=%s/.piz-slurm/logs/%s.err\nreceipt=%s\n' "$job" "$host" "$root" "${job%%;*}" "$root" "${job%%;*}" "$state"
