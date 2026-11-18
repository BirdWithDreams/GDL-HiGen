#!/usr/bin/env bash
# Fixture tests for piz-slurm transport helpers.  No network or scheduler needed.
set -euo pipefail

SCRIPTS=$(cd -- "$(dirname -- "$0")/.." && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/piz-slurm-test.XXXXXX")
[[ ${KEEP_WORK:-0} == 1 ]] || trap 'rm -rf -- "$WORK"' EXIT
BIN="$WORK/bin"; REMOTE="$WORK/remote root ' \$(touch REMOTE_NO) \`touch REMOTE_TICK\`"; LOCAL="$WORK/local root"
mkdir -p -- "$BIN" "$REMOTE" "$LOCAL"
export PATH="$BIN:$PATH" FAKE_REMOTE_ROOT="$REMOTE"

pass=0 fail_count=0
ok() { pass=$((pass + 1)); printf 'ok %s\n' "$1"; }
not_ok() { fail_count=$((fail_count + 1)); printf 'not ok %s\n' "$1" >&2; }
expect_ok() { local name=$1; shift; if "$@" >"$WORK/out" 2>"$WORK/err"; then ok "$name"; else not_ok "$name: $(<"$WORK/err")"; fi; }
expect_fail() { local name=$1; shift; if "$@" >"$WORK/out" 2>"$WORK/err"; then not_ok "$name: unexpectedly succeeded"; else ok "$name"; fi; }
contains() { local name=$1 needle=$2 file=$3; if rg -F --quiet -- "$needle" "$file"; then ok "$name"; else not_ok "$name: missing [$needle] in $file"; fi; }
absent() { local name=$1 needle=$2 file=$3; if rg -F --quiet -- "$needle" "$file"; then not_ok "$name: found [$needle] in $file"; else ok "$name"; fi; }

# rsync calls this as: ssh [options] host rsync --server ... .  For the helper
# scripts, execute the one quoted remote command string with bash.  The command
# argument is never re-parsed by this fixture itself.
cat > "$BIN/ssh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
printf 'ssh argv:' >> "${FAKE_SSH_TRACE:-/dev/null}"; printf ' <%s>' "$@" >> "${FAKE_SSH_TRACE:-/dev/null}"; printf '\n' >> "${FAKE_SSH_TRACE:-/dev/null}"
while [[ $# -gt 0 && $1 == -* ]]; do
  case "$1" in -o) shift 2;; -T|-n) shift;; *) shift;; esac
done
host=$1; shift
if [[ ${1:-} == rsync ]]; then
  [[ ${FAKE_SSH_FAIL_RSYNC:-0} == 1 ]] && exit 1
  # ssh normally supplies this quoted command to a remote shell.  Recreate
  # exactly that last parsing step so openrsync sees the protocol's bare `.`.
  shift
  exec bash -c "exec /usr/bin/rsync $*"
fi
cmd=${1:-}; [[ -n "$cmd" ]] || exit 0
bash -c "$cmd"
SH
cat > "$BIN/sbatch" <<'SH'
#!/usr/bin/env bash
if [[ ${FAKE_SBATCH_MODE:-ok} == fail ]]; then echo 'scheduler unavailable' >&2; exit 1; fi
printf '%s\n' "${FAKE_JOB_ID:-12345;cluster}"
SH
cat > "$BIN/squeue" <<'SH'
#!/usr/bin/env bash
[[ ${FAKE_SQUEUE_MODE:-empty} == fail ]] && exit 7
[[ ${FAKE_SQUEUE_MODE:-empty} == active ]] && printf '%s\n' "${FAKE_SQUEUE_ROW:-123|RUNNING|00:01|nodeA}"
exit 0
SH
cat > "$BIN/sacct" <<'SH'
#!/usr/bin/env bash
[[ ${FAKE_SACCT_MODE:-empty} == fail ]] && exit 9
[[ ${FAKE_SACCT_MODE:-empty} == completed ]] && printf '%s\n' "${FAKE_SACCT_ROW:-123|COMPLETED|0:0|00:02}"
exit 0
SH
chmod +x "$BIN/ssh" "$BIN/sbatch" "$BIN/squeue" "$BIN/sacct"
cat > "$BIN/stat" <<'SH'
#!/usr/bin/env bash
if [[ ${1:-} == -c && ${2:-} == '%i:%s' ]]; then shift 2; [[ ${1:-} == -- ]] && shift; /usr/bin/stat -f '%i:%z' -- "$1"; else exec /usr/bin/stat "$@"; fi
SH
chmod +x "$BIN/stat"
cat > "$BIN/sha256sum" <<'SH'
#!/usr/bin/env bash
/usr/bin/shasum -a 256 "$@"
SH
chmod +x "$BIN/sha256sum"

mkdir -p -- "$LOCAL/a dir" "$LOCAL/evil \$(touch SHOULD_NOT_EXIST)" "$LOCAL/tick \`touch ALSO_NOT\`"
printf 'alpha\n' > "$LOCAL/a dir/one file.txt"
chmod +x "$LOCAL/a dir/one file.txt"
printf 'beta\n' > "$LOCAL/evil \$(touch SHOULD_NOT_EXIST)/quote'file.txt"
printf 'gamma\n' > "$LOCAL/tick \`touch ALSO_NOT\`/three.txt"
LIST="$WORK/files.txt"
printf '%s\n' "a dir/one file.txt" "evil \$(touch SHOULD_NOT_EXIST)/quote'file.txt" "tick \`touch ALSO_NOT\`/three.txt" > "$LIST"

expect_ok 'preflight validates the fixture login host and readable path' "$SCRIPTS/preflight.sh" fake "$REMOTE" "$LOCAL/a dir/one file.txt"
contains 'preflight reports scoped checks' 'scope=login-host paths only' "$WORK/out"

SYNC="$WORK/sync receipt"
expect_ok 'sync transfers and verifies unusual safe paths' "$SCRIPTS/sync.sh" fake "$LOCAL" "$REMOTE" "$LIST" "$SYNC"
contains 'sync marks verified' VERIFIED "$SYNC/state"
[[ -x "$REMOTE/a dir/one file.txt" ]] && ok 'sync preserves executable mode' || not_ok 'sync loses executable mode'
[[ -f "$REMOTE/a dir/one file.txt" && -f "$REMOTE/evil \$(touch SHOULD_NOT_EXIST)/quote'file.txt" ]] && ok 'sync preserves literal filenames' || not_ok 'sync preserves literal filenames'
[[ ! -e "$WORK/SHOULD_NOT_EXIST" && ! -e "$WORK/ALSO_NOT" ]] && ok 'metacharacters did not execute' || not_ok 'metacharacters did execute'
[[ ! -e "$WORK/REMOTE_NO" && ! -e "$WORK/REMOTE_TICK" ]] && ok 'remote-root metacharacters did not execute' || not_ok 'remote-root metacharacters did execute'

ln -s -- "$LOCAL/a dir" "$LOCAL/symlink-parent"
SYMLINK_LIST="$WORK/symlink-files.txt"; printf '%s\n' 'symlink-parent/one file.txt' > "$SYMLINK_LIST"
expect_fail 'sync rejects a symlink parent in source list' "$SCRIPTS/sync.sh" fake "$LOCAL" "$REMOTE" "$SYMLINK_LIST" "$WORK/symlink sync"

mkdir -p -- "$LOCAL/linked-parent" "$WORK/outside destination"
printf 'must-not-transfer\n' > "$LOCAL/linked-parent/child.txt"
DEST_LINK_LIST="$WORK/destination-link-files.txt"; printf '%s\n' 'linked-parent/child.txt' > "$DEST_LINK_LIST"
ln -s -- "$WORK/outside destination" "$REMOTE/linked-parent"
DEST_LINK_SYNC="$WORK/destination-link-sync"
expect_fail 'sync rejects a remote destination symlink before rsync' "$SCRIPTS/sync.sh" fake "$LOCAL" "$REMOTE" "$DEST_LINK_LIST" "$DEST_LINK_SYNC"
contains 'destination symlink preparation marks receipt failed' FAILED "$DEST_LINK_SYNC/state"
[[ ! -e "$WORK/outside destination/child.txt" ]] && ok 'destination symlink target receives no transferred file' || not_ok 'destination symlink target received a file'

BADSYNC="$WORK/bad sync"
export FAKE_SSH_FAIL_RSYNC=1
expect_fail 'failed transfer exits nonzero' "$SCRIPTS/sync.sh" fake "$LOCAL" "$WORK/bad remote" "$LIST" "$BADSYNC"
contains 'failed transfer never becomes verified' FAILED "$BADSYNC/state"
unset FAKE_SSH_FAIL_RSYNC

BATCH='a dir/one file.txt'
SUB="$WORK/submit receipt"
expect_ok 'submit accepts verified matching sync receipt' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$SUB" --sync-receipt "$SYNC" -- --time=1
contains 'submit stores submitted state' SUBMITTED "$SUB/state"
contains 'submit captures parsable id' '12345;cluster' "$SUB/job-id"
expect_fail 'existing submit receipt blocks retry after uncertain state' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$SUB"

printf 'changed after verification\n' > "$REMOTE/$BATCH"
CHANGED="$WORK/changed batch receipt"
expect_fail 'submit rejects a batch file changed after sync verification' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$CHANGED" --sync-receipt "$SYNC"
contains 'changed batch leaves an unconfirmed receipt' UNCONFIRMED "$CHANGED/state"
cp -- "$LOCAL/$BATCH" "$REMOTE/$BATCH"

UNCONF="$WORK/unconfirmed"
export FAKE_SBATCH_MODE=fail
expect_fail 'scheduler failure leaves unconfirmed receipt' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$UNCONF" --sync-receipt "$SYNC"
contains 'uncertain submission is explicit' UNCONFIRMED "$UNCONF/state"
unset FAKE_SBATCH_MODE

MISMATCH="$WORK/mismatch"
expect_fail 'submit rejects a receipt for another destination' "$SCRIPTS/submit.sh" fake "$WORK/other remote" "$BATCH" "$MISMATCH" --sync-receipt "$SYNC"
expect_fail 'submit rejects abbreviated output override' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$WORK/abbreviated out" --sync-receipt "$SYNC" -- --out=attacker.log
expect_fail 'submit rejects abbreviated error override' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$WORK/abbreviated err" --sync-receipt "$SYNC" -- --err=attacker.err
expect_fail 'submit rejects abbreviated job-name override' "$SCRIPTS/submit.sh" fake "$REMOTE" "$BATCH" "$WORK/abbreviated job" --sync-receipt "$SYNC" -- --job=attacker

export FAKE_SQUEUE_MODE=active FAKE_SQUEUE_ROW='123|RUNNING|00:01|node has a long reason'
expect_ok 'status reports active scheduler job' "$SCRIPTS/status.sh" fake 123
contains 'active status row' '123|RUNNING|00:01|-|node has a long reason' "$WORK/out"
export FAKE_SQUEUE_MODE=empty FAKE_SACCT_MODE=completed FAKE_SACCT_ROW='123|COMPLETED|0:0|00:02'
expect_ok 'status falls back to accounting' "$SCRIPTS/status.sh" fake 123
contains 'completed accounting row' '123|COMPLETED|00:02|0:0|accounting' "$WORK/out"
export FAKE_SACCT_MODE=fail
expect_fail 'status makes absent scheduler data unknown and nonzero' "$SCRIPTS/status.sh" fake 123
contains 'unknown status explains scheduler failures' 'queue_exit=0 accounting_exit=9' "$WORK/out"
unset FAKE_SQUEUE_MODE FAKE_SACCT_MODE FAKE_SACCT_ROW

LOG="$REMOTE/log file.txt"; dd if=/dev/zero bs=20000 count=1 2>/dev/null | tr '\0' x > "$LOG"
expect_ok 'logs produces a bounded excerpt' "$SCRIPTS/logs.sh" fake "$LOG" 40
[[ $(wc -c < "$WORK/out") -le 16650 ]] && ok 'logs output bounded near 16 KiB' || not_ok 'logs output exceeded bound'
contains 'logs labels truncation' END_EXCERPT "$WORK/out"
CURSOR="$WORK/log cursor"
expect_ok 'logs writes a safe cursor receipt' "$SCRIPTS/logs.sh" fake "$LOG" 1 "$CURSOR"
expect_ok 'logs recognizes unchanged cursor' "$SCRIPTS/logs.sh" fake "$LOG" 1 "$CURSOR"
contains 'logs reports unchanged cursor' UNCHANGED "$WORK/out"
printf 'APPENDED_MARKER\n' >> "$LOG"
expect_ok 'logs returns only appended bytes with cursor' "$SCRIPTS/logs.sh" fake "$LOG" 1 "$CURSOR"
contains 'logs identifies appended-byte mode' 'mode=NEW_BYTES' "$WORK/out"
contains 'logs includes appended text' APPENDED_MARKER "$WORK/out"
absent 'logs does not repeat old excerpt after append' xxxxxxxxx "$WORK/out"

FETCH_LIST="$WORK/fetch-files.txt"; printf '%s\n' "a dir/one file.txt" > "$FETCH_LIST"
DEST="$WORK/fetched destination"; FETCH="$WORK/fetch receipt"
expect_ok 'fetch transfers into a fresh destination' "$SCRIPTS/fetch.sh" fake "$REMOTE" "$FETCH_LIST" "$DEST" "$FETCH"
contains 'fetch marks receipt fetched' FETCHED "$FETCH/state"
expect_fail 'fetch refuses overwrite of existing destination' "$SCRIPTS/fetch.sh" fake "$REMOTE" "$FETCH_LIST" "$DEST" "$WORK/fetch retry"
ln -s -- "$REMOTE/a dir" "$REMOTE/symlink-parent"
REMOTE_LINK_LIST="$WORK/remote-link-files.txt"; printf '%s\n' 'symlink-parent/one file.txt' > "$REMOTE_LINK_LIST"
expect_fail 'fetch rejects a remote symlink parent' "$SCRIPTS/fetch.sh" fake "$REMOTE" "$REMOTE_LINK_LIST" "$WORK/rejected fetch" "$WORK/rejected fetch receipt"
contains 'remote symlink fetch records failed verification' FAILED "$WORK/rejected fetch receipt/state"

printf 'tests=%s failures=%s\n' "$pass" "$fail_count"
[[ $fail_count -eq 0 ]]
