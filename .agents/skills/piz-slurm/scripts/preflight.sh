#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# -ge 2 ]] || fail 'Usage: preflight.sh HOST REMOTE_ROOT [REQUIRED_ABSOLUTE_PATH ...]'
host=$1; shift
for path in "$@"; do absolute "$path"; done
remote "$host" "$@" <<'REMOTE'
set -uo pipefail
printf 'checked_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
failed=0
for cmd in bash sbatch squeue sacct rsync sha256sum; do
    if command -v "$cmd" >/dev/null; then printf 'command=%s available\n' "$cmd"; else printf 'command=%s MISSING\n' "$cmd"; failed=1; fi
done
root=$1
if [[ -d "$root" && -w "$root" ]]; then printf 'project_directory=readable-writable\n'; else printf 'project_directory=MISSING_OR_NOT_WRITABLE\n'; failed=1; fi
shift
for path in "$@"; do
    if [[ -r "$path" ]]; then printf 'path=%s readable\n' "$path"; else printf 'path=%s MISSING_OR_UNREADABLE\n' "$path"; failed=1; fi
done
printf 'scope=login-host paths only; container mounts/runtime/account permissions are not verified\n'
exit "$failed"
REMOTE
