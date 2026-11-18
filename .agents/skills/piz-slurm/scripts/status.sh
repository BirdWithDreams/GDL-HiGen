#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# -ge 2 && $# -le 21 ]] || fail 'Usage: status.sh HOST JOB_ID [JOB_ID ...] (max 20)'
host=$1; shift
for id in "$@"; do [[ "$id" =~ ^[0-9]+(_[0-9]+)?$ ]] || fail 'Use numeric job IDs or individual array task IDs'; done
remote "$host" "$@" <<'REMOTE'
set -uo pipefail
export LC_ALL=C
ids=$(IFS=,; echo "$*")
qr=0; ar=0
q=$(squeue -h -j "$ids" -o '%i|%T|%M|%R' 2>/dev/null) || qr=$?
a=$(sacct -n -X -j "$ids" --format=JobIDRaw,State,ExitCode,Elapsed --parsable2 2>/dev/null) || ar=$?
printf 'job|state|elapsed|exit|reason/source\n'
failed=0
for id in "$@"; do
    row=$(printf '%s\n' "$q" | awk -F '|' -v id="$id" '$1==id {print;exit}')
    if [[ -n "$row" ]]; then
        printf '%s\n' "$row" | awk -F '|' '{printf "%s|%s|%s|-|%.160s\n",$1,$2,$3,$4}'; continue
    fi
    row=$(printf '%s\n' "$a" | awk -F '|' -v id="$id" '$1==id {print;exit}')
    if [[ -n "$row" ]]; then
        printf '%s\n' "$row" | awk -F '|' '{printf "%s|%s|%s|%s|accounting\n",$1,$2,$4,$3}'
    else
        printf '%s|UNKNOWN|-|-|queue_exit=%s accounting_exit=%s; absent or accounting delayed\n' "$id" "$qr" "$ar"; failed=1
    fi
done
exit "$failed"
REMOTE
