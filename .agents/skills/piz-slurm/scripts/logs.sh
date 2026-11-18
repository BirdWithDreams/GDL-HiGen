#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# -ge 2 && $# -le 4 ]] || fail 'Usage: logs.sh HOST ABSOLUTE_LOG_PATH [LINES=40] [LOCAL_CURSOR_FILE]'
host=$1 path=$2 lines=${3:-40} cursor=${4:-}; absolute "$path"; host_ok "$host"
[[ "$lines" =~ ^[0-9]+$ && $lines -ge 1 && $lines -le 200 ]] || fail 'Lines must be 1..200'
previous='none'
if [[ -n "$cursor" ]]; then
    absolute "$cursor"
    if [[ -f "$cursor" ]]; then
        [[ $(sed -n '1p' "$cursor") == "$host" && $(sed -n '2p' "$cursor") == "$path" ]] || fail 'Cursor belongs to a different host or path'
        previous=$(sed -n '3p' "$cursor"); [[ "$previous" =~ ^[0-9]+:[0-9]+$ ]] || fail 'Malformed cursor'
    fi
fi
result=$(remote "$host" "$path" "$lines" "$previous" <<'REMOTE'
set -euo pipefail
path=$1 lines=$2 previous=$3
[[ -f "$path" && -r "$path" ]] || { printf 'LOG_UNAVAILABLE %s\n' "$path"; exit 1; }
metadata=$(stat -c '%i:%s' -- "$path"); inode=${metadata%:*}; size=${metadata#*:}
bytes=$size; mode=TAIL
if [[ "$previous" == "$metadata" ]]; then
    printf 'UNCHANGED %s\nPIZ_CURSOR=%s\n' "$path" "$metadata"; exit
fi
if [[ "$previous" != none && ${previous%:*} == "$inode" && ${previous#*:} -le $size ]]; then
    bytes=$((size-${previous#*:})); mode=NEW_BYTES
fi
[[ $bytes -le 16384 ]] || bytes=16384
printf 'log=%s mode=%s max_lines=%s bytes=%s (bounded excerpt)\n' "$path" "$mode" "$lines" "$bytes"
# Read the captured extent, not bytes appended after the stat. dd handles rotation
# conservatively on the next call; the cursor describes only this observed extent.
if [[ $bytes -gt 0 ]]; then
    dd if="$path" bs=1 skip=$((size-bytes)) count="$bytes" 2>/dev/null | tail -n "$lines"
fi
printf '\nEND_EXCERPT (earlier bytes/lines may be omitted)\nPIZ_CURSOR=%s\n' "$metadata"
REMOTE
) || { printf '%s\n' "$result"; exit 1; }
token=$(printf '%s\n' "$result" | tail -n 1); token=${token#PIZ_CURSOR=}
[[ "$token" =~ ^[0-9]+:[0-9]+$ ]] || fail 'Invalid log response; cursor not advanced'
printf '%s\n' "$result" | sed '$d'
if [[ -n "$cursor" ]]; then
    mkdir -p -- "$(dirname -- "$cursor")"
    temp=$(mktemp "${cursor}.XXXXXX")
    printf '%s\n%s\n%s\n' "$host" "$path" "$token" > "$temp"
    mv -- "$temp" "$cursor"
fi
