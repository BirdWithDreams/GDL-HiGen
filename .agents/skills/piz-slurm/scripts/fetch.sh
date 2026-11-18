#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# == 5 ]] || fail 'Usage: fetch.sh HOST REMOTE_ROOT FILE_LIST LOCAL_DEST RECEIPT_DIR'
host=$1 root=$2 list=$3 dest=$4 state=$5
host_ok "$host"; absolute "$root"; absolute "$dest"; absolute "$state"
[[ -s "$list" ]] || fail 'File list is missing or empty'
while IFS= read -r item || [[ -n "$item" ]]; do relative "$item"; done < "$list"
# Fresh destination prevents both overwrite and symlink-parent traversal locally.
[[ ! -e "$dest" && ! -L "$dest" ]] || fail 'Use a fresh local destination; existing work is never overwritten'
receipt "$state"; cp -- "$list" "$state/files.txt"; printf 'FETCHING\n' > "$state/state"
# Validate selected remote paths before transferring; do not follow symlinks.
{
    printf 'set -euo pipefail\ncd -- %s\n' "$(quote "$root")"
    while IFS= read -r item || [[ -n "$item" ]]; do
        printf 'test -f %s && test ! -L %s\n' "$(quote "$item")" "$(quote "$item")"
        rest=$item; parent=''
        while [[ "$rest" == */* ]]; do part=${rest%%/*}; rest=${rest#*/}; parent="${parent:+$parent/}$part"; printf 'test ! -L %s\n' "$(quote "$parent")"; done
    done < "$list"
} | remote "$host" > "$state/verify.log" 2>&1 || { printf 'FAILED\n' > "$state/state"; fail "Source verification failed: $state/verify.log"; }
mkdir -p -- "$(dirname -- "$dest")"; mkdir -- "$dest"
if ! rsync -rlt --files-from="$state/files.txt" -e 'ssh -o BatchMode=yes -o ConnectTimeout=15' -- "$host:$(quote "$root/")" "$dest/" > "$state/transfer.log" 2>&1; then
    printf 'FAILED\n' > "$state/state"; fail "Fetch incomplete: $state/transfer.log (partial output preserved)"
fi
check_list "$dest" "$state/files.txt"
printf 'FETCHED\n' > "$state/state"; stamp > "$state/finished-at"
printf 'FETCHED files=%s destination=%s\nreceipt=%s\n' "$(wc -l < "$state/files.txt" | tr -d ' ')" "$dest" "$state"
