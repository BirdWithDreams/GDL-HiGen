#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
[[ $# -ge 5 && $# -le 6 ]] || fail 'Usage: sync.sh HOST LOCAL_ROOT REMOTE_ROOT FILE_LIST RECEIPT_DIR [--dry-run]'
host=$1 local_root=$2 remote_root=$3 list=$4 state=$5
host_ok "$host"; absolute "$local_root"; absolute "$remote_root"; absolute "$state"
[[ $# == 5 || $6 == --dry-run ]] || fail 'Only --dry-run is supported'
check_list "$local_root" "$list"
receipt "$state"; cp -- "$list" "$state/files.txt"
printf '%s\n' "$host" > "$state/host"; printf '%s\n' "$remote_root" > "$state/remote-root"
stamp > "$state/started-at"; printf 'TRANSFERRING\n' > "$state/state"
while IFS= read -r item || [[ -n "$item" ]]; do printf '%s\t%s\n' "$(hash_file "$local_root/$item")" "$item"; done < "$list" > "$state/manifest.tsv"
if [[ $# == 6 ]]; then
    rsync -rltpni --files-from="$state/files.txt" -e 'ssh -o BatchMode=yes -o ConnectTimeout=15' -- "$local_root/" "$host:$(quote "$remote_root/")" > "$state/transfer.log" 2>&1 || { printf 'FAILED\n' > "$state/state"; fail "Preview failed: $state/transfer.log"; }
    printf 'PREVIEW\n' > "$state/state"; head -40 "$state/transfer.log"; printf 'Full preview: %s\n' "$state/transfer.log"; exit
fi
{
    printf 'set -euo pipefail\nmkdir -p -- %s\ncd -- %s\n' "$(quote "$remote_root")" "$(quote "$remote_root")"
    while IFS= read -r item || [[ -n "$item" ]]; do
        rest=$item; parent=''
        while [[ "$rest" == */* ]]; do
            part=${rest%%/*}; rest=${rest#*/}; parent="${parent:+$parent/}$part"
            printf 'test ! -L %s\nmkdir -p -- %s\n' "$(quote "$parent")" "$(quote "$parent")"
        done
        printf 'test ! -L %s\n' "$(quote "$item")"
    done < "$list"
} | remote "$host" > "$state/prepare.log" 2>&1 || { printf 'FAILED\n' > "$state/state"; fail "Remote destination preparation failed: $state/prepare.log"; }
if ! rsync -rltp --files-from="$state/files.txt" -e 'ssh -o BatchMode=yes -o ConnectTimeout=15' -- "$local_root/" "$host:$(quote "$remote_root/")" > "$state/transfer.log" 2>&1; then
    printf 'FAILED\n' > "$state/state"; fail "Transfer failed; do not submit. See $state/transfer.log"
fi
# Verify every remote file against its pre-transfer local SHA-256.
{
    printf 'set -euo pipefail\ncd -- %s\n' "$(quote "$remote_root")"
    while IFS=$'\t' read -r digest item; do
        printf 'test -f %s && test ! -L %s\n' "$(quote "$item")" "$(quote "$item")"
        printf 'actual=$(sha256sum < %s); test "${actual%%%% *}" = %s\n' "$(quote "$item")" "$(quote "$digest")"
    done < "$state/manifest.tsv"
} | remote "$host" > "$state/verify.log" 2>&1 || { printf 'FAILED\n' > "$state/state"; fail "Remote verification failed: $state/verify.log"; }
printf 'VERIFIED\n' > "$state/state"; stamp > "$state/finished-at"
printf 'VERIFIED files=%s host=%s destination=%s\nreceipt=%s\n' "$(wc -l < "$state/manifest.tsv" | tr -d ' ')" "$host" "$remote_root" "$state"
