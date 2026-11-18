#!/usr/bin/env bash
# Shared Bash 3.2-compatible transport and validation. No eval or Python.
set -euo pipefail
export LC_ALL=C
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
clean() { [[ -n "$1" && "$1" != *$'\n'* && "$1" != *$'\r'* && "$1" != *$'\t'* ]] || fail 'Empty value or control characters'; }
host_ok() { [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._@-]*$ ]] || fail 'Use a configured SSH alias or user@host'; }
absolute() { clean "$1"; [[ "$1" == /* && "$1" != / && "$1" != */../* && "$1" != */.. ]] || fail 'Expected an absolute non-root path without ..'; }
relative() { clean "$1"; [[ "$1" != /* && "$1" != -* && "$1" != .. && "$1" != ../* && "$1" != */../* && "$1" != */.. ]] || fail 'Expected a relative file path without ..'; }
quote() { local v=${1//\'/\'\\\'\'}; printf "'%s'" "$v"; }
remote() {
    local host=$1 cmd='bash -s --' arg; shift
    host_ok "$host"
    for arg in "$@"; do clean "$arg"; cmd="$cmd $(quote "$arg")"; done
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$host" "$cmd"
}
stamp() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
receipt() { absolute "$1"; mkdir -p -- "$(dirname -- "$1")"; mkdir -- "$1" || fail 'Receipt exists: inspect it before retrying; use a fresh receipt for a new operation'; chmod 700 "$1"; }
hash_file() { if command -v sha256sum >/dev/null; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | awk '{print $1}'; }
# A file list has one regular relative filename per line, no directory/symlink entries.
check_list() {
    local root=$1 list=$2 item part current rest count=0
    [[ -s "$list" ]] || fail 'File list is empty or absent'
    while IFS= read -r item || [[ -n "$item" ]]; do
        relative "$item"; current=$root; rest=$item
        while [[ "$rest" == */* ]]; do part=${rest%%/*}; rest=${rest#*/}; current="$current/$part"; [[ ! -L "$current" ]] || fail "Symlink parent: $item"; done
        [[ -f "$root/$item" && ! -L "$root/$item" ]] || fail "Not a regular source file: $item"
        count=$((count+1))
    done < "$list"
    [[ $count -gt 0 ]] || fail 'Empty file list'
}
