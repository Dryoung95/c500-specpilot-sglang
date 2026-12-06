#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for arm in "$@"; do
    output="$root/$arm"
    mkdir -p "$output"
    test ! -e "$output/server.log"
    printf '%s %s start\n' "$(date -Iseconds)" "$arm"
    if bash "$root/launch.sh" "$arm" > "$output/run.log" 2>&1; then
        printf '%s %s finished\n' "$(date -Iseconds)" "$arm"
    else
        code=$?
        printf '%s %s failed, exit %s\n' "$(date -Iseconds)" "$arm" "$code"
    fi
done
