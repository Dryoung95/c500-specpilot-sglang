#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cat "$r/queue.log"
for arm in sampling tail profile calib; do
  if [[ -f "$r/$arm/run.log" ]]; then
    if [[ -f "$r/$arm/results.jsonl" ]]; then wc -l "$r/$arm/results.jsonl"; fi
    tail -4 "$r/$arm/run.log" | cut -c1-200
  fi
done
