#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for i in $(seq 1 165); do
    if rg -q '^(completed|failed) 1\.3' "$r/queue.log"; then break; fi
    sleep 4
done
python3 "$r/compare_screen.py"
candidate=$(python3 - "$r/screen-summary.json" <<'PY'
import json,sys
base,*rows=json.load(open(sys.argv[1]))
eligible=[r for r in rows if not r["divergences"] and r["rounds"]<base["rounds"] and r["seconds"]<base["seconds"]]
if eligible: print(min(eligible,key=lambda r:r["seconds"])["temperature"])
PY
)
if [[ -n "$candidate" ]]; then
    out="$r/full-$candidate"
    mkdir -p "$out"
    bash "$r/launch.sh" "$candidate" "$out" quality+fixed > "$out/run.log" 2>&1
    python3 "$r/compare_full.py" "$out" --output "$r/full-summary.json"
else
    echo "No temperature candidate reduced rounds and time with matching screen outputs."
fi
