#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
unset SPECPILOT_TREE_TEMPS
for boost in 0.35 0.8; do
    out="$r/screen-$boost"
    mkdir -p "$out"
    echo "$(date -Iseconds) boost=$boost"
    SPECPILOT_C500_BRANCH_BOOST="$boost" bash "$r/launch_candidate.sh" 1 "$out" > "$out/run.log" 2>&1
done
python3 "$r/compare_screen.py" 0.35 0.8
candidate=$(python3 - "$r/screen-summary.json" <<'PY'
import json,sys
base,*rows=json.load(open(sys.argv[1]))
good=[r for r in rows if not r['divergences'] and r['rounds']<base['rounds'] and r['seconds']<base['seconds']]
if good: print(min(good,key=lambda r:r["rounds"])["temperature"])
PY
)
if [[ -n "$candidate" ]]; then
    out="$r/full-$candidate"
    SPECPILOT_C500_BRANCH_BOOST="$candidate" bash "$r/launch_candidate.sh" 1 "$out" quality+fixed > "$r/full.log" 2>&1
    python3 "$r/compare_full.py" "$out" --output "$r/full-summary.json"
fi
