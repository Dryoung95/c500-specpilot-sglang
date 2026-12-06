#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
until mx-smi | rg -q 'no process found'; do sleep 15; done
unset SPECPILOT_TREE_TEMPS
for pair in 'broad -0.15' 'deep 0.15' 'deeper 0.30'; do
    read -r arm reward <<< "$pair"
    out="$r/screen-$arm"
    mkdir -p "$out"
    printf '%s %s\n' "$(date -Iseconds)" "$arm"
    SPECPILOT_C500_DEPTH_REWARD="$reward" bash "$r/launch_candidate.sh" 1 "$out" > "$out/run.log" 2>&1
done
python3 "$r/compare_screen.py" broad deep deeper
candidate=$(python3 - "$r/screen-summary.json" <<'PY'
import json, sys
base, *rows = json.load(open(sys.argv[1]))
choices = [x for x in rows if not x["divergences"] and x["rounds"] < base["rounds"]
           and x["seconds"] < base["seconds"]]
if choices:
    print(min(choices, key=lambda x: x["rounds"])["temperature"])
PY
)
case "$candidate" in
    broad) reward=-0.15 ;;
    deep) reward=0.15 ;;
    deeper) reward=0.30 ;;
    *) printf '%s\n' 'No candidate qualified for end-to-end regression.'; exit 0 ;;
esac
out="$r/full-$candidate"
mkdir -p "$out"
SPECPILOT_C500_DEPTH_REWARD="$reward" bash "$r/launch_candidate.sh" 1 "$out" quality+fixed > "$out/run.log" 2>&1
python3 "$r/compare_full.py" "$out" --output "$r/full-summary.json"
