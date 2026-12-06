import argparse
import json
from itertools import zip_longest
from pathlib import Path
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("key")
parser.add_argument("length", type=int)
args = parser.parse_args()
archive = Path("/data/specpilot-data/work/bench/c500-ar-graph-20.json")
ar = json.loads(archive.read_text())
reference = ar["outputs"][args.key][:args.length]
body = dict(
    input_ids=ar["inputs"][args.key],
    sampling_params=dict(temperature=0.0, top_k=1, max_new_tokens=args.length),
)
request = urllib.request.Request(
    "http://127.0.0.1:30000/generate",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    actual = json.load(response)["output_ids"]
mismatch = next(
    ((i, a, b) for i, (a, b) in enumerate(zip_longest(reference, actual), 1) if a != b),
    None,
)
print(json.dumps(dict(key=args.key, lengths=[len(reference), len(actual)],
                      first_difference=mismatch, output_ids=actual)))
