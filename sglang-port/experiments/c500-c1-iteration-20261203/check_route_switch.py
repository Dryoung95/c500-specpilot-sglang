import json
import sys
from pathlib import Path

import requests

from fixed_c1 import measure


def main():
    root = Path(__file__).resolve().parent
    expected = {}
    for length, arm in ((512, "tree-32"), (4096, "tree-32-split8")):
        with (root / arm / "fixed.jsonl").open() as handle:
            for row in map(json.loads, handle):
                if row["input"] == length and row["round"] == 1:
                    expected[length, row["index"]] = row["output_ids"]
    with requests.Session() as session:
        for length, index in ((4096, 0), (512, 0), (4096, 1), (512, 1)):
            result = measure(session, "http://127.0.0.1:30103/generate", length, index, 256)
            match = result.pop("output_ids") == expected[length, index]
            print(json.dumps({"matches_expected_graph": match, **result}), flush=True)
            if not match:
                sys.exit(1)


if __name__ == "__main__":
    main()
