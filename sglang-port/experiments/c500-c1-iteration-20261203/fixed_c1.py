import argparse
import json
import random
import statistics
import time
from pathlib import Path

import requests


def measure(session, endpoint, length, index, output_length):
    # Match the frozen #103 C1 input generator.
    rng = random.Random(10103 + index)
    input_ids = [rng.randrange(1000, 20000) for _ in range(length)]
    payload = {
        "input_ids": input_ids,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "top_k": 1,
            "max_new_tokens": output_length,
            "ignore_eos": True,
        },
    }
    first = last = None
    first_count = count = 0
    finished = None
    start = time.monotonic()
    with session.post(endpoint, json=payload, stream=True, timeout=180) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event)
            meta = event["meta_info"]
            tokens = meta["completion_tokens"]
            if tokens > count:
                now = time.monotonic()
                if first is None:
                    first, first_count = now, tokens
                last, count = now, tokens
            if meta.get("finish_reason") is not None:
                finished = event
    elapsed = time.monotonic() - start
    assert finished is not None and count == output_length, (length, index, count)
    meta = finished["meta_info"]
    tokens = finished["output_ids"]
    assert len(tokens) == output_length, len(tokens)
    assert meta["prompt_tokens"] == length and meta["cached_tokens"] == 0, meta
    assert first_count == 1, (length, index, first_count)
    return {
        "input": length,
        "index": index,
        "elapsed_s": elapsed,
        "ttft_s": first - start,
        "tpot_ms": 1000 * (last - first) / (count - 1),
        "verification_rounds": meta.get("spec_verify_ct"),
        "accepted_draft_tokens": meta.get("spec_accepted_drafts", meta.get("spec_num_correct_drafts")),
        "output_ids": tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=30103)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 4096])
    parser.add_argument("--output-length", type=int, default=256)
    parser.add_argument("--starting-index", type=int, default=0)
    args = parser.parse_args()
    endpoint = f"http://127.0.0.1:{args.port}/generate"
    with requests.Session() as session, args.output.open("x") as output:
        for length in args.lengths:
            for index in (-2, -1):
                measure(session, endpoint, length, index, args.output_length)
            for rep in range(1, args.rounds + 1):
                rows = []
                start = time.monotonic()
                for index in range(args.starting_index, args.starting_index + args.requests):
                    row = measure(session, endpoint, length, index, args.output_length)
                    rows.append(row)
                    print(json.dumps(dict(round=rep, **row)), file=output, flush=True)
                elapsed = time.monotonic() - start
                print(
                    json.dumps({
                        "input": length,
                        "round": rep,
                        "tok_s": args.output_length * len(rows) / elapsed,
                        "ttft_p50_s": statistics.median(r["ttft_s"] for r in rows),
                        "tpot_p50_ms": statistics.median(r["tpot_ms"] for r in rows),
                    }),
                    flush=True,
                )


if __name__ == "__main__":
    main()
