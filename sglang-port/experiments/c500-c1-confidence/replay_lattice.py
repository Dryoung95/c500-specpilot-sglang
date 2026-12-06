"""Measure branch decisions on recorded DFlash2 lattices at fixed prefixes."""

import base64
import json
from pathlib import Path

import numpy as np

from compare_prefix_trace import load_trace
from prefix_trace import load_rows


ROOT = Path(__file__).resolve().parent
MARGIN_BINS = [0.25, 0.5, 1.0, 2.0, 4.0]
WINDOW_DEPTH = 8


def load_rounds():
    folder = ROOT / "trace-0"
    steps = {
        (row["rid"], step["prefix"]): (row, step)
        for row, traces in load_trace(folder).values()
        for step in traces
        if step["prefix"] - row["input_len"] <= len(row["output_ids"]) - WINDOW_DEPTH - 1
    }
    for record in load_rows(folder / "lattice.jsonl"):
        key = record["rid"], record["prefix"]
        if key not in steps:
            continue
        row, step = steps.pop(key)
        candidates = np.asarray(record["candidate_ids"], dtype=np.int64)
        depth, width = candidates.shape
        raw = np.frombuffer(base64.b64decode(record["scores_f32"]), dtype=np.float32)
        scores = raw.reshape(depth, width, width)
        normalizer = np.log(np.exp(scores - scores.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True))
        logp = scores - (scores.max(axis=-1, keepdims=True) + normalizer)
        order = np.argsort(-scores, axis=-1, kind="stable")
        gap = (
            np.take_along_axis(scores, order[:, :, :1], axis=-1)
            - np.take_along_axis(scores, order[:, :, 1:2], axis=-1)
        ).squeeze(-1)
        out_ids = row["output_ids"]
        start = step["prefix"] - row["input_len"]
        assert step["tokens"][0] == out_ids[start]
        yield {
            "held_out": row["held_out"],
            "candidates": candidates,
            "logp": logp,
            "order": order,
            "gap": gap,
            "root": out_ids[start],
            "continuation": out_ids[start + 1:],
            "path": step["path"],
            "tokens": step["tokens"],
            "parents": step["parents"],
            "accepted": record["accepted"],
        }
    assert not steps, list(steps)[:3]


def margin_stats(rounds):
    stats = np.zeros((len(MARGIN_BINS) + 1, 5), dtype=np.int64)
    for data in rounds:
        parent = 0
        for depth, token in enumerate(data["continuation"][:WINDOW_DEPTH]):
            bucket = np.searchsorted(MARGIN_BINS, data["gap"][depth, parent], side="right")
            order = data["order"][depth, parent]
            matches = np.flatnonzero(data["candidates"][depth, order] == token)
            if not matches.size:
                stats[bucket, 4] += 1
                break
            rank = int(matches[0])
            rank_bucket = 0 if rank == 0 else 1 if rank == 1 else 2 if rank < 4 else 3
            stats[bucket, rank_bucket] += 1
            parent = order[rank]
    return stats.tolist()


def tree(data, alternative_boost=None, max_rank=None):
    candidates, logp, order, gap = (data[k] for k in ("candidates", "logp", "order", "gap"))
    slots, width = candidates.shape
    size = len(data["tokens"])
    pool = np.full((size, width), -np.inf, dtype=np.float32)
    priority = pool.copy()
    depths, parents, tokens = [0], [-1], [data["root"]]

    def enqueue(node, depth, column, parent_score):
        if depth >= slots:
            return
        pool[node] = logp[depth, column] + parent_score
        priority[node] = pool[node]
        if alternative_boost:
            scale, threshold, k = alternative_boost
            alternatives = order[depth, column, 1:k]
            priority[node, alternatives] += np.float32(
                scale * max(0.0, 1.0 - float(gap[depth, column]) / threshold)
            )
        if max_rank:
            threshold, cap = max_rank
            if gap[depth, column] >= threshold:
                priority[node, order[depth, column, cap:]] = -np.inf

    enqueue(0, 0, 0, 0.0)
    for node in range(1, size):
        best = int(np.argmax(priority))
        if np.isneginf(priority.flat[best]):
            best = int(np.argmax(pool))
            if np.isneginf(pool.flat[best]):
                break
        parent, col = divmod(best, width)
        depth = depths[parent] + 1
        depths.append(depth)
        parents.append(parent)
        tokens.append(int(candidates[depth - 1, col]))
        enqueue(node, depth, col, pool[parent, col])
        pool[parent, col] = priority[parent, col] = -np.inf
    return tokens, parents


def accepted(tokens, parents, continuation):
    current = 0
    for depth, target in enumerate(continuation):
        selected = next(
            (i for i, (parent, token) in enumerate(zip(parents, tokens))
             if parent == current and token == target),
            None,
        )
        if selected is None:
            return depth
        current = selected
    return len(continuation)


def evaluate(rounds, **policy):
    total = matched = same_accept = wins = losses = 0
    for data in rounds:
        tokens, parents = tree(data, **policy)
        matched += tokens == data["tokens"] and parents == data["parents"]
        a = accepted(tokens, parents, data["continuation"])
        b = min(data["accepted"], len(data["continuation"]))
        total += a
        same_accept += a == b
        wins += a > b
        losses += a < b
    return {
        "rounds": len(rounds),
        "mean_accepted": total / len(rounds),
        "same_tree": matched,
        "same_accept": same_accept,
        "improved_rounds": wins,
        "worse_rounds": losses,
    }


def main():
    rounds = list(load_rounds())
    dev = [row for row in rounds if not row["held_out"]]
    held_out = [row for row in rounds if row["held_out"]]
    policies = {
        "control": {},
        "boost-0.35": {"alternative_boost": (0.35, 1.0, 16)},
        "boost-0.8": {"alternative_boost": (0.8, 1.0, 16)},
    }
    for scale in (0.15, 0.35, 0.8):
        for threshold in (0.5, 1.0, 2.0):
            for rank in (2, 4):
                policies[f"boost-{scale}-{threshold}-{rank}"] = {
                    "alternative_boost": (scale, threshold, rank)
                }
    for threshold in (1.0, 2.0, 4.0):
        for rank in (1, 2, 4):
            policies[f"cap-{threshold}-{rank}"] = {"max_rank": (threshold, rank)}

    development_scores = {name: evaluate(dev, **policy) for name, policy in policies.items()}
    selected = max(development_scores, key=lambda name: development_scores[name]["mean_accepted"])
    validation_scores = {
        name: evaluate(held_out, **policies[name])
        for name in dict.fromkeys(("control", "boost-0.35", "boost-0.8", selected))
    }
    summary = {
        "margin_bin_edges": MARGIN_BINS,
        "columns": ["rank_1", "rank_2", "ranks_3_to_4", "ranks_5_to_16", "missing"],
        "margin_stats_development": margin_stats(dev),
        "margin_stats_held_out": margin_stats(held_out),
        "development": development_scores,
        "selected": selected,
        "selected_policy": policies[selected],
        "held_out": validation_scores,
    }
    (ROOT / "lattice-replay-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Selected:", selected, development_scores[selected])
    for name, result in validation_scores.items():
        print(name, result)


if __name__ == "__main__":
    main()
