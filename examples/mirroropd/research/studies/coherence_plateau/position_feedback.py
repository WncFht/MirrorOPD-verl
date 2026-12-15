# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare normalized question and absolute position mass on matched archived S0 / S prompts."""

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

INITIAL = Path("runs/qwen-ema-sweep-u240-20261212/rkl-s0-7k-u240/rollouts/raw")
CURRENT = Path("runs/prefix-budget-followup-20261201/qwen4bi-full5-signals-top16/checkpoints/prefix-statistics")


def initial_lengths():
    lengths = {}
    for i in (1, 2):
        for path in sorted((INITIAL / f"outer-{i:06}").glob("*.json.gz")):
            with gzip.open(path) as handle:
                row = json.load(handle)
            key = tuple(row["prompt_ids"])
            assert key not in lengths and row["configured_sampling"]["response_length"] == 7168
            lengths[key] = len(row["response_ids"])
    assert len(lengths) == 512
    return lengths


def current_batch(i, lengths):
    rows = []
    columns = ["prompt_ids", "expected_delta", "rkl"]
    for path in sorted((CURRENT / f"outer-{i:06}").glob("*/statistics.parquet")):
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    keys = [tuple(r["prompt_ids"]) for r in rows]
    assert len(set(keys)) == len(rows) == 64 and all(k in lengths for k in keys)
    size = max(max(lengths[k] for k in keys), max(len(r["rkl"]) for r in rows))
    initial = np.arange(size)[None, :] < np.array([lengths[k] for k in keys])[:, None]
    full = np.zeros_like(initial, dtype=float)
    cost = np.zeros_like(full)
    kl = np.zeros_like(full)
    for j, row in enumerate(rows):
        n = len(row["rkl"])
        assert n == len(row["expected_delta"]) and n > 0
        full[j, :n] = 1
        cost[j, 1:n] = np.cumsum(np.maximum(row["expected_delta"][:-1], 0.0))
        kl[j, :n] = row["rkl"]
    assert np.isfinite(cost).all() and np.isfinite(kl).all()
    return keys, initial, full, cost, kl


def tv(x, y):
    return float(np.abs(x / x.sum() - y / y.sum()).sum() / 2)


def analyze(initial, full, cost, kl):
    weights = {f"R{b}": full * np.exp(-cost / b) for b in (128, 256, 384, 512, 768, 1024, 2048)}
    w = weights["R512"]
    pos = full * (w.sum(0) / np.maximum(full.sum(0), 1))
    assert np.allclose(pos.sum(0), w.sum(0))
    equal = full / full.sum(1, keepdims=True)
    results = {}
    for name, x in {"initial": initial, "full": full, "position": pos, "equal": equal, **weights}.items():
        p, q = x.sum(0), x.sum(1)
        r = dict(
            after_2048=float(p[2048:].sum() / p.sum()),
            tv_position=tv(initial.sum(0), p),
            tv_question=tv(initial.sum(1), q),
            tv_cells=tv(initial, x),
            ess_fraction=float(q.sum() ** 2 / (q @ q) / len(q)),
        )
        if name != "initial":
            r.update(rkl=float((kl * x).sum() / x.sum()), tv_to_r512=tv(x, w))
        results[name] = r
    return results


def main():
    lengths = initial_lengths()
    out = {"common_7168": [], "original": []}
    seen = set()
    for i in range(1, 6):
        keys, *arrays = current_batch(i, lengths)
        assert seen.isdisjoint(keys)
        seen.update(keys)
        out["common_7168"].append(analyze(*(a[:, :7168] for a in arrays)))
        out["original"].append(analyze(*arrays))
    for batches in out.values():
        means = {
            name: {metric: float(np.mean([b[name][metric] for b in batches[1:]])) for metric in rec}
            for name, rec in batches[0].items()
        }
        batches.append({"mean_outer_2_to_5": means})
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
