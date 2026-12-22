# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify which questions differ and estimate macro-contrasts on the four n=32 tasks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pass_by_task import PAIRS, SIZES, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cuts = [2, 4, 7, 8, 12, 16, 20, 24]
    ks = [1, 2, 4, 8, 16, 32]
    sets = {}
    cache = {}
    matches = []
    estimates = []
    rng = np.random.default_rng(20261216)
    weights = {t: rng.multinomial(q, np.full(q, 1 / q), 10000) / q for t, (q, n) in SIZES.items() if n == 32}
    keys = {}
    for model in sorted({k for pair in PAIRS for k in pair}):
        src = args.scores / f"{model}.csv"
        if not src.exists():
            continue
        scores = pd.read_csv(src)
        for rule in ["prefix", "strict"]:
            samples = []
            for task, (q, n) in SIZES.items():
                s = scores.loc[scores.ds == task].sort_values(["q", "ix"])
                ids = list(zip(s.q, s.ix, strict=True))
                assert ids == keys.setdefault(task, ids)
                if rule == "prefix":
                    arr = s[[f"c{b}" for b in cuts]].to_numpy()
                else:
                    arr = np.stack([(s.original == 1) & (s.length <= b * 1024) & (s.reason == "stop") for b in cuts], 1)
                counts = arr.reshape(q, n, -1).sum(1)
                sets[model, rule, task] = counts > 0
                if n == 32:
                    x = curves(counts, n)[:, :, [k - 1 for k in ks]].reshape(q, -1)
                    samples.append(np.vstack([x.mean(0), weights[task] @ x]))
            cache[model, rule] = np.mean(samples, 0)
    for a, b in PAIRS:
        for rule in ["prefix", "strict"]:
            if (a, rule) not in cache or (b, rule) not in cache:
                continue
            for task, (q, n) in SIZES.items():
                x = sets[a, rule, task]
                y = sets[b, rule, task]
                for i, c in enumerate(cuts):
                    matches.append(
                        [a, b, rule, task, c, n, q, *[int(z[:, i].sum()) for z in (x & y, x & ~y, y & ~x, ~x & ~y)]]
                    )
            mat = cache[a, rule] - cache[b, rule]
            mean = mat[0]
            sd = mat[1:].std(0)
            lo, hi = np.quantile(mat[1:], [0.025, 0.975], 0)
            factor = np.quantile(np.max(np.abs(mat[1:] - mean) / np.maximum(sd, 1e-10), 1), 0.95)
            for j in range(len(mean)):
                estimates.append(
                    [
                        a,
                        b,
                        rule,
                        cuts[j // len(ks)],
                        ks[j % len(ks)],
                        mean[j],
                        lo[j],
                        hi[j],
                        mean[j] - factor * sd[j],
                        mean[j] + factor * sd[j],
                    ]
                )
    pd.DataFrame(
        matches, columns=["a", "b", "rule", "task", "cap_k", "k", "questions", "both", "only_a", "only_b", "neither"]
    ).to_csv(args.out / "overlap.csv", index=False)
    pd.DataFrame(estimates, columns=["a", "b", "rule", "cap_k", "k", "delta", "lo", "hi", "sim_lo", "sim_hi"]).round(
        6
    ).to_csv(args.out / "four_paired.csv", index=False)


if __name__ == "__main__":
    main()
