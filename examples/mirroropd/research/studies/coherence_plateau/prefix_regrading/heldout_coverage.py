# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite-sample audit: coverage, fixed token allowances, and held-out marginal gains.

Label a question with m other samples at the short cap. Measure the 8K to
24K change on a different response index. Average over possible partitions.
"""

import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from pass_by_task import SIZES


def unseen(x, delta, k):
    n = x.shape[1]
    failures = (1 - x).sum(1, keepdims=True)
    remaining = failures - (1 - x)
    assert 0 <= k < n
    lookup = np.array([comb(a, k) / comb(n - 1, k) for a in range(n)])
    prob = lookup[remaining]
    return np.column_stack([prob.mean(1), (prob * delta).mean(1), ((1 - prob) * delta).mean(1)])


def test():
    x = np.array([[0, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])
    d = np.array([[1, -1, 0, 0], [0, 0, 1, 1], [0, 0, -1, 0], [1, 0, 1, 0]])
    for k in range(1, 4):
        actual = unseen(x, d, k)
        rows = []
        for i in range(4):
            for ref in combinations([j for j in range(4) if j != i], k):
                mask = x[:, ref].sum(1) == 0
                rows.append(np.column_stack([mask, mask * d[:, i], (~mask) * d[:, i]]))
        np.testing.assert_allclose(actual, np.mean(rows, 0))
    print("Disjoint-sample check passed.")


def evaluate(path):
    data = pd.read_csv(path).sort_values(["ds", "q", "ix"])
    base = {}
    exam = []
    for ds, (q, n) in SIZES.items():
        s = data[data.ds == ds]
        assert len(s) == q * n and np.array_equal(s.ix, np.tile(np.arange(n), q))
        for name in ["prefix", "strict"]:

            def success(cap, s=s, n=n, q=q, name=name):
                a = (
                    s[f"c{cap}"]
                    if name == "prefix"
                    else ((s.length <= 1024 * cap) & (s.reason == "stop") & (s.original == 1))
                )
                return np.asarray(a, dtype=int).reshape(q, n)

            x = success(8)
            y = success(24)

            def passed(c, k, n=n, success=success):
                count = success(c).sum(1)
                return np.array([1 - comb(n - j, k) / comb(n, k) for j in count])

            klist = [1, 2, 3, 4, 8, 16, 31]
            for k in klist:
                if k >= n:
                    continue
                observed = unseen(x, y - x, k)
                assert np.allclose(observed[:, 1] + observed[:, 2], (y - x).mean(1))
                base[ds, name, k] = np.column_stack([observed, (y - x).mean(1)])
            exam.append(
                dict(
                    task=ds,
                    rule=name,
                    one24=100 * y.mean(),
                    two12=100 * passed(12, 2).mean(),
                    three8=100 * passed(8, 3).mean(),
                    six4=100 * passed(4, 6).mean() if n >= 6 else None,
                    twelve2=100 * passed(2, 12).mean() if n >= 12 else None,
                )
            )
    for label, tasks in [("four", list(SIZES)[1:]), ("math5", list(SIZES))]:
        for name in ["prefix", "strict"]:
            for k in klist:
                if all((d, name, k) in base for d in tasks):
                    base[label, name, k] = np.stack([base[d, name, k].mean(0) for d in tasks])
    return base, exam


def main(args):
    test()
    summary = []
    allowances = []
    band = []
    keys = []
    for path in sorted(args.scores.rglob("*.csv")):
        key = path.relative_to(args.scores).with_suffix("").as_posix()
        keys.append(key)
        matrices, budget = evaluate(path)
        allowances.extend(dict(model=key, **r) for r in budget)
        for (ds, name, k), m in matrices.items():
            prev, first, known, total = m.mean(0) * 100
            summary.append(
                dict(
                    model=key,
                    task=ds,
                    rule=name,
                    discovery_n=k,
                    prior_zero=prev,
                    net_from_unseen=first,
                    net_from_seen=known,
                    net_gain=total,
                    unseen_fraction=first / total if abs(total) > 1e-8 else None,
                )
            )
        if key not in ("S7", "C7", "R", "R512", "S4", "S7early", "C7early"):
            continue
        rng = np.random.default_rng(20261216)
        for label, tasks in [("four", list(SIZES)[1:]), ("math5", list(SIZES))]:
            counts = [1, 2, 3] if label == "math5" else [1, 2, 3, 4, 8, 16, 31]
            boot = []
            for ds in tasks:
                x = np.concatenate([matrices[ds, "prefix", k] for k in counts], axis=1)
                n = len(x)
                boot.append((rng.multinomial(n, np.full(n, 1 / n), 10000) @ x / n).reshape(10000, len(counts), 4))
            z = np.mean(boot, axis=0)
            for j, k in enumerate(counts):
                den = z[:, j, 3]
                valid = den > 1e-8
                lo, hi = np.quantile(z[valid, j, 1] / den[valid], [0.025, 0.975]) if valid.any() else (np.nan, np.nan)
                band.append(
                    dict(model=key, task=label, discovery_n=k, positive_denominator_rate=valid.mean(), lo=lo, hi=hi)
                )
    out = args.out
    pd.DataFrame(summary).round(6).to_csv(out / "heldout_gain.csv", index=False)
    pd.DataFrame(allowances).round(6).to_csv(out / "constant_allowance.csv", index=False)
    pd.DataFrame(band).round(6).to_csv(out / "heldout_band.csv", index=False)
    print(len(keys), "sources")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    main(parser.parse_args())
