# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check if different training interventions alter survival or conditional tail improvement.

Independent from the common-prefix continuation run: this is a descriptive identity on historical samples.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pass_by_task import SIZES

PAIRS = [("S7", "C7"), ("C7", "R"), ("S7", "R"), ("S4", "R"), ("R512", "R"), ("S7early", "C7early")]


def array(frame, ds, c, k):
    x = frame[frame.ds == ds]
    n = SIZES[ds][1]
    live = (x.length.to_numpy() > 1024 * c).reshape(-1, n)
    changes = ((x.c24 - x[f"c{c}"]).to_numpy()).reshape(-1, n)
    assert np.all(changes[~live] == 0)
    return live[:, k], changes[:, k]


def decompose(a, b):
    x, u = a
    y, v = b
    w1 = x.mean(-1)
    w2 = y.mean(-1)
    g1 = u.mean(-1)
    g2 = v.mean(-1)
    means_a = g1 / np.maximum(w1, 1e-12)
    means_b = g2 / np.maximum(w2, 1e-12)
    joint = np.minimum(w1, w2) > 0
    diff = g1 - g2
    exposure = joint * (w1 - w2) * (means_a + means_b) / 2
    conversion = joint * (w1 + w2) * (means_a - means_b) / 2
    unpaired = diff * (~joint)
    assert np.allclose(diff, exposure + conversion + unpaired)
    matched = np.sum((u - v) * x * y, -1) / np.maximum(1, np.sum(x * y, -1))
    both = (x * y).any(-1)
    return np.stack([diff, exposure, conversion, unpaired, both, matched], axis=-1) * 100


def main(args):
    keys = {m for pair in PAIRS for m in pair}
    frames = {k: pd.read_csv(args.scores / f"{k}.csv").sort_values(["ds", "q", "ix"]) for k in keys}
    ref = frames["R"][["ds", "q", "ix"]].to_numpy()
    for f in frames.values():
        assert np.array_equal(f[["ds", "q", "ix"]].to_numpy(), ref)
    rows = []
    for c in [4, 8, 12, 16]:
        for a, b in PAIRS:
            rng = np.random.default_rng(20261216)
            results = []
            for ds in list(SIZES)[1:]:
                X, Y = [array(frames[m], ds, c, slice(None)) for m in [a, b]]
                estimates = []
                for n in [8, 16, 32]:
                    for rep in range(50 if n < 32 else 1):
                        ix = np.argsort(rng.random(X[0].shape), axis=1)[:, :n]
                        first = [np.take_along_axis(x, ix, axis=1) for x in X]
                        second = [np.take_along_axis(y, ix, axis=1) for y in Y]
                        d = decompose(first, second)
                        estimates.append(
                            [ds, n, rep, *d[:, :5].mean(0), d[d[:, 4] > 0, 5].mean() if d[:, 4].any() else np.nan]
                        )
                results.extend(estimates)
            frame = pd.DataFrame(
                results,
                columns=["task", "n", "rep", "net", "survival", "conversion", "rest", "both_rate", "both_delta"],
            )
            for n, r in frame.groupby("n"):
                x = r.drop(columns=["task", "n"]).groupby("rep").mean()
                for name in x.columns:
                    rows.append(
                        dict(
                            a=a,
                            b=b,
                            cut=c,
                            n=n,
                            metric=name,
                            mean=x[name].mean(),
                            split_p10=x[name].quantile(0.1),
                            split_p90=x[name].quantile(0.9),
                        )
                    )
    pd.DataFrame(rows).round(6).to_csv(args.out / "sample_sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args())
