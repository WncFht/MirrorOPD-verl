# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate exposure to extra decoding, within-question yield and composition of survivors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pass_by_task import SIZES

PAIRS = [
    ("S7", "C7"),
    ("C7", "R"),
    ("S7", "R"),
    ("S4", "R"),
    ("R512", "R"),
    ("S7early", "C7early"),
    ("S7", "S7early"),
    ("C7", "C7early"),
]


def stats(df, c, b):
    live = df.length.gt(c * 1024).astype(float)
    net = df[f"c{b}"] - df[f"c{c}"]
    extra = df.length.clip(upper=b * 1024) - df.length.clip(upper=c * 1024)
    assert np.allclose(net, live * net)
    grouped = pd.DataFrame(dict(w=live, m=net, cost=extra)).groupby([df.ds, df.q]).mean()
    grouped["yield"] = grouped.m / grouped.w.replace(0, np.nan)
    return grouped


def compare(x, y):
    assert x.index.equals(y.index)
    joint = (x.w > 0) & (y.w > 0)
    gap = x.m - y.m
    yi = x["yield"].fillna(0)
    yj = y["yield"].fillna(0)
    exposure = ((x.w - y.w) * (yi + yj) / 2).where(joint, 0)
    quality = ((x.w + y.w) * (yi - yj) / 2).where(joint, 0)
    only = gap.where(~joint, 0)
    assert np.allclose(exposure + quality + only, gap)
    return pd.DataFrame(
        dict(
            gap=gap * 100,
            exposure=exposure * 100,
            quality=quality * 100,
            unpaired=only * 100,
            joint=joint.astype(float) * 100,
            extra_tokens=x.cost - y.cost,
        )
    )


def main(args):
    keys = {k for pair in PAIRS for k in pair}
    records = {k: pd.read_csv(args.scores / f"{k}.csv") for k in keys}
    rng = np.random.default_rng(20261216)
    weights = {ds: rng.multinomial(n, np.full(n, 1 / n), 10000) / n for ds, (n, _) in SIZES.items()}
    result = []
    per_task = []
    for c, b in [(4, 8), (8, 12), (8, 16), (8, 24), (12, 24), (16, 24)]:
        levels = {k: stats(v, c, b) for k, v in records.items()}
        for a, t in PAIRS:
            d = compare(levels[a], levels[t])
            for ds, z in d.groupby(level=0):
                per_task.append(dict(start=c, end=b, a=a, b=t, task=ds, **z.mean().to_dict()))
            for name, tasks in [("Math5", list(SIZES)), ("four", list(SIZES)[1:])]:
                draws = np.mean([weights[ds] @ d.loc[ds].to_numpy() for ds in tasks], axis=0)
                mu = np.mean([d.loc[ds].mean().to_numpy() for ds in tasks], axis=0)
                lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
                for j, column in enumerate(d.columns):
                    result.append([c, b, a, t, name, column, mu[j], lo[j], hi[j]])
    pd.DataFrame(result, columns=["start", "end", "a", "b", "panel", "metric", "value", "lo", "hi"]).round(6).to_csv(
        args.out / "matched.csv", index=False
    )
    pd.DataFrame(per_task).round(6).to_csv(args.out / "matched_tasks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
