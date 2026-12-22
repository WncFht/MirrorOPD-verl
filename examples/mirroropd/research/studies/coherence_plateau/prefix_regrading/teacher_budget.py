# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair historical rollout sources on identical math prompts and regraded prefixes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matched_budget import compare, stats
from pass_by_task import SIZES, curves, read_rows

CAPS = [2, 4, 7, 8, 12, 16, 20, 24]
MODELS = {
    "T80": "teacher-rollout-fkl-current-fkl-u160-20261213-teacher/evals/u80/all",
    "TT160": "TtoT",
    "TC160": "TtoC",
    **{f"TC{k}": f"fkl-teacher80-current480-20261214/evals/u{k}/all" for k in [240, 320, 400, 480]},
    "C80": "full-fkl-u80",
    "C160": "oldF",
    "C240": "full-fkl-u240",
    "C320": "full-fkl-u320",
    "S7": "S7",
    "C7": "C7",
    "R": "R",
    "S7early": "S7early",
    "C7early": "C7early",
    "R512": "R512",
}
PAIRS = [
    ("TC160", "TT160"),
    ("TC160", "C160"),
    ("TC160", "C80"),
    ("TT160", "T80"),
    ("TC240", "C240"),
    ("TC320", "C320"),
    ("TC480", "TC160"),
    ("S7", "C7"),
    ("C7", "R"),
    ("S7early", "C7early"),
    ("R512", "R"),
]


def panel(df):
    out = []
    for task, (n, m) in SIZES.items():
        x = df[df.ds == task]
        assert len(x) == n * m and x.q.nunique() == n and np.array_equal(x.ix, np.tile(np.arange(m), n))
        score = x[[f"c{c}" for c in CAPS]].to_numpy().reshape(n, m, -1)
        passed = curves(score.sum(1), m)
        for i, c in enumerate(CAPS):
            done = x.reason.eq("stop") & x.length.le(c * 1024)
            measures = pd.DataFrame(
                dict(
                    strict=100 * done * x.original,
                    done=100 * done,
                    live=100 * x.length.gt(c * 1024),
                    repeat=100 * (x.reason.eq("repetition") & x.length.le(c * 1024)),
                    tokens=x.length.clip(upper=c * 1024),
                )
            )
            y = measures.groupby(x.q).mean()
            y["prefix"] = passed[:, i, 0]
            y["pass4"] = passed[:, i, 3]
            y["coverage"] = passed[:, i, -1]
            out.append(y.assign(ds=task, cap=c).reset_index())
    return pd.concat(out).set_index(["ds", "q", "cap"]).sort_index()


def interval(values, weights):
    blocks = [values.loc[task].to_numpy() for task in SIZES]
    estimates = sum(w @ v for w, v in zip(weights, blocks, strict=True)) / len(blocks)
    mu = np.mean([v.mean(0) for v in blocks], axis=0)
    sd = np.maximum(estimates.std(0), 1e-10)
    lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0)
    factor = np.quantile(np.abs((estimates - mu) / sd).max(1), 0.95)
    return zip(values.columns, mu, lo, hi, mu - factor * sd, mu + factor * sd, strict=True)


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    idx = pd.read_csv(root / "sources.csv").set_index("key")
    frames = {}
    panels = {}
    keys = ["ds", "q", "ix"]
    for label, key in MODELS.items():
        x = pd.read_csv(root / "scores" / f"{key}.csv").sort_values(keys).reset_index(drop=True)
        raw = read_rows(idx.loc[key]).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(raw, x[raw.columns], check_dtype=False)
        assert x.c24.equals(x.original.astype(x.c24.dtype))
        if frames:
            pd.testing.assert_frame_equal(x[keys], frames["T80"][keys])
        frames[label] = x
        panels[label] = panel(x)
    idx.loc[list(MODELS.values())].assign(label=list(MODELS)).to_csv(out / "models.csv")
    tasks = pd.concat(panels, names=["model"]).groupby(level=["model", "ds", "cap"]).mean()
    tasks.to_csv(out / "tasks.csv", float_format="%.6f")
    tasks.groupby(level=["model", "cap"]).mean().drop(columns="coverage").to_csv(
        out / "summary.csv", float_format="%.6f"
    )
    rng = np.random.default_rng(20261216)
    weights = [rng.multinomial(n, np.ones(n) / n, 10000) / n for n, _ in SIZES.values()]
    bands = []
    parts = []
    for a, b in PAIRS:
        diff = panels[a] - panels[b]
        for metric in ("prefix", "strict", "pass4", "tokens", "done", "repeat"):
            for c, *v in interval(diff[metric].unstack("cap"), weights):
                bands.append([a, b, metric, c, *v])
        for lo, hi in [(2, 12), (4, 12), (8, 24), (12, 24)]:
            u, v = frames[a], frames[b]
            res = compare(stats(u, lo, hi), stats(v, lo, hi))
            for label, df in [(a, u), (b, v)]:
                delta = df[f"c{hi}"] - df[f"c{lo}"]
                for kind, sign in [("gain", 1), ("loss", -1)]:
                    res[f"{label}_{kind}"] = 100 * delta.eq(sign).groupby([df.ds, df.q]).mean()
            assert np.allclose(res.gap, res[f"{a}_gain"] - res[f"{a}_loss"] - res[f"{b}_gain"] + res[f"{b}_loss"])
            for metric, *vals in interval(res, weights):
                parts.append([a, b, lo, hi, metric, *vals[:3]])
    pd.DataFrame(bands, columns=["a", "b", "metric", "cap", "diff", "lo", "hi", "sim_lo", "sim_hi"]).to_csv(
        out / "paired.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(parts, columns=["a", "b", "start", "end", "metric", "mean", "lo", "hi"]).to_csv(
        out / "increments.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
