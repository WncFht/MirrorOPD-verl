# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Decompose forced sequence differences into content and stopping on same-question pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR = [("S7", "C7"), ("S4", "S7"), ("C7", "R"), ("R512", "R"), ("S7", "R"), ("T", "R")]
FIELDS = [
    "terminal_prob",
    "end_logp",
    "end_log_odds",
    "body_logp",
    "survival",
    "exposure",
    "exposure_early",
    "survival_early",
    "hazard_last128",
    "max_before",
    "first4k_body",
    "rest_body",
    "continuation",
    "stop_total",
    "full",
    "body_per_k",
    "terminal_gt_half",
    "end_abs_teacher",
    "survival_abs_teacher",
]


def summarize(df, metric, name, panel):
    rng = np.random.default_rng(20261216)
    data = df[metric]
    sims = []
    for _, sub in data.groupby(level="ds"):
        n = len(sub)
        sims.append(rng.multinomial(n, np.full(n, 1 / n), 10000) @ sub.to_numpy() / n)
    mu = data.groupby(level="ds").mean().mean()
    lo, hi = np.quantile(np.mean(sims, 0), [0.025, 0.975], axis=0)
    return [
        dict(name=name, panel=panel, metric=k, value=mu[k], lo=lo[i], hi=hi[i], questions=len(data))
        for i, k in enumerate(metric)
    ]


def run(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    scores = {}
    for model in meta["models"]:
        df = pd.read_csv(folder / f"{model}.csv").set_index(["ds", "q", "arm", "ix"]).sort_index()
        assert len(df) == meta["records"] and df.sha256.eq(meta["sha256"]).all()
        assert df.model.eq(model).all() and df.index.is_unique
        assert df.groupby(level="q").size().eq(2).all()
        assert df.terminal_prob.between(0, 1).all()
        np.testing.assert_allclose(df.first4k_body + df.rest_body, df.body_logp)
        df["continuation"] = df.survival - df.survival_early
        df["stop_total"] = df.end_logp + df.survival
        df["full"] = df.body_logp + df.stop_total
        df["body_per_k"] = 1000 * df.body_logp / (df.length - 1)
        df["terminal_gt_half"] = (df.terminal_prob >= 0.5).astype(float)
        scores[model] = df
    t = scores["T"]
    for df in scores.values():
        assert df.index.equals(t.index) and df.length.equals(t.length)
        df["end_abs_teacher"] = (df.terminal_prob - t.terminal_prob).abs()
        df["survival_abs_teacher"] = (df.survival - t.survival).abs()
    output = []
    groups = [(k, d[FIELDS]) for k, d in scores.items()]
    groups.extend((a + "-" + b, scores[a][FIELDS] - scores[b][FIELDS]) for a, b in PAIR)
    for label, data in groups:
        data = data.droplevel("ix")
        first = data.xs("short", level="arm")
        last = data.xs("long", level="arm")
        assert first.index.equals(last.index)
        for panel, frame in [
            ("short", first),
            ("long", last),
            ("long-short", last - first),
            ("mean", (first + last) / 2),
        ]:
            output.extend(summarize(frame, FIELDS, label, panel))
    pd.DataFrame(output).to_csv(folder / "comparisons.csv", index=False)
    t.groupby(level=["ds", "arm"]).length.agg(["min", "max", "mean", "count"]).to_csv(folder / "composition.csv")
    print(meta["records"], "records,", len(scores), "models checked.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    run(p.parse_args().folder)
