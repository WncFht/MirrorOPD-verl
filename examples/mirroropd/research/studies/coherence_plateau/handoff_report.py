# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Factorial contrasts for a common set of live prefixes. Resampling unit is a question."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["ds", "q", "ix"]
CONTRASTS = {
    "source_S7-C7": {("S7", "*"): 1, ("C7", "*"): -1},
    "source_C7-R": {("C7", "*"): 1, ("R", "*"): -1},
    "solver_S7-C7": {("*", "S7"): 1, ("*", "C7"): -1},
    "solver_C7-R": {("*", "C7"): 1, ("*", "R"): -1},
    "source_S7-C7_on_teacher": {("S7", "T"): 1, ("C7", "T"): -1},
    "solver_S7-C7_after_R": {("R", "S7"): 1, ("R", "C7"): -1},
    "diagonal_bonus": {("S7", "S7"): 0.5, ("C7", "C7"): 0.5, ("S7", "C7"): -0.5, ("C7", "S7"): -0.5},
    "S7_to_R_vs_S7": {("S7", "R"): 1, ("S7", "S7"): -1},
    "C7_to_R_vs_C7": {("C7", "R"): 1, ("C7", "C7"): -1},
}
for source in ("C7", "S7", "R"):
    for solver in ("C7", "S7", "R", "T"):
        CONTRASTS[f"{source}_vs_fresh_by_{solver}"] = {(source, solver): 1, ("fresh", solver): -1}


def contrast_matrix(labels):
    coeff = []
    for rules in CONTRASTS.values():
        row = np.zeros(len(labels))
        for (source, solver), w in rules.items():
            select = [
                i
                for i, (a, b) in enumerate(labels)
                if (a == source or source == "*" and a != "fresh") and (b == solver or solver == "*" and b != "T")
            ]
            assert select
            row[select] += w / len(select)
        assert abs(row.sum()) < 1e-10
        coeff.append(row)
    return np.stack(coeff).T


def report(args):
    root = args.out
    data = pd.read_csv(root / "scores.csv")
    assert not data.duplicated(KEYS + ["arm", "solver"]).any()
    assert data.groupby(KEYS).size().eq(16).all()
    assert data.groupby(KEYS + ["arm"]).pre.nunique().max() == 1
    data["gain"] = data.score * (1 - data.pre)
    data["loss"] = data.pre * (1 - data.score)
    data["stop"] = data.reason.eq("stop").astype(int)
    data["cost"] = data.extra_tokens + data.groupby(KEYS).prefix_tokens.transform("max")
    data["length"] = data.reason.eq("length").astype(int)
    data["repeat"] = data.reason.eq("repetition").astype(int)
    assert (data.stop + data.length + data.repeat).eq(1).all()
    fields = ["pre", "score", "strict", "gain", "loss", "stop", "length", "repeat", "cost", "extra_tokens"]
    data[fields[:-2]] = data[fields[:-2]] * 100
    rows = []
    effects = []
    for panel, df in [("joint", data), ("no_initial_success", data[data.groupby(KEYS).pre.transform("max") == 0])]:
        per_q = df.groupby(["ds", "q", "arm", "solver"])[fields].mean()
        summary = per_q.groupby(["ds", "arm", "solver"]).mean()
        for name, s in [
            ("macro", summary.groupby(["arm", "solver"]).mean()),
            ("pooled_questions", per_q.groupby(["arm", "solver"]).mean()),
        ]:
            for (a, b), r in s.iterrows():
                rows.append(dict(panel=panel, task=name, arm=a, solver=b, questions=df.q.nunique(), **r.to_dict()))
        for (ds, a, b), r in summary.iterrows():
            rows.append(
                dict(panel=panel, task=ds, arm=a, solver=b, questions=df.loc[df.ds == ds, "q"].nunique(), **r.to_dict())
            )
        for metric in ["score", "strict", "stop", "extra_tokens"]:
            rng = np.random.default_rng(20261216)
            x = per_q[metric].unstack(["arm", "solver"])
            assert not x.isna().any().any() and len(x.columns) == 16
            coef = contrast_matrix(x.columns)
            boot = []
            means = []
            for _, task in x.groupby(level=0):
                n = len(task)
                y = task.to_numpy() @ coef
                boot.append(rng.multinomial(n, np.full(n, 1 / n), 10000) @ y / n)
                means.append(y.mean(0))
            center = np.mean(means, 0)
            draws = np.mean(boot, 0)
            lo, hi = np.quantile(draws, [0.025, 0.975], 0)
            se = draws.std(0)
            mult = np.quantile((np.abs(draws - center) / np.maximum(se, 1e-10)).max(1), 0.95)
            for i, name in enumerate(CONTRASTS):
                effects.append(
                    [panel, metric, name, center[i], lo[i], hi[i], center[i] - mult * se[i], center[i] + mult * se[i]]
                )
    pd.DataFrame(rows).round(6).to_csv(root / "summary.csv", index=False)
    pd.DataFrame(effects, columns=["panel", "metric", "contrast", "delta", "lo", "hi", "sim_lo", "sim_hi"]).round(
        6
    ).to_csv(root / "contrasts.csv", index=False)
    print(len(data), "completed branches on", data.q.nunique(), "questions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args())
