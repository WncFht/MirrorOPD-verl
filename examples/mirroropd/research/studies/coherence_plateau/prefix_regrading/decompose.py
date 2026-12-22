# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize saved prefix grades, first by question and then by benchmark."""

import os
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

home = Path(os.environ["OPD_REPLAY_DIR"])
cuts = [2, 4, 7, 8, 12, 16, 20, 24]
paths = ["C7", "S7", "R", "S4", "R512", "S7early", "C7early"]
tables = {}
summary = []
bytask = []
transitions = []
for model in paths:
    src = home / "scores" / f"{model}.csv"
    assert src.exists()
    s = pd.read_csv(src).sort_values(["ds", "q", "ix"]).reset_index(drop=True)
    other = home / "boxes" / src.name
    if other.exists():
        s = s.merge(pd.read_csv(other), on=["ds", "q", "ix"], validate="1:1")
    assert len(s) == 6160 and not s.duplicated(["ds", "q", "ix"]).any()
    print(model, "new terminal disagreements", sum(s.c24 != s.original))
    matrices = {}
    for c in cuts:
        groups = [s.ds, s.q]
        y = s[f"c{c}"]
        strict = (s.length <= c * 1024) & (s.reason == "stop") & (s.original == 1)
        valid = s.length > c * 1024
        end = s.c24
        vals = pd.DataFrame(
            dict(
                raw=y,
                strict=strict,
                unfinished=valid,
                correct_live=y * valid,
                credit_stopped_other=y * (~valid) * (s.reason != "stop"),
                gain=(1 - y) * end,
                loss=y * (1 - end),
                preserved=y * end,
                both_wrong=(1 - y) * (1 - end),
                cost=s.length.clip(upper=c * 1024),
            )
        )
        if "b2" in s:
            vals["no_closed_box_scored"] = (1 - s[f"b{c}"]) * y
            vals["boxed_score"] = s[f"b{c}"] * y
        q = vals.groupby(groups).mean()
        counts = y.groupby(groups).agg(["size", "sum"])
        q["pass4"] = [1 - comb(n - r, 4) / comb(n, 4) for n, r in counts.to_numpy()]
        q["none"] = q.raw == 0
        q["all"] = q.raw == 1
        q["rare"] = (q.raw > 0) & (q.raw < 0.25)
        q["mixed"] = (q.raw >= 0.25) & (q.raw < 0.75)
        q["usually"] = (q.raw >= 0.75) & (q.raw < 1)
        q = q.astype(float) * 100
        q["cost"] /= 100
        matrices[c] = q
        assert np.allclose(q.raw + q.gain - q.loss, 100 * end.groupby(groups).mean())
        assert np.allclose(q.raw, q.strict + q.correct_live + q.credit_stopped_other)
    for c in cuts:
        q = matrices[c]
        d = matrices[24].raw - q.raw
        q["better"] = (d > 1e-7) * 100
        q["lower"] = (d < -1e-7) * 100
        q["flat"] = 100 - q.better - q.lower
        q["gain_from_zero"] = d * (q.raw == 0)
        q["gain_already_solved"] = d * (q.raw > 0)
        vals = q.groupby(level=0).mean()
        for ds, r in vals.iterrows():
            bytask.append(dict(model=model, cap=c, task=ds, **r.to_dict()))
        summary.append(dict(model=model, cap=c, **vals.mean().to_dict()))
        if c in (7, 8, 16):
            for ds, r in q.groupby(level=0):
                b = matrices[24].loc[ds].raw
                a = r.droplevel(0).raw
                transitions.append(
                    dict(
                        model=model,
                        cap=c,
                        task=ds,
                        n=len(a),
                        improved=int(sum(b > a)),
                        degraded=int(sum(b < a)),
                        equal=int(sum(a == b)),
                        newly_solved=int(sum((a == 0) & (b > 0))),
                        lost=int(sum((a > 0) & (b == 0))),
                        zero_then_zero=int(sum((a == 0) & (b == 0))),
                    )
                )
    tables[model] = matrices
pd.DataFrame(summary).round(6).to_csv(home / "summary.csv", index=False)
pd.DataFrame(bytask).round(6).to_csv(home / "tasks.csv", index=False)
pd.DataFrame(transitions).to_csv(home / "transitions.csv", index=False)
result = []
for a, b in [("S7", "C7"), ("S7early", "C7early"), ("C7", "R"), ("S7", "R"), ("S4", "R"), ("R512", "R"), ("S4", "S7")]:
    if a not in tables or b not in tables:
        continue
    for measure in ["raw", "strict", "pass4", "cost", "boxed_score"]:
        if measure not in tables[a][8] or measure not in tables[b][8]:
            continue
        diff = pd.concat([tables[a][c][measure] - tables[b][c][measure] for c in cuts], axis=1)
        assert diff.shape == (630, len(cuts)) and not diff.isna().any().any()
        rng = np.random.default_rng(20261216)
        ctr = []
        samples = []
        for ds, x in diff.groupby(level=0):
            n = len(x)
            ctr.append(x.mean().to_numpy())
            samples.append((rng.multinomial(n, np.full(n, 1 / n), 10000) @ x.to_numpy()) / n)
        mean = np.mean(ctr, 0)
        z = np.mean(samples, 0)
        sd = z.std(0)
        lo, hi = np.quantile(z, [0.025, 0.975], axis=0)
        factor = np.quantile(np.abs((z - mean) / np.maximum(sd, 1e-10)).max(1), 0.95)
        for i, c in enumerate(cuts):
            result.append([a, b, measure, c, mean[i], lo[i], hi[i], mean[i] - sd[i] * factor, mean[i] + sd[i] * factor])
pd.DataFrame(result, columns=["a", "b", "metric", "cap", "delta", "lo", "hi", "sim_lo", "sim_hi"]).round(6).to_csv(
    home / "paired.csv", index=False
)
