# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Connect the training clocks, deadline, repeated draws, continuation and paired validation panels."""

import numpy as np
import pandas as pd
from comparisons import estimate
from curves import arr, avgdata, blocks, inp, ks, lookup, math, out
from process import rows


def survivors():
    a = avgdata("q32")
    a = a[a.model.isin(["C7", "S7", "R"])].copy()
    slot = ["ds", "q", "ix"]
    h = pd.read_csv(inp / "handoff.csv")
    a["alive"] = a.length.gt(8192)
    a["joint"] = a.groupby(slot).alive.transform("min")
    picks = h[slot].drop_duplicates()
    a = a.merge(picks.assign(picked=True), on=slot, how="left", validate="many_to_one")
    a["pick"] = a.picked.notna()
    assert a[a.pick].joint.all()
    a["y"] = a.original * a.reason.eq("stop")
    a["to16"] = a.y * a.length.le(16384) * 100
    a["to24"] = a.y * 100
    a["after16"] = a.to24 - a.to16
    stats = []
    for col in ["alive", "joint", "pick", "resampled", "common"]:
        if col in ("resampled", "common"):
            z = h[h.arm.isin(["C7", "S7"]) & h.solver.isin(["C7", "S7"])].copy()
            if col == "resampled":
                z = z[z.arm == z.solver]
            z["model"] = z.solver
            z["to16"] = z.strict * 100
            fields = ["to16"]
        else:
            z = a[a[col] & a.model.isin(["C7", "S7"])]
            fields = ["to16", "to24", "after16"]
        y = z.groupby(["ds", "q", "model"])[fields].mean().unstack("model")
        for field in fields:
            both = y[field].dropna().copy()
            both["C7-S7"] = both.C7 - both.S7
            for r in rows(col, [g.to_numpy() for _, g in both.groupby(level=0)], list(both)):
                stats.append(dict(scale="equal questions", window=field, questions=len(both), **r))
            if col in ("resampled", "common"):
                continue
            # Probability of success conditional on a live answer in a macro-balanced experiment.
            num = a.pivot(index=slot, columns="model", values=field)[["C7", "S7"]]
            den = a.pivot(index=slot, columns="model", values=col)[["C7", "S7"]].astype(float)
            parts = pd.concat([num * den, den], axis=1).groupby(["ds", "q"]).mean()
            point, _, _, sim = estimate([v.to_numpy() for _, v in parts.groupby(level=0)])
            for i, m in enumerate(["C7", "S7", "C7-S7"]):
                w = np.array([[1, 0], [0, 1], [1, -1]])[i]
                t = (sim[:, :2] / sim[:, 2:]) @ w
                low, u = np.quantile(t, [0.025, 0.975])
                stats.append(
                    dict(
                        scale="slot mass",
                        window=field,
                        questions=len(both),
                        panel=col,
                        metric=m,
                        est=(point[:2] / point[2:]) @ w,
                        lo=low,
                        hi=u,
                    )
                )
    pd.DataFrame(stats).to_csv(out / "survivors.csv", index=False)


def budgets():
    results = []
    for p, models in [
        ("novR", ["J480", "P480", "Jteacher", "Pteacher", "init"]),
        ("sftMi", ["E93-outer-020", "E91-outer-020"]),
        ("baseMi", ["E72-outer-020", "E73-outer-020"]),
        ("q32", ["C7", "S7", "R", "F", "S4r1", "TtoC", "oldF", "eopd-u320", "topd-eta0p1-u480"]),
    ]:
        g = {}
        for task, m, n, f in blocks(p, models):
            if task not in math:
                continue
            length = arr(f, "length", n)
            hit = arr(f, "original", n).astype(int) * (arr(f, "reason", n) == "stop")
            g[task, m] = {
                b: (100 * lookup(n)[(hit * (length <= b * 1024)).sum(1)], np.minimum(length / 1024, b).mean(1))
                for b in [8, 24]
            }
        for m in models:
            for group, ts in (
                [("Contest2", math[1:3])]
                if p == "novR"
                else [("Contest4", math[1:])] + ([("Math5", math)] if p == "q32" else [])
            ):
                for j in [1, 2, 4, 8]:
                    if j == 8 and p != "q32" or j > 1 and group == "Math5":
                        continue
                    parts = []
                    for task in ts:
                        a, b = g[task, m][8], g[task, m][24]
                        x, y = a[0][:, ks.index(3 * j)], b[0][:, ks.index(j)]
                        parts.append(np.column_stack([x, y, x - y, a[1] * 3 * j, b[1] * j]))
                    est, lo, hi, _ = estimate(parts)
                    results.append(
                        dict(
                            panel=p,
                            group=group,
                            model=m,
                            max_tokens_K=j * 24,
                            short_attempts=3 * j,
                            long_attempts=j,
                            short_pass=est[0],
                            long_pass=est[1],
                            gap=est[2],
                            lo=lo[2],
                            hi=hi[2],
                            short_cost_K=est[3],
                            long_cost_K=est[4],
                        )
                    )
    pd.DataFrame(results).to_csv(out / "allocation.csv", index=False)


def cross():
    p = pd.read_csv(out / "panels.csv")
    s = p.query("rule=='strict' and panel=='q32'")
    t = s.query("group=='Math5'").pivot(index="model", columns="cap", values="avg")
    for b in [8, 24]:
        t["p32_" + str(b)] = s.query("group=='Contest4' and cap==@b").set_index("model").p32
    t = t.join(pd.read_csv(out / "ood.csv").set_index("model").iloc[:, :4])
    target = [8, 24, "p32_24", "ood3"]
    for k in target:
        t["d_" + str(k)] = t[k] - t.loc["R", k]
    t.to_csv(out / "screen.csv")
    methods = [
        "C7",
        "S7",
        "F",
        "S4",
        "EMA",
        "rkl-ema-tau0p15-u160",
        "full-tv-u160",
        "topq-rescue-u160",
        "topd-eta0p1-u160",
        "p0a-local-bc-u160",
        "p0b-warmup-u160",
        "fkl-to-rkl-sw80-u160",
        "fkl-rstm-wu-u160",
        "R5-u160",
        "R10-u160",
        "R20-u160",
        "F5-u160",
        "F10",
        "F100",
        "rkl-lr3e-6-u160-u160",
        "fkl-lr3e-6-u160-u160",
        "rkl-lr2e6-u160-v2-u160",
        "muon-m80",
        "muon-m95",
    ]
    parts = []
    for panel in ["q32", "ood"]:
        a = avgdata(panel)
        a = a[a.model.isin([*methods, "R"])].copy()
        a["hit"] = a.reason.eq("stop") * a.original
        a["early"] = a.hit * a.length.le(8192)
        y = a.groupby(["ds", "q", "model"])[["hit", "early"]].mean().unstack("model")
        for ds, v in y.groupby(level=0):

            def diff(x):
                return (x[methods].subtract(x.R, axis=0) * 100).to_numpy()

            empty = np.zeros((len(v), len(methods)))
            if panel == "q32":
                coverage = diff((v.hit > 0).astype(float)) / 4 if ds != "MATH-500" else empty
                pieces = [diff(v.early) / 5, diff(v.hit) / 5, coverage, empty]
            else:
                pieces = [empty] * 3 + [diff(v.hit) / 3]
            parts.append(np.column_stack(pieces) * 8)
    c, low, h, sim = estimate(parts)
    assert np.allclose(c, t.loc[methods, ["d_" + str(k) for k in target]].values.T.flatten())
    se = sim.std(axis=0)
    half = se * np.quantile((np.abs(sim - c) / np.maximum(se, 1e-8)).max(axis=1), 0.95)
    screen = pd.DataFrame(
        [
            dict(
                model=m, metric=k, delta=c[i], lo=low[i], hi=h[i], family_low=c[i] - half[i], family_high=c[i] + half[i]
            )
            for i, (k, m) in enumerate((k, m) for k in target for m in methods)
        ]
    )
    screen.to_csv(out / "simultaneous.csv", index=False)
    z = pd.read_csv(inp / "training.csv")
    z["model"] = ["qwen4bi-" + v.loss + "-full-b256-r16-u" + str(v.u).zfill(3) for v in z.itertuples()]
    g = p.query("panel=='qwen3' and group=='Math3' and rule=='strict' and cap in [8,24]")
    for b in [8, 24]:
        f = g[g.cap == b].set_index("model")[["avg", "p4", "stop", "wrong", "tokens"]]
        z = z.join(f.add_suffix(str(b)), on="model")
    assert z.avg8.notna().sum() == 120
    z["late"] = z.avg24 - z.avg8
    z["window"] = np.ceil(z.u / 160).astype(int) * 160
    z.to_csv(out / "clocks.csv", index=False)
    z[z.u > 0].groupby(["loss", "window"]).mean(numeric_only=True).to_csv(out / "windows.csv")


if __name__ == "__main__":
    survivors()
    budgets()
    cross()
