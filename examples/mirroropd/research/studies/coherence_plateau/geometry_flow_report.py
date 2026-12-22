# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Layerwise transfer, exact leave-one-bin directions and same-norm finite effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def intervals(x, w):
    delta = x.mean(0)
    boot = w @ x
    se = boot.std(0)
    mult = np.quantile((np.abs(boot - delta) / np.maximum(1e-14, se)).max(1), 0.95)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return np.column_stack((delta, lo, hi, delta - mult * se, delta + mult * se))


def analyze(path):
    tag = path.name.removesuffix("-flow.npz")
    with np.load(path) as f:
        gram = f["gram"]
        dots = f["dot"]
        names = f["groups"].tolist()
        n = int(f["source"])
        counts = f["counts"]
        objective = str(f["objective"])
    m = len(names)
    assert gram.shape == (28, m, m) and dots.shape == (len(counts) - n, m, 28, m)
    omit = pd.read_csv(path.with_name(tag + "-omissions.csv"))
    finite = pd.read_csv(path.with_name(tag + "-finite.csv"))
    base = finite[(finite.rel == 2e-6) & (finite.rule == "all")].sort_values("q")
    assert len(base) == len(dots)
    g = gram.sum(0)
    norm = g.sum() ** 0.5
    np.testing.assert_allclose(norm, base.grad_norm.iloc[0], rtol=1e-4)
    radius = base.norm.iloc[0] * 2e-6
    d = dots.sum((1, 2))
    full = d.sum(1) / norm
    masks = 1 - np.eye(len(names))
    norms = ((masks @ g * masks).sum(1)) ** 0.5
    analytic = (d @ masks.T / norms - full[:, None]) * radius
    w = np.random.default_rng(20261216).multinomial(len(dots), np.ones(len(dots)) / len(dots), 10000) / len(dots)
    rows = []
    sims = []
    for target in "RF":
        v = omit.pivot(index="q", columns="omit", values=target + "_gain").loc[:, names]
        obs = v.to_numpy() - base[target + "_gain"].to_numpy()[:, None]
        if target == objective:
            sims.append(
                dict(
                    model=tag,
                    linear=radius * full.mean(),
                    observed=base[target + "_gain"].mean(),
                    linear_finite_corr=np.corrcoef(full, base[target + "_gain"])[0, 1],
                    sensitivity_corr=np.corrcoef(analytic.ravel(), obs.ravel())[0, 1],
                )
            )
        for kind, arr in [("finite", obs), ("linear", analytic)]:
            if kind == "linear" and target != objective:
                continue
            for j, (mu, lo, hi, lcb, ucb) in enumerate(intervals(arr, w)):
                rows.append(
                    dict(
                        model=tag,
                        objective=objective,
                        target=target,
                        mode=kind,
                        omit=names[j],
                        n_questions=len(dots),
                        positions=counts[:n, j].sum(),
                        target_positions=counts[n:, j].sum(),
                        fraction=counts[:n, j].sum() / counts[:n].sum(),
                        norm_share=(g[j, j] ** 0.5) / norm,
                        direction_cosine=(g.sum() - g[j].sum()) / norms[j] / norm,
                        delta=mu,
                        lo=lo,
                        hi=hi,
                        sim_lo=lcb,
                        sim_hi=ucb,
                        baseline=base[target + "_gain"].mean() if kind == "finite" else radius * full.mean(),
                        better=np.mean(arr[:, j] > 0),
                    )
                )
    layer = []
    for component in list(range(28)) + ["all"]:
        dot = dots.sum(2) if component == "all" else dots[:, :, component, :]
        ks = g if component == "all" else gram[component]
        for j, s in enumerate(names):
            for i, t in enumerate(names + ["all"]):
                x = dot[:, i, j] if t != "all" else dot[:, :, j].sum(1)
                layer.append(
                    dict(
                        model=tag,
                        objective=objective,
                        layer=component,
                        source=s,
                        target=t,
                        inner=x.mean(),
                        contribution=(radius / norm) * x.mean(),
                        positive=(x > 0).mean(),
                        negative=(x < 0).mean(),
                        source_norm=ks[j, j] ** 0.5,
                        source_to_full=ks[j].sum(),
                        source_total_norm=ks.sum() ** 0.5,
                    )
                )
    return rows, layer, sims


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    opt = p.parse_args()
    records = [analyze(path) for path in sorted(opt.folder.glob("*-flow.npz"))]
    assert records
    for i, file in enumerate(["omit_effects", "layer_flow", "flow_check"]):
        df = pd.DataFrame([v for rec in records for v in rec[i]])
        df.to_csv(opt.folder / (file + ".csv"), index=False)
        print(file, len(df))
