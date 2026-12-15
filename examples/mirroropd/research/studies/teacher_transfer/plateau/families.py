# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recalculate fixed-state transfer using cross-domain, leave-family-out tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from examples.mirroropd import paths

EXPERIMENTS = paths.MIRROROPD_ROOT / "docs/experiments"
DIAG = EXPERIMENTS / "teacher-transfer/fixed-state-results/figures/absorption-diagnostics"
BASE = EXPERIMENTS / "learning-signal/loss-gradient/data/rootcause-and-solutions/realizable-81arm-and-42pairs"


def validate():
    traj = pd.read_csv(DIAG / "metrics.csv")
    clean = pd.read_csv(BASE / "repo_clean_47_conditions.csv")
    if not (len(clean) == 47 and clean.run_id.is_unique and set(traj.run_id) == set(clean.run_id)):
        raise ValueError("Mismatched input conditions")
    np.testing.assert_allclose(np.log10(traj.held_initial / traj.held_rkl), traj.held_absorption, atol=1e-10)
    np.testing.assert_allclose(np.log10(traj.train_initial / traj.train_rkl), traj.train_absorption, atol=1e-10)
    final = traj[traj.step == traj.budget].copy()
    for panel, g in final.groupby("panel"):
        tab = g.set_index("run_id").reindex(clean.run_id)
        np.testing.assert_allclose(100 * (1 - tab.held_rkl / tab.held_initial), clean[panel], atol=1e-8)
        np.testing.assert_allclose(100 * (1 - tab.train_rkl / tab.train_initial), clean["Training scored"], atol=1e-8)
    traj["family"] = traj.student.map(lambda x: "R1" if x in {"r1", "r7"} else x.split("-")[0])
    return traj


def features(traj, early=64):
    d = traj[(traj.budget == 320)].set_index(["step", "panel", "run_id"]).sort_index()
    out = d.loc[320, "All held-out"].copy()
    out["initial"] = np.log10(out.held_initial)
    out["train"] = d.loc[early, "All held-out"].train_absorption
    for p in ("Math", "Code", "IF", "All held-out"):
        k = p if p != "All held-out" else "average"
        out[k + "_early"] = d.loc[early, p].held_absorption
        out[k + "_base"] = np.log10(d.loc[early, p].held_initial)
        out[k + "_final"] = d.loc[320, p].held_absorption
        out[k + "_late"] = out[k + "_final"] - out[k + "_early"]
    return out


def leaveout(f, inputs, target, group="family"):
    X = np.column_stack((np.ones(len(f)), f[inputs].to_numpy(float)))
    y = f[target].to_numpy()
    pred = np.full(len(y), np.nan)
    for held in f[group].unique():
        test = (f[group] == held).to_numpy()
        coefs = np.linalg.lstsq(X[~test], y[~test], rcond=None)[0]
        pred[test] = X[test] @ coefs
    if not np.isfinite(pred).all():
        raise ValueError("Singular prediction")
    return pred


def compare(f, early):
    base = ["same_size", "initial"]
    result = []
    for t in ["average", "Math", "Code", "IF"]:
        target = f"{t}_late"
        # The Math-only predictor never reads the target trajectory in Code or IF.
        for label, inputs in [
            ("constant", []),
            ("initial", ["initial"]),
            ("metadata", base),
            ("train", base + ["train"]),
            ("math", base + ["Math_early"]),
            ("same_panel", base + [f"{t}_early"]),
            ("train_math", base + ["train", "Math_early"]),
        ]:
            y = f[target].to_numpy()
            pred = leaveout(f, inputs, target)
            errors = (y - pred) ** 2
            result.append(
                dict(
                    early=early,
                    test=t,
                    model=label,
                    n=len(y),
                    rmse=np.sqrt(errors.mean()),
                    by_family_rmse=np.sqrt(pd.Series(errors).groupby(f.family.to_numpy()).mean().mean()),
                    mae=np.mean(abs(y - pred)),
                    r=spearmanr(pred, y).statistic,
                    **{f"rmse_{k}": np.sqrt(errors[f.family.to_numpy() == k].mean()) for k in f.family.unique()},
                )
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    traj = validate()
    table = features(traj)
    if len(table) != 41:
        raise ValueError(len(table))
    table.to_csv(args.out / "fixed.csv")
    pd.DataFrame([r for early in (16, 32, 64) for r in compare(features(traj, early), early)]).to_csv(
        args.out / "by_family.csv", index=False
    )
    g = table.assign(held_drop=1 - 10 ** (-table.held_absorption), train_drop=1 - 10 ** (-table.train_absorption))
    g["gap_pp"] = 100 * (g.train_drop - g.held_drop)
    g.groupby(["same_size", "added_stage"]).agg(
        n=("held_drop", "size"), held=("held_drop", "median"), train=("train_drop", "median"), gap=("gap_pp", "median")
    ).to_csv(args.out / "stages.csv")


if __name__ == "__main__":
    main()
