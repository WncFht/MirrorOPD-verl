# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate local preferences, actual later policy shifts and original continuation quality."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .branches import ALL, FOLLOW, SMALL_SETS
from .outcomes import SMALL, draw_matrix


def paired_differences(df, vals, columns):
    # Both candidates have the very same prompt and token history.
    def side(action):
        return (
            df[["ctx", action]]
            .rename(columns={action: "token"})
            .merge(vals, how="left", on=["ctx", "token"], validate="many_to_one", sort=False)
        )

    x, y = side("x"), side("y")
    keep = (df.ctx >= 0).to_numpy()
    if not np.isfinite(x.loc[keep, columns].to_numpy()).all() or not np.isfinite(y.loc[keep, columns].to_numpy()).all():
        raise ValueError("Missing logits")
    d = x[columns].to_numpy() - y[columns].to_numpy()
    d[~keep, :] = 0
    for k in ("rkl", "fkl", "h", "ht"):
        np.testing.assert_allclose(x[k], y[k], atol=1e-6)
    return d, x


def question_arrays(root, key, small, excluded=frozenset()):
    df = pd.read_parquet(root / f"{key}.pairs.parquet")
    if excluded:
        df = df[~df.prompt.isin(excluded)].copy()
    if small:
        df = df[df.task.isin(SMALL)].copy()
    if small and key not in SMALL_SETS:
        # Use the first 16 generations for AMC23/AIME24 in common-panel comparisons.
        df = df[df.j < 16].copy()
    df = df.reset_index(drop=True)
    vals = pd.read_parquet(root / f"{key}.values.parquet")
    columns = ["logp", "logq", "ratio", "rkl_u", "fkl_u", *[f"shift_{v}" for v in FOLLOW.get(key, [])]]
    d, s = paired_differences(df, vals, columns)
    out = {"covered": (df.ctx >= 0).astype(float), "early": df.pos.between(0, 7).astype(float)}
    for outcome in ["strict", "score", "by8", "stop"]:
        y = df[outcome].values / 2
        out[f"oracle/{outcome}"] = np.abs(y)
        for ci, col in enumerate(columns):
            z = d[:, ci]
            out[f"{col}/{outcome}"] = np.sign(z) * y
            if outcome == "strict":
                out[f"{col}/linear"] = z * y
                out[f"{col}/smooth"] = np.tanh(z / 2) * y
                out[f"{col}/first8"] = np.sign(z) * y * df.pos.between(0, 7)
                out[f"{col}/lowkl"] = np.sign(z) * y * (s.rkl < 0.1)
                out[f"{col}/agree"] = np.sign(z) * np.sign(d[:, 2])
                out[f"{col}/r_align"] = np.sign(z) * np.sign(d[:, 3])
                out[f"{col}/f_align"] = np.sign(z) * np.sign(d[:, 4])
    return pd.DataFrame(out).groupby([df.task, df.prompt]).mean()


def population(table):
    groups = table.index.get_level_values("task")
    w = draw_matrix(groups)
    point = table.groupby("task").mean().mean(axis=0)
    sims = w @ table.to_numpy()
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(measure=table.columns, mean=point.to_numpy(), lo=lo, hi=hi))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--exclude", type=Path, help="CSV with test_prompt hashes to omit")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    excluded = frozenset(pd.read_csv(args.exclude).test_prompt.astype(str)) if args.exclude else frozenset()
    panels = []
    details = {}
    for key in args.keys:
        for small in [True] if key in SMALL_SETS else [False, True]:
            table = question_arrays(args.root, key, small, excluded)
            panel = "math3" if small else "math5"
            details[(panel, key)] = table
            panels.append(population(table).assign(key=key, panel=panel))
    merged = pd.concat(details, names=["panel", "key"])
    merged.to_parquet(args.out / "questions.parquet")
    merged.groupby(["panel", "key", "task"]).mean().to_csv(args.out / "tasks.csv")
    pd.concat(panels, ignore_index=True).to_csv(args.out / "gains.csv", index=False)


if __name__ == "__main__":
    main()
