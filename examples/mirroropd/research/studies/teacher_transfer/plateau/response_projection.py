# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Use products between distinct draws to measure accuracy movement in the teacher's direction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from outcome_response import estimate, weights


def product(x, y):
    n = x.shape[1]
    return (x.sum(1) * y.sum(1) - (x * y).sum(1)) / (n * (n - 1))


def measure(w, b, t, s, desc):
    g = t - b
    h = s - b
    assert np.allclose(product(g - h, g - h), product(g, g) + product(h, h) - 2 * product(g, h))
    m = w @ np.stack([g.mean(1), h.mean(1), product(g, g), product(h, h), product(g, h), product(g - h, g - h)], axis=1)
    row = dict(**desc)
    for i, label in enumerate(["teacher_gap", "student_gain", "initial_mse", "movement_mse", "inner", "residual_mse"]):
        estimate(row, label, m[:, i])
    if np.all(m[:, 2] > 0):
        estimate(row, "projected_pct", m[:, 4] / m[:, 2])
        estimate(row, "mse_reduction_pct", 1 - m[:, 5] / m[:, 2])
    return row


def project(src, out):
    old = pd.read_csv(src / "r1-trials.csv")
    old["pair"] = "fixed"
    pairs = pd.read_csv(src / "r1-refs.csv").set_index("name").teacher.to_dict()
    new = pd.read_csv(src / "online-trials.csv").query('task!="DAPO-heldout"')
    rows = []
    for cohort, d in pd.concat([old, new]).groupby("pair"):
        assert d.groupby(["q", "ix"]).seed.nunique().eq(1).all()
        assert d.groupby(["q", "model"]).seed.nunique().eq(4).all()
        for metric in ["raw", "strict", "strict8"]:
            d = d.copy()
            d["score"] = (
                d.hit
                if metric == "raw"
                else d.hit * d.stop.eq("stop") * d.length.le(8192 if metric == "strict8" else 31744)
            )
            mat = d.pivot(index=["task", "q", "ix"], columns="model", values="score").sort_index()
            assert mat.shape[0] == 2520 and mat.notna().all().all()
            w = weights(mat.index.get_level_values(0).values[::4])
            models = {k: mat[k].values.reshape(-1, 4).astype(float) for k in mat}
            base = models["r1" if cohort == "fixed" else "S0"]
            cases = pairs if cohort == "fixed" else {key: key.split("-")[0] for key in models if "-" in key}
            for name, teacher in cases.items():
                rows.append(
                    measure(
                        w,
                        base,
                        models[teacher],
                        models[name],
                        dict(pair=cohort, outcome=metric, teacher=teacher, model=name),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(out / "projection.csv", index=False, float_format="%.10g")
    print(
        table.query("outcome=='raw'")
        .round(2)
        .to_string(
            index=False,
            columns=[
                "pair",
                "teacher",
                "model",
                "teacher_gap",
                "student_gain",
                "initial_mse",
                "residual_mse",
                "projected_pct",
                "projected_pct_lo",
                "projected_pct_hi",
                "mse_reduction_pct",
                "mse_reduction_pct_lo",
                "mse_reduction_pct_hi",
            ],
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--inputs", type=Path, default=Path("inputs"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    project(args.inputs, args.out)
