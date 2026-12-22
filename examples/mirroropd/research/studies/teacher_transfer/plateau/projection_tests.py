# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the KL frontier, the oracle comparison and within-question moment tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from projection_logits import fit
from scipy.special import log_softmax


def check():
    rng = np.random.default_rng(20261216)
    p, t, q = rng.dirichlet(np.ones(11), size=(3, 200))
    y = rng.integers(0, 2, size=(200, 11))
    alpha = rng.uniform(0.3, 3.5, size=(200, 1))

    def d(a, b):
        return (a * (np.log(a) - np.log(b))).sum(1)

    optimum = log_softmax(np.log(p) + alpha * y, axis=1)
    opt = np.exp(optimum)
    diff = ((opt - t) * y).sum(1)
    error = abs(alpha[:, 0] * diff - (d(opt, p) - d(t, p) + d(t, opt)))
    assert error.max() < 1e-10
    init = np.log(p)
    after = log_softmax(alpha * init, axis=1)
    _, temp, sharp, a = fit(init, after)
    assert max(temp) < 1e-8 and np.max(abs(alpha[:, 0] - a)) < 1e-4
    assert np.all(sharp >= temp - 1e-10)
    assert np.allclose(np.exp(after).argmax(1), p.argmax(1))
    w = rng.integers(0, 2, size=y.shape)

    def contrast(first, second):
        a = first[:, :, None] * second[:, None, :] * (y[:, :, None] == y[:, None, :])
        return (a * (w[:, :, None] - w[:, None, :])).sum((1, 2)), a.sum((1, 2))

    assert abs(contrast(opt, p)[0]).max() < 1e-10
    c, m = contrast(t, p)
    coeff = np.exp(log_softmax(np.log(p) + alpha * w, axis=1))
    assert np.all(d(t, opt) + 1e-12 >= 2 * c**2 / m)
    assert (abs(contrast(coeff, p)[0]) > 1e-4).mean() > 0.9
    assert np.all(d(t, q) >= -1e-10)
    print("200 numerical cases, maximum frontier gap error", error.max())


def oracle(src, out):
    d = pd.read_csv(src / "logits.csv")
    teacher = d[d.arm == "teacher"].set_index(["seq", "pos"])
    rows = []
    for arm in ("fkl-u960", "rkl-u960"):
        part = d[d.arm == arm].set_index(["seq", "pos"])
        assert teacher.index.equals(part.index)
        stage = part[["family", "q", "source", "teacher_gain"]].copy()
        stage["start"] = teacher.kl
        stage["after"] = teacher.kl - part.teacher_gain
        stage["oracle"] = teacher.joint_residual
        stage["excess"] = stage.oracle - stage.after
        for subset, g in [
            ("all", stage),
            ("without_opening", stage[stage.index.get_level_values("pos") > 0]),
            ("initial_only", stage[stage.family == "initial"]),
            ("teacher_only", stage[stage.family == "teacher"]),
        ]:
            x = (
                g.reset_index()
                .groupby(["q", "family", "seq"])[["start", "after", "oracle", "excess"]]
                .mean()
                .groupby(level=["q", "family"])
                .mean()
                .groupby(level="q")
                .mean()
            )
            w = np.random.default_rng(20261216).multinomial(len(x), np.ones(len(x)) / len(x), size=10000)
            obs = x.mean()
            lo, hi = np.quantile(w @ x.excess.values / len(x), [0.025, 0.975])
            rows.append(
                dict(
                    arm=arm,
                    subset=subset,
                    **obs.to_dict(),
                    lo=lo,
                    hi=hi,
                    n_above=int((x.excess > 0).sum()),
                    questions=len(x),
                    gain_fraction=1 - obs.after / obs.start,
                    oracle_gain=1 - obs.oracle / obs.start,
                )
            )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    result.to_csv(out / "oracle.csv", index=False)


def behavior(src, out):
    d = pd.read_csv(src / "wait.csv")
    d["strict"] = d.hit * d.finish.eq("stop")
    d["early"] = d.early.gt(0)
    d["density"] = 1000 * d["count"] / d.length.clip(lower=1)
    d["stop"] = d.finish.eq("stop")
    rng = np.random.default_rng(20261216)
    rows = []
    for panel, left, right in [
        ("online480", "J-480", "P-480"),
        ("online480", "J-480", "J-144"),
        ("online480", "P-480", "P-144"),
        ("online480", "J-480", "J"),
        ("online480", "P-480", "P"),
        ("online640", "J-S", "P-S"),
        ("fixed64", "justrl-64", "polaris-64"),
    ]:
        data = d[d.panel == panel]

        def per(name, data=data):
            x = data[data.arm == name].groupby(["task", "q"])
            table = x[["hit", "strict", "early", "density", "stop", "length"]].mean()
            n = x.size()
            table["pass4"] = 1 - np.prod([(n - x.strict.sum() - j) / (n - j) for j in range(4)], axis=0)
            return table

        diff = per(left) - per(right)
        assert diff.notna().all().all()
        sims = []
        for _, g in diff.groupby(level="task"):
            w = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=10000)
            sims.append(np.vstack([g.mean().values, w @ g.values / len(g)]))
        vals = np.mean(sims, axis=0)
        for name, col in zip(diff.columns, vals.T, strict=True):
            lo, hi = np.quantile(col[1:], [0.025, 0.975])
            rows.append(dict(panel=panel, left=left, right=right, metric=name, estimate=col[0], lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(out / "behavior.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=Path("raw"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    check()
    oracle(args.raw, args.out)
    behavior(args.raw, args.out)
