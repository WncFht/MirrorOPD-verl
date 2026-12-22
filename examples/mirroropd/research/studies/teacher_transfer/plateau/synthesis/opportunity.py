# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Upper and lower moment bounds for short-deadline changes at fixed per-question final success."""

import argparse
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

CONTEST = ["AMC23", "AIME24", "AIME25", "AIME26"]
DESIGNS = {
    "novR": (
        "Contest2",
        CONTEST[:2],
        24,
        ["init", "Jteacher", "Pteacher"] + [k + str(j) for k in ["J", "P"] for j in range(48, 481, 48)],
    ),
    "online640": ("Math5", ["MATH-500", *CONTEST], 31, None),
    "sftMi": ("Contest4", CONTEST, 24, None),
    "baseMi": ("Contest4", CONTEST, 24, None),
    "q32": (
        "Contest4",
        CONTEST,
        24,
        ["C7", "R", "S7", "F", "init2", "S4r1", "S4", "TtoC", "TtoT", "oldF", "R512", "eopd-u320", "baseline-u320"],
    ),
    "qwen3": (
        "Contest2",
        CONTEST[:2],
        24,
        [f"qwen4bi-{loss}-full-b256-r16-u{u:03d}" for loss in ("rkl", "fkl") for u in [160, 320, 640, 960]],
    ),
}
ALIASES = {
    "base-r1-distill-qwen-1.5b": "init",
    "teacher-justrl-deepseek-1.5b": "Jteacher",
    "teacher-polaris-7b-preview": "Pteacher",
}


def alias(x):
    return ALIASES.get(x, x.replace("r1-justrl-update", "J").replace("r1-polaris-update", "P"))


@lru_cache(None)
def moment(e, late, n, k):
    """Symmetrize over d=2k-2 held-out slots without an early success. Divide V,W by k squared, C by k."""
    assert n >= 2 * k and 0 <= e <= e + late <= n
    d = 2 * k - 2
    m = n - d
    f = n - e - late
    v = e / n * comb(n - e, 2 * k - 1) / comb(n - 1, 2 * k - 1) if e else 0.0
    u = (e + late) * f / (n * (n - 1))
    c = e * f / (n * (n - 1)) * comb(n - e - 1, k - 1) / comb(n - 2, k - 1) if e * f else 0.0
    lo = extra = 0.0
    for j in range(max(0, d - f), min(d, late) + 1):
        p = comb(late, j) * comb(f, d - j) / comb(n, d)
        s = e + late - j
        if s >= 2:
            lo += p * e * (late - j) / (m * (s - 1))
        elif s == 1:
            extra += p / (4 * m)
    return e / n, (e + late) / n, v, lo, lo + extra, u, c


def checks():
    """Exact enumeration of multinomial samples verifies each expectation, including zero success."""
    for n in [4, 8, 16]:
        for k in [1, 2, n // 2]:
            for a, late in [(0.0, 0.0), (0.0, 0.12), (0.07, 0.33), (0.2, 0.8), (0.4, 0.4), (0.9, 0.0), (0.95, 0.04)]:
                s = a + late
                truth = a * late / s if s else 0.0
                scale = (1 - a) ** (2 * k - 2)
                m = n - 2 * k + 2
                z = scale * (1 - s) ** (m - 1)
                ref = [
                    a,
                    s,
                    a * (1 - a) ** (2 * k - 1),
                    truth * (scale - z),
                    truth * (scale - z) + s * z / 4,
                    s * (1 - s),
                    a * (1 - s) * (1 - a) ** (k - 1),
                ]
                obs = np.zeros(7)
                for i in range(n + 1):
                    for j in range(n + 1 - i):
                        prob = comb(n, i) * comb(n - i, j) * a**i * late**j * (1 - s) ** (n - i - j)
                        obs += prob * np.array(moment(i, j, n, k))
                assert np.allclose(obs, ref, atol=1e-10)
                assert ref[3] - 1e-12 <= truth * scale <= ref[4] + 1e-12


def summary(z):
    a, s, v, lo, hi, u, c = z.T
    ratio = np.where(v > 1e-12, lo / np.maximum(v, 1e-12), np.nan)
    upper = np.where(v > 1e-12, hi / np.maximum(v, 1e-12), np.nan)
    cosine = np.where(v * u > 1e-12, c / np.sqrt(np.maximum(v * u, 1e-12)), np.nan)
    return dict(
        early=a,
        final=s,
        V_scaled=v,
        Wmin_scaled=lo,
        Wmax_scaled=hi,
        long_var=u,
        cov_scaled=c,
        share_low=ratio,
        share_high=upper,
        uniform_cos=cosine,
        tilt_ratio_max=np.sqrt(np.clip(1 - ratio, 0, 1)),
        fixed_ratio_min=np.sqrt(np.clip(ratio, 0, 1)),
    )


@lru_cache(None)
def weights(index, n):
    return np.random.default_rng([20261217, n, index]).multinomial(n, np.ones(n) / n, 10000) / n


def analyze(root, dest):
    records = []
    differences = []
    source = []
    for panel, (name, tasks, cap, selection) in DESIGNS.items():
        x = pd.read_csv(root / (panel + ".gz"), usecols=["model", "ds", "q", "ix", "length", "original", "reason"])
        x = x[x.ds.isin(tasks)].copy()
        x["model"] = x.model.map(alias)
        if selection is not None:
            x = x[x.model.isin(selection)]
        assert not x.duplicated(["ds", "q", "ix", "model"]).any()
        x["win"] = x.reason.eq("stop") & x.original.eq(1)
        assert x.length.max() <= cap * 1024
        n = x.ix.nunique()
        assert n in [4, 16, 32]
        assert x.groupby(["ds", "q", "model"]).size().eq(n).all()
        dq = x[["ds", "q"]].drop_duplicates()
        assert len(dq) == sum(500 if ds == "MATH-500" else 40 if ds == "AMC23" else 30 for ds in tasks)
        assert len(x) == len(dq) * x.model.nunique() * n
        for b in [4, 8, 12, 16]:
            x["early"] = x.win & x.length.le(b * 1024)
            y = x.groupby(["ds", "q", "model"])[["early", "win"]].sum().reset_index()
            for k in [j for j in (1, 2, 4, 8, 16) if 2 * j <= n]:
                by_model = {}
                for model, part in y.groupby("model"):
                    pieces = []
                    for idx, task in enumerate(tasks):
                        g = part[part.ds == task].sort_values("q")
                        z = np.array([moment(int(v.early), int(v.win - v.early), n, k) for v in g.itertuples()])
                        pieces.append(np.vstack([z.mean(axis=0), weights(idx, len(g)) @ z]))
                    obs = summary(np.mean(pieces, axis=0))
                    by_model[model] = obs
                    row = dict(panel=panel, group=name, model=model, deadline=b, full=cap, n=n, k=k, questions=len(dq))
                    for col, val in obs.items():
                        row[col] = val[0]
                        if col in ["share_low", "share_high", "uniform_cos"]:
                            finite = val[1:][np.isfinite(val[1:])]
                            row[col + "_valid"] = len(finite)
                            row[col + "_p025"], row[col + "_p975"] = (
                                np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
                            )
                    records.append(row)
                if panel == "online640":
                    for arm in ("S", "S0"):
                        for title, members in [
                            ("Polaris", {"P-" + arm: 1, "P-T": -1}),
                            ("JustRL", {"J-" + arm: 1, "J-T": -1}),
                            ("Interaction", {"P-" + arm: 1, "P-T": -1, "J-" + arm: -1, "J-T": 1}),
                        ]:
                            for key1, key2 in [
                                ("share_low", "share_high"),
                                ("share_high", "share_low"),
                                ("uniform_cos", "uniform_cos"),
                                ("Wmin_scaled", "Wmax_scaled"),
                                ("Wmax_scaled", "Wmin_scaled"),
                                ("V_scaled", "V_scaled"),
                            ]:
                                delta = sum(
                                    coef * by_model[model][key1 if coef > 0 else key2]
                                    for model, coef in members.items()
                                )
                                source.append((arm, title, k, b, key1, delta))
                for left, right in [
                    ("P480", "J480"),
                    ("P-S", "J-S"),
                    ("P-T", "J-T"),
                    ("P-S0", "J-S0"),
                    ("S7", "C7"),
                    ("C7", "R"),
                    ("E91-outer-020", "E93-outer-020"),
                ]:
                    if left not in by_model:
                        continue
                    for col, ref in [
                        ("share_low", "share_high"),
                        ("share_high", "share_low"),
                        ("uniform_cos", "uniform_cos"),
                    ]:
                        delta = by_model[left][col] - by_model[right][ref]
                        finite = delta[1:][np.isfinite(delta[1:])]
                        if not len(finite):
                            continue
                        low, high = np.quantile(finite, [0.025, 0.975])
                        differences.append(
                            dict(
                                panel=panel,
                                left=left,
                                right=right,
                                deadline=b,
                                k=k,
                                metric=col,
                                delta=delta[0],
                                lower=low,
                                upper=high,
                                valid=len(finite),
                            )
                        )
        print(panel, name, n, x.model.nunique(), len(x), flush=True)
    columns = []
    for arm, name, k, metric in sorted({(arm, title, k, key) for arm, title, k, b, key, _ in source}):
        parts = [(cut, d) for a, t, kk, cut, met, d in source if (a, t, kk, met) == (arm, name, k, metric)]
        x = np.stack([d for cut, d in parts], axis=1)
        boot = x[1:]
        boot = boot[np.isfinite(boot).all(axis=1)]
        se = boot.std(axis=0)
        if len(boot) < 9000 or not np.isfinite(x[0]).all():
            continue
        width = np.quantile((np.abs(boot - x[0]) / np.maximum(se, 1e-12)).max(axis=1), 0.95) * se
        for i, (b, vals) in enumerate(parts):
            low, high = np.quantile(boot[:, i], [0.025, 0.975])
            columns.append(
                dict(
                    arm=arm,
                    comparison=name,
                    k=k,
                    deadline=b,
                    metric=metric,
                    estimate=vals[0],
                    p025=low,
                    p975=high,
                    band_lo=vals[0] - width[i],
                    band_hi=vals[0] + width[i],
                    valid=len(boot),
                )
            )
    pd.DataFrame(columns).to_csv(dest / "sources.csv", index=False, float_format="%.10g")
    pd.DataFrame(records).to_csv(dest / "bounds.csv", index=False, float_format="%.10g")
    pd.DataFrame(differences).to_csv(dest / "differences.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    checks()
    analyze(args.input, args.out)
