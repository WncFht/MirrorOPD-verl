# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read frozen OPD panels and replay neighborhood diagnostics. Run from the repository root."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("examples/mirroropd/docs/experiments/teacher-transfer")
MICRO = Path("runs/layer3-microscope-20261208")


def grouped_errors(data, configs, group, target):
    y = data[target].to_numpy()
    results = {}
    for label, features in configs.items():
        x = np.column_stack([np.ones(len(data)), data[features].to_numpy()])
        predictions = np.zeros_like(y)
        for key in data[group].unique():
            mask = data[group].to_numpy() == key
            predictions[mask] = x[mask] @ np.linalg.lstsq(x[~mask], y[~mask], rcond=None)[0]
        results[label] = np.mean((predictions - y) ** 2) ** 0.5
    return results


def fixed_states():
    df = pd.read_csv(ROOT / "fixed-state-results/figures/absorption-diagnostics/metrics.csv")
    out = {}
    for panel, frame in df.groupby("panel"):
        t = frame.set_index(["step", "run_id"]).sort_index()
        assert t.index.is_unique and len(t.loc[64]) == 47 and len(t.loc[320]) == 41
        rows = t.loc[320].copy()
        rows["family"] = rows.student.map(lambda s: "r1" if s in {"r1", "r7"} else s.split("-")[0])
        rows["log_initial"] = np.log10(rows.held_initial)
        rows["log_final"] = np.log10(rows.held_rkl)
        rows["early"] = t.loc[64].held_absorption
        rows["training"] = t.loc[64].train_absorption
        rows["remaining"] = rows.held_absorption - rows.early
        assert rows.early.notna().all()
        base = ["log_initial", "same_size"]
        configs = {
            "initial": base[:1],
            "size": base,
            "train": [*base, "training"],
            "held": [*base, "early"],
            "both": [*base, "early", "training"],
            "early_only": ["log_initial", "early"],
        }
        for cols in configs.values():
            rows[cols] = rows[cols].astype(float)
        groups = {}
        for subset, x in [("all", rows), ("same", rows[rows.same_size == 1]), ("cross", rows[rows.same_size == 0])]:
            groups[subset] = dict(
                n=len(x),
                median_early=x.early.median(),
                median_train=x.training.median(),
                median_final=x.held_absorption.median(),
                early_vs_later=spearmanr(x.early, x.remaining).statistic,
                initial_vs_final=spearmanr(x.log_initial, x.log_final).statistic,
            )
        out[panel] = dict(
            groups=groups,
            rmse=grouped_errors(rows, configs, "family", "log_final"),
            examples=rows[["early", "training", "remaining", "log_initial", "held_rkl"]].to_dict("index"),
        )
    return out


def long_runs():
    data = json.loads((ROOT / "checkpoint-dynamics/analyses/expanded-lightweight/pairs.json").read_text())
    rows = []
    for key, record in data.items():
        if record["cross_size"]:
            continue
        f = record["features"]
        amplitude = f["teacher_global_amplitude"]
        for name, v in record["outcomes"].items():
            rows.append(
                dict(
                    pair=key,
                    bank=name,
                    amplitude=amplitude,
                    student=f["student_global_amplitude"],
                    start=v["initial"],
                    end=v["final"],
                    fraction=v["final"] / v["initial"],
                    group=record["student_group"],
                )
            )
    df = pd.DataFrame(rows)
    out = {}
    for bank, x in df.groupby("bank"):
        assert len(x) == 17
        x = x.copy()
        x[["start", "end", "amplitude", "fraction"]] = np.log10(x[["start", "end", "amplitude", "fraction"]])
        pairs = [
            (a, b)
            for _, g in x.groupby("group")
            for i, a in enumerate(g.itertuples())
            for b in list(g.itertuples())[i + 1 :]
        ]
        out[bank] = dict(
            amplitude_vs_residual=spearmanr(x.amplitude, x.end).statistic,
            amplitude_vs_fraction=spearmanr(x.amplitude, x.fraction).statistic,
            pairs=len(pairs),
            ranked={
                k: int(sum((getattr(a, k) - getattr(b, k)) * (a.end - b.end) > 0 for a, b in pairs))
                for k in ["amplitude", "start"]
            },
            rmse=grouped_errors(x, {"initial": ["start"], "add": ["start", "amplitude"]}, "group", "end"),
        )
    return out


def microscope(name):
    def read(kind, step):
        return pd.read_csv(MICRO / f"{kind}-{name}-u{step}.csv.gz")

    d, end = read("states", 80), read("states", 320)
    ids = ["q", "pos", "token"]
    assert d[ids].equals(end[ids])
    stats = {}
    for step, states in [(80, d), (320, end)]:
        edges = read("pairs", step)
        assert len(edges) == 3 * len(states) and (edges.q != edges.other).all()
        for threshold in [0.8, 0.85]:
            p = edges[edges.hcos > threshold]
            a, b = states.iloc[p.a], states.iloc[p.b]
            opposite = (a.q_top.to_numpy() != b.q_top.to_numpy()) & (
                np.minimum(a.q_top_prob.to_numpy(), b.q_top_prob.to_numpy()) >= 0.9
            )
            stats[f"{step}_{threshold}"] = dict(
                n=len(p),
                negative=p.conflict.mean(),
                strong=(p.gcos < -0.5).mean(),
                very_strong=(p.gcos < -0.9).mean(),
                different_confident=opposite.mean(),
                both=(opposite & (p.gcos.to_numpy() < -0.5)).mean(),
                mean_head=p.head_dot.mean(),
                js=p.js.mean(),
            )
    # Contrast conflict with aligned neighbors among anchors that have at least one close neighbor.
    edges = read("pairs", 80)
    close = edges[edges.hcos > 0.8]
    flagged = d.index.isin(close[close.conflict].a)
    assert (flagged == d.alias_conflict).all()
    eligible = d.nn_cos > 0.8
    change = end.rkl - d.rkl

    def diff(x):
        return x[flagged].mean() - x[~flagged].mean()

    stats["change"] = dict(gap80=diff(d.rkl), gap320=diff(end.rkl), delta=diff(change))
    # Condition on a common difficulty distribution using strata defined at u80.
    sub = d.loc[eligible].copy()
    sub["future"] = end.rkl
    sub["bins"] = pd.qcut(sub.rkl, 10, labels=False)
    cells = sub.groupby(["bins", "alias_conflict"]).future.agg(["mean", "size"]).unstack()
    cells = cells.dropna()
    weights = cells["size"].sum(axis=1)
    stats["matched"] = dict(
        n=int(weights.sum()),
        eligible=len(sub),
        adjusted_gap=np.average(cells["mean"][True] - cells["mean"][False], weights=weights),
        bins=len(cells),
    )
    return stats


if __name__ == "__main__":
    panels = ["aime-u0", "aime-current", "aime-teacher", "held64-initial", "held64-teacher"]
    report = dict(fixed=fixed_states(), long=long_runs(), probe={k: microscope(k) for k in panels})
    print(json.dumps(report, indent=2, allow_nan=False))
