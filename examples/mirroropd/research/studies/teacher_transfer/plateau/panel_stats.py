# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired estimates for the held-prefix replay and controls against logged probabilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .prefix_panel import PANELS, choose


def means(df, cols, weights):
    x = df[cols].multiply(weights, axis=0)
    levels = [df.prompt, df.arm]
    return x.groupby(levels).sum().div(weights.groupby(levels).sum(), axis=0)


def report(values, blocks, panel, section):
    keys, checkpoints = PANELS[panel]
    index = values.index.get_level_values("prompt")
    full = values.groupby(level="prompt").size()
    if len(full) == 0 or full.max() > 2 or len(full) < 8:
        raise ValueError((section, len(full)))
    arr = []
    for arm in keys:
        subset = values.loc[values.index.get_level_values("arm") == arm]
        if not subset.empty:
            arr.append(subset.droplevel("arm").assign(source=arm))
    paired = values[index.isin(full[full == 2].index)]
    if len(paired):
        x, y = (paired.xs(arm, level="arm") for arm in keys)
        if not x.index.equals(y.index):
            raise ValueError(section)
        delta = x - y
        for k in ("rkl", "fkl", "tv"):
            if f"{checkpoints[0]}_{k}" not in values.columns:
                continue
            if panel == "ci":
                c0, i0, c1, i1 = [f"{v}_{k}" for v in checkpoints]
                # Checkpoint by source interaction, before vs after using these questions.
                delta[f"interaction80_{k}"] = delta[c0] - delta[i0]
                delta[f"interaction160_{k}"] = delta[c1] - delta[i1]
                delta[f"interaction_change_{k}"] = delta[c1] - delta[i1] - delta[c0] + delta[i0]
            if panel == "fork":
                delta[f"interaction160_{k}"] = delta[f"T160_{k}"] - delta[f"TC160_{k}"]
        arr.append(delta.assign(source="paired"))
    result = []
    rng = np.random.default_rng(20261214)
    for table in arr:
        name = table.source.iloc[0]
        data = table.drop(columns="source").dropna(axis=1)
        n = len(data)
        groups = blocks.reindex(data.index)
        if groups.isna().any():
            raise ValueError("No stratum")
        vals = data.to_numpy()
        estimates = vals.mean(axis=0)
        # Each stratum keeps its observed count, even on conditional subsets.
        reps = np.zeros((5000, len(estimates)))
        for g in sorted(groups.unique()):
            v = vals[groups.to_numpy() == g]
            m = len(v)
            reps += rng.multinomial(m, np.full(m, 1 / m), size=len(reps)) @ v / n
        lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
        result.append(
            pd.DataFrame(dict(source=name, metric=data.columns, n=n, mean=estimates, lo=lo, hi=hi, section=section))
        )
    return pd.concat(result, ignore_index=True)


def summarize(root, raw, panel, out, per_outer):
    arms, checkpoints = PANELS[panel]
    parts = sorted(root.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    blocks = pd.Series({a.prompt: a.outer for a, b in choose(raw, panel, per_outer)})
    if set(df.prompt) != set(blocks.index) or set(df.arm) != set(arms):
        raise ValueError("Incomplete prefix sample")
    df = df.sort_values(["prompt", "arm", "pos"], ignore_index=True)
    if df.duplicated(["prompt", "arm", "pos"]).any():
        raise ValueError("Duplicate token")
    g = df.groupby(["prompt", "arm"])
    if not g.wt.sum().eq(g.n.first()).all() or len(g) != 2 * len(blocks):
        raise ValueError("Missing sampled positions")
    cols = list(df.loc[:, "t_nll" : f"{checkpoints[-1]}_eos_f"].columns) + ["behavior_nll"]
    if panel == "ci":
        same = df[(df.outer == 6) & (df.arm == "C7")]
    elif panel == "fork":
        same = df[(df.outer == 6) & (df.arm == "TC")]
    else:
        same = None
    if same is not None:
        behavior = same.behavior_nll
        now = same[("C80" if panel == "ci" else "T80") + "_nll"]
        pd.DataFrame(
            dict(
                n=[len(now)],
                corr=[behavior.corr(now)],
                mae=[(now - behavior).abs().mean()],
                shift=[(now - behavior).mean()],
            )
        ).to_csv(out / "behavior.csv", index=False)
    contrasts = [
        ("C80", "C160"),
        ("I80", "I160"),
        ("C80", "I80"),
        ("C160", "I160"),
        ("T80", "T160"),
        ("T80", "TC160"),
        ("T160", "TC160"),
        ("TC160", "B160"),
    ]
    for left, right in contrasts:
        if left not in checkpoints or right not in checkpoints:
            continue
        for metric in ["rkl", "fkl", "tv", "entropy", "eos"]:
            name = f"{left}-{right}_{metric}"
            df[name] = df[f"{left}_{metric}"] - df[f"{right}_{metric}"]
            cols.append(name)
    records = []

    def add(section, sub, wt="wt"):
        if not sub.empty:
            frame = means(sub, cols, sub[wt])
            if len(frame) >= 20:
                records.append(report(frame, blocks, panel, section))
            return frame
        return None

    total = add("all", df)
    total.to_parquet(out / "by_prompt.parquet")
    vals = total.reset_index()
    tokens = g.n.first().reset_index()
    allrows = vals.merge(tokens, on=["prompt", "arm"], validate="one_to_one")
    means(allrows, cols, allrows.n).to_csv(out / "means_by_prompt.csv")
    pooled = allrows.groupby("arm").apply(
        lambda x: pd.Series(np.average(x[cols], weights=x.n, axis=0), index=cols), include_groups=False
    )
    pooled.to_csv(out / "token_means.csv")
    add("first", df[df.pos == 0])
    add("last", df[df.pos == df.n - 1])
    add("stopped_last", df[(df.pos == df.n - 1) & df.stopped])
    paired = df.groupby(["prompt", "pos"]).wt
    keep = paired.transform("size").eq(2) & paired.transform("nunique").eq(1)
    add("common", df[keep])
    for start, end in [(0, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 7168), (7168, 16384)]:
        sel = df.pos.between(start, end - 1)
        add(f"bin_{start}", df[sel])
        if start < 4096:
            add(f"matched_{start}", df[keep & sel])
    # Compare two windows on exactly the same long trajectories.
    survivors = df[df.n >= 5120]
    first = means(survivors[survivors.pos < 1024], cols, survivors.loc[survivors.pos < 1024, "wt"])
    late = survivors[survivors.pos.between(4096, 5119)]
    change = means(late, cols, late.wt) - first
    if not change.empty:
        records.append(report(change, blocks, panel, "survivor_4k_minus_first"))
    pd.concat(records, ignore_index=True).to_csv(out / "panel.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--per-outer", type=int, default=64)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summarize(a.root, a.raw, a.panel, a.out, a.per_outer)


if __name__ == "__main__":
    main()
