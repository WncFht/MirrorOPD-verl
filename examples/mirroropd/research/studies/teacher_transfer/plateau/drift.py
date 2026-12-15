# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Test whether a flat mean masks persistent, task-dependent gains and losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import ROOT
from .outcomes import SMALL, block, draw_matrix

KEYS = ("score", "strict", "by8", "late", "wrong_stop", "repeat", "cap", "n_k")


def channels(df):
    y = df.score.to_numpy()
    end = (df.finish == "stop").to_numpy()
    return np.column_stack(
        [
            y,
            y * end,
            y * end * (df.length <= 8192),
            y * end * (df.length > 8192),
            (1 - y) * end,
            df.finish == "repetition",
            df.finish == "length",
            df.length / 1024,
        ]
    )


def off_diagonal(a, b):
    """E[a_j b_k] on distinct sample indices within a question."""
    n = a.shape[1]
    if n < 2 or a.shape != b.shape:
        raise ValueError("Need paired repeats on each question")
    return (a.sum(1) * b.sum(1) - (a * b).sum(1)) / (n * (n - 1))


def windows(archive, inputs):
    info = pd.read_csv(inputs)
    if info.questions.nunique() != 1 or info.model.nunique() != 120 or len(info) != 120:
        raise ValueError("Longitudinal checkpoint registry changed")
    raw = {}
    for rec in info.itertuples():
        arm, u = rec.key.rsplit("-u", 1)
        step = int(u)
        if step <= 320 or step > 800:
            data, _ = block(archive, (ROOT / rec.src).parent, SMALL)
            for task, (size, n) in SMALL.items():
                df = data[data.task == task]
                ids = df.qid.unique()
                by_arm = raw.setdefault(task, dict(qid=ids))
                if not np.array_equal(by_arm["qid"], ids):
                    raise ValueError("Mismatch in the paired sample IDs")
                by_arm.setdefault(arm, {})[step] = channels(df).reshape(size, n, len(KEYS))
    return raw


def tasks_panel(data):
    items = []
    for task, arms in sorted(data.items()):
        ids = arms["qid"]
        panel = dict(qid=ids, task=task)
        diff = {}
        for arm in ["rkl", "fkl"]:
            records = arms[arm]
            for end in [160, 320, 960]:
                g = np.stack([records[step] for step in range(end - 144, end + 1, 16)])
                for c, label in enumerate(KEYS):
                    panel[f"{arm}_{label}_{end}"] = g[..., c].mean((0, 2))
                if end == 320:
                    earlier = g
                if end == 960:
                    delta = g - earlier
                    diff[arm] = delta.mean(0)
                    for idx, label in enumerate(KEYS):
                        v = diff[arm][:, :, idx]
                        panel[f"{arm}_{label}_d"] = v.mean(1)
                        panel[f"{arm}_{label}_ms"] = off_diagonal(v, v)
                        first = delta[::2, :, :, idx].mean(0)
                        second = delta[1::2, :, :, idx].mean(0)
                        panel[f"{arm}_{label}_cross"] = off_diagonal(first, second)
                    for metric in ["repeat", "cap", "wrong_stop", "by8", "late"]:
                        panel[f"{arm}_strict_x_{metric}"] = off_diagonal(
                            diff[arm][:, :, 1], diff[arm][:, :, KEYS.index(metric)]
                        )
        for idx, label in enumerate(KEYS):
            panel[f"common_{label}"] = off_diagonal(diff["rkl"][:, :, idx], diff["fkl"][:, :, idx])
        items.append(pd.DataFrame(panel))
    return pd.concat(items, ignore_index=True)


def summarize(panel):
    weights = draw_matrix(panel.task)
    output = []
    for k in KEYS:
        cols = [f"{arm}_{k}_{suffix}" for arm in ["rkl", "fkl"] for suffix in ["d", "ms", "cross"]] + [f"common_{k}"]
        means = panel.groupby("task")[cols].mean().mean().to_numpy()
        stats = np.vstack([means, weights @ panel[cols].to_numpy()])
        for j, c in enumerate(cols):
            if c.endswith("_d"):
                vals = stats[:, j]
            elif c.startswith("common"):
                vals = stats[:, j] / np.sqrt(np.maximum(stats[:, 1], 0) * np.maximum(stats[:, 4], 0)).clip(1e-15)
            else:
                vals = np.sqrt(np.maximum(stats[:, j], 0))
            lo, hi = np.quantile(vals[1:], [0.025, 0.975])
            output.append(
                dict(
                    key=c,
                    est=vals[0],
                    lo=lo,
                    hi=hi,
                    moment=means[j],
                    moment_lo=np.quantile(stats[1:, j], 0.025),
                    moment_hi=np.quantile(stats[1:, j], 0.975),
                )
            )
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--long", required=True, type=Path)
    a = parser.parse_args()
    panel = tasks_panel(windows(a.archive, a.long / "inputs.csv"))
    for arm in ["rkl", "fkl"]:
        loss = sum(panel[f"{arm}_{k}_d"] for k in ["cap", "repeat", "wrong_stop"])
        np.testing.assert_allclose(panel[f"{arm}_strict_d"] + loss, 0, atol=1e-10)
    panel.to_parquet(a.long / "motion.parquet", index=False)
    panel.groupby("task").mean(numeric_only=True).T.to_csv(a.long / "motion_tasks.csv")
    summarize(panel).to_csv(a.long / "motion.csv", index=False)


if __name__ == "__main__":
    main()
