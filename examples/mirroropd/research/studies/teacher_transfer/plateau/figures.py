# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audited figures for crossed rollout effects and sampled-branch value."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from examples.mirroropd import paths


def fvstyle():
    root = paths.REPO_ROOT.parent / "dotfiles/.agents/skills/figure-viz/assets/mpl"
    if not root.is_dir():
        raise FileNotFoundError(f"figure-viz assets missing at {root}")
    sys.path.insert(0, str(root))
    import fvstyle as fv

    return fv


def render_checked(fig, fv, output, name):
    fig.canvas.draw()
    problems = fv.audit(fig)
    if problems:
        raise RuntimeError("; ".join(problems))
    fv.save(fig, name, output, formats=["png", "pdf"])


def replay_figure(root: Path, output: Path, fv):
    data = pd.read_csv(root / "visitation/decomposition.csv")
    theme = fv.apply_rc("paper", font="sans", fontsize=9)
    colors = fv.series_colors("paper", 2)
    groups = [
        ("RKL all", "rkl", "all"),
        ("RKL equal length", "rkl", "common"),
        ("FKL all", "fkl", "all"),
        ("FKL equal length", "fkl", "common"),
    ]
    result = {}
    for effect in ("fit", "visit"):
        values = []
        lower = []
        upper = []
        for _, loss, window in groups:
            row = data[
                (data.family == loss)
                & (data.stage == "central")
                & (data.window == window)
                & (data.effect == effect)
                & (data.metric == loss)
            ].iloc[0]
            values.append(row.value)
            lower.append(row.lo)
            upper.append(row.hi)
        result[effect] = np.array(values), np.array(lower), np.array(upper)

    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    x = np.arange(len(groups), dtype=float)
    series = [("fit", "Change at fixed prefixes"), ("visit", "Change from new rollouts")]
    for index, (effect, label) in enumerate(series):
        value, lo, hi = result[effect]
        ax.errorbar(
            x + (-0.12 if index == 0 else 0.12),
            value,
            yerr=np.vstack([value - lo, hi - value]),
            fmt="o-",
            color=colors[index],
            capsize=3,
            linewidth=1.3,
            markersize=5,
            label=label,
        )
    ax.axhline(0, color=fv.NEUTRALS["baseline"], linestyle="--", linewidth=1)
    ax.set_xticks(x, [row[0] for row in groups])
    ax.set_ylabel("Change in conditional KL (nats/token)")
    fig.text(0.5, 0.97, "Crossed replay separates fitting from rollout access", ha="center", va="top", fontsize=10)
    ax.set_ylim(-0.065, 0.045)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2)
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    fig.subplots_adjust(top=0.78, bottom=0.23, left=0.14, right=0.97)
    fig.text(
        0.5,
        0.035,
        "Central windows compare u128/240/400 with u720/880/960. Intervals resample questions.",
        ha="center",
        fontsize=7.5,
        color=fv.NEUTRALS["baseline"],
    )
    render_checked(fig, fv, output, "2026-12-14-crossed-rollout-effects")


def branch_figure(root: Path, output: Path, fv):
    data = pd.read_csv(root / "branches-clean/gains.csv")
    theme = fv.apply_rc("paper", font="sans", fontsize=9)
    colors = fv.series_colors("paper", 3)
    groups = [
        ("student preference", "logp/strict"),
        ("teacher preference", "logq/strict"),
        ("best after observing outcomes", "oracle/strict"),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    x = np.array([0.0, 1.0])
    for color, (label, measure) in zip(colors, groups, strict=True):
        block = data[(data.panel == "math5") & data.measure.eq(measure)]
        rows = [block[block.key == key].iloc[0] for key in ["C80", "T80"]]
        value = np.array([r["mean"] for r in rows]) * 100
        lo = np.array([r.lo for r in rows]) * 100
        hi = np.array([r.hi for r in rows]) * 100
        ax.plot(x, value, "o-", color=color, linewidth=1.3, markersize=5, label=label)
        cap = 0.025
        segments = []
        for xpos, lower, upper in zip(x, lo, hi, strict=True):
            segments.extend(
                [
                    [(xpos, lower), (xpos, upper)],
                    [(xpos - cap, lower), (xpos + cap, lower)],
                    [(xpos - cap, upper), (xpos + cap, upper)],
                ]
            )
        ax.add_collection(LineCollection(segments, colors=[color], linewidths=1.0))
    ax.axhline(0, color=fv.NEUTRALS["baseline"], linestyle="--", linewidth=1)
    ax.set_xticks(x, ["C80", "T80"])
    ax.set_ylabel("Strict success gain over random choice (pp)")
    fig.text(
        0.5,
        0.97,
        "Teacher preference does not rank sampled branches by success",
        ha="center",
        va="top",
        fontsize=10,
    )
    ax.set_ylim(-1.5, 12)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=1)
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    fig.subplots_adjust(top=0.73, bottom=0.23, left=0.14, right=0.97)
    fig.text(
        0.5,
        0.035,
        "The oracle picks the successful one among two existing continuations. Intervals resample questions.",
        ha="center",
        fontsize=7.5,
        color=fv.NEUTRALS["baseline"],
    )
    render_checked(fig, fv, output, "2026-12-14-sampled-branch-value")


def precision_figure(root: Path, output: Path, fv):
    bf16 = pd.read_csv(root / "transfer/transfer.csv")
    fp32 = pd.read_csv(root / "transfer-fp32/transfer.csv")
    theme = fv.apply_rc("paper", font="sans", fontsize=9)
    palette = fv.series_colors("paper", 4)
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    x = np.array([0.0, 1.0])
    configs = [
        (bf16, "BF16, 128 prompt pairs", ["C7/full", "I7/full"], palette[0], "o"),
        (fp32, "FP32, 16 prompt pairs", ["C7/full", "I7/full"], palette[1], "s"),
    ]
    for frame, label, names, color, marker in configs:
        rows = [
            frame[
                (frame.ref == "screened/all_folds")
                & (frame.measure == "cos")
                & (frame.block == "projections")
                & (frame.name == name)
            ].iloc[0]
            for name in names
        ]
        value = np.array([row.estimate for row in rows])
        lo = np.array([row.lo for row in rows])
        hi = np.array([row.hi for row in rows])
        xpos = x + (-0.1 if "BF16" in label else 0.1)
        ax.plot(xpos, value, marker + "-", color=color, linewidth=1.3, markersize=5, label=label)
        cap = 0.025
        segments = []
        for px, lower, upper in zip(xpos, lo, hi, strict=True):
            segments.extend(
                [
                    [(px, lower), (px, upper)],
                    [(px - cap, lower), (px + cap, lower)],
                    [(px - cap, upper), (px + cap, upper)],
                ]
            )
        ax.add_collection(LineCollection(segments, colors=[color], linewidths=1.0))
    ax.axhline(0, color=fv.NEUTRALS["baseline"], linestyle="--", linewidth=1)
    ax.set_xticks(x, ["C7 current", "I7 initial-policy data"])
    ax.set_ylabel("Cosine with independent success reference")
    fig.text(
        0.5,
        0.97,
        "Measured transfer direction is near zero at both precisions",
        ha="center",
        va="top",
        fontsize=10,
    )
    ax.set_ylim(-0.09, 0.08)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2)
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    fig.subplots_adjust(top=0.78, bottom=0.23, left=0.14, right=0.97)
    fig.text(
        0.5,
        0.035,
        "The FP32 subset reuses question-wise outcome-gradient folds. Intervals resample questions and folds.",
        ha="center",
        fontsize=7.5,
        color=fv.NEUTRALS["baseline"],
    )
    render_checked(fig, fv, output, "2026-12-14-gradient-transfer-precision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fv = fvstyle()
    replay_figure(args.root, args.out, fv)
    branch_figure(args.root, args.out, fv)
    precision_figure(args.root, args.out, fv)
    print("Rendered and audited all figures", flush=True)


if __name__ == "__main__":
    main()
