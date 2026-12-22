# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Common scales for the original current-policy panel, with separate R and F definitions of high loss."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm

ANCHORS = [16, 32, 80, 160, 320, 640, 960]


def heatmaps(df, folder, axis, column):
    data = df[(df.axis == axis) & df.step.isin(ANCHORS)].copy()
    title = "Positions" if column == "tok_pct" else axis.upper() + " share"
    fig, axes = plt.subplots(1, 2, figsize=(8.85, 6.35), layout="constrained")
    cmap = fv.ramp_cmap("seq")
    norm = PowerNorm(0.43, vmin=0, vmax=80)
    for ax, arm in zip(axes, ["rkl", "fkl"], strict=True):
        d = data[data.arm == arm]
        grid = d.pivot(index=["G", "D"], columns="step", values=column).sort_index()
        assert grid.shape == (20, 7)
        values = grid.to_numpy()
        counts = d.pivot(index=["G", "D"], columns="step", values="n").sort_index().to_numpy()
        ax.imshow(values, alpha=0.66, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(7), [str(k) for k in ANCHORS])
        ax.set_yticks(range(20), [f"G{g}  D{di}" for g, di in grid.index])
        ax.set_title(f"{arm.upper()} training   /   {title} (%)", loc="left", fontsize=10.6)
        ax.set_ylabel(f"Geometry and history ({axis.upper()})")
        ax.set_xlabel("Training step")
        ax.tick_params(length=0, labelsize=9.3)
        for i in range(3, 19, 4):
            fv.mark_neutral(ax.axhline(i + 0.5, lw=0.85, color=fv.NEUTRALS["baseline"]))
        for i, j in np.ndindex(values.shape):
            x = values[i, j]
            color = fv.NEUTRALS["vink"]
            label = "–" if not counts[i, j] else ("<.01" if x < 0.005 else f"{x:.2f}")
            ax.text(j, i, label, ha="center", va="center", fontsize=9.2, color=color)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.canvas.draw()
    name = f"current-{axis}-" + ("mass" if column == "tok_pct" else "loss")
    print(name, fv.audit(fig))
    fv.save(fig, name, folder, formats=["png"])
    plt.close(fig)


def curves(df, folder):
    fig, axes = plt.subplots(2, 2, figsize=(8.25, 5.8), layout="constrained")
    colors = fv.series_colors("paper", 3)
    for i, axis in enumerate(["rkl", "fkl"]):
        for j, (g, d) in enumerate([(2, 3), (3, 2)]):
            ax = axes[i, j]
            sel = df[(df.G == g) & (df.D == d) & (df.axis == axis)]
            for arm, c in zip(["rkl", "fkl"], colors, strict=False):
                sub = sel[sel.arm == arm].sort_values("step")
                ax.plot(sub.step, sub.tok_pct, label=arm.upper(), color=c, lw=1.8)
            ax.set_title(f"G{g} × D{d}    /    {axis.upper()} threshold", loc="left", fontsize=10.5)
            ax.set_xlim(0, 960)
            ax.set_ylim(0, 14.5)
            ax.set_xticks([0, 160, 320, 480, 640, 800, 960])
            ax.set_ylabel("Positions (%)")
            ax.set_xlabel("Training step")
            ax.grid(axis="y", alpha=0.18)
            fv.apply_frame(ax, "open")
            if i == j == 0:
                ax.legend(frameon=False, ncols=2, loc="upper right")
    fig.canvas.draw()
    print("paths", fv.audit(fig))
    fv.save(fig, "current-paths", folder, formats=["png"])
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--legacy", action="store_true")
    a = p.parse_args()
    fv.apply_rc("paper", fontsize=10)
    frame = pd.read_csv(a.folder / ("current_legacy.csv" if a.legacy else "current_fixed.csv"))
    for label in ["rkl", "fkl"]:
        for metric in ["tok_pct", label + "_pct"]:
            heatmaps(frame, a.folder, label, metric)
    if not a.legacy:
        curves(frame, a.folder)
