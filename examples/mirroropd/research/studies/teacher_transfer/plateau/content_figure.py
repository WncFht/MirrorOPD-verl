# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Projection of student differences onto teacher differences, with paired contrasts and deadlines."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(out):
    fv.apply_rc("paper", fontsize=9)
    palette = fv.series_colors("paper", 3)
    d = pd.read_csv(out / "calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 2.75), sharey=True, sharex=True)
    panels = ["fixed64", "online480", "online640"]
    y = np.array([2, 1, 0])
    for ax in axes:
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.set_xlim(-0.64, 1.25)
        ax.set_ylim(-0.49, 2.49)
        ax.axvline(0, lw=1, color=fv.NEUTRALS["baseline"])
        ax.set_xticks([-0.5, 0, 0.5, 1])
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(y, ["Fixed 64", "Online 480", "Online 640"])
        ax.grid(axis="x", alpha=0.22)
    for i, (feat, label) in enumerate([("inclusive", "Verified equalities"), ("strict", "Strict success")]):
        g = d[d.feature == feat].set_index("panel").loc[panels]
        axes[0].errorbar(
            g.ratio,
            y + 0.14 - 0.28 * i,
            xerr=[g.ratio - g.ratio_lo, g.ratio_hi - g.ratio],
            color=palette[i],
            fmt="os"[i],
            ms=5,
            elinewidth=1.4,
            capsize=2.5,
            label=label,
        )
    g = d[d.feature == "inclusive"].set_index("panel").loc[panels]
    axes[1].errorbar(
        g.minus_strict,
        y,
        xerr=[g.minus_strict - g.diff_lo, g.diff_hi - g.minus_strict],
        color=palette[2],
        label="Difference",
        fmt="D",
        ms=5,
        elinewidth=1.4,
        capsize=2.5,
    )
    axes[0].set_xlabel("Slope")
    axes[1].set_xlabel("Paired difference")
    axes[0].set_ylabel("Training panel")
    axes[0].set_title("A   Projection slope", loc="left", fontweight="bold", fontsize=10)
    axes[1].set_title("B   Equalities minus success", loc="left", fontweight="bold", fontsize=10)
    fig.legend(loc="lower left", ncol=3, frameon=False, bbox_to_anchor=(0.01, 0))
    fig.text(0.98, 0.052, "95% intervals", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.8)
    warnings = render(fig, out, "contrast")
    deadlines = pd.read_csv(out / "deadline.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 2.75), sharex=True, sharey=True)
    for i, (ax, panel, label) in enumerate(
        zip(axes, panels[1:], ["A   Online 480   /   Math3", "B   Online 640   /   Math5"], strict=True)
    ):
        g = deadlines[deadlines.panel == panel]
        x = g.deadline.to_numpy() / 1024
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color=fv.NEUTRALS["baseline"], lw=0.75)
        ax.fill_between(x, g.net_lo.to_numpy() * 100, g.net_hi.to_numpy() * 100, color=palette[0], alpha=0.16, lw=0)
        ax.plot(x, g.net * 100, color=palette[0], marker="o", ms=4, lw=1.5, label="Student vs. teacher")
        ax.plot(x, g.teacher * 100, color=palette[1], marker="s", ms=3.4, lw=1.3, ls="--", label="Teacher vs. teacher")
        ax.set_xticks([2, 8, 16, 24, 31])
        ax.set_yticks([-2, 0, 2, 4])
        ax.set_ylim(-2.6, 5)
        ax.set_xlim(1, 32)
        ax.set_xlabel("Deadline (1,024 tokens)")
        ax.grid(axis="y", alpha=0.20)
        ax.set_title(label, loc="left", fontweight="bold", fontsize=10)
    axes[0].set_ylabel("Similarity gap × 100")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(0.01, 0))
    fig.text(0.98, 0.05, "Shading    /    pointwise 95% intervals", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.5)
    warnings += render(fig, out, "deadlines")
    print(warnings)
    return any(fv.RENDER_RULES.get(s.split()[0], "error") == "error" for s in warnings)


def render(fig, out, name):
    fig.canvas.draw()
    warnings = fv.audit(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / (name + "." + ext), dpi=200)
    plt.close(fig)
    return warnings


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("tables"))
    raise SystemExit(plot(cli.parse_args().out))
