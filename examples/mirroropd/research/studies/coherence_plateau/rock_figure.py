# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Distinguish Pr(mask | G), Pr(G | mask), and share of loss masked by geometry."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(root):
    fv.apply_rc("paper", fontsize=10)
    frame = pd.read_csv(root / "rock_groups_cpu.csv")
    frame = frame.query("bank=='fixed' & rule=='code' & group!='all'")
    colors = fv.series_colors("paper", 3)
    fig, axes = plt.subplots(2, 1, figsize=(8.35, 5.2), layout="constrained")
    for ax, arm in zip(axes, ["rkl", "fkl"], strict=True):
        d = frame[frame.model == arm + "-960"].sort_values("group")
        assert len(d) == 5
        labels = ["Fraction masked in group", "Group share of mask", arm.upper() + " share of masked loss"]
        for i, k in enumerate(["coverage", "within_mask", arm + "_within"]):
            x = np.arange(5) + (i - 1) * 0.252
            b = ax.bar(x, d[k], width=0.229, color=colors[i], label=labels[i])
            ax.bar_label(b, fmt="%.1f", padding=1.5, fontsize=9.2)
        ax.set_xticks(np.arange(5), d.group)
        ax.set_xlabel("Current geometry")
        ax.set_ylabel("Share (%)")
        ax.set_ylim(0, 101)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.legend(frameon=False, ncols=3, loc="upper center", fontsize=9.1, handlelength=1.2, columnspacing=1.45)
        ax.set_title(arm.upper() + " training    /    u960", loc="left", fontsize=10.7)
        fv.apply_frame(ax, "open")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "rock-groups", root, formats=["png"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    plot(cli.parse_args().out)
