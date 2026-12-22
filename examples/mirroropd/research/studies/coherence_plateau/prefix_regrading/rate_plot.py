# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare complete LR readouts by step and metric, leaving unmeasured cells blank."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullLocator


def run(d):
    fv.apply_rc("paper", fontsize=10)
    df = pd.read_csv(d / "rates.csv")
    fig, grid = plt.subplots(3, 2, figsize=(8.15, 8.4), layout="constrained")
    labels = {"c24": ("Math5 at 24K", (30, 52)), "c8": ("Math5 at 8K", (30, 52)), "ood3": ("OOD3", (17, 45))}
    for row, obj in enumerate(["rkl", "fkl"]):
        for ax, (k, (title, ylim)) in zip(grid[:, row], labels.items(), strict=True):
            for step, c, mark in zip([32, 80, 160], fv.series_colors("paper", 3), ["s", "^", "o"], strict=True):
                x = df[(df.objective == obj) & (df.step == step)].sort_values("lr_in_1e6")
                ax.plot(x.lr_in_1e6, x[k], marker=mark, label=f"u{step}", color=c, ms=4, lw=1.35)
            fv.apply_frame(ax, "open")
            if k == "c24":
                ax.set_title(f"{obj.upper()} training", loc="left", fontsize=11)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 3, 5, 10, 20, 100], labels=["1", "2", "3", "5", "10", "20", "100"])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("Learning rate  (× 10⁻⁶)")
            ax.set_xlim(0.85, 125)
            ax.set_ylim(*ylim)
            ax.set_ylabel(f"{title} (%)")
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            if row == 0 and k == "c24":
                ax.legend(loc="lower left", ncols=3, frameon=False, fontsize=9.4, handlelength=1.5, columnspacing=0.9)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "lr-accuracy", d, formats=["png", "pdf"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
