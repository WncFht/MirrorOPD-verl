# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Raw EOS probability at the same ending. Change the writer in the second panel."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder, mode):
    fv.apply_rc("paper", fontsize=10)
    fig, ax = plt.subplots(figsize=(7.6, 3.45), layout="constrained")
    if mode == "base":
        d = pd.read_csv(folder / "comparisons.csv")
        d = d[d.metric == "terminal_prob"]
        models = ["initial", "T", "R", "C7", "R512", "S7", "S4"]
        trial = [("short", "Short ending"), ("long", "Long ending")]
        xlab = "Reader of the fixed R endings"
    else:
        d = pd.read_csv(folder / "report.csv")
        d = (
            d[(d.measure == "stop") & (d.panel == "mean")]
            .drop(columns="panel")
            .rename(columns={"reader": "name", "writer": "panel"})
        )
        models = ["initial", "T", "R", "C80", "C7", "S80", "S7", "S4"]
        trial = [(p, p + " endings") for p in ["R", "C7", "S7"]]
        xlab = "Reader of the same endings"
    for j, ((panel, label), c, marker) in enumerate(
        zip(trial, fv.series_colors("paper", len(trial)), ["o", "s", "^"], strict=False)
    ):
        subset = d[d.panel == panel].set_index("name").loc[models]
        xs = np.arange(len(models)) + 0.18 * (j - (len(trial) - 1) / 2)
        err = np.stack([subset.value - subset.lo, subset.hi - subset.value])
        ax.errorbar(
            xs, 100 * subset.value, yerr=100 * err, marker=marker, color=c, lw=1.3, capsize=0, label=label, ls="none"
        )
    ax.set_xticks(range(len(models)), models)
    ax.set_ylim(0, 120)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Stop probability (%)")
    ax.set_xlabel(xlab)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncols=len(trial), loc="upper center", frameon=False, fontsize=9.4)
    fv.apply_frame(ax, "open")
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "stop-" + mode, folder, formats=["png"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--mode", choices=["base", "cross"], default="base")
    a = p.parse_args()
    plot(a.folder, a.mode)
