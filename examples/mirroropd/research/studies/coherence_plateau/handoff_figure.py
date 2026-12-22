# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Experimental crossover across shared unfinished prefixes. Each cell is a task macro-average."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def figure(out):
    fv.apply_rc("paper", fontsize=10)
    table = pd.read_csv(out / "summary.csv")
    table = table[(table.panel == "joint") & (table.task == "macro")]
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.9), layout="constrained")
    labels = ["R", "C7", "S7", "T"]
    for ax, (k, title, mx) in zip(
        axes.flat,
        [
            ("score", "a    Extracted answer (%)", 50),
            ("strict", "b    Correct and stopped (%)", 50),
            ("stop", "c    Natural stop (%)", 100),
            ("extra_tokens", "d    Mean new tokens", 8192),
        ],
        strict=True,
    ):
        v = table.pivot(index="arm", columns="solver", values=k).loc[["R", "C7", "S7", "fresh"], labels].to_numpy()
        ax.imshow(v, cmap=fv.ramp_cmap("seq"), vmin=0, vmax=mx, aspect="auto", alpha=0.61)
        for i, j in np.ndindex(v.shape):
            fmt = ",.0f" if k == "extra_tokens" else ".1f"
            ax.text(j, i, format(v[i, j], fmt), ha="center", va="center", color=fv.NEUTRALS["vink"], fontsize=10)
        ax.set_title(title, loc="left", fontsize=10.6)
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), ["R", "C7", "S7", "Restart"])
        ax.set_xlabel("Answering model")
        ax.set_ylabel("Prefix")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "handoff", out, formats=["png"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    figure(p.parse_args().folder)
