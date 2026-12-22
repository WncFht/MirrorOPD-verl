# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw coverage curves separately at the largest supported k in each benchmark."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import pandas as pd


def draw(folder):
    fv.apply_rc("paper", fontsize=10)
    colors = fv.series_colors("paper", 3)
    df = pd.read_csv(folder / "pass_all.csv")
    df = df[(df.rule == "prefix") & df.model.isin(["S7", "C7", "R"])]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.1), layout="constrained")
    axes = axes.ravel()
    for idx, (task, k) in enumerate(
        [("MATH-500", 4), ("AMC23", 32), ("AMC23", 1), ("AIME24", 32), ("AIME25", 32), ("AIME26", 32)]
    ):
        ax = axes[idx]
        for key, lab, color, mark in zip(
            ["R", "C7", "S7"],
            ["Current 16K", "Current 7K", "Initial 7K"],
            [colors[2], colors[0], colors[1]],
            ["s", "o", "^"],
            strict=True,
        ):
            d = df[(df.model == key) & (df.task == task)].sort_values("cap_k")
            assert len(d) == 8
            ax.plot(d.cap_k, d[f"pass@{k}"], color=color, lw=1.45, marker=mark, ms=3.5, label=lab)
        fv.apply_frame(ax, "open")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.28)
        ax.set_title(f"{task}    pass@{k}", fontsize=11, loc="left")
        ax.set_xticks([2, 8, 12, 16, 20, 24])
        ax.set_xlabel("Budget (1,024 tokens)")
        ax.set_ylabel("Coverage (%)")
        ax.set_ylim(0, 102)
        if idx == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "coverage", folder, formats=["png", "pdf"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
