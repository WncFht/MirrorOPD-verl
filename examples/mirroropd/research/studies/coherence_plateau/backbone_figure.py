# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Changes in held-out KL gains at equal displacement, under alternative ablations."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(folder):
    fv.apply_rc("paper", fontsize=10)
    groups = pd.read_csv(folder / "omit_effects.csv").query("mode=='finite' and target==objective")
    rock = pd.read_csv(folder / "rock_effects.csv").query(
        "mode=='finite' and target==objective and baseline=='matched' and rule=='input'"
    )
    models = [f"{family}-{u}" for family in ["rkl", "fkl"] for u in [80, 320, 960]]
    fig, axes = plt.subplots(1, 2, figsize=(8.45, 3.7), layout="constrained")
    y = np.arange(len(models))
    for ax, items, title in zip(
        axes,
        [
            [(groups[groups.omit == "G2"], "Omit G2"), (groups[groups.omit == "G1"], "Omit G1")],
            [(rock, "Rock vs matched")],
        ],
        ["a    Relative to all positions", "b    Relative to matched removal"],
        strict=True,
    ):
        for j, ((df, label), color, marker) in enumerate(
            zip(items, fv.series_colors("paper", 3), ["o", "s"], strict=False)
        ):
            d = df.set_index("model").loc[models]
            ci = np.stack((d.delta - d.sim_lo, d.sim_hi - d.delta)) * 1000
            ax.errorbar(
                d.delta * 1000,
                y + (j - (len(items) - 1) / 2) * 0.23,
                xerr=ci,
                ls="none",
                label=label,
                color=color,
                marker=marker,
                ms=4.5,
                lw=1.4,
            )
        ax.set_yticks(y, [s.upper().replace("-", " u") for s in models])
        ax.set_xlim(-5.5, 4)
        ax.set_ylim(5.55, -1.25)
        ax.set_xlabel("Change in KL gain (10⁻³ nat)")
        ax.set_ylabel("Checkpoint")
        ax.set_title(title, loc="left", fontsize=10.8)
        ax.grid(axis="x", alpha=0.18)
        fv.mark_neutral(ax.axvline(0, color=fv.NEUTRALS["baseline"], lw=0.85, ls="--"))
        fv.apply_frame(ax, "open")
        ax.legend(loc="upper left", frameon=False, ncols=2, fontsize=9.2)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "backbone", folder, formats=["png"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    draw(parser.parse_args().folder)
