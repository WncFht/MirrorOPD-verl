# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Visualize fixed-label recovery, common-position composition, and individual case gradients."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def paired(ax, x, names, stat):
    for j, (obj, c, mark) in enumerate(zip(["rkl", "fkl"], fv.series_colors("paper", 2), ["o", "s"], strict=True)):
        d = x[x.objective == obj].set_index("group").loc[names]
        y = np.arange(len(names)) + (j * 2 - 1) * 0.13
        err = np.stack((d[stat] - d[stat + "_lo"], d[stat + "_hi"] - d[stat]))
        ax.errorbar(d[stat], y, xerr=err, fmt=mark, capsize=2, color=c, label=obj.upper(), lw=1.3, ms=4)
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    fv.mark_neutral(ax.axvline(0, color=fv.NEUTRALS["baseline"], lw=0.85, ls="--"))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.23)
    fv.apply_frame(ax, "open")


def figures(folder):
    fv.apply_rc("paper", fontsize=10)
    d = pd.read_csv(folder / "frozen_groups.csv")
    d = d[(d.start == 0) & (d.end == 960) & (d.weight == "balanced")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), layout="constrained")
    paired(axes[0], d[d.axis == "G"], ["G0", "G1", "G2", "G3", "G4"], "dtv")
    axes[0].set_title("a    Fixed initial group", loc="left", fontsize=11)
    axes[0].legend(loc="lower right", frameon=False)
    axes[0].set_xlabel("TV reduction by step 960")
    sub = ["sharp_miss_saturated", "sharp_miss_active", "same_sharp", "soft_same", "soft_disagree"]
    paired(axes[1], d[d.axis == "sub"], sub, "dtv")
    axes[1].set_yticks(
        np.arange(len(sub)), ["G1   weak R", "G1   active R", "G2   same top", "G3   same top", "G3   split top"]
    )
    axes[1].set_xlabel("TV reduction by step 960")
    axes[1].set_title("b    Gradient strength and top choices", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xlim(-0.045, 0.37)
        ax.set_ylim(len(ax.get_yticks()) - 0.5, -0.5)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "geometry_recovery", folder, formats=["png", "pdf"])
    plt.close(fig)
    c = pd.read_csv(folder / "case_rkl_parts.csv")
    groups = c[(c.model == "rkl-u960")].groupby(["sequence", "layer"])[["r2", "f2", "rf"]].sum()
    groups["cos"] = groups.rf / np.sqrt(groups.r2 * groups.f2)
    groups["ratio"] = np.sqrt(groups.f2 / groups.r2)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.4), layout="constrained")
    for i, label, c in zip(
        [438, 623, 164], ["Now / Therefore", "z / 3", "how many"], fv.series_colors("paper", 3), strict=True
    ):
        z = groups.loc[i]
        assert len(z) == 28
        for ax, k in zip(axes, ["cos", "ratio"], strict=True):
            ax.plot(z.index + 1, z[k], lw=1.55, color=c, label=label)
    for ax in axes:
        fv.apply_frame(ax, "open")
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28])
        ax.set_xlim(0.6, 28.4)
    fv.mark_neutral(axes[0].axhline(0, color=fv.NEUTRALS["baseline"], ls="--", lw=0.85))
    axes[0].set_ylim(-1.07, 1.36)
    axes[0].set_yticks([-1, -0.5, 0, 0.5, 1])
    axes[0].set_xlabel("Transformer layer")
    axes[0].set_ylabel("R / F gradient cosine")
    axes[0].legend(loc="upper center", ncols=3, frameon=False, fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Transformer layer")
    axes[1].set_ylabel("Norm ratio   F / R")
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "case_layers", folder, formats=["png", "pdf"])
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    figures(cli.parse_args().folder)
