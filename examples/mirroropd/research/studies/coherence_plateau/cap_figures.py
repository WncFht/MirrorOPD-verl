# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render paired budget curves and the two long training trajectories."""

import argparse
import re
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
from cap_panels import read


def canvas(titles):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), layout="constrained")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", pad=11, fontsize=12)
        fv.apply_frame(ax, "open")
        ax.grid(axis="y", alpha=0.28)
        ax.set_axisbelow(True)
    return fig, axes


def finish(fig, folder, name):
    fig.canvas.draw()
    print(name, fv.audit(fig))
    fv.save(fig, name, folder, formats=["png", "pdf"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    fv.apply_rc("paper", fontsize=10)
    colors = fv.series_colors("paper", 4)
    rows = read(folder / "math5_pairs.csv")
    fig, axes = canvas(["a   Training cap at fixed source", "b   Source at fixed training cap"])
    for ax, (a, b), label, color in zip(
        axes,
        [("C7", "R"), ("S7", "C7")],
        ["Current 7K minus current 16K", "Initial 7K minus current 7K"],
        colors[:2],
        strict=True,
    ):
        series = [
            r
            for r in rows
            if r["a"] == a and r["b"] == b and r["measure"].startswith("s") and r["measure"][1:].isdigit()
        ]
        x = [int(r["measure"][1:]) for r in series]

        def vec(key, series=series):
            return [float(r[key]) for r in series]

        fv.mark_neutral(ax.axhline(0, color=fv.NEUTRALS["baseline"], lw=0.85, ls="--"))
        ax.fill_between(x, vec("curve_lo"), vec("curve_hi"), color=color, alpha=0.18, lw=0)
        ax.plot(x, vec("delta"), marker="o", ms=4, color=color, label=label)
        ax.set(
            xlabel="Evaluation budget (1,024 tokens)",
            ylabel="Strict accuracy difference (pp)",
            ylim=(-6.3, 5.1),
            xticks=[2, 4, 8, 12, 16, 20, 24],
        )
        ax.legend(loc="upper left", frameon=False, fontsize=10)
    finish(fig, folder, "paired")
    paths = {r["key"]: r["path"] for r in read(folder / "manifest.csv")}
    series = {"fkl": [], "rkl": []}
    for r in read(folder / "panels.csv"):
        match = re.search(
            r"960u-20261204-evaluations/checkpoints/qwen4bi-(.kl)-full-b256-r16-u(\d+)/results$", paths[r["key"]]
        )
        if match and r["panel"] == "math3" and r["budget"] == "native":
            series[match[1]].append((int(match[2]), float(r["raw"]), float(r["correct"]), float(r["repeat"])))
    fig, axes = canvas(["a   Forward KL", "b   Reverse KL"])
    for ax, points in zip(axes, series.values(), strict=True):
        x, raw, strict, rep = np.array(sorted(points)).T
        assert len(x) == 60 and min(rep) >= 0
        ax.plot(x, raw, color=colors[0], lw=1.4, label="Original score")
        ax.plot(x, strict, color=colors[2], ls="--", lw=1.4, label="Stopped and correct")
        ax.set(
            xlabel="Optimizer updates",
            ylabel="Math3 accuracy (%)",
            ylim=(59, 69),
            xticks=[16, 160, 320, 480, 640, 800, 960],
        )
        ax.legend(loc="lower right", fontsize=10, frameon=False)
    finish(fig, folder, "longitudinal")


if __name__ == "__main__":
    main()
