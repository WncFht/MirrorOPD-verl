# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot the three different diagnostics from the scripts/nonstationary.py tables."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import OUT_DIR, STUDY


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else STUDY / "scaling-results"
    out = OUT_DIR / "fsl_nonstationary_diagnostics.png"
    df = pd.read_csv(root / "outer.csv")
    points = pd.read_csv(root / "outside.csv")
    coef = pd.read_csv(root / "params.csv").query("group=='F5' and key=='initial' and m==1").iloc[0]
    blue, red, ink = "#116C88", "#BE4D2B", "#162940"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, title in zip(
        (a, b, c),
        ("A   F100  |  LR extrapolation", "B   R20  |  Changing batches", "C   Early length and Math5"),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=14)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BCC9D3")
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="y", color="#E0E8EF", linewidth=0.7)
        ax.set_axisbelow(True)
    for ax, run in [(a, "F100"), (b, "R20")]:
        x = df[(df.run == run) & df.u.between(48, 160)]
        ax.plot(x.u, x.initial, "o-", color=blue, ms=4, label="Frozen initial")
        ax.set_xlabel("Completed updates")
        ax.set_xticks([48, 80, 112, 144, 160])
        ax.set_ylabel("FKL" if ax == a else "RKL")
        if ax == a:
            y = np.exp(coef.c0 - coef.c1 * np.log(x.u / 80) - coef.c2 * np.log(100))
            ax.plot(x.u, y, "--", color=red, label="M1 trained on F1, F3, F5")
            ax.set_ylim(0.115, 0.225)
        else:
            ax.plot(x.u, x.train, "s-", color=red, ms=4, label="Fresh batch loss")
            ax.set_ylim(0.19, 0.29)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    offsets = {
        "F3": (7, -1),
        "F1": (4, 6),
        "R1": (-6, -11),
        "R3": (0, -13),
        "F10": (-11, 7),
        "R2": (8, 1),
        "F5": (-6, -12),
        "R5": (-17, 4),
        "R20": (-22, -9),
        "R10": (-21, -8),
        "F100": (-29, 4),
    }
    for r in points.itertuples():
        x, y = r.spike / 1000, r.math * 100
        c.scatter(x, y, color=blue if r.run.startswith("F") else red, s=23)
        c.annotate(r.run, (x, y), xytext=offsets[r.run], textcoords="offset points", fontsize=8)
    c.set(xlabel="Peak mean length through u48 (k tokens)", ylabel="Math5 at u160 (%)", ylim=(36, 51), xlim=(5, 17))
    fig.savefig(out, dpi=180)


if __name__ == "__main__":
    main()
