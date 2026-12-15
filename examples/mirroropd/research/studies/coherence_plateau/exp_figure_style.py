# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared paper figure formatting and backup handling."""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from examples.mirroropd import paths

OUT = paths.MIRROROPD_ROOT / "docs/paper/figures/coherence-20261209"
INK, GRAY, BLUE, TEAL, CORAL, VIOLET, ORANGE, GREEN, PINK = (
    "#18283c",
    "#56687d",
    "#2565ab",
    "#087f7a",
    "#c44637",
    "#7654bb",
    "#ce7117",
    "#348441",
    "#b33676",
)
OBJECTIVES = dict(
    zip(
        ("RKL", "FKL", "EOPD", "TV", "TopQ", "TOP-D", "Switch"),
        (BLUE, CORAL, VIOLET, TEAL, ORANGE, GRAY, GREEN),
        strict=True,
    )
)


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelpad": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#dfe6ed",
            "grid.linewidth": 0.75,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "lines.markeredgewidth": 0.7,
            "lines.markeredgecolor": "white",
        }
    )


def header(fig, title, subtitle):
    fig.text(0.035, 0.975, title, fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.975 - 0.36 / fig.get_figheight(), subtitle, fontsize=11, color=GRAY, va="top")


def save(fig, stem, note=""):
    if note:
        fig.text(0.035, 0.022, note, fontsize=10, color=GRAY, va="bottom")
    path = OUT / f"{stem}.png"
    backup = path.with_suffix(".v1.png")
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=190, facecolor="white")
    tmp.replace(path)
    plt.close(fig)
    print(path.name, flush=True)


def key(label, color, marker="o", line=False):
    return Line2D([], [], label=label, color=color, marker=marker, ls="-" if line else "none", ms=8)


def legend(fig, handles, y, ncol=None):
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or len(handles),
        columnspacing=1.3,
        handletextpad=0.45,
        handlelength=1.6,
        borderaxespad=0,
    )


def dot(ax, value, y, ci, c, marker="o"):
    ax.hlines(y, *ci, color=c, lw=1.65)
    ax.plot(value, y, marker, color=c, ms=7)
