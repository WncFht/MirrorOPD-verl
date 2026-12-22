# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the source experiment and the partially observed stopping interventions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import fvstyle as fv
except ImportError:
    fv = None
if fv:
    fv.apply_rc("paper", fontsize=9.5)
    C = fv.series_colors("paper", 5)
else:
    C = ["#398EAA", "#E87A31", "#C44A59", "#795BAF", "#56A355"]
    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})


def finish(fig, axs, name, folder, legend, cols):
    for ax in axs:
        ax.grid(axis="y", alpha=0.32)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.9)
    fig.legend(*legend.get_legend_handles_labels(), ncol=cols, loc="lower center", frameon=False, fontsize=9.25)
    fig.canvas.draw()
    if fv:
        print(name, fv.audit(fig, scoped_ignore=[("facet-ylim-mismatch", k) for k in range(1, len(axs))]))
    fig.savefig(folder / (name + ".pdf"), dpi=400)
    plt.close(fig)


def draw(root):
    folder = root / "manuscript/figures"
    folder.mkdir(exist_ok=True, parents=True)
    table = root / "tables"
    x = pd.read_csv(root / "input/taskpanel.csv.gz").query('u==640 and pair!="Q"')
    fig, ax = plt.subplots(1, 3, figsize=(7.65, 3.08))
    for i, (src, lab) in enumerate([("S", "Current student"), ("S0", "Initial student"), ("T", "Teacher")]):
        d = x.query("source==@src").copy()
        bs = [4, 8, 12, 16, 24, 31]
        gaps = []
        for b in bs:
            d["y"] = d.reason.eq("stop") * d.grade * d.length.le(b * 1024) * 100
            vals = (
                d.groupby(["ds", "id", "pair"])
                .y.agg(["mean", "max"])
                .groupby(["pair", "ds"])
                .mean()
                .groupby("pair")
                .mean()
            )
            gaps.append((vals.loc["J"] - vals.loc["P"]).to_numpy())
        style = dict(color=C[i], label=lab, lw=1.6, ms=4, marker=["o", "s", "^"][i], linestyle=["-", "--", "-"][i])
        for j in range(2):
            ax[j].plot(bs, np.array(gaps)[:, j], **style)
        s = pd.read_csv(table / "joined.csv").query("source==@src and pair!='Q'").set_index("pair")
        vals = s.loc[["J", "P"], "Q"]
        ax[2].plot(
            np.arange(2) + 0.20 * (i - 1), vals, marker=style["marker"], ls="none", ms=5.5, color=C[i], label=lab
        )
    for j in range(2):
        ax[j].set_xticks([4, 8, 16, 24, 31])
        ax[j].set_xlabel("Test cap (K tokens)")
        ax[j].set_ylabel(["J − P accuracy (pp)", "J − P pass@4 (pp)"][j])
        ax[j].axhline(0, lw=1, c="#85898F", ls=":")
        ax[j].set_ylim(-4, 28)
    ax[2].set_xticks([0, 1], ["JustRL", "Polaris"])
    ax[2].set_xlim(-0.5, 1.5)
    ax[2].set_xlabel("Teacher")
    ax[2].set_ylabel("Success if live at 8K (%)")
    ax[2].set_ylim(0, 33)
    finish(fig, ax, "source-response", folder, ax[0], 3)
    fig, ax = plt.subplots(1, 2, figsize=(7.65, 3.16))
    d = pd.read_csv(table / "oracle.csv", dtype={"cut": str})
    group = d.query("cut=='8192'").set_index("metric")
    cats = ["SS_low", "SC_low", "mix", "odds10", "suppress", "CC_low"]
    y = group.loc[cats, "est"].to_numpy()
    ax[0].barh(range(6), y, color=["#85898F", "#85898F", C[0], C[1], C[2], "#85898F"], height=0.64)
    for i, v in enumerate(y):
        ax[0].text(v + 0.45, i, f"{v:.1f}", va="center", fontsize=9)
    ax[0].set_yticks(range(6), ["S7", "Swap stop", "Oracle mix", "10× odds", "Allow delay", "C7"])
    ax[0].set_ylim(5.65, -0.7)
    ax[0].set_xlim(0, 30)
    ax[0].set_xlabel("Strict accuracy after 8K prefix (%)")
    grid = pd.read_csv(table / "oracle_grid.csv")
    for i, (key, lab) in enumerate([("mix", "Oracle mix"), ("odds10", "10× odds"), ("suppress", "Allow delay")]):
        z = grid[grid.metric == key + "_gap"].sort_values("cut")
        ax[1].errorbar(
            np.arange(3) + (i - 1) * 0.18,
            z.est,
            yerr=[z.est - z.grid_lower, z.grid_upper - z.est],
            color=C[i],
            capsize=0,
            fmt=["o", "s", "^"][i],
            ms=5,
            label=lab,
        )
    ax[1].axhline(0, lw=1, c="#85898F", ls="--")
    ax[1].set_xticks([0, 1, 2], ["4K", "8K", "12K"])
    ax[1].set_xlim(-0.49, 2.49)
    ax[1].set_ylabel("C7 minus upper bound (pp)")
    ax[1].set_xlabel("Prefix length, then 8K more")
    finish(fig, ax, "stop-limit", folder, ax[1], 3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    draw(p.parse_args().root)
