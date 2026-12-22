# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw paired budget differences, training paths and late-score decomposition."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, name, out):
    for ax in fig.axes:
        fv.apply_frame(ax, "open")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.19)
    fig.canvas.draw()
    print(name, fv.audit(fig))
    fv.save(fig, name, out, formats=["png", "pdf"])
    plt.close(fig)


def main(out):
    fv.apply_rc("paper", fontsize=10)
    data = pd.read_csv(out / "summary.csv")
    paired = pd.read_csv(out / "paired.csv")
    parts = pd.read_csv(out / "increments.csv")
    colors = fv.series_colors("paper", 4)
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.45), layout="constrained")
    for ax in axes:
        ax.set_xticks([2, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel("Test budget (K tokens)")
    ax = axes[0]
    ax.set_title("FKL at update 160", loc="left")
    for k, name, c, m in zip(
        ["TT160", "TC160", "C160"],
        ["Teacher throughout", "Teacher then current", "Current throughout"],
        colors[:3],
        ["o", "s", "^"],
        strict=True,
    ):
        sub = data[data.model == k]
        ax.plot(sub.cap, sub.prefix, label=name, marker=m, ms=4, color=c, lw=1.45)
    ax.set_ylim(20, 54)
    ax.set_ylabel("Math5 prefix score (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax = axes[1]
    ax.set_title("Switch minus same-source control", loc="left")
    ax.axhline(0, color="black", alpha=0.4, lw=0.85, ls="--")
    for metric, label, c, m in [
        ("prefix", "Rescored prefix", colors[1], "s"),
        ("strict", "Natural stop", colors[0], "o"),
    ]:
        x = paired.query("a=='TC160' & b=='TT160' & metric==@metric")
        ax.fill_between(x.cap.to_numpy(), x.sim_lo.to_numpy(), x.sim_hi.to_numpy(), alpha=0.13, color=c)
        ax.plot(x.cap, x["diff"], marker=m, color=c, label=label, ms=4, lw=1.4)
    ax.set_ylim(-6, 10)
    ax.set_ylabel("Score difference (pp)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "teacher-switch", out)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.65), layout="constrained")
    for ax, (metric, title) in zip(axes, [("prefix", "Rescored at 24K"), ("pass4", "Pass@4 at 24K")], strict=True):
        ax.set_title(title, loc="left")
        for ids, label, c, m in [
            (["C80", "C160", "C240", "C320"], "Current", colors[2], "^"),
            (["T80", "TT160"], "Teacher", colors[0], "o"),
            (["T80", "TC160", "TC240", "TC320", "TC400", "TC480"], "Switch after 80", colors[1], "s"),
        ]:
            steps = [80 * i for i in range(1, len(ids) + 1)]
            y = data[data.cap == 24].set_index("model").loc[ids, metric]
            ax.plot(steps, y, label=label, color=c, marker=m, lw=1.4, ms=4)
        ax.set_xticks([80, 160, 240, 320, 400, 480])
        ax.set_xlabel("Optimizer updates")
        ax.set_ylabel("Math5 (%)")
        ax.set_ylim(40, 66)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "teacher-history", out)
    fig, ax = plt.subplots(figsize=(8.2, 3.5), layout="constrained")
    pairs = [("TC160", "TT160"), ("C7", "R"), ("S7", "C7"), ("R512", "R")]
    for i, (metric, label, m) in enumerate(
        [
            ("exposure", "Still generating", "s"),
            ("quality", "Conditional net gain", "o"),
            ("unpaired", "No shared support", "^"),
        ]
    ):
        rows = parts.query("start==8 & end==24 & metric==@metric").set_index(["a", "b"]).loc[pairs]
        y = rows["mean"].to_numpy()
        ax.errorbar(
            np.arange(4) + 0.195 * (i - 1),
            y,
            yerr=[y - rows.lo, rows.hi - y],
            color=colors[i],
            fmt=m,
            label=label,
            ms=5,
            capsize=0,
            lw=1.2,
        )
    ax.set_xticks(np.arange(4), ["TC − TT", "C7 − R", "S7 − C7", "R512 − R"])
    ax.set_ylabel("Contribution (pp)")
    ax.axhline(0, color="black", alpha=0.4, ls="--", lw=0.9)
    ax.set_xlabel("Training contrasts at update 160")
    ax.set_title("Extra score gained from 8K to 24K", loc="left")
    ax.set_ylim(-1.8, 4.5)
    ax.legend(frameon=False, ncols=3, loc="upper center", fontsize=9)
    save(fig, "late-gains", out)

    paper = pd.read_csv(out / "ropd.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.45), layout="constrained")
    caps = [4, 8, 16, 24, 32]
    for ax, first in zip(axes, ["Current", "Initial"], strict=True):
        for label, c, mark in zip(["Initial", "Current", "Recent"], colors[:3], ["o", "s", "^"], strict=True):
            z = paper.query("first40==@first & last20==@label")
            if len(z):
                ax.plot(caps, z[[str(i) for i in caps]].to_numpy()[0], color=c, marker=mark, ms=4, lw=1.5, label=label)
        ax.set_xticks(caps)
        ax.set_ylim(11, 33)
        ax.set_title(f"First 40 updates: {first}", loc="left")
        ax.set_ylabel("Eight-task accuracy (%)")
        ax.set_xlabel("Test budget (K tokens)")
        ax.legend(title="Last 20 updates", loc="lower right", frameon=False, fontsize=9, title_fontsize=9)
    save(fig, "ropd", out)

    endpoints = pd.read_csv(out / "ropd-endpoints.csv")
    scan = pd.read_csv(out / "ropd-onset.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), layout="constrained")
    ax = axes[0]
    ax.set_title("R-OPD minus Current (one run)", loc="left", fontsize=11)
    ax.axhline(0, color="black", alpha=0.4, ls="--", lw=0.9)
    for i, size in enumerate(["0.6B", "1.7B", "8B"]):
        z = endpoints[endpoints["size"] == size].set_index("method")[[str(c) for c in caps]]
        ax.plot(caps, z.loc["R-OPD"] - z.loc["Current"], color=colors[i], marker="os^"[i], label=size, lw=1.4, ms=4)
    ax.set_xticks(caps)
    ax.set_xlabel("Test budget (K tokens)")
    ax.set_ylim(-5, 7)
    ax.set_ylabel("Difference (pp)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax = axes[1]
    ax.set_title("0.6B, three data orders", loc="left", fontsize=11)
    for i, k in enumerate(["16", "32"]):
        ax.plot(
            scan.iteration[:-1].astype(int), scan[k][:-1], label=k + "K fixed", marker="os"[i], color=colors[i], ms=4
        )
        ax.axhline(scan[k].iloc[-1], color=colors[i], ls="--", lw=1.15, label=k + "K adaptive")
    ax.set_xlim(-0.6, 15.6)
    ax.set_ylim(22, 32)
    ax.set_xticks([0, 4, 5, 6, 7, 8, 10, 12, 15])
    ax.set_xlabel("Current iterations before replay")
    ax.set_ylabel("Eight-task accuracy (%)")
    ax.legend(loc="lower center", ncols=2, frameon=False, fontsize=8.8)
    save(fig, "ropd-control", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
