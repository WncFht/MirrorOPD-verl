# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired online R1 trajectories and the sharp-versus-wait projection diagnostic."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(out):
    fv.apply_rc("paper", fontsize=9)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.85))
    data = pd.read_csv(out / "wait_rates.csv").query("panel=='online480'").set_index("arm")
    kl = pd.read_csv(out / "r1_heldout.csv")
    x = np.arange(0, 481, 48)
    colors = fv.series_colors("paper", 3)
    for i, (arm, label) in enumerate([("J", "JustRL"), ("P", "Polaris")]):
        sub = data.loc[["S0", *[f"{arm}-{u}" for u in x[1:]]]]
        part = kl[kl.teacher == label.lower()].set_index("u").loc[x]
        values = [sub.early * 100, sub.strict * 100, part.initial_rkl]
        for ax, y in zip(axes, values, strict=True):
            ax.plot(x, y, color=colors[i], lw=1.7, marker="o" if not i else "s", ms=3.5, label=label)
    for ax, title in zip(axes, ["Early ‘wait’ (%)", "Strict accuracy (%)", "RKL on initial prefixes"], strict=True):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Optimizer updates")
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xticks([0, 144, 288, 480])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Responses (%)")
    axes[1].set_ylabel("Success (%)")
    axes[2].set_ylabel("Nats per token")
    axes[2].set_yscale("log")
    axes[0].set_ylim(72, 88)
    axes[1].set_ylim(58, 80)
    axes[0].set_yticks([72, 76, 80, 84, 88])
    axes[1].set_yticks([60, 65, 70, 75, 80])
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0.025, 0))
    fig.text(
        0.98, 0.05, "R1-1.5B    /    Math3    /    570 questions    /    first 2,048 characters", ha="right", fontsize=8
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.05)
    fig.canvas.draw()
    # Each axis is a distinct quantity, with a log scale for the last one.
    warnings = fv.audit(fig, scoped_ignore=[("facet-ylim-mismatch", 1), ("facet-ylim-mismatch", 2)])
    print(warnings)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("wait." + ext), dpi=200)
    return any(fv.RENDER_RULES.get(s.split()[0], "error") == "error" for s in warnings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("tables"))
    raise SystemExit(plot(cli.parse_args().out))
