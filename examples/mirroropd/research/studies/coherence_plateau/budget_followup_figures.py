# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot FKL writer/solver effects, stopping swaps and scheduled cap readouts."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path, name):
    for ax in fig.axes:
        fv.apply_frame(ax, "open")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.16)
    fig.canvas.draw()
    print(name, fv.audit(fig))
    fv.save(fig, name, path, formats=["png", "pdf"])
    plt.close(fig)


def teacher(path):
    colors = fv.series_colors("paper", 4)
    frame = pd.read_csv(path / "with-restart.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.75), layout="constrained")
    for ax, metric, title in zip(axs, ["score", "done"], ["Correct after handoff", "Natural completion"], strict=True):
        for i, k in enumerate(["TtoT", "TtoC", "oldF", "T"]):
            x = frame.query("solver==@k").set_index("arm").loc[["TtoT", "TtoC", "oldF", "fresh"]]
            ax.scatter(
                np.arange(4) + (i - 1.5) * 0.14,
                x[metric],
                color=colors[i],
                marker="os^D"[i],
                s=32,
                label=["TT", "TC", "Current", "Teacher"][i],
            )
        ax.set_xticks(range(4), ["TT", "TC", "Current", "Restart"])
        ax.set_ylim(10, 95)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Math5 (%)")
        ax.set_xlabel("Writer of first 4K tokens")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="outside lower center",
        frameon=False,
        ncols=4,
        title="Continuation model",
    )
    save(fig, path, "handoff")


def swap(path):
    colors = fv.series_colors("paper", 4)
    frame = pd.read_csv(path / "swap.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), layout="constrained")
    for ax, metric, title in zip(
        axes.flat,
        ["score", "strict", "done", "tokens"],
        ["Rescored prefix", "Correct and finished", "Natural completion", "Mean output length"],
        strict=True,
    ):
        for i, (content, stop) in enumerate([("C7", "C7"), ("C7", "S7"), ("S7", "C7"), ("S7", "S7")]):
            x = frame.query("cut==0 & content==@content & stop==@stop")
            ax.plot(
                x.cap / 1024,
                x[metric],
                label=f"{content} / {stop}",
                color=colors[i],
                marker="so^D"[i],
                ms=4,
                lw=1.4,
                ls="--" if content != stop else "-",
            )
        ax.set_title(title, loc="left")
        ax.set_xticks([4, 8, 12, 16, 24])
        ax.set_xlabel("Test budget (K tokens)")
        ax.set_ylabel("Tokens" if metric == "tokens" else ("Finished (%)" if metric == "done" else "Math5 (%)"))
    axes[0, 0].set_ylim(10, 65)
    axes[0, 1].set_ylim(10, 65)
    axes[1, 0].set_ylim(0, 105)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        frameon=False,
        ncols=4,
        title="Content / stop",
    )
    save(fig, path, "exchange")

    sub = frame[frame.cut > 0]
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), layout="constrained")
    for ax, measure, title in zip(
        axes, ["done", "strict"], ["Natural completion", "Correct and finished"], strict=True
    ):
        for i, (content, stop) in enumerate([("C7", "C7"), ("S7", "C7"), ("S7", "S7")]):
            z = sub.query("content==@content & stop==@stop")
            ax.plot(
                z.cut / 1024,
                z[measure],
                color=colors[[0, 2, 3][i]],
                marker="s^D"[i],
                ms=5,
                lw=1.45,
                ls="--" if i == 1 else "-",
                label=f"{content} / {stop}",
            )
        ax.set_xlabel("Shared prefix (K tokens)")
        ax.set_xticks([4, 8, 12])
        ax.set_xlim(3.5, 12.5)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Math5 (%)" if measure == "strict" else "Finished (%)")
        ax.set_ylim(20, 70) if measure == "done" else ax.set_ylim(10, 35)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        frameon=False,
        ncols=3,
        title="Content / stop, 8K continuation",
    )
    save(fig, path, "fixed")


def span(path):
    colors = fv.series_colors("paper", 4)
    data = pd.read_csv(path / "math.csv")
    train = pd.read_csv(path / "train.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.6), layout="constrained")
    for ax, metric, cap, title in zip(
        axes.flat,
        ["avg", "done", "prefix", "prefix"],
        [None, 24, 8, 24],
        ["Realized training length", "Natural completion at 24K", "Rescored at 8K", "Rescored at 24K"],
        strict=True,
    ):
        for i, (k, label) in enumerate(
            [("full", "16K"), ("short", "7K"), ("step", "7 → 16K"), ("ramp", "4 → 10 → 16K")]
        ):
            x = train[train.model == k] if cap is None else data.query("model==@k & cap==@cap")
            ax.plot(x.step, x[metric], color=colors[i], marker="os^D"[i], ms=4, lw=1.35, label=label)
        ax.axvline(64, color="black", alpha=0.32, ls=":", lw=0.8)
        ax.set_xlabel("Optimizer update")
        ax.set_ylabel("Tokens" if cap is None else "Math5 (%)")
        ax.set_title(title, loc="left")
        ax.set_xticks([16, 32, 64, 96, 128, 160] if cap is None else [64, 80, 96, 128, 160])
        if metric == "prefix":
            ax.set_ylim(30, 60)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=4)
    save(fig, path, "common-tail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("teacher", "swap", "span"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    fv.apply_rc("paper", fontsize=10)
    globals()[args.mode](args.path)
