# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read aggregated trajectories and paired u160 evaluation curves."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import pandas as pd


def plot(out):
    fv.apply_rc("paper", fontsize=10)
    train = pd.read_csv(out / "training.csv")
    norms = pd.read_csv(out / "norms.csv")
    labels = {"A90": "AdamW 0.90", "A80": "AdamW 0.80", "M95": "Muon 0.95", "M80": "Muon 0.80"}
    colors = fv.series_colors("paper", 4)
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.2), layout="constrained")
    for ax, key, title in zip(
        axs.flat,
        ["norm", "scale", "rkl_initial", "rkl_teacher"],
        ["Pre-clip gradient norm", "Gradient scale after clipping", "Initial prefixes", "Teacher prefixes"],
        strict=True,
    ):
        df = norms if key in norms else train
        for i, (model, label) in enumerate(labels.items()):
            x = df[df.model == model]
            if x.empty:
                continue
            ax.plot(
                x.step,
                x[key],
                label=label,
                color=colors[i],
                marker="os^D"[i] if df is train else None,
                ms=3.5,
                lw=1.15,
                ls="--" if i % 2 else "-",
            )
        ax.set_xlabel("Optimizer update")
        ax.set_xticks([0, 32, 64, 96, 128, 160])
        ax.set_title(title, loc="left", fontsize=11)
        if key == "norm":
            ax.set_yscale("log")
            ax.axhline(1, color="black", lw=0.85, ls=":", alpha=0.7)
            ax.set_ylabel("Global L2 norm")
        elif key == "scale":
            ax.set_ylabel("Multiplier")
            ax.set_ylim(0, 1.08)
        else:
            ax.set_ylabel("RKL (nat)")
            ax.set_ylim(0.25, 0.42)
        fv.apply_frame(ax, "open")
        ax.grid(axis="y", alpha=0.18)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=4)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "momentum", out, formats=["png", "pdf"])
    if not (out / "math.csv").exists():
        return
    data = pd.read_csv(out / "math.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.35, 3.55), layout="constrained")
    for ax, key, title in zip(
        axs, ["prefix", "strict"], ["Rescored prefix", "Correct and naturally finished"], strict=True
    ):
        for i, (model, label) in enumerate(labels.items()):
            x = data[data.model == model]
            ax.plot(
                x.cap, x[key], color=colors[i], label=label, marker="os^D"[i], ms=4, lw=1.35, ls="--" if i % 2 else "-"
            )
        ax.set_xticks([2, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel("Test budget (K tokens)")
        ax.set_ylabel("Math5 (%)")
        ax.set_title(title, loc="left", fontsize=11)
        fv.apply_frame(ax, "open")
        ax.grid(axis="y", alpha=0.18)
    for ax in axs:
        ax.set_ylim(18, 52)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=4)
    fig.canvas.draw()
    print(fv.audit(fig))
    fv.save(fig, "accuracy", out, formats=["png", "pdf"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    plot(p.parse_args().out)
