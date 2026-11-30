# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate report figures from durable paired-branch evidence, without GPUs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.evidence.read_text())["branches"]
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    def branch(outer, method):
        return next(b for b in rows if b["outer"] == outer and b["method"] == method)

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(args.output / f"{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", sharey=True)
    for outer, ax in zip((30, 31, 32), axes, strict=True):
        b = branch(outer, "none")
        points = b["positions_by_inner"]
        x = sorted(map(int, points))
        for kind, label, style in [("token", "Single-token ratio", "o-"), ("prefix", "Strict prefix ratio", "s-")]:
            ax.plot(x, [100 * points[str(i)]["4096"][kind]["ess_fraction"] for i in x], style, label=label)
        n = points["16"]["4096"]["n"]
        ax.axhline(100 / n, color="grey", ls=":", label="One-answer limit")
        ax.set(title=f"Rollout {outer}: N={n} surviving answers", xlabel="Optimizer updates", ylim=(0, 105))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("4096-position ESS / N (%)")
    axes[0].legend(fontsize=9)
    save(fig, "lag-token-prefix")

    methods = [
        "none",
        "prefix",
        "prefix_sn",
        "minpro_state",
        "geometric_state",
        "vespo_state2",
        "ess80",
        "window128",
        "behavior_kl1",
    ]
    labels = [
        "None",
        "Prefix",
        "Prefix SN",
        "MinPRO state",
        "Geometric state",
        "VESPO state",
        "ESS 80%",
        "Window 128",
        "Behavior KL=1",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for bank, ax in zip(("initial", "teacher"), axes, strict=True):
        for o, marker in zip((30, 31, 32), ("o", "s", "^"), strict=True):
            values = [branch(o, m)["paired_vs_none"][bank]["mean"] * 1000 for m in methods]
            ax.scatter(values, np.arange(len(methods)), marker=marker, label=f"Rollout {o}", alpha=0.8)
        means = [np.mean([branch(o, m)["paired_vs_none"][bank]["mean"] for o in (30, 31, 32)]) * 1000 for m in methods]
        ax.scatter(means, np.arange(len(methods)), marker="|", s=200, c="black", label="Three-start mean")
        ax.axvline(0, color="grey", lw=1)
        ax.set(title=f"{bank.title()} bank", xlabel="Final RKL minus none, x 1000 (lower is better)")
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(np.arange(len(methods)), labels)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=9)
    save(fig, "paired-three-starts")

    sources = ["AIME24", "AIME25", "AIME26", "AMC23", "DAPO", "MATH-500"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for bank, ax in zip(("initial", "teacher"), axes, strict=True):
        values = np.array(
            [
                [
                    1000
                    * (
                        branch(o, "behavior_kl1")["source_question_rkl_delta"][f"{bank}/{s}"]
                        - branch(o, "none")["source_question_rkl_delta"][f"{bank}/{s}"]
                    )
                    for o in (30, 31, 32)
                ]
                for s in sources
            ]
        )
        grid = np.column_stack((values, values.mean(1)))
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
        for i in range(6):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{grid[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(grid[i, j]) > 3.8 else "black",
                )
        ax.set(
            title=f"{bank.title()}: behavior KL=1 minus none",
            xticks=range(4),
            xticklabels=["30", "31", "32", "Mean"],
            xlabel="Rollout / three-start mean",
        )
    axes[0].set_yticks(range(6), sources)
    fig.colorbar(im, ax=axes, label="Paired source RKL difference x 1000 (blue is better)", shrink=0.8)
    save(fig, "regularizer-by-source")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for method, label in [
        ("none", "None"),
        ("prefix", "Prefix"),
        ("prefix_sn", "Prefix SN"),
        ("prefix_full", "Full prefix derivative"),
        ("ctpo_cost", "CTPO cost"),
        ("behavior_kl1", "Behavior KL=1"),
    ]:
        b = branch(31, method)
        (line,) = axes[0].plot([0, 15], [b["training_rkl_first"], b["training_rkl_last_preupdate"]], "o-", label=label)
        for bank, ls in [("initial", "-"), ("teacher", "--")]:
            hs = b["heldout"]
            values = [np.mean([v for k, v in h["question_rkl"].items() if k.startswith(bank + "/")]) for h in hs]
            axes[1].plot(
                [h["step"] for h in hs],
                (np.array(values) - values[0]) * 1000,
                ls,
                marker="o",
                color=line.get_color(),
                label=f"{label}: {bank}",
            )
    axes[0].set(
        title="Training RKL: measured endpoints",
        xlabel="Completed updates before loss measurement",
        ylabel="Unweighted training RKL",
        xticks=[0, 15],
    )
    axes[0].legend(fontsize=8)
    axes[1].set(title="Heldout RKL trajectory", xlabel="Completed updates", ylabel="RKL change x 1000")
    axes[1].axhline(0, color="grey", lw=1)
    axes[1].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.2)
    save(fig, "objective-training-heldout")

    # These diagnostic figures also use durable evidence, rather than temporary run files.
    selected = ["none", "prefix", "prefix_sn", "minpro_state", "geometric_state", "vespo_state2", "ess80", "window128"]
    palette = ["#64748b", "#dc2626", "#ea580c", "#a16207", "#2563eb", "#7c3aed", "#0f766e", "#db2777"]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for m, color in zip(selected, palette, strict=True):
        values = branch(30, m)["final_weight_allocation"]["relative_position_mean_weights"]
        ax.plot(np.arange(10) * 10 + 5, values, "o-", ms=4, color=color, label=m)
    ax.axhline(1, c="#94a3b8", lw=1, ls=":")
    ax.set(
        xlabel="Relative position within saved answer (%)",
        ylabel="Mean applied coefficient (symlog scale)",
        title="Rollout 30: where the final update places its weight",
        yscale="symlog",
    )
    ax.set_yscale("symlog", linthresh=0.01)
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    save(fig, "outer30-allocation")

    group = sorted([b for b in rows if b["outer"] == 31], key=lambda b: b["paired_vs_none"]["initial"]["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 10), sharey=True, layout="constrained")
    for bank, ax in zip(("initial", "teacher"), axes[:2], strict=True):
        for j, b in enumerate(group):
            entry = b["paired_vs_none"][bank]
            value = entry["mean"] * 1000
            low, high = np.array(entry["percentile95"]) * 1000
            color = "#15803d" if value < 0 else "#dc2626"
            ax.hlines(j, low, high, color=color, lw=2, alpha=0.6)
            ax.scatter(value, j, color=color, s=25, zorder=3)
        ax.axvline(0, c="#475569", lw=1)
        ax.set(title=f"{bank.title()} bank", xlabel="RKL minus unweighted, x 1000\nLeft = better")
        ax.grid(axis="x", alpha=0.15)
    raw = [100 * b["positions_by_inner"]["16"]["4096"]["prefix"]["ess_fraction"] for b in group]
    applied = [100 * b["positions_by_inner"]["16"]["4096"]["applied"]["ess_fraction"] for b in group]
    y = np.arange(len(group))
    axes[2].scatter(raw, y, label="Strict prefix ratio", c="#2563eb", marker="x", s=35)
    axes[2].scatter(applied, y, label="Applied coefficient", edgecolors="#ea580c", facecolors="none", s=40)
    axes[2].set(title="Two different ESS diagnostics", xlabel="4096-position ESS / N (%)", xlim=(-3, 105))
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(axis="x", alpha=0.15)
    axes[0].set_yticks(y, [b["method"] for b in group])
    axes[0].invert_yaxis()
    fig.suptitle("Rollout 31: all 21 methods | paired fixed-panel 95% bootstrap intervals", fontsize=12)
    save(fig, "outer31-comparison")


if __name__ == "__main__":
    main()
