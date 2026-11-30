# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot paired outcomes, state coverage and measured costs from durable evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUTERS = (30, 31, 32)
METHODS = ["none", "behavior_kl1", "anchor_kl1"] + [
    f"mdpo_k{k}_eta{e}" for e in ("0p5", "0p1") for k in ("0", "0p5", "1")
]
LABELS = ["Unweighted OPD", "Behavior KL=1 (legal)", "Anchor KL=1 (native)"] + [
    f"MDPO: k={k}, eta={e}" for e in (0.5, 0.1) for k in (0, 0.5, 1)
]
COLORS = ["#64748b", "#15803d", "#0f766e", "#2563eb", "#7c3aed", "#db2777", "#60a5fa", "#a78bfa", "#f472b6"]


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

    def paired(method, bank):
        return np.array([branch(o, method)["paired_vs_none"][bank]["mean"] * 1000 for o in OUTERS])

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(args.output / f"{name}.{ext}", dpi=190, bbox_inches="tight")
        plt.close(fig)

    # Same metric and same method order in both banks; every start stays visible.
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True, layout="constrained")
    for bank, ax in zip(("initial", "teacher"), axes, strict=True):
        ax.axvspan(-2.6, 0, color="#dcfce7", alpha=0.45)
        for j, (m, color) in enumerate(zip(METHODS, COLORS, strict=True)):
            values = paired(m, bank)
            ax.plot([min(values), max(values)], [j, j], color=color, alpha=0.4, lw=2)
            for value, marker, shift in zip(values, ("o", "s", "^"), (-0.13, 0, 0.13), strict=True):
                ax.scatter(value, j + shift, marker=marker, c=color, s=35, zorder=3)
            ax.scatter(values.mean(), j, marker="|", c="black", s=230, zorder=4)
        ax.axvline(0, c="#475569", lw=1)
        ax.axhline(2.5, c="#cbd5e1", lw=1)
        ax.axhline(5.5, c="#cbd5e1", lw=1)
        ax.set(title=f"{bank.title()} bank", xlabel="RKL minus unweighted, x 1000\nLeft of zero = better")
        ax.grid(axis="x", alpha=0.15)
    axes[0].set_yticks(range(len(METHODS)), LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(
        handles=[
            Line2D([], [], marker=m, c="grey", ls="none", label=f"Rollout {o}")
            for o, m in zip(OUTERS, ("o", "s", "^"), strict=True)
        ]
        + [Line2D([], [], marker="|", c="black", ls="none", markersize=12, label="Three-start mean")],
        loc="upper right",
        fontsize=9,
    )
    save(fig, "weighted-target-heldout")

    # Split eta into rows so curves do not compete in a single eight-line legend.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True, layout="constrained")
    for row, eta in enumerate(("0p5", "0p1")):
        selected = ["none", "behavior_kl1", "anchor_kl1"] + [f"mdpo_k{k}_eta{eta}" for k in ("0", "0p5", "1")]
        for outer, ax in zip(OUTERS, axes[row], strict=True):
            for m in selected:
                points = branch(outer, m)["positions_by_inner"]
                steps = sorted(map(int, points))
                j = METHODS.index(m)
                ax.plot(
                    steps,
                    [100 * points[str(s)]["4096"]["prefix"]["ess_fraction"] for s in steps],
                    marker="o",
                    ms=3,
                    color=COLORS[j],
                    ls="--" if j < 3 else "-",
                    label=LABELS[j],
                )
            n = branch(outer, "none")["positions_by_inner"]["16"]["4096"]["n"]
            ax.axhline(100 / n, c="#94a3b8", ls=":", lw=1)
            ax.set(title=f"Rollout {outer} | eta={eta.replace('p', '.')}", yscale="log", ylim=(1.8, 115))
            ax.grid(alpha=0.15)
        axes[row, 0].set_ylabel("Strict prefix ESS / N (%)")
        axes[row, -1].legend(fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer updates")
    fig.suptitle("4096-token history coverage | dotted line: one-answer ESS limit", fontsize=12)
    save(fig, "weighted-target-prefix-ess")

    sources = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26", "DAPO"]
    selected = METHODS[1:]
    panels = [
        np.array(
            [
                [
                    np.mean(
                        [
                            branch(o, m)["source_question_rkl_delta"][f"{bank}/{s}"]
                            - branch(o, "none")["source_question_rkl_delta"][f"{bank}/{s}"]
                            for o in OUTERS
                        ]
                    )
                    * 1000
                    for s in sources
                ]
                for m in selected
            ]
        )
        for bank in ("initial", "teacher")
    ]
    scale = max(float(np.abs(v).max()) for v in panels)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, layout="constrained")
    for bank, ax, values in zip(("initial", "teacher"), axes, panels, strict=True):
        im = ax.imshow(values, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
        for row, col in np.ndindex(values.shape):
            ax.text(
                col,
                row,
                f"{values[row, col]:+.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(values[row, col]) > 0.6 * scale else "black",
            )
        ax.set(title=f"{bank.title()} bank", xticks=range(len(sources)), xticklabels=sources)
        ax.tick_params(axis="x", labelrotation=30)
        for line in (1.5, 4.5):
            ax.axhline(line, c="white", lw=2)
    axes[0].set_yticks(range(len(selected)), LABELS[1:])
    fig.colorbar(im, ax=axes, label="RKL minus unweighted, x 1000 | blue = better", shrink=0.8)
    save(fig, "weighted-target-by-source")

    # Cost is paired per start, including scoring and fixed-panel evaluation.
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True, layout="constrained")
    for j, (m, color) in enumerate(zip(METHODS, COLORS, strict=True)):
        gain = -(paired(m, "initial").mean() + paired(m, "teacher").mean()) / 2
        cost = np.array(
            [
                100 * (branch(o, m)["completion"]["seconds"] / branch(o, "none")["completion"]["seconds"] - 1)
                for o in OUTERS
            ]
        )
        training = [
            1000 * (branch(o, m)["training_rkl_last_preupdate"] - branch(o, m)["training_rkl_first"]) for o in OUTERS
        ]
        for ax, value, text in zip(
            axes,
            (gain, cost.mean(), np.mean(training)),
            (f"{gain:+.2f}" if m != "none" else "0.00", f"{cost.mean():+.0f}%", f"{np.mean(training):.1f}"),
            strict=True,
        ):
            ax.barh(j, value, color=color, height=0.6, alpha=0.85)
            ax.annotate(
                text,
                (value, j),
                xytext=(4 if value >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=9,
            )
    axes[0].set_yticks(range(len(METHODS)), LABELS)
    axes[0].invert_yaxis()
    for ax, title, xlabel in zip(
        axes,
        ("Heldout gain", "Measured runtime overhead", "Unweighted training RKL"),
        (
            "Both banks equally weighted, x 1000\nPositive = better",
            "Versus paired unweighted run (%)\nLower = faster",
            "Change before updates 1 to 16, x 1000\nMore negative = more fitting",
        ),
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel)
        ax.axvline(0, c="#475569", lw=1)
        ax.margins(x=0.25)
        ax.grid(axis="x", alpha=0.15)
    save(fig, "weighted-target-cost")

    # Put the promising candidate's actual heldout trajectory next to its controls.
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, layout="constrained")
    selected = ["none", "behavior_kl1", "anchor_kl1", "mdpo_k0_eta0p5"]
    for bank, panel in zip(("initial", "teacher"), axes, strict=True):
        for outer, ax in zip(OUTERS, panel, strict=True):
            for m in selected:
                heldout = branch(outer, m)["heldout"]
                values = [
                    np.mean([v for k, v in h["question_rkl"].items() if k.startswith(bank + "/")]) for h in heldout
                ]
                j = METHODS.index(m)
                ax.plot(
                    [h["step"] for h in heldout],
                    (np.array(values) - values[0]) * 1000,
                    "o-",
                    ms=4,
                    color=COLORS[j],
                    label=LABELS[j],
                )
            ax.axhline(0, c="#94a3b8", lw=1)
            ax.set(title=f"{bank.title()} bank | rollout {outer}")
            ax.grid(alpha=0.15)
        panel[0].set_ylabel("RKL change from start, x 1000")
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer updates")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=9)
    save(fig, "weighted-target-candidates")


if __name__ == "__main__":
    main()
