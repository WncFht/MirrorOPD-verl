# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare detached prefix weight transforms on saved probability readouts."""

import csv
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import OUTPUT

SOURCE = Path(os.environ["TIM_PREFIX_DATA"])
INNER = (0, 1, 2, 4, 8, 12, 16)
HORIZONS = (128, 1024, 4096)
STYLES = {
    "Raw IS": ("#2878b5", "-", "o"),
    "Geometric (REVO)": ("#279668", "--", "s"),
    "VESPO (2,3)": ("#db8525", "-.", "^"),
    "VESPO (3,2)": ("#aa477b", ":", "D"),
}


def summarize(log_weights):
    scaled = np.exp(log_weights - log_weights.max())
    normalized = scaled / scaled.sum()
    return {
        "n": len(scaled),
        "ess_fraction": float(1 / (normalized @ normalized) / len(scaled)),
        "log10_mean_weight": float((log_weights.max() + np.log(scaled.mean())) / np.log(10)),
        "median_log10_weight": float(np.median(log_weights) / np.log(10)),
        "max_normalized_weight": float(normalized.max()),
    }


def collect():
    rows = []
    for outer in (1, 2, 3):
        directory = SOURCE / f"outer-{outer:02d}"
        trajectory = json.loads((directory / "trajectories.json").read_text())
        anchor = json.loads((directory / "inner-00.json").read_text())["current_log_probs"]
        for inner in INNER:
            current = json.loads((directory / f"inner-{inner:02d}.json").read_text())["current_log_probs"]
            for denominator, reference in (
                ("behavior", trajectory["behavior_log_probs"]),
                ("anchor", anchor),
            ):
                for horizon in HORIZONS:
                    log_weights = np.array(
                        [
                            np.sum(np.array(p[:horizon], dtype=np.float64) - np.array(b[:horizon], dtype=np.float64))
                            for row, p, b in zip(trajectory["rows"], current, reference, strict=True)
                            if len(row["response_mask"]) > horizon and row["response_mask"][horizon]
                        ]
                    )
                    transformed = {
                        "Raw IS": log_weights,
                        "Geometric (REVO)": np.minimum(log_weights / horizon, np.log(4)),
                        "VESPO (2,3)": 2 * log_weights + 3 * (1 - np.exp(log_weights)),
                        "VESPO (3,2)": 3 * log_weights + 2 * (1 - np.exp(log_weights)),
                    }
                    for kernel, values in transformed.items():
                        stats = summarize(values)
                        assert 1 / stats["n"] - 1e-10 <= stats["ess_fraction"] <= 1 + 1e-10
                        rows.append(
                            {
                                "original_outer": outer + 30,
                                "inner": inner,
                                "denominator": denominator,
                                "horizon": horizon,
                                "kernel": kernel,
                                **stats,
                            }
                        )
    return rows


def draw(ax, rows, outer, denominator, horizon, metric, percent=False):
    for kernel, (color, style, marker) in STYLES.items():
        selected = [
            row
            for row in rows
            if row["original_outer"] == outer
            and row["denominator"] == denominator
            and row["horizon"] == horizon
            and row["kernel"] == kernel
        ]
        selected.sort(key=lambda row: row["inner"])
        ax.plot(
            [row["inner"] for row in selected],
            [row[metric] * (100 if percent else 1) for row in selected],
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
            linewidth=1.5,
            label=kernel,
        )
    ax.set(xlabel="Completed inner updates", xticks=INNER)
    ax.grid(alpha=0.2)


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=170)
    plt.close(fig)


def main():
    rows = collect()
    with (OUTPUT / "weight-comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for denominator in ("behavior", "anchor"):
        fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
        for row_index, outer in enumerate((31, 32, 33)):
            for column, horizon in enumerate(HORIZONS):
                ax = axes[row_index, column]
                draw(ax, rows, outer, denominator, horizon, "ess_fraction", True)
                ax.set(
                    title=f"Outer {outer}, prefix {horizon}",
                    ylabel="Weight ESS / surviving N (%)",
                    ylim=(0, 105),
                )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4)
        fig.suptitle(
            f"Prefix weight ESS: {denominator} denominator\n"
            "Offline transforms of identical saved trajectories; measured nodes only",
            fontsize=13,
        )
        save(fig, f"weight-comparison-ess-{denominator}")
        fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
        metrics = (
            ("log10_mean_weight", "log10(mean weight)", "Absolute scale"),
            ("median_log10_weight", "median(log10 weight)", "Typical weight scale"),
            ("max_normalized_weight", "Largest weight / sum (%)", "Concentration"),
        )
        for row_index, outer in enumerate((31, 32, 33)):
            for column, (metric, label, title) in enumerate(metrics):
                ax = axes[row_index, column]
                draw(ax, rows, outer, denominator, 4096, metric, column == 2)
                ax.set(title=f"Outer {outer}: {title}", ylabel=label)
                if column == 2:
                    ax.set_ylim(0, 105)
                else:
                    ax.axhline(0, color="gray", linewidth=0.6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4)
        fig.suptitle(
            f"Prefix 4096: transformed weight diagnostics, {denominator} denominator\n"
            "Weights are NOT mean-normalized for scale panels; both VESPO branches applied separately",
            fontsize=12,
        )
        save(fig, f"weight-comparison-scale-{denominator}")
    print(f"Saved {len(rows)} metric rows and four PNG/PDF comparisons in {OUTPUT}")
