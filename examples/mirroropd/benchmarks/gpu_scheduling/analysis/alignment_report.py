# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Report the independent token-view versus batched-gather transport A/B."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.decoder_report import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = analyze(args.root, args.output)
    comparisons = []
    for count in (8, 2):
        row = dict(teacher_count=count, modes={})
        for mode in ("token_views", "batched"):
            records = [
                r
                for r in source["records"]
                if not r["name"].startswith("warmup")
                and r["config"]["teacher_count"] == count
                and r["config"]["hidden_alignment"] == mode
            ]
            if not records:
                continue
            cycles = [r["measured_cycle_seconds"] for r in records if "measured_cycle_seconds" in r]
            row["modes"][mode] = dict(
                collections=len(records),
                complete_cycles=len(cycles),
                collection_seconds=[r["summary"]["activation_plus_collection_seconds"] for r in records],
                cycle_seconds=cycles,
                align_seconds=[r["driver_phase_seconds"]["decoder_hidden_align"] for r in records],
                drain_seconds=[r["driver_phase_seconds"]["decoder_hidden_drain"] for r in records],
                sampled_logprob_max_errors=[r["summary"]["sampled_logprob_abs_error_max"] for r in records],
                generated_tokens=[r["summary"]["generated_tokens"] for r in records],
                retained_tokens=[r["summary"]["retained_tokens"] for r in records],
            )
        if len(row["modes"]) == 2:
            original, batched = (row["modes"][m] for m in ("token_views", "batched"))
            row["median_ratios_batched_over_original"] = {
                field: float(np.median(batched[field]) / np.median(original[field]))
                for field in ("collection_seconds", "cycle_seconds", "align_seconds", "drain_seconds")
                if original[field] and batched[field]
            }
            row["same_repeat_identical_owners"] = []
            for repeat in (0, 1):
                first = next((r for r in source["records"] if r["name"] == f"t{count}-token_views-r{repeat}"), None)
                second = next((r for r in source["records"] if r["name"] == f"t{count}-batched-r{repeat}"), None)
                if first and second:
                    row["same_repeat_identical_owners"].append(
                        dict(
                            repeat=repeat,
                            identical=sum(v == second["trajectories"].get(k) for k, v in first["trajectories"].items()),
                            total=len(first["trajectories"]),
                        )
                    )
        comparisons.append(row)
    result = dict(
        scope="Matched captured decoder path, no stopping; two reverse-order repeats per scorer count. LR=0.",
        comparisons=comparisons,
    )
    (args.output / "alignment.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    colors = ("#59778F", "#168C82")
    for ax, row in zip(axes, comparisons, strict=True):
        for index, (mode, color) in enumerate(zip(("token_views", "batched"), colors, strict=True)):
            values = row["modes"][mode]
            for y, field in enumerate(("align_seconds", "collection_seconds", "cycle_seconds")):
                data = values[field]
                ax.barh(
                    y + index * 0.28 - 0.14,
                    np.median(data),
                    height=0.24,
                    color=color,
                    label=("Token views" if index == 0 else "Batched gather") if y == 0 else None,
                )
                ax.scatter(data, [y + index * 0.28 - 0.14] * len(data), s=14, color="#263747", zorder=3)
        ax.set(
            yticks=[0, 1, 2],
            yticklabels=["Hidden alignment", "Complete collection", "Collection + actor"],
            xlabel="Wall time (s); dots are the two repeats",
            title=f"{row['teacher_count']} scorer GPUs",
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    axes[0].legend(frameon=False)
    fig.savefig(args.output / "alignment.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
