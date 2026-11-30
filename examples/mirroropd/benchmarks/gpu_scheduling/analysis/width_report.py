# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Scorer cohort width: useful work, FSDP padding and measured collection cost."""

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
    groups = []
    for budget in (None, 512):
        for width in (2, 4, 8):
            selected = [
                row
                for row in source["records"]
                if not row["name"].startswith("warmup")
                and row["config"]["teacher_count"] == 8
                and row["config"]["cap"] == 16384
                and row["config"].get("reuse_decoder_hidden", False)
                and row["config"]["score_batch_size"] == width
                and row["config"]["budget"] == budget
            ]
            if not selected:
                continue
            entry = dict(budget=budget, width=width, repeats=len(selected), records=[])
            for row in selected:
                scores = json.loads((args.root / row["name"] / "scores.json").read_text())
                rank_waves = {(r["gpu"], r["started"]) for r in scores}
                # Timestamps are per rank, not a common FSDP wave identifier.
                # The rank call counts below are observed useful calls only.
                calls = {str(rank): sum(gpu == rank for gpu, _ in rank_waves) for rank in range(8)}
                entry["records"].append(
                    dict(
                        name=row["name"],
                        collection_seconds=row["summary"]["activation_plus_collection_seconds"],
                        generated_tokens=row["summary"]["generated_tokens"],
                        retained_tokens=row["summary"]["retained_tokens"],
                        forwarded_tokens=row["summary"]["forwarded_tokens"],
                        cache_hit_chunks=row["score_cache_hit_chunks"],
                        score_chunks=row["score_chunks"],
                        useful_calls_by_rank=calls,
                        useful_rank_calls=len(rank_waves),
                        padded_real_tokens=sum(r["padded_forwarded_tokens"] for r in scores),
                        low_util_gpu_seconds=row["collection_gpu"].get("low_util_gpu_seconds"),
                        peak_device_gib=row["collection_gpu"].get("peak_device_gib"),
                        trajectories=row["trajectories"],
                    )
                )
            groups.append(entry)
    result = dict(
        scope="Real trajectories, scorer batch2/4/8; matched caps, not frozen tokens. No actor or quality claim.",
        padding_note="Padded token counts cover real rank rows only; dummy FSDP forwards are excluded.",
        groups=groups,
    )
    (args.output / "width.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for axrow, budget in zip(axes, (None, 512), strict=True):
        selected = [r for r in groups if r["budget"] == budget]
        for ax, field, label in zip(
            axrow,
            ("collection_seconds", "forwarded_tokens", "low_util_gpu_seconds"),
            ("Collection wall time (s)", "Scorer forward tokens", "NVML ≤10% GPU·s"),
            strict=True,
        ):
            for index, group in enumerate(selected):
                values = [r[field] for r in group["records"] if r[field] is not None]
                ax.bar(index, np.median(values), color="#238A8D")
                ax.scatter([index] * len(values), values, color="#263747", s=15, zorder=3)
            ax.set(
                xticks=range(len(selected)),
                xticklabels=[r["width"] for r in selected],
                xlabel="Scorer batch width",
                ylabel=label,
                title=f"Budget {budget}",
            )
            ax.grid(axis="y", alpha=0.15)
    fig.savefig(args.output / "width.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
