# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-pair costs with explicit stopped work and completed actor receipts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.decoder_report import analyze


def median(rows, get):
    values = [get(row) for row in rows]
    values = [value for value in values if value is not None]
    return float(np.median(values)) if values else None


def summarize(pair, source):
    records = [r for r in source["records"] if not r["name"].startswith("warmup")]
    effects = []
    for count in (8, 2):
        for capture in (False, True):
            for cap in (2048, 16384):
                modes = {}
                for budget in (None, 512):
                    subset = [
                        r
                        for r in records
                        if r["config"]["teacher_count"] == count
                        and bool(r["config"].get("reuse_decoder_hidden")) == capture
                        and r["config"]["budget"] == budget
                        and r["config"]["cap"] == cap
                        and r["config"]["stats_mode"] == "paired"
                    ]
                    if not subset:
                        continue
                    modes[str(budget)] = dict(
                        repeats=len(subset),
                        collection_seconds=median(subset, lambda r: r["summary"]["activation_plus_collection_seconds"]),
                        cycle_seconds=median(subset, lambda r: r.get("measured_cycle_seconds")),
                        generated_tokens=median(subset, lambda r: r["summary"]["generated_tokens"]),
                        retained_tokens=median(subset, lambda r: r["summary"]["retained_tokens"]),
                        forwarded_tokens=median(subset, lambda r: r["summary"]["forwarded_tokens"]),
                        low_util_gpu_seconds=median(subset, lambda r: r["collection_gpu"].get("low_util_gpu_seconds")),
                    )
                if len(modes) != 2:
                    continue
                ratios = {
                    field: modes["512"][field] / modes["None"][field]
                    for field in modes["512"]
                    if field != "repeats" and modes["None"][field] and modes["512"][field] is not None
                }
                effects.append(dict(teacher_count=count, capture=capture, cap=cap, modes=modes, ratios=ratios))
    return dict(pair=pair, no_stop_baselines=source["no_stop_baselines"], stopping_effects=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = []
    for job in json.loads(args.manifest.read_text()):
        root = Path(job["root"])
        receipt = root / "guardian-receipt.json"
        if not receipt.exists():
            continue
        status = json.loads(receipt.read_text())
        if not status["occupancy_restored"] or status["state"] != "complete":
            continue
        source = analyze(root, root / "analysis")
        plan = json.loads(Path(job["plan"]).read_text())
        if len(source["records"]) != len(plan["cases"]):
            raise ValueError(f"Terminal run has incomplete collection coverage: {root}")
        if sum(r.get("applied_updates", 0) for r in source["records"]) != sum(c["actor_steps"] for c in plan["cases"]):
            raise ValueError(f"Terminal run has incomplete applied optimizer coverage: {root}")
        pairs.append(summarize(job["pair"], source))
    result = dict(
        scope="Completed and reclaimed runs only. Two 2k repeats; single 16k collection. LR=0, no weight sync.",
        forward_count_scope="Nonpadding input tokens for real score rows, including replay; excludes dummy FSDP ranks.",
        pairs=pairs,
    )
    (args.output / "matrix.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(14, 4 * len(pairs)), squeeze=False, constrained_layout=True)
    for pair, (cycle_ax, stop_ax) in zip(pairs, axes, strict=True):
        baselines = pair["no_stop_baselines"]
        labels = [f"{r['teacher_count']} scorer | {r['mode']}" for r in baselines]
        cycle_ax.barh(labels, [r["cycle_median_seconds"] for r in baselines], color="#52677D")
        cycle_ax.set(title=f"{pair['pair'].upper()} | no stopping, cap2048", xlabel="Median complete cycle (s)")
        cycle_ax.invert_yaxis()
        long = [r for r in pair["stopping_effects"] if r["cap"] == 16384]
        labels = [f"{r['teacher_count']} scorer | {'decoder' if r['capture'] else 'HF'}" for r in long]
        positions = np.arange(len(long))
        for offset, field, color, label in (
            (-0.25, "generated_tokens", "#A7BDC9", "Generated tokens"),
            (0, "forwarded_tokens", "#D69638", "Scorer forward tokens"),
            (0.25, "collection_seconds", "#21978B", "Collection wall time"),
        ):
            stop_ax.barh(positions + offset, [r["ratios"][field] for r in long], height=0.23, color=color, label=label)
        stop_ax.set(
            yticks=positions,
            yticklabels=labels,
            xlabel="Stopped / no-stop ratio (smaller is less work or time)",
            title=f"{pair['pair'].upper()} | cap16384, R budget512, single collection",
        )
        stop_ax.axvline(1, color="#667788", linewidth=0.8)
        stop_ax.invert_yaxis()
        for ax in (cycle_ax, stop_ax):
            ax.grid(axis="x", alpha=0.15)
    handles, labels = axes[-1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(args.output / "matrix.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
