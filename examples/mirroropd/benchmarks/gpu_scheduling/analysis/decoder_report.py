# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end decoder-hidden A/B accounting, including transport and actor cost."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.critical_report import completed_cases, gpu_metrics


def read(path):
    return json.loads(path.read_text())


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, comparisons = [], []
    groups = defaultdict(list)
    worker_events = []
    for path in root.glob("worker-*-events.jsonl"):
        for line in path.read_text().splitlines():
            try:
                worker_events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # A live worker can have an incomplete final record.
    for case in completed_cases(root):
        cfg, summary = read(case / "config.json"), read(case / "summary.json")
        phases = defaultdict(float)
        for event in read(case / "events.json"):
            phases[event["phase"]] += event["end"] - event["start"]
        stream_elapsed = defaultdict(float)
        for event in worker_events:
            if summary["started"] <= event["start"] and event["end"] <= summary["ended"]:
                stream_elapsed[event["stage"]] += event["cuda_elapsed_seconds"]
        if cfg.get("reuse_decoder_hidden") and stream_elapsed.get("student_backbone", 0):
            raise ValueError(f"Captured decoder path unexpectedly recomputed student backbone: {case}")
        scores = read(case / "scores.json")
        row = dict(
            name=case.name,
            config=cfg,
            summary=summary,
            driver_phase_seconds=dict(phases),
            worker_stream_elapsed_sum=dict(stream_elapsed),
            worker_stream_note="Sum over ranks; includes waits and nested ranges, not additive kernel compute time.",
            score_cache_hit_chunks=sum(bool(r.get("score_cache_hit")) for r in scores),
            score_chunks=len(scores),
            device_memory=read(case / "device-memory.json"),
            collection_gpu=gpu_metrics(root, summary["started"], summary["ended"]),
            trajectories={r["id"]: r["sha256"] for r in read(case / "trajectories.json")},
        )
        actor_path = case / "actor/summary.json"
        if actor_path.exists():
            actor = read(actor_path)
            records = actor["records"]
            row.update(
                applied_updates=sum(r["optimizer_step_applied"] for r in records),
                recorded_updates=len(records),
            )
            # Actor writes incremental records before its final residency receipt.
            # An in-progress block must not be presented as a completed cycle.
            if residency := actor.get("residency"):
                row.update(
                    actor_block_seconds=residency["phase_ended"] - residency["phase_started"],
                    actor_gpu=gpu_metrics(root, residency["phase_started"], residency["phase_ended"]),
                )
                row["measured_cycle_seconds"] = (
                    summary["activation_plus_collection_seconds"] + row["actor_block_seconds"]
                )
        rows.append(row)
        if not case.name.startswith("warmup") and cfg["stats_mode"] == "paired":
            key = cfg["teacher_count"], cfg["budget"], cfg["cap"]
            groups[key].append(row)
    for (count, budget, cap), members in sorted(groups.items(), key=lambda item: str(item[0])):
        entry = dict(teacher_count=count, budget=budget, cap=cap, modes={})
        for capture in (False, True):
            subset = [r for r in members if r["config"].get("reuse_decoder_hidden", False) == capture]
            if not subset:
                continue
            mode = "decoder" if capture else "HF"
            entry["modes"][mode] = dict(
                repeats=len(subset),
                collection_seconds=[r["summary"]["activation_plus_collection_seconds"] for r in subset],
                cycle_seconds=[r["measured_cycle_seconds"] for r in subset if "measured_cycle_seconds" in r],
                generated_tokens=[r["summary"]["generated_tokens"] for r in subset],
                retained_tokens=[r["summary"]["retained_tokens"] for r in subset],
                drain_seconds=[r["driver_phase_seconds"].get("decoder_hidden_drain", 0) for r in subset],
                peak_device_gib=[r["collection_gpu"].get("peak_device_gib") for r in subset],
                low_util_gpu_seconds=[r["collection_gpu"].get("low_util_gpu_seconds") for r in subset],
                sampled_logprob_max_errors=[r["summary"]["sampled_logprob_abs_error_max"] for r in subset],
            )
        if set(entry["modes"]) == {"HF", "decoder"}:
            hf, decoder = entry["modes"]["HF"], entry["modes"]["decoder"]
            entry["collection_ratio_decoder_over_HF"] = float(
                np.median(decoder["collection_seconds"]) / np.median(hf["collection_seconds"])
            )
            if hf["cycle_seconds"] and decoder["cycle_seconds"]:
                entry["cycle_ratio_decoder_over_HF"] = float(
                    np.median(decoder["cycle_seconds"]) / np.median(hf["cycle_seconds"])
                )
            pairings = []
            for repeat in (0, 1):
                matched = [r for r in members if r["name"].endswith(f"-r{repeat}")]
                if len(matched) == 2:
                    a, b = matched
                    pairings.append(
                        dict(
                            repeat=repeat,
                            identical_trajectories=sum(
                                v == b["trajectories"].get(k) for k, v in a["trajectories"].items()
                            ),
                            trajectories=len(a["trajectories"]),
                        )
                    )
            entry["same_repeat_output_agreement"] = pairings
        comparisons.append(entry)
    no_stop_baselines = []
    for count in sorted({r["config"]["teacher_count"] for r in rows}):
        for mode in ("labels", "HF", "decoder"):
            subset = []
            for row in rows:
                cfg = row["config"]
                actual = (
                    "labels"
                    if cfg["stats_mode"] == "labels"
                    else "decoder"
                    if cfg.get("reuse_decoder_hidden")
                    else "HF"
                )
                if (
                    not row["name"].startswith("warmup")
                    and cfg["teacher_count"] == count
                    and cfg["cap"] == 2048
                    and cfg["budget"] is None
                    and actual == mode
                ):
                    subset.append(row)
            if not subset:
                continue
            cycles = [r["measured_cycle_seconds"] for r in subset if "measured_cycle_seconds" in r]
            no_stop_baselines.append(
                dict(
                    teacher_count=count,
                    mode=mode,
                    repeats=len(subset),
                    collection_median_seconds=float(
                        np.median([r["summary"]["activation_plus_collection_seconds"] for r in subset])
                    ),
                    cycle_median_seconds=float(np.median(cycles)) if cycles else None,
                    generated_tokens=[r["summary"]["generated_tokens"] for r in subset],
                    retained_tokens=[r["summary"]["retained_tokens"] for r in subset],
                )
            )
    result = dict(
        scope="Matched sync TP1 FP32-head engines; real generation. Different outputs are not frozen causal trials.",
        cycle_scope=(
            "Collection+activation+actual actor block; excludes cold construction, label files and weight sync."
        ),
        records=rows,
        comparisons=comparisons,
        no_stop_baselines=no_stop_baselines,
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plotted = [r for r in rows if not r["name"].startswith("warmup")] or rows
    if not plotted:
        return result
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, len(plotted) * 0.30)), constrained_layout=True)
    labels = [r["name"] for r in plotted]
    colors = ["#238A8D" if r["config"].get("reuse_decoder_hidden") else "#52677D" for r in plotted]
    collect = np.array([r["summary"]["activation_plus_collection_seconds"] for r in plotted])
    axes[0].barh(labels, collect, color=colors, label="Collection + activation")
    actors = np.array([r.get("actor_block_seconds", 0) for r in plotted])
    axes[0].barh(labels, actors, left=collect, color="#D3983E", label="Actual actor block")
    axes[0].set(xlabel="Wall time (s)", title="End-to-end stages, transport included")
    axes[0].legend(frameon=False)
    generation = np.array([r["summary"]["generated_tokens"] for r in plotted])
    retained = np.array([r["summary"]["retained_tokens"] for r in plotted])
    axes[1].barh(labels, generation / 1000, color="#CDD8E1", label="Generated")
    axes[1].barh(labels, retained / 1000, color=colors, label="Retained")
    axes[1].set(xlabel="Tokens (thousands)", title="Useful prefix and chunk overshoot")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Decoder hidden reuse | sync FP32-head matched A/B | LR=0")
    fig.savefig(output / "decoder-path.png", dpi=180)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
