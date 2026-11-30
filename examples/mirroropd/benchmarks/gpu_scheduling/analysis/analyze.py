# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Integrate NVML samples over measured collection intervals; render comparable panels.

Low NVML activity is a bubble proxy, not the union of CUDA kernel intervals.
Cold setup, measured collection and final training handoff are stored separately.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def plot_kernels(root, output):
    source = root / "kernel-unions.json"
    if not source.exists():
        return
    records = read(source)
    rows = []
    for case in dict.fromkeys(row["case"] for row in records):
        for kind in ("collection", "teacher_backbone", "student_backbone", "heads_statistics"):
            group = [r for r in records if r["case"] == case and r["kind"] == kind]
            if not group:
                continue
            total = sum(r["seconds"] for r in group)
            compute = sum(r["non_nccl_kernels"]["busy_seconds"] for r in group)
            kernels = sum(r["all_kernels"]["busy_seconds"] for r in group)
            activity = sum(r["all_device_activity"]["busy_seconds"] for r in group)
            rows.append(
                dict(
                    case=case,
                    stage=kind,
                    gpu_seconds=total,
                    non_nccl=compute / total,
                    nccl_only=(kernels - compute) / total,
                    dma_only=(activity - kernels) / total,
                    no_device_activity=1 - activity / total,
                    cross_context_overlap_gpu_seconds=sum(r["cross_context_kernel_overlap_seconds"] for r in group),
                )
            )
    (output / "kernel-summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for stage in ("collection", "teacher_backbone", "heads_statistics"):
        group = [r for r in rows if r["stage"] == stage and "warmup" not in r["case"]]
        if not group:
            continue
        fig, ax = plt.subplots(figsize=(11, max(3, len(group) * 0.65 + 1.6)), constrained_layout=True)
        left = np.zeros(len(group))
        for field, color, label in (
            ("non_nccl", "#217A8C", "Non-NCCL kernel"),
            ("nccl_only", "#D9933F", "NCCL only"),
            ("dma_only", "#8294B7", "Copy/set only"),
            ("no_device_activity", "#E3E7EB", "No device activity"),
        ):
            values = np.array([r[field] for r in group]) * 100
            ax.barh([r["case"] for r in group], values, left=left, color=color, label=label)
            for i, (value, begin) in enumerate(zip(values, left, strict=True)):
                if value >= 5:
                    ax.text(begin + value / 2, i, f"{value:.1f}%", ha="center", va="center", fontsize=9)
            left += values
        ax.set(xlim=(0, 100), xlabel="Sum of measured card-time (%)", title=f"Nsight interval unions | {stage}")
        ax.invert_yaxis()
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
        fig.savefig(output / f"kernels-{stage}.png", dpi=180)
        plt.close(fig)


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    plan = read(root / "plan.json")
    plot_kernels(root, output)
    samples = [json.loads(line) for line in (root / "gpu.jsonl").read_text().splitlines()]
    times = np.array([row["time"] for row in samples])
    util = np.array([[card["utilization"] for card in row["cards"]] for row in samples])
    memory = np.array([[card["memory_mib"] for card in row["cards"]] for row in samples])
    power = np.array([[card["power_w"] for card in row["cards"]] for row in samples])

    def interval_metrics(start, end):
        weights = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
        mask = weights > 0
        if not mask.any():
            return dict(nvml_covered_seconds=0)
        w, u, m = weights[mask], util[:-1][mask], memory[:-1][mask]
        return dict(
            nvml_covered_seconds=float(w.sum()),
            mean_util_percent=float(np.sum(w[:, None] * u) / (8 * w.sum())),
            per_card_mean_util_percent=(np.sum(w[:, None] * u, axis=0) / w.sum()).tolist(),
            low_util_gpu_seconds=float(np.sum(w[:, None] * (u <= 10))),
            peak_card_memory_gib=float(m.max() / 1024),
            sample_max_gap_seconds=float(w.max()),
        )

    worker_events = [
        json.loads(line) | dict(rank=rank)
        for rank in range(8)
        if (root / f"worker-{rank}-events.jsonl").exists()
        for line in (root / f"worker-{rank}-events.jsonl").read_text().splitlines()
    ]
    cases = []
    for path in root.iterdir():
        if not (path / "summary.json").exists():
            continue
        cfg, summary = read(path / "config.json"), read(path / "summary.json")
        start, end = summary["started"], summary["ended"]
        # Left-hold integration, clipped exactly to the measured interval.
        weights = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
        mask = weights > 0
        w, u, m, p = weights[mask], util[:-1][mask], memory[:-1][mask], power[:-1][mask]
        if not len(w):
            continue
        record = dict(
            name=cfg["name"],
            config=cfg,
            cuda_graph=bool(plan.get("cuda_graph", False)),
            **summary,
            retained_tps=summary["retained_tokens"] / summary["seconds"],
            generated_tps=summary["generated_tokens"] / summary["seconds"],
            mean_util_percent=float(np.sum(w[:, None] * u) / (8 * w.sum())),
            nvml_covered_seconds=float(w.sum()),
            nvml_interval_coverage_fraction=float(w.sum() / (end - start)),
            low_util_gpu_seconds=float(np.sum(w[:, None] * (u <= 10))),
            low_util_fraction=float(np.sum(w[:, None] * (u <= 10)) / (8 * w.sum())),
            at_most_one_active_seconds=float(np.sum(w * ((u > 10).sum(axis=1) <= 1))),
            peak_card_memory_gib=float(m.max() / 1024),
            per_card_peak_memory_gib=(m.max(axis=0) / 1024).tolist(),
            energy_kj=float(np.sum(w[:, None] * p) / 1000),
            sample_max_gap_seconds=float(w.max()),
            generated_but_discarded_tokens=summary["generated_tokens"] - summary["retained_tokens"],
            scorer_prefix_amplification=summary["forwarded_tokens"] / max(summary["generated_tokens"], 1),
            phase_measurements=[
                event | interval_metrics(event["start"], event["end"]) for event in read(path / "events.json")
            ],
            stage_seconds={
                kind: sum(e["end"] - e["start"] for e in read(path / "events.json") if e["phase"] == kind)
                for kind in {e["phase"] for e in read(path / "events.json")}
            },
        )
        if (path / "device-memory.json").exists():
            record["scorer_process_memory"] = read(path / "device-memory.json")
        if "setup_started" in cfg:
            setup_inside = (times >= cfg["setup_started"]) & (times <= cfg["setup_ended"])
            record["setup_peak_card_memory_gib"] = (
                float(memory[setup_inside].max() / 1024) if setup_inside.any() else None
            )
        in_case = [e for e in worker_events if start <= e["start"] and e["end"] <= end]
        record["worker_stream_elapsed_sum"] = {
            kind: sum(e.get("cuda_elapsed_seconds", 0) for e in in_case if e["stage"] == kind)
            for kind in {e["stage"] for e in in_case}
        }
        waves = read(path / "waves.json")
        record["scorer_wave_count"] = len(waves)
        record["scorer_padding_slots"] = sum(wave["padding"] for wave in waves)
        generation = read(path / "generation.json")
        scored = read(path / "scores.json")
        trajectories = read(path / "trajectories.json")
        record["lengths"] = {
            name: dict(
                minimum=int(np.min(values)),
                median=float(np.median(values)),
                p90=float(np.quantile(values, 0.9)),
                maximum=int(np.max(values)),
                total=int(np.sum(values)),
            )
            for name, values in (
                ("generated", [len(row["response"]) for row in trajectories]),
                ("retained", [row["retained"] for row in trajectories]),
            )
        }
        record["scorer_cache_hit_rows"] = sum(bool(row.get("score_cache_hit")) for row in scored)
        record["scorer_padded_forwarded_tokens"] = sum(
            row.get("padded_forwarded_tokens", row["forwarded_tokens"]) for row in scored
        )
        waits = [
            s["started"] - g["ended"]
            for s in scored
            for g in generation
            if s["id"] == g["id"] and s["offset"] == g["offset"] and "ended" in g
        ]
        record["scorer_queue_wait_p50_seconds"] = float(np.median(waits)) if waits else None
        record["scorer_queue_wait_p95_seconds"] = float(np.quantile(waits, 0.95)) if waits else None
        actor_path = path / "actor/summary.json"
        if actor_path.exists():
            actor = read(actor_path)
            updates = []
            for update in actor["records"]:
                uw = np.maximum(
                    0,
                    np.minimum(times[1:], update["ended"]) - np.maximum(times[:-1], update["started"]),
                )
                selected = uw > 0
                entry = dict(update)
                if selected.any():
                    entry.update(
                        mean_all8_util_percent=float(np.sum(uw[:, None] * util[:-1]) / (8 * uw.sum())),
                        low_util_gpu_seconds=float(np.sum(uw[:, None] * (util[:-1] <= 10))),
                        peak_card_memory_gib=float(memory[:-1][selected].max() / 1024),
                    )
                updates.append(entry)
            medians = {}
            for capture in (False, True):
                measured = [u["seconds"] for u in updates if not u["warmup"] and u["capture_statistics"] == capture]
                medians["statistics_on" if capture else "statistics_off"] = (
                    dict(
                        count=len(measured),
                        median=float(np.median(measured)),
                        minimum=min(measured),
                        maximum=max(measured),
                    )
                    if measured
                    else None
                )
            residency = actor.get("residency")
            record["actor"] = dict(world=actor["world"], updates=updates, warm_medians=medians, residency=residency)
            if residency:
                record["actor"]["phase_measurements"] = interval_metrics(
                    residency["phase_started"], residency["phase_ended"]
                )
        cases.append(record)
        inside = (times >= start) & (times <= end)
        fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, constrained_layout=True)
        edges = np.clip(times[np.r_[mask, False]] - start, 0, end - start)
        mesh = axes[0].pcolormesh(
            np.r_[edges, end - start],
            np.arange(9) - 0.5,
            u.T,
            vmin=0,
            vmax=100,
            cmap="viridis",
            shading="flat",
        )
        fig.colorbar(mesh, ax=axes[0], label="NVML util (%)", pad=0.01)
        axes[0].set(ylabel="Physical GPU", yticks=range(8), title=cfg["name"])
        for phase in read(path / "events.json"):
            if phase["phase"] in ("generation", "teacher_student_load", "teacher_student_offload"):
                axes[0].axvline(phase["start"] - start, color="white", alpha=0.65, linewidth=0.7)
        for rank in range(8):
            axes[1].plot(times[inside] - start, memory[inside, rank] / 1024, label=f"GPU {rank}", linewidth=1)
        axes[1].set(xlabel="Collection + handoff elapsed (s)", ylabel="Device memory (GiB)")
        axes[1].legend(ncol=4, fontsize=8, loc="upper right")
        fig.savefig(output / f"{cfg['name']}.png", dpi=150)
        plt.close(fig)
    cases.sort(key=lambda r: r["started"])
    (output / "summary.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    if not cases:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, max(4, 0.3 * len(cases))), constrained_layout=True)
    labels = [r["name"] for r in cases]
    for axis, field, title in zip(
        axes,
        ("seconds", "low_util_fraction", "peak_card_memory_gib"),
        ("Collection + handoff (s)", "NVML activity ≤10% fraction", "Peak card memory (GiB)"),
        strict=True,
    ):
        axis.barh(labels, [r[field] for r in cases], color="#287D8E")
        axis.set_xlabel(title)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    lines = [
        "| Case | Collection + handoff s | Retained tok/s | Mean util % | Low-util fraction | Peak GiB | Energy kJ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in cases:
        lines.append(
            f"| {r['name']} | {r['seconds']:.2f} | {r['retained_tps']:.1f} | {r['mean_util_percent']:.1f} | "
            f"{r['low_util_fraction']:.1%} | {r['peak_card_memory_gib']:.2f} | {r['energy_kj']:.1f} |"
        )
    (output / "table.md").write_text("\n".join(lines) + "\n")
    placements = [
        (8, "phased"),
        (8, "resident_round"),
        (8, "resident_pipeline"),
        (1, "split_pipeline"),
        (2, "split_pipeline"),
        (4, "split_pipeline"),
    ]
    placement_labels = ["Phased 8", "Shared 8 round", "Shared 8 pipeline", "7 + 1", "6 + 2", "4 + 4"]
    for teacher_index, teacher in enumerate(dict.fromkeys(r["config"]["teacher"] for r in cases)):
        fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)
        for col, mode in enumerate(("whole", "chunk-control", "stop")):
            selected = [
                max(
                    [
                        r
                        for r in cases
                        if r["config"]["teacher"] == teacher
                        and (r["config"]["teacher_count"], r["config"]["placement"]) == placement
                        and f"-{mode}-r" in r["name"]
                    ],
                    key=lambda r: r["started"],
                    default=None,
                )
                for placement in placements
            ]
            values = [
                [
                    r.get("activation_plus_collection_seconds", r["seconds"] + r["config"]["setup_seconds"])
                    if r
                    else np.nan
                    for r in selected
                ],
                [r["low_util_fraction"] * 100 if r else np.nan for r in selected],
                [r["peak_card_memory_gib"] if r else np.nan for r in selected],
            ]
            for row, (v, label) in enumerate(
                zip(
                    values,
                    ("Activation + collection (s)", "Collection low-util (%)", "Peak device memory (GiB)"),
                    strict=True,
                )
            ):
                axis = axes[row, col]
                bars = axis.barh(placement_labels, v, color="#287D8E", height=0.65)
                axis.invert_yaxis()
                axis.grid(axis="x", alpha=0.2)
                axis.set_xlabel(label, fontsize=9)
                axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
                axis.margins(x=0.18)
                if row == 0:
                    axis.set_title(
                        {
                            "whole": "Complete rollout",
                            "chunk-control": "Chunk 128, no stop",
                            "stop": "Chunk 128, R budget 128",
                        }[mode]
                    )
                if col > 0:
                    axis.set_yticklabels([])
        fig.suptitle(f"{Path(teacher).parent.name} | latest measured pass; fixed 16 × 512 control", fontsize=13)
        fig.savefig(output / f"placements-teacher{teacher_index}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)
