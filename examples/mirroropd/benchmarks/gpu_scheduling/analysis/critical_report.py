# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyze only completed critical-path cases; preserve raw equivalence failures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def completed_cases(root):
    """Discover case receipts only; derived analysis summaries are not trials."""
    return sorted(path.parent for path in root.glob("*/config.json") if (path.parent / "summary.json").is_file())


def score_rows(path):
    rows = {}
    for row in read(path / "scores.json"):
        for offset, value in enumerate(row["values"], row["offset"]):
            key = row["id"], offset
            if key in rows:
                raise ValueError(f"Duplicate score at {path}: {key}")
            rows[key] = value
    return rows


def cohort_receipts(path):
    """Record actual batch owners/cache hits; equal tokens need not mean equal execution."""
    rows = read(path / "scores.json")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["gpu"], row["started"])].append((row["id"], row["offset"]))
    return {
        (row["id"], row["offset"]): (
            tuple(sorted(groups[(row["gpu"], row["started"])])),
            row.get("score_cache_hit"),
            row.get("forwarded_tokens"),
            row.get("padded_forwarded_tokens"),
        )
        for row in rows
    }


def frozen_equivalence(path, baseline):
    actual = score_rows(path)
    if actual.keys() != baseline.keys():
        raise ValueError(f"Frozen scorer coverage changed at {path}")
    keys = sorted(actual)
    a, b = np.array([actual[k] for k in keys]), np.array([baseline[k] for k in keys])
    cuts = {}
    for budget in (128, 512, 2048):
        changed = 0
        for owner in sorted({k[0] for k in keys}):
            mask = np.array([k[0] == owner for k in keys])
            first = (
                lambda x, threshold=budget: int(np.flatnonzero(x > threshold)[0]) if np.any(x > threshold) else len(x)
            )
            changed += first(np.maximum(a[mask, 6], 0).cumsum()) != first(np.maximum(b[mask, 6], 0).cumsum())
        cuts[str(budget)] = changed
    return dict(
        tokens=len(keys),
        bitwise=bool(np.array_equal(a, b)),
        max_absolute_error=float(np.abs(a - b).max()),
        changed_cuts=cuts,
    )


def gpu_metrics(root, start, end):
    rows = []
    for line in (root / "gpu.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A live sampler can have an incomplete final row.
    times = np.array([r["time"] for r in rows])
    weights = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
    util = np.array([[c["utilization"] for c in r["cards"]] for r in rows])
    memory = np.array([[c["memory_mib"] for c in r["cards"]] for r in rows])
    selected = weights > 0
    if not selected.any():
        return dict(coverage_seconds=0)
    return dict(
        coverage_seconds=float(weights.sum()),
        mean_all8_nvml_util=float((weights[:, None] * util[:-1]).sum() / (8 * weights.sum())),
        low_util_gpu_seconds=float((weights[:, None] * (util[:-1] <= 10)).sum()),
        peak_device_gib=float(memory[:-1][selected].max() / 1024),
    )


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    baseline = {}
    records = []
    for case in completed_cases(root):
        cfg, summary = read(case / "config.json"), read(case / "summary.json")
        label = "decision" if not cfg.get("compute_rkl", True) else cfg.get("rkl_impl", "fused")
        record = dict(
            name=case.name,
            mode=label,
            config=cfg,
            summary=summary,
            gpu=gpu_metrics(root, summary["started"], summary["ended"]),
        )
        record["driver_phase_seconds"] = {}
        for event in read(case / "events.json"):
            name = event["phase"]
            record["driver_phase_seconds"][name] = (
                record["driver_phase_seconds"].get(name, 0) + event["end"] - event["start"]
            )
        record["worker_stream_elapsed_sum"] = {}
        for events in root.glob("worker-*-events.jsonl"):
            for line in events.read_text().splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if summary["started"] <= event["start"] and event["end"] <= summary["ended"]:
                    name = event["stage"]
                    record["worker_stream_elapsed_sum"][name] = (
                        record["worker_stream_elapsed_sum"].get(name, 0) + event["cuda_elapsed_seconds"]
                    )
        if cfg.get("replay"):
            key = cfg["teacher_count"], cfg["chunk"]
            # Same cache layout and workload, only RKL implementation differs.
            # Compare against separate-r0 even if directory traversal is different.
            if key not in baseline:
                base = root / f"frozen-t{key[0]}-c{key[1]}-separate-r0"
                if (base / "summary.json").exists():
                    baseline[key] = score_rows(base)
            if key in baseline:
                record["equivalence"] = frozen_equivalence(case, baseline[key])
                before = cohort_receipts(root / f"frozen-t{key[0]}-c{key[1]}-separate-r0")
                after = cohort_receipts(case)
                record["execution_receipts"] = dict(
                    chunks=len(after),
                    changed_cohort_or_cache_chunks=sum(before.get(k) != v for k, v in after.items()),
                )
        actor_path = case / "actor/summary.json"
        if actor_path.exists():
            actor = read(actor_path)
            if actor.get("residency"):
                residency = actor["residency"]
                record["actor_complete"] = len(actor["records"])
                record["all_steps_applied"] = all(r["optimizer_step_applied"] for r in actor["records"])
                record["actor_block_seconds"] = residency["phase_ended"] - residency["phase_started"]
                record["actor_gpu"] = gpu_metrics(root, residency["phase_started"], residency["phase_ended"])
                record["measured_cycle_seconds"] = (
                    summary["activation_plus_collection_seconds"] + record["actor_block_seconds"]
                )
                record["cycle_scope"] = (
                    "18 actual updates incl warmup, staging/offload; excludes cold construction and production sync"
                )
        records.append(record)
    (output / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    colors = {"separate": "#52677D", "fused": "#238A8D", "decision": "#D3983E"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, count in zip(axes[0], (8, 2), strict=True):
        for i, mode in enumerate(colors):
            xs, ys, ranges = [], [], []
            for j, chunk in enumerate((128, 512)):
                measured = [
                    r["summary"]["seconds"]
                    for r in records
                    if r["mode"] == mode
                    and r["config"].get("replay")
                    and r["config"]["teacher_count"] == count
                    and r["config"]["chunk"] == chunk
                ]
                if measured:
                    median = float(np.median(measured))
                    xs.append(j + (i - 1) * 0.22)
                    ys.append(median)
                    ranges.append([median - min(measured), max(measured) - median])
            if ys:
                ax.bar(xs, ys, width=0.2, color=colors[mode], label=mode)
                ax.errorbar(xs, ys, yerr=np.array(ranges).T, fmt="none", color="#263340", capsize=3)
        ax.set(
            title=f"Frozen scoring / teacher {count} GPUs",
            xticks=[0, 1],
            xticklabels=["chunk128", "chunk512"],
            ylabel="Collection + handoff (s)",
        )
        ax.grid(axis="y", alpha=0.15)
        ax.legend(frameon=False)
    for ax, field, title in zip(
        axes[1],
        ("activation_plus_collection_seconds", "measured_cycle_seconds"),
        ("Real decode + scoring + handoff", "Measured 18-update cycle"),
        strict=True,
    ):
        for i, mode in enumerate(colors):
            selected = [r for r in records if r["name"].startswith("cycle-") and r["mode"] == mode]
            values = [r["summary"][field] if field in r["summary"] else r.get(field) for r in selected]
            values = [v for v in values if v is not None]
            if values:
                med = float(np.median(values))
                ax.bar(i, med, color=colors[mode], width=0.65)
                ax.errorbar(
                    i, med, yerr=[[med - min(values)], [max(values) - med]], fmt="none", color="#263340", capsize=3
                )
        ax.set(title=title, xticks=range(3), xticklabels=list(colors), ylabel="Seconds")
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        f"{root.name.upper()} / RKL critical path\nBars: median; whiskers: observed range; quality not evaluated",
        fontsize=14,
    )
    fig.savefig(output / "critical-path.png", dpi=180)
    plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
