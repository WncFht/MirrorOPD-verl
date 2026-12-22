# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pipeline step-timing summary and Torch CUDA decode-trace analysis.

Merges single-run pipeline timing summarization (``analyze-run``) and overlapping-stream
CUDA trace summarization (``decode-trace``). Pure-stdlib at import time.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from examples.mirroropd.research.core.io import dump as write_json
from examples.mirroropd.research.core.io import write_text
from examples.mirroropd.research.studies.diagnostics.logs import finite as is_number
from examples.mirroropd.research.studies.diagnostics.logs import read_rows, write_rows

__all__ = [
    "DISJOINT_STEP_TIMING_KEYS",
    "is_number",
    "main",
    "read_rows",
    "summarize",
    "summarize_decode_trace",
    "summarize_decode_trace_file",
    "summarize_run",
    "union_duration",
    "write_rows",
]

# Only disjoint step components belong in the stage breakdown. ``rollout_batch`` overlaps
# ``gen``, and ``testing`` runs outside ``timing_s/step``. Optional ``save_checkpoint`` is
# amortized across all selected steady steps.
DISJOINT_STEP_TIMING_KEYS: tuple[str, ...] = (
    "gen",
    "teacher_forward",
    "teacher_transfer",
    "old_log_prob",
    "adv",
    "update_actor",
    "save_checkpoint",
    "update_weights",
)


def summarize_run(directory: str | Path, gpus: int = 8, batch: int = 64) -> dict[str, Any]:
    """Summarize sparse ``history.jsonl`` step timings and write ``analysis.json``."""
    if gpus <= 0 or batch <= 0:
        raise ValueError("gpus and batch must be positive")
    root = Path(directory)
    history_path = root / "history.jsonl"
    if not history_path.is_file():
        history_path = root / "history.jsonl.gz"
    rows = read_rows(history_path)
    train = [r for r in rows if is_number(r.get("timing_s/step")) and is_number(r.get("training/global_step"))]
    steady = [r for r in train if r["training/global_step"] > 1]
    if not steady:
        steady = train
    result: dict[str, Any] = {
        "training_rows": len(train),
        "normalization_gpus": gpus,
        "prompts_per_step": batch,
    }
    if train:
        result["last_observed_global_step"] = max(r["training/global_step"] for r in train)
        result["observed_training_seconds"] = sum(r["timing_s/step"] for r in train)
        result["observed_testing_seconds"] = sum(
            r["timing_s/testing"] for r in rows if is_number(r.get("timing_s/testing"))
        )
        total = result["observed_training_seconds"] + result["observed_testing_seconds"]
        result["testing_fraction_of_timed_work"] = (result["observed_testing_seconds"] / total) if total else 0.0
    if steady:
        result["steady_steps"] = [r["training/global_step"] for r in steady]
        result["steady"] = {}
        for key in sorted({k for r in steady for k in r if not k.startswith(("val-", "_"))}):
            vals = [r[key] for r in steady if is_number(r.get(key))]
            if vals:
                result["steady"][key] = {
                    "mean": mean(vals),
                    "median": median(vals),
                    "min": min(vals),
                    "max": max(vals),
                }
        step = mean(r["timing_s/step"] for r in steady)
        stage_seconds = {
            k: sum(r["timing_s/" + k] for r in steady if is_number(r.get("timing_s/" + k))) / len(steady)
            for k in DISJOINT_STEP_TIMING_KEYS
            if any(is_number(r.get("timing_s/" + k)) for r in steady)
        }
        stage_seconds["other"] = step - sum(stage_seconds.values())
        result["stage_seconds"] = stage_seconds
        result["stage_percent"] = {k: (v / step * 100.0) if step else 0.0 for k, v in stage_seconds.items()}
        total_step_seconds = sum(r["timing_s/step"] for r in steady)
        total_tokens = sum(r["perf/total_num_tokens"] for r in steady if is_number(r.get("perf/total_num_tokens")))
        result["aggregate_valid_tokens_per_second"] = total_tokens / total_step_seconds if total_step_seconds else 0.0
        result["normalized_valid_tokens_per_second"] = result["aggregate_valid_tokens_per_second"] / gpus
        result["prompts_per_minute"] = (batch / step * 60.0) if step else 0.0
    for key in ("response_length/clip_ratio", "critic/score/mean"):
        vals = [r[key] for r in train if is_number(r.get(key))]
        if vals:
            result["pooled_" + key] = mean(vals)
    write_json(root / "analysis.json", result)
    return result


# Canonical alias kept for run-summary callers.
summarize = summarize_run


def union_duration(intervals: Iterable[tuple[float, float]]) -> float:
    """Measure the union of half-open intervals so overlapping streams count only once."""
    ordered = sorted((a, b) for a, b in intervals if b > a)
    if not ordered:
        return 0.0
    total = 0.0
    start, end = ordered[0]
    for left, right in ordered[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def summarize_decode_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize CUDA activity in a Torch Chrome trace without double-counting stream overlap.

    The denominator is the first-to-last device activity envelope. This is an instrumented
    interval, not nvidia-smi utilization, SM occupancy, or FLOP usage.
    """
    events = trace["traceEvents"]
    device_events = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"} and e.get("dur", 0) > 0
    ]
    if not any(e.get("cat") == "kernel" for e in device_events):
        raise ValueError("Trace has no CUDA kernels; CPU-only traces do not validate GPU profiling")
    devices: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for event in device_events:
        devices[event["args"]["device"]].append(event)
    annotations = Counter(e["name"] for e in events if e.get("cat") == "user_annotation")
    out: dict[str, Any] = {"annotations": dict(annotations), "devices": {}}
    for device, records in devices.items():
        kernels = [e for e in records if e["cat"] == "kernel"]
        start = min(e["ts"] for e in records)
        end = max(e["ts"] + e["dur"] for e in records)
        busy = union_duration((e["ts"], e["ts"] + e["dur"]) for e in records)
        kernel_busy = union_duration((e["ts"], e["ts"] + e["dur"]) for e in kernels)
        counts: Counter[str] = Counter()
        durations: Counter[str] = Counter()
        for event in kernels:
            counts[event["name"]] += 1
            durations[event["name"]] += event["dur"]
        out["devices"][device] = {
            "activity_envelope_ms": (end - start) / 1000.0,
            "device_activity_union_ms": busy / 1000.0,
            "kernel_union_ms": kernel_busy / 1000.0,
            "device_activity_envelope_fraction": busy / (end - start),
            "kernel_count": len(kernels),
            "top_kernels_by_summed_duration": [
                {"name": name, "count": counts[name], "sum_ms": duration / 1000.0}
                for name, duration in durations.most_common(8)
            ],
        }
    out["interpretation"] = (
        "Profiled interval only; overhead changes gaps. Activity union is not compute/bandwidth utilization. "
        "Top-kernel durations are summed and can overlap. Use separate unprofiled runs for speed comparisons."
    )
    return out


def summarize_decode_trace_file(trace_path: str | Path, out_path: str | Path | None = None) -> dict[str, Any]:
    """Load a plain or gzipped Chrome trace file, summarize CUDA activity, and optionally save JSON."""
    source = Path(trace_path)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as stream:
        result = summarize_decode_trace(json.load(stream))
    if out_path is not None:
        write_text(out_path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("analyze-run", help="Summarize sparse history.jsonl pipeline timings")
    p_run.add_argument("--out", type=Path, required=True, help="Existing snapshot directory containing history.jsonl")
    p_run.add_argument("--gpus", type=int, default=8)
    p_run.add_argument("--batch", type=int, default=64)

    p_trace = sub.add_parser("decode-trace", help="Summarize CUDA activity from a Torch Chrome trace")
    p_trace.add_argument("trace", type=Path, help="Path to trace .json or .json.gz")
    p_trace.add_argument("--out", type=Path, help="Optional JSON output file")

    args = parser.parse_args(argv)
    if args.command == "analyze-run":
        if args.gpus <= 0 or args.batch <= 0:
            parser.error("gpus and batch must be positive")
        result = summarize_run(args.out, args.gpus, args.batch)
        print(json.dumps({k: v for k, v in result.items() if k != "steady"}, ensure_ascii=False, indent=2))
    elif args.command == "decode-trace":
        result = summarize_decode_trace_file(args.trace, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
