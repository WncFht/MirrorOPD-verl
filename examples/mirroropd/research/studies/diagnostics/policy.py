# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Policy-v3 run analysis, multi-run comparison, and figure generation.

Preserves the full producer -> consumer chain in one cohesive module:
``analyze`` (extract normalized series & summary) -> ``compare`` (align multiple runs on
recorded axes and outer-step boundaries) -> ``plot`` (render audited PNG/PDF figures via
``core.plotting``). Pure-stdlib at import time; matplotlib and numpy are imported lazily.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import statistics as st
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.research.core.artifacts import atomic_write_hashed
from examples.mirroropd.research.core.io import dump as write_json
from examples.mirroropd.research.core.io import read as read_json
from examples.mirroropd.research.core.io import read_rows, write_csv, write_text
from examples.mirroropd.research.core.plotting import load_style
from examples.mirroropd.research.studies.diagnostics.inventory import CATALOG_DATASETS, is_full_kl
from examples.mirroropd.research.studies.diagnostics.logs import (
    finite,
    metric_names,
    normalize,
    recorded_axes,
    stats,
    timing,
    values,
)

__all__ = [
    "analyze",
    "analyze_run",
    "archive",
    "compare_runs",
    "cost",
    "describe",
    "evaluation_detail",
    "flatten",
    "get",
    "gpu_observations",
    "gzip_bytes",
    "main",
    "normalize",
    "plot_comparison",
    "plot_run",
    "quantile",
    "recorded_axes",
    "reuse",
    "snapshot",
    "summarize",
    "telemetry",
]


def _discover_eval_datasets(keys: Iterable[str]) -> list[str]:
    """Discover dataset slugs with ``eval/<slug>/acc/mean``, ordered by ``CATALOG_DATASETS`` first."""
    found = {
        k.split("/", 2)[1] for k in keys if k.startswith("eval/") and k.endswith("/acc/mean") and k.count("/") == 3
    }
    ordered = [slug for slug in CATALOG_DATASETS if slug in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


# ---------------------------------------------------------------------------
# Producer 1: Single-run extraction & lossless archiving (analyze_policy_run)
# ---------------------------------------------------------------------------


def gzip_bytes(path: str | Path, data: bytes) -> None:
    """Atomically write deterministic gzip bytes (``mtime=0``)."""
    compressed = gzip.compress(data, mtime=0)
    atomic_write_hashed(path, lambda stream: stream.write(compressed))


def snapshot(source: str | Path, destination: str | Path) -> None:
    """Losslessly archive scrubbed exporter outputs without overwriting an existing snapshot."""
    src = Path(source)
    dst = Path(destination)
    if (dst / "history.jsonl.gz").exists():
        raise FileExistsError("Raw snapshot already exists; omit --snapshot-from to recompute analysis")
    dst.mkdir(parents=True, exist_ok=True)
    # Only already-scrubbed exporter outputs; intentionally exclude legacy analysis.json.
    for name in ("config.json", "source.json", "hardware.json", "package-versions.txt"):
        shutil.copyfile(src / name, dst / name)
    system = src / "system.jsonl.gz"
    if not system.is_file():
        system = src / "system-sampled.jsonl.gz"
    shutil.copyfile(system, dst / system.name)
    for name in ("summary.json", "metric-definitions.jsonl"):
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    gzip_bytes(dst / "history.jsonl.gz", (src / "history.jsonl").read_bytes())


def summarize(
    rows: Sequence[Mapping[str, Any]],
    series: Mapping[str, Mapping[str, Any]],
    system_rows: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize one policy-v3 run from raw history rows, normalized series, and telemetry."""
    catalog = {key: stats(series, key) for key in series}
    result: dict[str, Any] = {
        "history_events": len(rows),
        "outer_steps": len({r["step/outer"] for r in rows if "step/outer" in r}),
        "last_optimizer_step": max((r["step/optimizer"] for r in rows if "step/optimizer" in r), default=0),
        "numeric_metrics_excluding_axes_and_internal": len(series),
        "families": dict(sorted(Counter(k.split("/")[0] for k in series).items())),
        "statistics": catalog,
        "timing": timing(series),
    }

    counts = dict(series["rollout/response_count"]["points"]) if "rollout/response_count" in series else {}
    lengths = (
        dict(series["rollout/finish_reason/length_count"]["points"])
        if "rollout/finish_reason/length_count" in series
        else {}
    )
    total_responses = sum(counts.values())
    total_length_stopped = sum(lengths.values())
    result["training"] = {
        "responses": total_responses,
        "response_tokens": sum(values(series, "rollout/response_tokens")) if "rollout/response_tokens" in series else 0,
        "length_stopped_count": total_length_stopped,
        "length_stopped_fraction": (total_length_stopped / total_responses) if total_responses else 0.0,
        "length_stopped_fraction_by_step": [
            [s, lengths.get(s, 0) / counts[s]] for s in sorted(counts) if counts[s] > 0
        ],
        "finish_reason_counts": {
            reason: (
                sum(values(series, f"rollout/finish_reason/{reason}_count"))
                if f"rollout/finish_reason/{reason}_count" in series
                else 0
            )
            for reason in ("length", "stop", "unknown", "aborted", "completed")
        },
        "applied_updates": (
            sum(values(series, "optim/actor/update_applied")) if "optim/actor/update_applied" in series else 0
        ),
        "skipped_updates": (
            sum(values(series, "optim/actor/update_skipped")) if "optim/actor/update_skipped" in series else 0
        ),
        "low_ess_outer_steps": (
            [p for p in series["policy/anchor_behavior/ess_fraction"]["points"] if p[1] < 0.98]
            if "policy/anchor_behavior/ess_fraction" in series
            else []
        ),
    }

    evaluation: dict[str, list[dict[str, Any]]] = {}
    selected = (
        "acc/mean",
        "acc/mean_ci_low",
        "acc/mean_ci_high",
        "acc/pass@16",
        "acc/majority@16",
        "response_count",
        "prompt_count",
        "failed_count",
        "acc/prediction_missing_count",
        "generation/response_length/mean",
        "generation/finish_reason/length_count",
    )
    for dataset in _discover_eval_datasets(series.keys()):
        prefix = f"eval/{dataset}/"
        observed = {
            key.removeprefix(prefix): dict(record["points"]) for key, record in series.items() if key.startswith(prefix)
        }
        steps = sorted(observed["acc/mean"])
        evaluation[dataset] = [
            {
                "step": step,
                **{key: observed[key][step] if key in observed and step in observed[key] else None for key in selected},
            }
            for step in steps
        ]
    result["evaluation"] = evaluation
    result["evaluation_response_tokens_from_means"] = round(
        sum(
            row["response_count"] * row["generation/response_length/mean"]
            for dataset in evaluation.values()
            for row in dataset
            if finite(row.get("response_count")) and finite(row.get("generation/response_length/mean"))
        )
    )

    system_stats: dict[str, dict[str, Any]] = {}
    for key in sorted({k for row in system_rows for k, v in row.items() if k.startswith("system.") and finite(v)}):
        vals = [row[key] for row in system_rows if finite(row.get(key))]
        system_stats[key] = {"count": len(vals), "min": min(vals), "max": max(vals), "sample_mean": st.mean(vals)}
    result["system"] = {
        "rows": len(system_rows),
        "complete": bool(
            source and source.get("kind") == "wandb-offline" and source.get("decoder_status") == "finished"
        ),
        "api_sampled": not source or source.get("kind") != "wandb-offline",
        "statistics": system_stats,
        "note": (
            "All decoded periodic records; completeness refers to logs, not continuous monitoring. "
            if source and source.get("kind") == "wandb-offline"
            else "API sampled stream; "
        )
        + "Sample means are not time-weighted full-run means.",
    }
    return result


def _resolve_axis_map(data_dir: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    axis_path = data_dir / "metric-axes.json"
    if axis_path.is_file():
        return read_json(axis_path)
    for defs_name in ("metric-definitions.jsonl", "metric-definitions.jsonl.gz"):
        defs_path = data_dir / defs_name
        if defs_path.is_file():
            definitions = read_rows(defs_path)
            if definitions:
                axis_map = recorded_axes(rows, definitions)
                write_json(axis_path, axis_map)
                return axis_map
    from verl.utils.metric.schema import metric_axis

    axis_map = {key: metric_axis(key) for key in metric_names(rows)}
    write_json(axis_path, axis_map)
    return axis_map


def analyze_run(data_dir: str | Path, *, snapshot_from: str | Path | None = None) -> dict[str, Any]:
    """Extract normalized series, summary JSON, and metric catalog CSV for one policy-v3 run."""
    root = Path(data_dir)
    if snapshot_from is not None:
        snapshot(snapshot_from, root)
    history_path = root / "history.jsonl.gz"
    if not history_path.is_file():
        history_path = root / "history.jsonl"
    rows = read_rows(history_path)
    axis_map = _resolve_axis_map(root, rows)
    series = normalize(rows, axis_map)
    gzip_bytes(root / "series.json.gz", json.dumps(series, allow_nan=False).encode("utf-8"))
    system_path = root / "system.jsonl.gz"
    if not system_path.is_file():
        system_path = root / "system-sampled.jsonl.gz"
    system_rows = read_rows(system_path) if system_path.is_file() else []
    source = read_json(root / "source.json") if (root / "source.json").is_file() else {}
    result = summarize(rows, series, system_rows, source)
    write_json(root / "analysis.json", result)
    if result["statistics"]:
        write_csv(
            root / "metric-catalog.csv",
            [{"metric": key, **record} for key, record in result["statistics"].items()],
        )
    return result


# ---------------------------------------------------------------------------
# Producer 2: Multi-run comparison (compare_policy_runs)
# ---------------------------------------------------------------------------


def get(config: Any, path: str, default: Any = None) -> Any:
    current = config
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def quantile(vals: Sequence[float], fraction: float) -> float | None:
    ordered = sorted(vals)
    if not ordered:
        return None
    idx = (len(ordered) - 1) * fraction
    lo, hi = math.floor(idx), math.ceil(idx)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def describe(vals: Sequence[Any]) -> dict[str, Any]:
    filtered = [v for v in vals if finite(v)]
    if not filtered:
        return {"count": 0}
    return {
        "count": len(filtered),
        "mean": st.mean(filtered),
        "median": st.median(filtered),
        "min": min(filtered),
        "max": max(filtered),
        "p10": quantile(filtered, 0.1),
        "p90": quantile(filtered, 0.9),
    }


def evaluation_detail(key: str) -> bool:
    """Keep compact report evaluation fields while full series stay in the catalog."""
    if not key.startswith("eval/"):
        return False
    parts = key.split("/", 2)
    if len(parts) != 3:
        return False
    metric = parts[2]
    return (
        not metric.startswith("acc/")
        or metric in {"acc/mean", "acc/mean_ci_low", "acc/mean_ci_high", "acc/prediction_missing_count"}
        or re.fullmatch(r"acc/(pass|majority|all_correct)@\d+", metric) is not None
    )


def flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in config.items():
        path = prefix + str(key)
        if isinstance(value, Mapping) and value:
            result.update(flatten(value, path + "."))
        else:
            result[path] = value
    return result


def archive(source: str | Path, destination: str | Path) -> None:
    """Archive one exported run into a comparison bundle without overwriting."""
    src = Path(source)
    dst = Path(destination)
    if dst.exists():
        raise FileExistsError(f"Never overwrite an archived run: {dst}")
    dst.mkdir(parents=True)
    for name in ("config.json", "summary.json", "hardware.json", "source.json", "package-versions.txt"):
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    for name in ("history.jsonl", "metric-definitions.jsonl"):
        gz_src = src / (name + ".gz")
        if gz_src.is_file():
            shutil.copyfile(gz_src, dst / (name + ".gz"))
        else:
            gzip_bytes(dst / (name + ".gz"), (src / name).read_bytes())
    system_src = src / "system.jsonl.gz"
    if not system_src.is_file():
        system_src = src / "system-sampled.jsonl.gz"
    shutil.copyfile(system_src, dst / "system.jsonl.gz")


def cost(outer: Sequence[Mapping[str, Any]], through: int | float) -> dict[str, Any]:
    """Summarize non-overlapping outer + validation hours through an outer-step boundary."""
    selected = [r for r in outer if r["step/outer"] <= through]
    # First step, checkpoint, and validation steps are excluded from steady summaries.
    regular = [
        r
        for r in selected
        if r["step/outer"] > 1
        and "perf/timing/validation_seconds" not in r
        and "perf/timing/save_checkpoint_seconds" not in r
    ]
    keys = sorted({k for r in selected for k in r if k.startswith("perf/timing/")})
    sums = {k: sum(r[k] for r in selected if finite(r.get(k))) for k in keys}
    regular_stats = {k: describe([r[k] for r in regular if finite(r.get(k))]) for k in keys}
    training_s = sums.get("perf/timing/outer_step_seconds", 0.0)
    validation_s = sums.get("perf/timing/validation_seconds", 0.0)
    return {
        "outer_records": len(selected),
        "regular_records": len(regular),
        "sums": sums,
        "regular": regular_stats,
        "accounted_hours": (training_s + validation_s) / 3600.0,
        "training_hours": training_s / 3600.0,
        "validation_hours": validation_s / 3600.0,
        "validation_fraction": (validation_s / (training_s + validation_s)) if (training_s + validation_s) else None,
    }


def reuse(updates: Sequence[Mapping[str, Any]], epochs: int) -> list[dict[str, Any]]:
    """Group complete multi-epoch update batches on full-KL runs."""
    groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in updates:
        groups[int(row["step/outer"])].append(row)
    batches: list[dict[str, Any]] = []
    for step, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: r["step/update"])
        if len(ordered) != epochs:
            continue
        indices = [r["rollout/data_reuse/update_index"] for r in ordered]
        if indices != list(range(1, epochs + 1)):
            raise ValueError(f"Unexpected mini-batch/update layout: {step}: {indices}")
        if "distill/full_kl" not in ordered[0]:
            continue
        vals = [r["distill/full_kl"] for r in ordered]
        batches.append(
            {
                "outer": step,
                "first": vals[0],
                "last": vals[-1],
                "values": vals,
                "first_update": ordered[0]["step/update"],
                "last_update": ordered[-1]["step/update"],
                "relative_drop": 1.0 - vals[-1] / vals[0],
                "increases": sum(b > a for a, b in zip(vals[:-1], vals[1:], strict=True)),
            }
        )
    return batches


def telemetry(
    system: Sequence[Mapping[str, Any]],
    outer: Sequence[Mapping[str, Any]],
    gpu_count: int,
) -> dict[str, Any]:
    """Summarize periodic GPU telemetry across approximate train/validation wall windows."""
    times = sorted({r["_timestamp"] for r in system if finite(r.get("_timestamp"))})
    gaps = [b - a for a, b in zip(times[:-1], times[1:], strict=True)]
    gpu_times = sorted(
        {
            r["_timestamp"]
            for r in system
            if finite(r.get("_timestamp")) and all(finite(r.get(f"system.gpu.{i}.gpu")) for i in range(gpu_count))
        }
    )
    windows: list[tuple[float, float, str]] = []
    for row in outer:
        end = row["_timestamp"]
        validation = row.get("perf/timing/validation_seconds", 0.0)
        train_end = end - validation
        windows.append((train_end - row["perf/timing/outer_step_seconds"], train_end, "train"))
        if validation:
            windows.append((train_end, end, "validation"))
    windows.sort()
    outputs: dict[str, Any] = {}
    for trim in (0, 10):
        grouped: dict[str, list[Mapping[str, Any]]] = {"train": [], "validation": []}
        wi = 0
        for row in sorted((r for r in system if finite(r.get("_timestamp"))), key=lambda r: r["_timestamp"]):
            t = row["_timestamp"]
            while wi < len(windows) and windows[wi][1] < t:
                wi += 1
            if wi < len(windows):
                start, end, phase = windows[wi]
                if start + trim <= t <= end - trim:
                    grouped[phase].append(row)
        for phase, rows in grouped.items():
            out: dict[str, Any] = {"sample_times": len(rows)}
            for suffix in ("gpu", "memory", "memoryAllocatedBytes", "powerWatts", "temp"):
                samples = []
                for row in rows:
                    vals = [row.get(f"system.gpu.{i}.{suffix}") for i in range(gpu_count)]
                    if all(finite(v) for v in vals):
                        samples.append(st.mean(vals) / (2**30 if suffix == "memoryAllocatedBytes" else 1.0))
                out[suffix] = describe(samples)
            outputs[f"{phase}_trim{trim}"] = out
    memory = [
        v / 2**30
        for r in system
        for k, v in r.items()
        if k.startswith("system.gpu.") and k.endswith(".memoryAllocatedBytes") and finite(v)
    ]
    return {
        "rows": len(system),
        "sample_gap_seconds": describe(gaps),
        "complete_gpu_sample_gap_seconds": describe(
            [b - a for a, b in zip(gpu_times[:-1], gpu_times[1:], strict=True)]
        ),
        "phases": outputs,
        "nvml_sampled_max_gib": max(memory) if memory else None,
        "note": "All decoded periodic samples; phase bounds approximate; sample means are not time-weighted.",
    }


def analyze(
    path: str | Path,
    label: str,
    *,
    checkpoints: Sequence[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[Any, Any]]]:
    """Analyze one archived policy-v3 run for multi-run comparison."""
    root = Path(path)
    config = read_json(root / "config.json")
    source = read_json(root / "source.json")
    history_path = root / "history.jsonl.gz"
    if not history_path.is_file():
        history_path = root / "history.jsonl"
    defs_path = root / "metric-definitions.jsonl.gz"
    if not defs_path.is_file():
        defs_path = root / "metric-definitions.jsonl"
    rows = read_rows(history_path)
    definitions = read_rows(defs_path)
    axes = recorded_axes(rows, definitions)
    series = normalize(rows, axes)
    updates = [r for r in rows if "optim/actor/update_applied" in r]
    outer = [r for r in rows if "perf/timing/outer_step_seconds" in r]
    evals = [r for r in rows if any(k.startswith("eval/") and k.endswith("/acc/mean") for k in r)]
    epochs = int(get(config, "actor_rollout_ref.actor.ppo_epochs", 1) or 1)
    full = is_full_kl(config)
    if any(r["optim/actor/update_applied"] != 1 or r.get("optim/actor/update_skipped") != 0 for r in updates):
        raise ValueError("This comparison requires a separate treatment of skipped/unknown updates")
    update_steps = [r["step/update"] for r in updates]
    if update_steps != list(range(1, len(updates) + 1)):
        raise ValueError("Update coordinate is incomplete or duplicated")
    outer_steps = [r["step/outer"] for r in outer]
    if outer_steps != list(range(1, len(outer) + 1)):
        raise ValueError("Complete outer records are not contiguous")
    if any(r["step/optimizer"] != r["step/update"] for r in updates):
        raise ValueError("Attempt and optimizer coordinates differ")
    catalog = {k: stats(series, k) for k in series}
    counts = Counter(k.split("/")[0] for k in series)
    flags = {k: v["max"] for k, v in catalog.items() if "nonfinite" in k or k.endswith("/undefined")}
    hardware = read_json(root / "hardware.json") if (root / "hardware.json").is_file() else {}
    gpu_count = int(get(config, "trainer.n_gpus_per_node", 8) or 8)
    system_path = root / "system.jsonl.gz"
    if not system_path.is_file():
        system_path = root / "system-sampled.jsonl.gz"
    system_rows = read_rows(system_path) if system_path.is_file() else []
    result: dict[str, Any] = {
        "label": label,
        "id": root.name,
        "source": source,
        "hardware": hardware,
        "configuration": {
            k: get(config, k)
            for k in (
                "trainer.experiment_name",
                "trainer.total_training_steps",
                "trainer.n_gpus_per_node",
                "data.train_batch_size",
                "data.seed",
                "actor_rollout_ref.actor.ppo_epochs",
                "actor_rollout_ref.actor.optim.lr",
                "actor_rollout_ref.actor.optim.clip_grad",
                "distillation.distillation_loss.loss_mode",
                "distillation.distillation_loss.policy_loss_mode",
                "distillation.distillation_loss.full_vocab.backend",
                "trainer.test_freq",
                "trainer.save_freq",
            )
        },
        "coverage": {
            "history_records": len(rows),
            "numeric_metrics": len(series),
            "families": dict(sorted(counts.items())),
            "constant_metrics": sum(v["constant"] for v in catalog.values()),
            "complete_outer_steps": len(outer),
            "max_observed_outer": max((r["step/outer"] for r in rows if "step/outer" in r), default=0),
            "updates": len(updates),
            "last_evaluation_outer": evals[-1]["step/outer"] if evals else None,
            "evaluations": len(evals),
            "event_flags": flags,
            "updates_without_outer_record": [r["step/update"] for r in updates if r["step/outer"] not in outer_steps],
        },
        "time": cost(outer, len(outer)),
        "training": {},
        "evaluation": [],
        "reuse": reuse(updates, epochs),
        "selected_metrics": {
            k: v
            for k, v in catalog.items()
            if k.startswith(("optim/", "distill/", "policy/", "advantage/", "correction/", "perf/"))
        },
        "system": telemetry(system_rows, outer, gpu_count),
    }
    horizons = sorted({*(int(c) for c in (checkpoints or ()) if 0 < int(c) <= len(outer)), len(outer)})
    for through in horizons:
        selected = [r for r in outer if r["step/outer"] <= through]
        if not selected:
            continue
        responses = sum(r.get("rollout/response_count", 0) for r in selected)
        stopped = sum(r.get("rollout/finish_reason/length_count", 0) for r in selected)
        score_vals = [r["rollout/score/mean"] for r in selected if finite(r.get("rollout/score/mean"))]
        len_vals = [
            r["rollout/response_length/mean"] for r in selected if finite(r.get("rollout/response_length/mean"))
        ]
        result["training"][str(through)] = {
            "outer_steps": len(selected),
            "responses": responses,
            "response_tokens": sum(r.get("rollout/response_tokens", 0) for r in selected),
            "mean_score": st.mean(score_vals) if score_vals else None,
            "last20_score": st.mean(score_vals[-20:]) if score_vals else None,
            "last20_length": st.mean(len_vals[-20:]) if len_vals else None,
            "length_stopped_fraction": (stopped / responses) if responses else 0.0,
            "time": cost(outer, through),
        }
    clip_grad = get(config, "actor_rollout_ref.actor.optim.clip_grad")
    clipped = [
        r
        for r in updates
        if finite(clip_grad)
        and finite(r.get("optim/actor/grad_norm_preclip"))
        and r["optim/actor/grad_norm_preclip"] > clip_grad
    ]
    result["gradient_clip"] = {
        "count": len(clipped),
        "fraction": (len(clipped) / len(updates)) if updates else 0.0,
        "last_update": max((r["step/update"] for r in clipped), default=None),
    }
    for row in evals:
        entry = {
            "outer": row["step/outer"],
            "optimizer": row["step/optimizer"],
            "accounted_hours": cost(outer, row["step/outer"])["accounted_hours"],
            "metrics": {k: v for k, v in row.items() if evaluation_detail(k) and finite(v)},
        }
        result["evaluation"].append(entry)
    if full and result["reuse"]:
        result["fresh_vs_last"] = {}
        max_upd_outer = max(r["step/outer"] for r in updates)
        fvl_horizons = sorted({*(int(c) for c in (checkpoints or ()) if 0 < int(c) <= max_upd_outer), max_upd_outer})
        for through in fvl_horizons:
            tail = [b for b in result["reuse"] if b["outer"] <= through][-20:]
            if tail:
                result["fresh_vs_last"][str(through)] = {
                    "batches": len(tail),
                    "first_mean": st.mean(b["first"] for b in tail),
                    "last_mean": st.mean(b["last"] for b in tail),
                    "relative_drop_mean": st.mean(b["relative_drop"] for b in tail),
                    "within_batch_increases": sum(b["increases"] for b in tail),
                }
    coordinate: dict[str, dict[Any, Any]] = {"step/update": {}, "step/optimizer": {}, "step/outer": {}}
    for row in rows:
        for axis in coordinate:
            if axis in row and "step/outer" in row:
                coordinate[axis][row[axis]] = row["step/outer"]
    return result, series, catalog, flatten(config), coordinate


def compare_runs(
    data_dir: str | Path,
    runs: Mapping[str, str],
    *,
    snapshot_from: str | Path | None = None,
    compare_through: int | None = None,
) -> dict[str, Any]:
    """Compare multiple policy-v3 runs and emit ``analysis.json`` + ``comparison.json.gz``."""
    if not runs:
        raise ValueError("runs must be non-empty")
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    if snapshot_from is not None:
        src_root = Path(snapshot_from)
        for run_id in runs.values():
            archive(src_root / run_id, root / run_id)
    results: dict[str, Any] = {}
    all_series: dict[str, Any] = {}
    catalogs: dict[str, Any] = {}
    configs: dict[str, Any] = {}
    coordinates: dict[str, Any] = {}
    checkpoints = [compare_through] if compare_through is not None else None
    for label, run_id in runs.items():
        results[label], all_series[label], catalogs[label], configs[label], coordinates[label] = analyze(
            root / run_id, label, checkpoints=checkpoints
        )
    common_eval = sorted(set.intersection(*[{r["outer"] for r in v["evaluation"]} for v in results.values()]))
    common_update = sorted(set.intersection(*[{r["optimizer"] for r in v["evaluation"]} for v in results.values()]))
    shared = set.intersection(*(set(s) for s in all_series.values()))
    union = set.union(*(set(s) for s in all_series.values()))
    result = {
        "runs": results,
        "common_last_evaluation_outer": common_eval[-1] if common_eval else None,
        "common_evaluation_optimizer_steps": common_update,
        "common_numeric_metrics": len(shared),
        "union_numeric_metrics": len(union),
    }
    write_json(root / "analysis.json", result)
    differences = {
        k: {label: c.get(k) for label, c in configs.items()}
        for k in sorted(set.union(*(set(c) for c in configs.values())))
        if len({json.dumps(c.get(k), sort_keys=True) for c in configs.values()}) > 1
    }
    write_json(root / "config-differences.json", differences)
    bundle = {"analysis": result, "series": all_series, "coordinates": coordinates}
    gzip_bytes(root / "comparison.json.gz", json.dumps(bundle, allow_nan=False).encode("utf-8"))
    catalog_rows = [
        {"run": label, "metric": key, **record}
        for label, catalog in catalogs.items()
        for key, record in catalog.items()
    ]
    if catalog_rows:
        write_csv(root / "metric-catalog.csv", catalog_rows)
    if union:
        write_csv(
            root / "metric-coverage.csv",
            [
                {"metric": key, **{label: catalogs[label].get(key, {}).get("count", "missing") for label in runs}}
                for key in sorted(union)
            ],
        )
    return result


# ---------------------------------------------------------------------------
# Consumer: Audited figure generation (plot_policy_run + plot_policy_comparison)
# ---------------------------------------------------------------------------


def gpu_observations(rows: Sequence[Mapping[str, Any]], suffix: str, *, gpu_count: int = 8) -> Any:
    """Summarize complete multi-GPU telemetry samples; never substitute zero for missing devices."""
    import numpy as np

    result = []
    for row in rows:
        vals = [row.get(f"system.gpu.{device}.{suffix}") for device in range(gpu_count)]
        if finite(row.get("_timestamp")) and all(finite(v) for v in vals):
            result.append((row["_timestamp"], min(vals), float(np.median(vals)), max(vals)))
    if not result:
        return np.empty((0, 4), dtype=float)
    return np.array(sorted(result))


def _prepare_plotting(style_dir: str | Path | None = None) -> tuple[Any, Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fv = load_style(style_dir)
    fv.apply_rc("paper")
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
    return fv, plt, np


def _make_figure(
    fv: Any, plt: Any, rows: int, columns: int, title: str | None, width: float = 10, height: float | None = None
):
    fig, axes = plt.subplots(rows, columns, figsize=(width, height or (3 * rows + 0.8)), squeeze=False)
    if title:
        fig.suptitle(title, y=0.98, fontsize=13, fontweight="bold")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=fv.NEUTRALS["vmist"], linewidth=0.5)
        ax.set_axisbelow(True)
    return fig, axes.flatten()


def _save_audited(
    fv: Any, plt: Any, fig: Any, output: Path, name: str, caption: str, *, rect=(0, 0.075, 1, 0.94)
) -> list[str]:
    fig.tight_layout(rect=rect, h_pad=2.8, w_pad=2.5)
    fig.text(0.5, 0.018, caption, ha="center", va="bottom", fontsize=8, color=fv.NEUTRALS["baseline"])
    fig.canvas.draw()
    problems = fv.audit(fig, print_slot=fig.get_figwidth())
    lines = fv.format_audit_lines(problems)
    audit_path = output / f"{name}.audit.txt"
    write_text(audit_path, "\n".join(lines) + "\n" if problems else "PASS: no audit issues.\n")
    if any(fv.problem_severity(p) == "error" for p in problems):
        plt.close(fig)
        raise RuntimeError(f"Figure audit failed: {name}: {lines}")
    saved = [str(audit_path)]
    for extension in ("png", "pdf"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=180, facecolor=fv.NEUTRALS["paper"])
        saved.append(str(path))
    plt.close(fig)
    return saved


def _plot_metric(
    ax: Any, np: Any, series: Mapping[str, Any], key: str, label: str, color: Any, scale: float = 1.0
) -> None:
    x, y = np.array(series[key]["points"], dtype=float).T
    ax.plot(x, y * scale, label=label, color=color, linewidth=1.4)
    ax.set_xlabel(series[key]["axis"])


def _legend(ax: Any, columns: int = 2) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=columns, frameon=False, fontsize=8)


def plot_run(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    style_dir: str | Path | None = None,
    run_title: str | None = None,
    clip_grad: float | None = None,
    response_cap: int | None = None,
) -> dict[str, Any]:
    """Render audited policy-v3 figures from ``analyze_run`` outputs (``series.json.gz`` + ``analysis.json``)."""
    root = Path(data_dir)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    fv, plt, np = _prepare_plotting(style_dir)
    with gzip.open(root / "series.json.gz", "rt", encoding="utf-8") as stream:
        series = json.load(stream)
    analysis = read_json(root / "analysis.json")
    source = read_json(root / "source.json") if (root / "source.json").is_file() else {}
    config = read_json(root / "config.json") if (root / "config.json").is_file() else {}
    run_id = str(source.get("run") or root.name).split("/")[-1]
    prefix_title = run_title or run_id
    eff_clip_grad = clip_grad if clip_grad is not None else get(config, "actor_rollout_ref.actor.optim.clip_grad")
    eff_resp_cap = response_cap if response_cap is not None else get(config, "data.max_response_length")
    colors = fv.series_colors("paper", 3)
    neutral = fv.NEUTRALS["baseline"]

    rendered: list[str] = []
    skipped: list[str] = []

    def has_all(keys: Sequence[str]) -> bool:
        return all(k in series and bool(series[k].get("points")) for k in keys)

    # 1. training
    training_keys = (
        "optim/actor/loss",
        "optim/actor/grad_norm_preclip",
        "rollout/score/mean",
        "rollout/response_length/mean",
        "policy/entropy/pre_update",
    )
    if has_all(training_keys):
        fig, axes = _make_figure(fv, plt, 2, 2, f"{prefix_title}: optimization and rollout")
        for ax, keys, ylabel in zip(
            axes,
            [
                [("optim/actor/loss", "Loss"), ("optim/actor/grad_norm_preclip", "Gradient norm (preclip)")],
                [("rollout/score/mean", "Training task score (diagnostic)")],
                [("rollout/response_length/mean", "Mean response length")],
                [("policy/entropy/pre_update", "Pre-update entropy")],
            ],
            ["Recorded scalar", "Mean score", "Tokens", "Nats / token"],
            strict=True,
        ):
            for i, (key, label) in enumerate(keys):
                _plot_metric(ax, np, series, key, label, colors[i])
            ax.set_ylabel(ylabel)
            _legend(ax)
        if finite(eff_clip_grad) and float(eff_clip_grad) > 0:
            axes[0].axhline(float(eff_clip_grad), color=neutral, linestyle="--", linewidth=0.8)
        axes[1].set_ylim(0, 1)
        if finite(eff_resp_cap) and float(eff_resp_cap) > 0:
            axes[2].axhline(float(eff_resp_cap), color=neutral, linestyle="--", linewidth=0.8)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "training",
            "Observed updates; no smoothing. Task score is not included in the loss. "
            "Dashed: clip threshold / length cap.",
        )
        rendered.append("training")
    else:
        skipped.append("training")

    # 2. signal
    signal_keys = (
        "advantage/distillation/std",
        "advantage/distillation/abs_mean",
        "distill/advantage/sign_flip_fraction",
        "advantage/distillation/zero_fraction",
        "distill/student_teacher/sampled_log_gap_p01",
        "distill/student_teacher/sampled_log_gap_p50",
        "distill/student_teacher/sampled_log_gap_p99",
    )
    if has_all(signal_keys) and analysis["training"].get("length_stopped_fraction_by_step"):
        fig, axes = _make_figure(fv, plt, 2, 2, f"{prefix_title}: distillation signal and response truncation")
        for key, label, color in [("std", "Advantage std", colors[0]), ("abs_mean", "Mean |advantage|", colors[1])]:
            _plot_metric(axes[0], np, series, "advantage/distillation/" + key, label, color)
        axes[0].set_ylabel("Advantage magnitude")
        for key, label, color in [
            ("distill/advantage/sign_flip_fraction", "Current vs behavior signal flip", colors[0]),
            ("advantage/distillation/zero_fraction", "Exactly zero advantage", colors[1]),
        ]:
            _plot_metric(axes[1], np, series, key, label, color, 100.0)
        axes[1].set_ylabel("Token fraction (%)")
        for q, color in [("p01", colors[0]), ("p50", neutral), ("p99", colors[1])]:
            _plot_metric(axes[2], np, series, f"distill/student_teacher/sampled_log_gap_{q}", q, color)
        axes[2].set_ylabel("Sampled student - teacher log-prob")
        x, y = np.array(analysis["training"]["length_stopped_fraction_by_step"], dtype=float).T
        axes[3].plot(x, y * 100.0, color=colors[0], label="finish_reason = length")
        axes[3].set(xlabel="step/outer", ylabel="Responses (%)", ylim=(0, 100))
        for ax in axes:
            _legend(ax)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "signal",
            "Quantiles summarize recorded batches, not confidence intervals. "
            "Flip compares two signals on the same sampled tokens.",
        )
        rendered.append("signal")
    else:
        skipped.append("signal")

    # 3. behavior
    behavior_keys = (
        "policy/anchor_behavior/k3",
        "policy/anchor_behavior/ess_fraction",
        "policy/anchor_behavior/log_ratio_abs_mean",
        "policy/anchor_behavior/sequence_log_ratio_min",
        "policy/anchor_behavior/sequence_log_ratio_mean",
        "policy/anchor_behavior/sequence_log_ratio_max",
    )
    if has_all(behavior_keys):
        fig, axes = _make_figure(fv, plt, 2, 2, f"{prefix_title}: training recomputation versus rollout probabilities")
        for ax, suffix, label, ylabel in zip(
            axes[:3],
            ["k3", "ess_fraction", "log_ratio_abs_mean"],
            ["Anchor / behavior k3", "Token ESS fraction", "Mean |token log-ratio|"],
            ["k3 estimator", "ESS / token count", "Nats / token"],
            strict=True,
        ):
            _plot_metric(ax, np, series, "policy/anchor_behavior/" + suffix, label, colors[0])
            ax.set_ylabel(ylabel)
        axes[1].set_ylim(0.65, 1.02)
        for step, value in analysis["training"]["low_ess_outer_steps"]:
            axes[1].annotate(str(int(step)), (step, value), xytext=(8, -3), textcoords="offset points", fontsize=9)
        for suffix, label, color in [
            ("min", "Batch min", colors[1]),
            ("mean", "Batch mean", colors[0]),
            ("max", "Batch max", neutral),
        ]:
            _plot_metric(axes[3], np, series, "policy/anchor_behavior/sequence_log_ratio_" + suffix, label, color)
        axes[3].set_ylabel("Sum of token log-ratios / response")
        for ax in axes:
            _legend(ax, 3)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "behavior",
            "Ratios and ESS are diagnostics; behavior importance sampling is disabled. "
            "Sequence sums depend on response length.",
        )
        rendered.append("behavior")
    else:
        skipped.append("behavior")

    # 4. evaluation (dynamically discovered datasets)
    eval_map = analysis.get("evaluation") or {}
    ds_slugs = [slug for slug in CATALOG_DATASETS if eval_map.get(slug)]
    ds_slugs.extend(sorted(slug for slug in eval_map if eval_map[slug] and slug not in ds_slugs))
    active_datasets: list[tuple[str, str]] = []
    for ds in ds_slugs:
        title = CATALOG_DATASETS.get(ds, ds)
        prompt_cnt = eval_map[ds][-1].get("prompt_count")
        label = f"{title} ({int(prompt_cnt)} prompts)" if finite(prompt_cnt) else title
        active_datasets.append((ds, label))
    if active_datasets:
        fig, axes = _make_figure(
            fv,
            plt,
            1,
            len(active_datasets),
            f"{prefix_title}: validation mean accuracy",
            width=4 * len(active_datasets),
            height=4.2,
        )
        for idx, (ax, (dataset, label)) in enumerate(zip(axes, active_datasets, strict=True)):
            color = colors[idx % len(colors)]
            rows = analysis["evaluation"][dataset]
            steps = [r["step"] for r in rows]
            ax.plot(steps, [r["acc/mean"] * 100.0 for r in rows], marker="o", color=color, label=label)
            if all(finite(r.get("acc/mean_ci_low")) and finite(r.get("acc/mean_ci_high")) for r in rows):
                ax.fill_between(
                    steps,
                    [r["acc/mean_ci_low"] * 100.0 for r in rows],
                    [r["acc/mean_ci_high"] * 100.0 for r in rows],
                    color=color,
                    alpha=0.15,
                )
            ax.set(xlabel="step/optimizer", ylabel="Accuracy (%)", ylim=(0, 100))
            _legend(ax, 1)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "evaluation",
            "Shading: stored 95% prompt-bootstrap CI; not training-seed uncertainty.",
        )
        rendered.append("evaluation")
    else:
        skipped.append("evaluation")

    # 5. budget (pass@k / majority@k at last eval step)
    budget_points: dict[str, dict[tuple[str, int], dict[Any, float]]] = {}
    budget_ready = bool(active_datasets)
    for ds, _ in active_datasets:
        ds_step = analysis["evaluation"][ds][-1]["step"]
        ds_map: dict[tuple[str, int], dict[Any, float]] = {}
        for fam in ("pass", "majority"):
            for k in range(1, 17):
                mkey = f"eval/{ds}/acc/{fam}@{k}"
                pts = dict(series[mkey]["points"]) if mkey in series else {}
                if ds_step not in pts:
                    budget_ready = False
                    break
                ds_map[(fam, k)] = pts
            if not budget_ready:
                break
        if not budget_ready:
            break
        budget_points[ds] = ds_map

    if budget_ready:
        last_steps = {analysis["evaluation"][ds][-1]["step"] for ds, _ in active_datasets}
        budget_title = (
            f"{prefix_title}: sampling budget at optimizer step {next(iter(last_steps))}"
            if len(last_steps) == 1
            else f"{prefix_title}: sampling budget at latest evaluation step"
        )
        fig, axes = _make_figure(
            fv,
            plt,
            1,
            len(active_datasets),
            budget_title,
            width=4 * len(active_datasets),
            height=4.2,
        )
        for ax, (dataset, label) in zip(axes, active_datasets, strict=True):
            ds_step = analysis["evaluation"][dataset][-1]["step"]
            for fam, color in [("pass", colors[0]), ("majority", colors[1])]:
                y = [budget_points[dataset][(fam, k)][ds_step] * 100.0 for k in range(1, 17)]
                ax.plot(range(1, 17), y, color=color, marker=".", label=f"{fam}@k")
            mean_acc = analysis["evaluation"][dataset][-1]["acc/mean"] * 100.0
            ax.axhline(mean_acc, color=neutral, linestyle="--", label="Mean accuracy")
            step_suffix = f" (step {ds_step})" if len(last_steps) > 1 else ""
            ax.set(xlabel=f"k: {label}{step_suffix}", ylabel="Accuracy (%)", ylim=(0, 100), xticks=[1, 4, 8, 12, 16])
            _legend(ax, 2)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "budget",
            "pass@k uses a correctness oracle. Majority: parsed answers, abstentions, averaged ties.",
        )
        rendered.append("budget")
    else:
        skipped.append("budget")

    # 6. timing
    times = analysis["timing"]["regular_mean_seconds"]
    stage_names = [
        "rollout_pipeline",
        "update_actor",
        "old_log_prob",
        "update_weights",
        "teacher_forward",
        "teacher_transfer",
        "adv",
    ]
    if "perf/timing/outer_step_seconds" in series and all(finite(times.get(n)) for n in stage_names):
        fig, axes = _make_figure(
            fv, plt, 1, 2, f"{prefix_title}: training-stage cost and validation overhead", width=11, height=4.8
        )
        axes[0].barh(range(len(stage_names)), [times[n] for n in stage_names], color=colors[0])
        axes[0].set(
            yticks=range(len(stage_names)),
            yticklabels=[n.replace("_", " ") for n in stage_names],
            xlabel="Mean seconds / regular step",
        )
        axes[0].invert_yaxis()
        max_stage = max(times[n] for n in stage_names)
        for i, name in enumerate(stage_names):
            axes[0].text(times[name] + max(0.05, max_stage * 0.02), i, f"{times[name]:.2f}", va="center", fontsize=9)
        axes[0].set_xlim(0, max(max_stage * 1.25, 1.0))
        outer = dict(series["perf/timing/outer_step_seconds"]["points"])
        validation = (
            dict(series["perf/timing/validation_seconds"]["points"])
            if "perf/timing/validation_seconds" in series
            else {}
        )
        steps = sorted(outer)
        outer_h = np.cumsum([outer[s] for s in steps]) / 3600.0
        validation_h = np.cumsum([validation.get(s, 0.0) for s in steps]) / 3600.0
        axes[1].plot(steps, outer_h, label="Training (incl. checkpoint)", color=colors[0])
        axes[1].plot(steps, validation_h, label="Validation", color=colors[1])
        axes[1].plot(steps, outer_h + validation_h, label="Accounted total", color=neutral)
        axes[1].set(xlabel="step/outer", ylabel="Cumulative hours", ylim=(0, None))
        _legend(axes[1], 1)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "timing",
            f"Regular = {analysis['timing']['regular_count']} steps excluding startup and evaluation. "
            "Nested timers are not added; no unmeasured stage is fabricated.",
        )
        rendered.append("timing")
    else:
        skipped.append("timing")

    # 7. evaluation_cost
    if (
        active_datasets
        and has_all(["perf/timing/validation_seconds", "perf/timing/validation_rollout_seconds"])
        and all(
            all(
                finite(r.get(k))
                for k in (
                    "generation/response_length/mean",
                    "generation/finish_reason/length_count",
                    "acc/prediction_missing_count",
                    "response_count",
                )
            )
            and float(r["response_count"]) > 0.0
            for ds, _ in active_datasets
            for r in analysis["evaluation"][ds]
        )
    ):
        fig, axes = _make_figure(fv, plt, 2, 2, f"{prefix_title}: validation length, truncation and cost")
        for idx, (dataset, label) in enumerate(active_datasets):
            color = colors[idx % len(colors)]
            rows = analysis["evaluation"][dataset]
            x = [r["step"] for r in rows]
            for ax, y in [
                (axes[0], [r["generation/response_length/mean"] for r in rows]),
                (axes[1], [100.0 * r["generation/finish_reason/length_count"] / r["response_count"] for r in rows]),
                (axes[2], [100.0 * r["acc/prediction_missing_count"] / r["response_count"] for r in rows]),
            ]:
                ax.plot(x, y, marker=".", color=color, label=label.split(" (")[0])
                ax.set_xlabel("step/optimizer")
        axes[0].set_ylabel("Mean response tokens")
        axes[1].set_ylabel("Length-stopped responses (%)")
        axes[2].set_ylabel("Missing parsed answers (%)")
        _plot_metric(axes[3], np, series, "perf/timing/validation_seconds", "Full validation", colors[0], 1 / 60.0)
        _plot_metric(
            axes[3], np, series, "perf/timing/validation_rollout_seconds", "Validation rollout", colors[1], 1 / 60.0
        )
        axes[3].set_ylabel("Minutes / evaluation")
        for ax in axes:
            ax.set_ylim(0, None)
            _legend(ax, 3)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "evaluation_cost",
            "Missing parsed answers and length stops can overlap.",
        )
        rendered.append("evaluation_cost")
    else:
        skipped.append("evaluation_cost")

    # 8. resources
    system_path = root / "system.jsonl.gz"
    if not system_path.is_file():
        system_path = root / "system-sampled.jsonl.gz"
    system_rows = read_rows(system_path) if system_path.is_file() else []
    gpu_mem = gpu_observations(system_rows, "memoryAllocatedBytes") if system_rows else np.empty((0, 4))
    gpu_busy = gpu_observations(system_rows, "gpu") if system_rows else np.empty((0, 4))
    if (
        has_all(["perf/actor/allocated_peak_gib", "perf/actor/reserved_peak_gib", "perf/actor/mfu"])
        and gpu_mem.size > 0
        and gpu_busy.size > 0
    ):
        fig, axes = _make_figure(fv, plt, 2, 2, f"{prefix_title}: process memory and sampled device telemetry")
        _plot_metric(axes[0], np, series, "perf/actor/allocated_peak_gib", "Actor allocated high-water", colors[0])
        _plot_metric(axes[0], np, series, "perf/actor/reserved_peak_gib", "Actor reserved high-water", colors[1])
        axes[0].set(ylabel="GiB (process allocator)", ylim=(0, None))
        _plot_metric(axes[1], np, series, "perf/actor/mfu", "Actor MFU estimate", colors[0], 100.0)
        axes[1].set(ylabel="Model FLOP utilization (%)", ylim=(0, 100))
        start = min(r["_timestamp"] for r in system_rows if finite(r.get("_timestamp")))
        for ax, observed, scale, label, ylabel in [
            (axes[2], gpu_mem, 1.0 / 2**30, "Device memory (8 GPUs)", "GiB (device-wide)"),
            (axes[3], gpu_busy, 1.0, "GPU busy (8 GPUs)", "Utilization (%)"),
        ]:
            x = (observed[:, 0] - start) / 3600.0
            ax.plot(x, observed[:, 2] * scale, color=colors[0], linewidth=1, label=label)
            ax.fill_between(x, observed[:, 1] * scale, observed[:, 3] * scale, color=colors[0], alpha=0.15)
            ax.set(xlabel="Hours since first telemetry sample", ylabel=ylabel, ylim=(0, None))
        axes[3].set_ylim(0, 105)
        for ax in axes:
            _legend(ax, 1)
        _save_audited(
            fv,
            plt,
            fig,
            output,
            "resources",
            "Top: allocator high-water / model-based MFU. Bottom: sampled median and device min-max; "
            "not a complete timeline or SM activity.",
        )
        rendered.append("resources")
    else:
        skipped.append("resources")

    if not rendered:
        raise ValueError(f"No plottable metric panels found in snapshot: {root}")
    return {"mode": "run", "data_dir": str(root), "out_dir": str(output), "rendered": rendered, "skipped": skipped}


def plot_comparison(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    style_dir: str | Path | None = None,
    labels: Mapping[str, str] | None = None,
    clip_grad: float | None = None,
) -> dict[str, Any]:
    """Render audited multi-run comparison figures from ``compare_runs`` outputs (``comparison.json.gz``)."""
    from matplotlib.lines import Line2D

    root = Path(data_dir)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    fv, plt, np = _prepare_plotting(style_dir)
    with gzip.open(root / "comparison.json.gz", "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    runs = bundle["analysis"]["runs"]
    series = bundle["series"]
    order = list(runs)
    palette = fv.series_colors("paper", max(len(order), 4))
    colors = {key: palette[i % len(palette)] for i, key in enumerate(order)}
    run_labels = {key: (labels.get(key, key) if labels else key) for key in order}

    rendered: list[str] = []
    skipped: list[str] = []

    def save_comp(fig: Any, name: str, caption: str, show_legend: bool = True) -> None:
        if show_legend:
            fig.legend(
                handles=[Line2D([0], [0], color=colors[k], label=run_labels[k], lw=2) for k in order],
                loc="upper center",
                ncol=min(3, len(order)),
                frameon=False,
                fontsize=9,
            )
        _save_audited(
            fv,
            plt,
            fig,
            output,
            name,
            caption,
            rect=(0, 0.10, 1, 0.88 if show_legend else 0.97),
        )
        rendered.append(name)

    # 1. Evaluation curves across outer / optimizer / accounted_hours (dynamically discovered)
    all_eval_keys = [k for key in order for e in runs[key]["evaluation"] for k in e["metrics"].keys()]
    active_ds = [(slug, CATALOG_DATASETS.get(slug, slug)) for slug in _discover_eval_datasets(all_eval_keys)]
    if active_ds:
        for mode in ("outer", "optimizer", "accounted_hours"):
            fig, axes = _make_figure(fv, plt, 1, len(active_ds), None, width=5 * len(active_ds), height=4.3)
            for ax, (slug, title) in zip(axes, active_ds, strict=True):
                for key in order:
                    pts = [e for e in runs[key]["evaluation"] if f"eval/{slug}/acc/mean" in e["metrics"]]
                    if not pts:
                        continue
                    xs = [e[mode] for e in pts]
                    ys = [100.0 * e["metrics"][f"eval/{slug}/acc/mean"] for e in pts]
                    ax.plot(xs, ys, color=colors[key], marker="o", markersize=3, lw=1.4, label=run_labels[key])
                ax.set_title(title)
                ax.set_ylabel("Mean accuracy (%)")
                ax.set_xlabel(
                    {
                        "outer": "Outer step",
                        "optimizer": "Applied optimizer updates",
                        "accounted_hours": "Accounted train + validation hours",
                    }[mode]
                )
                if mode == "optimizer" and all(e["optimizer"] > 0 for k in order for e in runs[k]["evaluation"]):
                    ax.set_xscale("log")
            save_comp(fig, "evaluation-" + mode, "Actual checkpoints only; no imputed evaluations.")
    else:
        skipped.extend(["evaluation-outer", "evaluation-optimizer", "evaluation-accounted_hours"])

    # 2. Cost breakdown at common or max outer horizon
    has_cost = all(bool(runs[k].get("training")) for k in order)
    if has_cost:
        fig, axes = _make_figure(fv, plt, 1, 2, None, width=10, height=4.3)
        group_colors = fv.series_colors("paper", 4)
        components: list[list[float]] = [[], [], [], []]
        shared_horizons = set.intersection(*(set(runs[k]["training"].keys()) for k in order))
        common_h = sorted(shared_horizons, key=int)[-1] if shared_horizons else None
        horizons: dict[str, str] = {}
        for key in order:
            horizon = common_h if common_h is not None else sorted(runs[key]["training"], key=int)[-1]
            horizons[key] = horizon
            reg = runs[key]["training"][horizon]["time"]["regular"]

            def _val(stage: str, reg_map: Mapping[str, Any] = reg) -> float:
                return float(reg_map.get(f"perf/timing/{stage}_seconds", {}).get("mean", 0.0))

            known = [_val("rollout_pipeline"), _val("teacher_forward") + _val("teacher_transfer"), _val("update_actor")]
            outer_mean = _val("outer_step")
            for idx, v in enumerate(known + [max(0.0, outer_mean - sum(known))]):
                components[idx].append(v)
        bottom = np.zeros(len(order))
        for idx, stage_label in enumerate(("Rollout", "Teacher + transfer", "Actor", "Other step work")):
            axes[0].bar(order, components[idx], bottom=bottom, color=group_colors[idx], label=stage_label)
            bottom += components[idx]
        axes[0].set_ylabel("Mean regular-step seconds")
        axes[0].set_xlabel("Run")
        axes[0].legend(loc="upper left", frameon=False, fontsize=8)
        for i, key in enumerate(order):
            t = runs[key]["training"][horizons[key]]["time"]
            axes[1].bar(i, t["training_hours"], color=group_colors[0], label="Training" if i == 0 else None)
            axes[1].bar(
                i,
                t["validation_hours"],
                bottom=t["training_hours"],
                color=group_colors[1],
                label="Validation" if i == 0 else None,
            )
        axes[1].set_xticks(range(len(order)), order)
        axes[1].set_xlabel("Run")
        axes[1].set_ylabel("Accounted hours")
        axes[1].legend(loc="upper left", frameon=False, fontsize=8)
        save_comp(fig, "cost", "Checkpoint is inside training; non-overlapping outer + validation timers.", False)
    else:
        skipped.append("cost")

    # 3. Training dynamics
    if all(
        all(
            k in series[run_key] and series[run_key][k].get("points")
            for k in (
                "rollout/score/mean",
                "rollout/response_length/mean",
                "rollout/response_count",
                "rollout/finish_reason/length_count",
                "optim/actor/grad_norm_preclip",
            )
        )
        for run_key in order
    ):
        fig, axes = _make_figure(fv, plt, 2, 2, None, width=10, height=7.8)
        for key in order:
            for ax, metric_name, scale in [
                (axes[0], "rollout/score/mean", 100.0),
                (axes[1], "rollout/response_length/mean", 1.0),
                (axes[3], "optim/actor/grad_norm_preclip", 1.0),
            ]:
                x, y = np.array(series[key][metric_name]["points"], dtype=float).T
                ax.plot(x, y * scale, color=colors[key], lw=1.4)
            counts_map = dict(series[key]["rollout/response_count"]["points"])
            len_rows = [
                (x, 100.0 * v / counts_map[x])
                for x, v in series[key]["rollout/finish_reason/length_count"]["points"]
                if x in counts_map and counts_map[x] > 0
            ]
            if len_rows:
                axes[2].plot([r[0] for r in len_rows], [r[1] for r in len_rows], color=colors[key])
        for ax, title, ylabel in zip(
            axes,
            ["Training score", "Training response length", "Length-limit stops", "Gradient norm"],
            ["Mean task score (%)", "Tokens", "Fraction (%)", "Global norm"],
            strict=True,
        ):
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Optimizer update" if ax is axes[3] else "Outer step")
        cfg_clips = {
            float(runs[k]["configuration"]["actor_rollout_ref.actor.optim.clip_grad"])
            for k in order
            if finite(runs[k].get("configuration", {}).get("actor_rollout_ref.actor.optim.clip_grad"))
        }
        eff_clip = clip_grad if clip_grad is not None else (next(iter(cfg_clips)) if len(cfg_clips) == 1 else None)
        if finite(eff_clip) and float(eff_clip) > 0:
            axes[3].axhline(float(eff_clip), color=fv.NEUTRALS.get("vink", fv.NEUTRALS["baseline"]), ls="--", lw=1)
        save_comp(fig, "training", "Observed rollout and preclip gradient norm trajectories.")
    else:
        skipped.append("training")

    if not rendered:
        raise ValueError(f"No plottable comparison panels found in {root}")
    return {
        "mode": "comparison",
        "data_dir": str(root),
        "out_dir": str(output),
        "rendered": rendered,
        "skipped": skipped,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Extract normalized series and summary for one policy-v3 run")
    p_an.add_argument("--data", type=Path, required=True, help="Run analysis directory")
    p_an.add_argument("--snapshot-from", type=Path, help="Optional scrubbed export directory to archive losslessly")

    p_cmp = sub.add_parser("compare", help="Compare multiple explicit policy-v3 runs on recorded axes")
    p_cmp.add_argument("--data", type=Path, required=True, help="Comparison output directory")
    p_cmp.add_argument("--runs", nargs="+", required=True, help="Explicit LABEL=RUN_ID entries")
    p_cmp.add_argument("--snapshot-from", type=Path, help="Optional parent directory of exported runs to archive")
    p_cmp.add_argument("--compare-through", type=int, help="Optional outer-step checkpoint horizon for comparison")

    p_plot = sub.add_parser("plot", help="Render audited figures from analyze or compare artifacts")
    p_plot.add_argument("--data", type=Path, required=True, help="Directory with series.json.gz or comparison.json.gz")
    p_plot.add_argument("--out", type=Path, required=True, help="Output directory for PNG, PDF, and audit files")
    p_plot.add_argument("--mode", choices=("auto", "run", "comparison"), default="auto")
    p_plot.add_argument("--style-dir", type=Path, help="Optional figure-viz assets/mpl directory")

    args = parser.parse_args(argv)
    if args.command == "analyze":
        result = analyze_run(args.data, snapshot_from=args.snapshot_from)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k
                    in (
                        "history_events",
                        "outer_steps",
                        "last_optimizer_step",
                        "numeric_metrics_excluding_axes_and_internal",
                        "families",
                    )
                },
                indent=2,
            )
        )
    elif args.command == "compare":
        runs: dict[str, str] = {}
        for value in args.runs:
            if "=" not in value:
                parser.error(f"Invalid --runs entry {value!r}; expected LABEL=RUN_ID")
            label, run_id = value.split("=", 1)
            label, run_id = label.strip(), run_id.strip()
            if not label or not run_id:
                parser.error(f"Invalid --runs entry {value!r}; both LABEL and RUN_ID must be non-empty")
            if label in runs:
                parser.error(f"Duplicate --runs label {label!r}")
            runs[label] = run_id
        result = compare_runs(args.data, runs, snapshot_from=args.snapshot_from, compare_through=args.compare_through)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k != "runs"},
                indent=2,
            )
        )
    elif args.command == "plot":
        mode = args.mode
        if mode == "auto":
            mode = "comparison" if (args.data / "comparison.json.gz").is_file() else "run"
        if mode == "comparison":
            manifest = plot_comparison(args.data, args.out, style_dir=args.style_dir)
        else:
            manifest = plot_run(args.data, args.out, style_dir=args.style_dir)
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
