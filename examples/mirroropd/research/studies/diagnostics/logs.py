# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Training, evaluation, W&B, and SwanLab log readers with axis validation and timing semantics.

Pure-stdlib at import time. Preserves sparse observations, rejects conflicting duplicate
observations and missing axes, and accounts for non-overlapping outer/validation timers.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.research.core.io import dump as write_json
from examples.mirroropd.research.core.io import read as read_json
from examples.mirroropd.research.core.io import read_rows

__all__ = [
    "REGULAR_TIMING_STAGES",
    "finite",
    "is_number",
    "main",
    "metric_names",
    "normalize",
    "parse_console_log",
    "read_eval_records",
    "read_rows",
    "read_swanlab_metrics",
    "read_wandb_decoded",
    "recorded_axes",
    "resolve_logs_repo",
    "scrub",
    "stats",
    "timestamp_ns",
    "timing",
    "values",
    "write_rows",
]

REGULAR_TIMING_STAGES: tuple[str, ...] = (
    "rollout_pipeline",
    "teacher_transfer",
    "teacher_forward",
    "old_log_prob",
    "update_actor",
    "update_weights",
    "adv",
)

_SECRET_KEY_RE = re.compile(r"api.?key|password|secret|credential|access.?token", re.IGNORECASE)
_STEP_PREFIX_RE = re.compile(r"\bstep:(\d+) - ")
_NUMPY_SCALAR_RE = re.compile(r"^np\.(?:float\d*|int\d*)\((.*)\)$")


def finite(value: Any) -> bool:
    """Return True for finite int/float observations; reject booleans, NaN, and infinity."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


is_number = finite


def write_rows(path: str | os.PathLike[str], rows: Iterable[Any], *, allow_nan: bool = False) -> Path:
    """Atomically write JSONL rows to a plain or ``.gz`` file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw:
            temporary = Path(raw.name)
            if target.suffix == ".gz":
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                    for row in rows:
                        line = json.dumps(row, ensure_ascii=False, allow_nan=allow_nan) + "\n"
                        gz.write(line.encode("utf-8"))
            else:
                for row in rows:
                    line = json.dumps(row, ensure_ascii=False, allow_nan=allow_nan) + "\n"
                    raw.write(line.encode("utf-8"))
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def scrub(obj: Any, nonfinite_to_none: bool = True) -> Any:
    """Redact secret-like keys and optionally convert non-finite floats to ``None``."""
    if isinstance(obj, dict):
        return {
            k: "[REDACTED]" if _SECRET_KEY_RE.search(str(k)) else scrub(v, nonfinite_to_none) for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [scrub(v, nonfinite_to_none) for v in obj]
    if nonfinite_to_none and isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def timestamp_ns(value: str) -> int:
    """Convert a UTC protobuf ISO-8601 timestamp without dropping its nanosecond remainder."""
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("Expected a UTC protobuf timestamp")
    seconds, _, fractional = value[:-1].partition(".")
    if fractional and (not fractional.isdigit() or len(fractional) > 9):
        raise ValueError(f"Invalid fractional seconds in timestamp: {value!r}")
    epoch = int(datetime.strptime(seconds, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    return epoch * 10**9 + int(fractional.ljust(9, "0"))


def resolve_logs_repo(logs_repo: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the local wandb-logs repository without hardcoded machine paths."""
    raw = logs_repo if logs_repo is not None else os.environ.get("WANDB_LOGS_REPO")
    if raw:
        return Path(raw).expanduser().resolve()
    return (paths.workspace_root() / "wandb-logs").resolve()


def metric_names(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return sorted non-internal, non-axis keys that have at least one finite observation."""
    return sorted({k for row in rows for k, v in row.items() if finite(v) and not k.startswith(("_", "step/"))})


def recorded_axes(
    rows: Sequence[Mapping[str, Any]],
    definitions: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Build and validate a per-metric axis map from recorded metric definitions."""
    axes: dict[str, str] = {}
    for record in definitions:
        name, axis = record.get("name"), record.get("step_metric")
        if name and axis:
            if name in axes and axes[name] != axis:
                raise ValueError(f"Axis changed within run: {name}")
            axes[str(name)] = str(axis)
    names = metric_names(rows)
    missing = set(names) - axes.keys()
    if missing:
        raise ValueError(f"Metrics lack recorded axes: {sorted(missing)}")
    return {key: axes[key] for key in names}


def normalize(
    rows: Sequence[Mapping[str, Any]],
    axis_map: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Keep each metric on its declared axis, preserving pre-update observations.

    Missing/``None`` fields stay absent; non-finite values, missing axis coordinates, and
    conflicting duplicate observations at the same axis coordinate raise ``ValueError``.
    """
    names = metric_names(rows)
    observations: dict[str, dict[int | float, int | float]] = {key: {} for key in names}
    for row in rows:
        for key, value in row.items():
            if value is None:
                continue
            if key not in observations:
                if key in axis_map and isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Nonfinite observation: {key}")
                continue
            if not finite(value):
                raise ValueError(f"Nonfinite observation: {key}")
            if key not in axis_map:
                raise ValueError(f"Missing axis mapping for {key}")
            axis = axis_map[key]
            step = row.get(axis)
            if not finite(step):
                raise ValueError(f"Missing axis {axis} for {key}")
            old = observations[key].get(step)
            if old is not None and old != value:
                raise ValueError(f"Conflicting observations: {key} at {axis}={step}")
            observations[key][step] = value
    return {key: {"axis": axis_map[key], "points": sorted(points.items())} for key, points in observations.items()}


def values(series: Mapping[str, Mapping[str, Any]], key: str) -> list[int | float]:
    """Extract ordered scalar values from a normalized metric series."""
    return [value for _, value in series[key]["points"]]


def stats(series: Mapping[str, Mapping[str, Any]], key: str) -> dict[str, Any]:
    """Compute summary statistics over a single normalized metric series."""
    points = series[key]["points"]
    vals = values(series, key)
    return {
        "axis": series[key]["axis"],
        "count": len(vals),
        "constant": len(set(vals)) == 1,
        "first_step": points[0][0],
        "last_step": points[-1][0],
        "first": vals[0],
        "last": vals[-1],
        "min": min(vals),
        "max": max(vals),
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "first20_mean": statistics.mean(vals[:20]),
        "last20_mean": statistics.mean(vals[-20:]),
    }


def timing(series: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize outer/validation/regular step timers without nested double-counting.

    Outer excludes validation; checkpoint is already inside outer. Never sum nested
    ``rollout_batch``/``rollout_pipeline`` or ``validation_rollout``/``validation``.
    Regular steps exclude startup (the minimum outer step) and all observed validation steps.
    """
    prefix = "perf/timing/"
    outer_key = prefix + "outer_step_seconds"
    if outer_key not in series or not series[outer_key]["points"]:
        raise ValueError("Missing perf/timing/outer_step_seconds observations")
    outer = dict(series[outer_key]["points"])
    val_key = prefix + "validation_seconds"
    validation = dict(series[val_key]["points"]) if val_key in series else {}
    regular = sorted(set(outer) - set(validation) - {min(outer)})
    means: dict[str, float | None] = {}
    for name in (*REGULAR_TIMING_STAGES, "outer_step"):
        metric_key = prefix + name + "_seconds"
        if metric_key not in series:
            raise ValueError(f"Incomplete regular-step timer: {name}")
        data = dict(series[metric_key]["points"])
        if any(step not in data for step in regular):
            raise ValueError(f"Incomplete regular-step timer: {name}")
        means[name] = statistics.mean(data[step] for step in regular) if regular else None
    outer_s = sum(outer.values())
    val_s = sum(validation.values())
    total_s = outer_s + val_s
    ckpt_key = prefix + "save_checkpoint_seconds"
    val_rollout_key = prefix + "validation_rollout_seconds"
    return {
        "regular_count": len(regular),
        "regular_steps": regular,
        "regular_mean_seconds": means,
        "outer_seconds": outer_s,
        "validation_seconds": val_s,
        "accounted_seconds": total_s,
        "validation_fraction": (val_s / total_s) if total_s else None,
        "checkpoint_seconds_included_in_outer": sum(values(series, ckpt_key)) if ckpt_key in series else 0.0,
        "validation_rollout_seconds_included_in_validation": (
            sum(values(series, val_rollout_key)) if val_rollout_key in series else 0.0
        ),
    }


def parse_console_log(
    path: str | os.PathLike[str],
    *,
    strict_duplicates: bool = False,
) -> list[dict[str, int | float]]:
    """Parse ``step:N - key:value`` rows from a console training log."""
    rows: dict[int, dict[str, int | float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = _STEP_PREFIX_RE.search(line)
        if not match:
            continue
        step = int(match[1])
        row: dict[str, int | float] = {"training/global_step": step}
        for field in line[match.end() :].split(" - "):
            key, sep, raw_val = field.partition(":")
            if not sep:
                continue
            cleaned = _NUMPY_SCALAR_RE.sub(r"\1", raw_val.strip())
            try:
                parsed = float(cleaned)
            except ValueError:
                continue
            if not math.isfinite(parsed):
                continue
            row[key] = parsed
        if strict_duplicates and step in rows and rows[step] != row:
            raise ValueError(f"Conflicting console log observations at step={step}")
        rows[step] = row
    if not rows:
        raise ValueError("No step:N metric rows found")
    return [rows[k] for k in sorted(rows)]


def read_swanlab_metrics(
    path: str | os.PathLike[str],
    *,
    allow_incomplete_tail: bool = True,
    strict_conflicts: bool = True,
) -> list[dict[str, Any]]:
    """Read local SwanLab/trainer ``metrics.jsonl`` rows, merging records per transport step.

    Tolerates a truncated final line from a live writer when ``allow_incomplete_tail=True``,
    rejects non-finite scalar values, and rejects conflicting duplicate keys at the same step
    when ``strict_conflicts=True``.
    """
    source = Path(path)
    if not source.is_file():
        return []
    raw_lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    merged: dict[int, dict[str, Any]] = {}
    for index, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            continue
        is_last = index == len(raw_lines) - 1
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            if allow_incomplete_tail and is_last and not raw_line.endswith("\n"):
                break
            raise ValueError(f"Malformed JSONL record at line {index + 1} of {source}") from exc
        if not isinstance(record, Mapping) or "step" not in record or not isinstance(record.get("data"), Mapping):
            raise ValueError(f"Invalid SwanLab metrics record at line {index + 1} of {source}")
        step = int(record["step"])
        bucket = merged.setdefault(step, {"_transport_step": step})
        for key, value in record["data"].items():
            if value is None:
                continue
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Nonfinite observation: {key} at step={step}")
            if strict_conflicts and key in bucket and bucket[key] != value:
                raise ValueError(f"Conflicting observations: {key} at step={step}")
            bucket[key] = value
    return [merged[step] for step in sorted(merged)]


def read_eval_records(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read an offline evaluation directory or single JSON/JSONL evaluation artifact."""
    target = Path(path)
    if target.is_file():
        if target.suffix == ".json":
            return {"kind": "file", "path": str(target), "data": read_json(target)}
        if target.suffix == ".jsonl" or target.name.endswith(".jsonl.gz"):
            return {"kind": "jsonl", "path": str(target), "rows": read_rows(target)}
        raise ValueError(f"Unsupported evaluation artifact format: {target}")
    if not target.is_dir():
        raise FileNotFoundError(f"Evaluation artifact path does not exist: {target}")
    bundle: dict[str, Any] = {"kind": "directory", "path": str(target)}
    for name in ("inputs.json", "complete.json", "summary.json", "metrics.json"):
        candidate = target / name
        if candidate.is_file():
            bundle[name.removesuffix(".json")] = read_json(candidate)
    for name in ("scores.jsonl", "scores.jsonl.gz", "responses.jsonl", "responses.jsonl.gz"):
        candidate = target / name
        if candidate.is_file():
            bundle[name.split(".", 1)[0]] = read_rows(candidate)
    return bundle


def read_wandb_decoded(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a decoded local wandb-logs run directory without invoking the network."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Decoded run directory does not exist: {root}")
    history_path = root / "history.jsonl"
    if not history_path.is_file():
        history_path = root / "history.jsonl.gz"
    if not history_path.is_file():
        raise FileNotFoundError(f"Missing history.jsonl(.gz) in {root}")
    result: dict[str, Any] = {
        "directory": str(root),
        "run": read_json(root / "run.json") if (root / "run.json").is_file() else None,
        "config": read_json(root / "config.json") if (root / "config.json").is_file() else {},
        "summary": read_json(root / "summary.json") if (root / "summary.json").is_file() else None,
        "source": read_json(root / "source.json") if (root / "source.json").is_file() else None,
        "hardware": read_json(root / "hardware.json") if (root / "hardware.json").is_file() else None,
        "history": read_rows(history_path),
    }
    for defs_name in ("metric-definitions.jsonl", "metric-definitions.jsonl.gz"):
        defs_path = root / defs_name
        if defs_path.is_file():
            result["metric_definitions"] = read_rows(defs_path)
            break
    else:
        result["metric_definitions"] = []
    for sys_name in ("system.jsonl.gz", "system-sampled.jsonl.gz"):
        sys_path = root / sys_name
        if sys_path.is_file():
            result["system"] = read_rows(sys_path)
            result["system_file"] = sys_name
            break
    else:
        result["system"] = []
        result["system_file"] = None
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_axes = sub.add_parser("validate-axes", help="Validate metric definitions and normalize history axes")
    p_axes.add_argument("--history", type=Path, required=True, help="Path to history.jsonl or history.jsonl.gz")
    p_axes.add_argument("--definitions", type=Path, required=True, help="Path to metric-definitions.jsonl(.gz)")
    p_axes.add_argument("--out", type=Path, help="Optional JSON path to write normalized series summary")

    p_timing = sub.add_parser("timing", help="Summarize outer, validation, and regular-step timers")
    p_timing.add_argument("--history", type=Path, required=True, help="Path to history.jsonl or history.jsonl.gz")
    p_timing.add_argument("--definitions", type=Path, required=True, help="Path to metric-definitions.jsonl(.gz)")

    p_console = sub.add_parser("parse-console", help="Parse step:N console log lines into JSONL")
    p_console.add_argument("--log", type=Path, required=True, help="Console log file path")
    p_console.add_argument("--out", type=Path, help="Optional JSONL output path")
    p_console.add_argument("--strict-duplicates", action="store_true")

    p_swanlab = sub.add_parser("read-swanlab", help="Validate and summarize a local SwanLab metrics.jsonl")
    p_swanlab.add_argument("--metrics", type=Path, required=True, help="Path to metrics.jsonl")
    p_swanlab.add_argument("--out", type=Path, help="Optional JSON output path")

    p_eval = sub.add_parser("read-eval", help="Inspect an offline evaluation artifact or directory")
    p_eval.add_argument("--path", type=Path, required=True, help="Evaluation file or directory")

    args = parser.parse_args(argv)
    if args.command == "validate-axes":
        rows = read_rows(args.history)
        defs = read_rows(args.definitions)
        axes = recorded_axes(rows, defs)
        series = normalize(rows, axes)
        payload = {"metrics": len(series), "axes": axes}
        if args.out:
            write_json(args.out, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.command == "timing":
        rows = read_rows(args.history)
        defs = read_rows(args.definitions)
        series = normalize(rows, recorded_axes(rows, defs))
        print(json.dumps(timing(series), ensure_ascii=False, indent=2))
    elif args.command == "parse-console":
        rows = parse_console_log(args.log, strict_duplicates=args.strict_duplicates)
        if args.out:
            write_rows(args.out, rows)
        print(json.dumps({"rows": len(rows), "steps": [r["training/global_step"] for r in rows]}, indent=2))
    elif args.command == "read-swanlab":
        rows = read_swanlab_metrics(args.metrics)
        summary = {"steps": len(rows), "metrics": metric_names(rows)}
        if args.out:
            write_json(args.out, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "read-eval":
        bundle = read_eval_records(args.path)
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in bundle.items()}, indent=2))


if __name__ == "__main__":
    main()
