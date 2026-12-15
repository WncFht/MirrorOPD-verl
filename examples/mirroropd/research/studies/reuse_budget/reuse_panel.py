# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen nested 256/64 Math panels and reference-source-weighted reports."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COUNTS = {"MATH-500": 500, "DAPO": 256, "AMC23": 40, "AIME24": 30, "AIME25": 30, "AIME26": 30}
INITIAL = {"MATH-500": 128, "DAPO": 64, "AMC23": 16, "AIME24": 16, "AIME25": 16, "AIME26": 16}
PREFIX = "eval/rkl_256_64"


def select_rows(frame, panel):
    mask = np.zeros(len(frame), dtype=bool)
    for bank, ids in panel["banks"].items():
        mask |= (frame.bank == bank) & frame.source_id.isin(ids)
    selected = frame.loc[mask].copy()
    if len(selected) != 320 or selected.tokens.le(0).any() or not np.isfinite(selected.rkl_sum).all():
        raise ValueError("Compact panel requires 320 finite, nonempty trajectory scores")
    if selected.duplicated(["bank", "source_id"]).any():
        raise ValueError("Duplicate compact score identity")
    return selected


def weighted_means(metrics, prefix="eval/rkl", banks=("public_initial", "public_teacher")):
    """Keep population source weights, despite the unequal sampling fractions."""
    for bank in banks:
        keys = {source: f"{prefix}/{bank}/dataset/{source}/question_mean" for source in COUNTS}
        if not all(key in metrics for key in keys.values()):
            raise ValueError(f"Missing compact source summary for {bank}")
        value = sum(COUNTS[source] * metrics[key] for source, key in keys.items()) / sum(COUNTS.values())
        for domain in ("all", "math"):
            key = f"{prefix}/{bank}/{domain}/question_mean"
            if key in metrics:
                metrics[f"{prefix}/{bank}/{domain}/sample_question_mean"] = metrics[key]
            metrics[key] = value
    return metrics


def weighted_forward_metrics(metrics, baselines):
    """Match the compact RKL population weighting, including its fixed baseline."""
    for bank in ("public_initial", "public_teacher"):
        stems = [f"eval/fkl/{bank}/{domain}" for domain in ("all", "math")]
        for stem in stems:
            for suffix in ("absolute_reduction", "reduction_percent"):
                metrics.pop(f"{stem}/{suffix}", None)
        keys = [f"eval/fkl/{bank}/dataset/{source}/question_mean" for source in COUNTS]
        if not all(key in metrics for key in keys):
            continue
        weighted_means(metrics, "eval/fkl", banks=(bank,))
        original = baselines.get(bank) or []
        if not original or any(
            r.get("fkl_sum") is None or r["tokens"] <= 0 or not math.isfinite(r["fkl_sum"]) for r in original
        ):
            continue
        groups = defaultdict(list)
        for row in original:
            groups[row["dataset"]].append(row["fkl_sum"] / row["tokens"])
        if set(groups) != set(COUNTS):
            continue
        before = sum(COUNTS[source] * math.fsum(groups[source]) / len(groups[source]) for source in COUNTS)
        before /= sum(COUNTS.values())
        for stem in stems:
            current = metrics[f"{stem}/question_mean"]
            metrics[f"{stem}/absolute_reduction"] = before - current
            if before > 0:
                metrics[f"{stem}/reduction_percent"] = 100 * (1 - current / before)
    return metrics


def compact_metrics(frame, panel):
    frame = select_rows(frame, panel)
    frame["question_rkl"] = frame.rkl_sum / frame.tokens
    metrics = {f"{PREFIX}/rows": len(frame)}
    for bank, group in frame.groupby("bank"):
        metrics[f"{PREFIX}/{bank}/all/valid_rows"] = len(group)
        metrics[f"{PREFIX}/{bank}/all/invalid_rows"] = 0
        for source, source_rows in group.groupby("dataset"):
            metrics[f"{PREFIX}/{bank}/dataset/{source}/question_mean"] = float(source_rows.question_rkl.mean())
        metrics[f"{PREFIX}/{bank}/all/question_mean"] = float(group.question_rkl.mean())
    return weighted_means(metrics, PREFIX)


def prepare(root):
    root = Path(root)
    destination = root / "shared/heldout-256-64.json"
    if destination.exists():
        return json.loads(destination.read_text())
    scores = pd.read_parquet(root / "reuse8/evaluation/events/outer-000/rkl.parquet")
    rng = np.random.default_rng(42)
    banks = {"public_initial": [], "public_teacher": []}
    for source, count in INITIAL.items():
        ids = sorted(scores.loc[(scores.bank == "public_initial") & (scores.dataset == source), "source_id"])
        if len(ids) != COUNTS[source] or len(set(ids)) != len(ids):
            raise ValueError(f"Unexpected source population: {source}")
        chosen = rng.permutation(ids).tolist()[:count]
        banks["public_initial"].extend(chosen)
        banks["public_teacher"].extend(chosen[: count // 4])
    panel = {
        "name": "math-initial256-teacher64",
        "seed": 42,
        "rng": "numpy.default_rng/PCG64",
        "source_order": list(INITIAL),
        "reference_source_counts": COUNTS,
        "initial_counts": INITIAL,
        "teacher_counts": {source: n // 4 for source, n in INITIAL.items()},
        "banks": banks,
        "metric_prefix": PREFIX,
        "baseline": compact_metrics(scores, {"banks": banks}),
        "generation": "existing bootstrap trajectories; no regeneration",
    }
    destination.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n")
    return panel


def reproject(root, panel):
    root = Path(root)
    destination = root / "shared/heldout-256-64-history.jsonl"
    rows = []
    training = {}
    for line in (root / "reuse8/metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        training.setdefault(record["step"], {}).update(
            {key: value for key, value in record["data"].items() if not key.startswith("eval/")}
        )
    for path in sorted((root / "reuse8/evaluation/events").glob("outer-*/rkl.parquet")):
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if manifest["status"] != "complete":
            continue
        step = manifest["metadata"]["optimizer_steps"]
        rows.append({"step": step, "data": training.get(step, {}) | compact_metrics(pd.read_parquet(path), panel)})
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(destination)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    panel = prepare(args.root)
    rows = reproject(args.root, panel)
    print(json.dumps({"panel": panel["name"], "reprojected_states": len(rows), "latest_step": rows[-1]["step"]}))


if __name__ == "__main__":
    main()
