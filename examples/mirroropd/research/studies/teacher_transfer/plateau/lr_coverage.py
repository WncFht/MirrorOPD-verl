# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair Math5 success coverage without selecting and measuring gain on the same draws."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .lr_screening import panel
from .lr_sweep_report import BOOTSTRAP_SEED, DOMAINS, read_csv, write_csv


def miss_probability(n, m):
    return np.asarray([math.comb(failures, m) / math.comb(n, m) for failures in range(n + 1)])


def task_effects(candidate, baseline):
    """Average over all half-splits, with a disjoint selection set per held-out draw.

    For a given evaluation slot, among the other n-1 baseline slots let f be the
    number of failures. The probability that all m selection slots fail is
    C(f,m)/C(n-1,m). The gain uses only that held-out candidate/baseline slot.
    """
    if candidate.shape != baseline.shape or candidate.ndim != 2:
        raise ValueError("Mismatched question/sample panel")
    if not np.isin(candidate, [0, 1]).all() or not np.isin(baseline, [0, 1]).all():
        raise ValueError("Binary scores required")
    n = candidate.shape[1]
    if n < 4:
        raise ValueError("Pass@4 requires at least four samples per question")
    cand = candidate.astype(int)
    base = baseline.astype(int)
    k, k0 = cand.sum(axis=1), base.sum(axis=1)
    denominator = miss_probability(n, 4)
    missed = miss_probability(n - 1, n // 2)[n - 1 - k0[:, None] + base]
    gain = cand - base
    return {
        "score_delta": gain.mean(axis=1),
        "pass4_candidate": 1 - denominator[n - k],
        "pass4_reference": 1 - denominator[n - k0],
        "pass4_delta": denominator[n - k0] - denominator[n - k],
        "newly_observed": ((k > 0) & (k0 == 0)).astype(float),
        "no_longer_observed": ((k == 0) & (k0 > 0)).astype(float),
        "missed_selection_mass": missed.mean(axis=1),
        "gain_on_missed": (gain * missed).mean(axis=1),
        "gain_on_seen": (gain * (1 - missed)).mean(axis=1),
    }


def comparison(points, a, b, draws):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_task = []
    bootstrap = np.zeros((draws, 3))
    tasks = DOMAINS["Math5"]
    for task in tasks:
        fields = task_effects(points[a][task][:, :, 0], points[b][task][:, :, 0])
        per_task.append({k: v.mean() for k, v in fields.items()})
        matrix = np.column_stack([fields[name] for name in ("pass4_delta", "gain_on_missed", "gain_on_seen")])
        n = len(matrix)
        for start in range(0, draws, 1024):
            sample = rng.integers(n, size=(min(draws - start, 1024), n))
            bootstrap[start : start + len(sample)] += matrix[sample].mean(axis=1) / len(tasks)
    summary = {k: np.mean([r[k] for r in per_task]) for k in per_task[0]}
    if not np.isclose(summary["score_delta"], summary["gain_on_missed"] + summary["gain_on_seen"]):
        raise ValueError("Coverage components fail to sum to the observed gain")
    for j, metric in enumerate(("pass4_delta", "gain_on_missed", "gain_on_seen")):
        low, high = np.quantile(bootstrap[:, j], [0.025, 0.975])
        summary[metric + "_low"], summary[metric + "_high"] = low, high
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "models", "runs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--draws", default=20000, type=int)
    args = parser.parse_args()
    data = defaultdict(dict)
    for row in json.loads((args.source / "provenance.json").read_text())["sources"]:
        if row["suite"] == "ood3":
            continue
        key = f"{row['method']}-{row['lr']}-{row['series']}-u{row['step']}"
        source = {"models": args.models, "runs": args.runs}[row["root"]] / row["directory"]
        data[key].update(panel(source, row["scores_sha256"]))
    results = []
    for effect in read_csv(args.source / "paired.csv"):
        if effect["domain"] != "Math5":
            continue
        a, b = effect["point"], effect["reference"]
        summary = comparison(data, a, b, args.draws)
        if not np.isclose(summary["score_delta"], float(effect["delta_score"]), rtol=0, atol=1e-12):
            raise ValueError("Coverage and score summaries differ")
        results.append({"point": a, "reference": b, "comparison": effect["comparison"], **summary})
    write_csv(args.output, results)


if __name__ == "__main__":
    main()
