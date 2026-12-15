# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Retrospective cost and uncertainty of smaller evaluation pilots using verified rollouts.

Never launches generation. The exact conditional SD uses sampling without replacement
among existing saved sample slots separately for each question. It measures pilot
instability given a fixed full run, not uncertainty across training seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .lr_sweep_report import DOMAINS, SAMPLES, read_csv, write_csv


def panel(directory, checksum):
    """Bind scores to an already audited source without reloading the much larger token lists."""
    scores = defaultdict(dict)
    digest = hashlib.sha256()
    with (directory / "scores.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            key = row["dataset"], row["source_id"], row["sample_index"]
            group = scores[key[0]]
            if key in group:
                raise ValueError("Duplicate slot in audited scores")
            group[key] = row["score"], row["response_tokens"]
    if digest.hexdigest() != checksum:
        raise ValueError(f"Score bytes changed in {directory}")
    return {
        name: np.asarray([rows[k] for k in sorted(rows)]).reshape(*SAMPLES[name], 2) for name, rows in scores.items()
    }


def pilot_statistics(groups, take):
    """Each group is (question, sample, [paired effect, response length])."""
    selected, full = [], []
    variance = 0.0
    cost, total = 0.0, 0.0
    responses, population = 0, 0
    for array in groups:
        questions, n, _ = array.shape
        m = max(1, n // take)
        selected.append(array[:, :m, 0].mean())
        full.append(array[:, :, 0].mean())
        if m < n:
            # Var(mean_m - mean_n) = (1 - m/n) * variance_n / m.
            variance += (1 - m / n) * array[:, :, 0].var(axis=1, ddof=1).sum() / (m * questions**2)
        cost += array[:, :m, 1].sum()
        total += array[:, :, 1].sum()
        responses += questions * m
        population += questions * n
    return {
        "pilot": float(np.mean(selected)),
        "full": float(np.mean(full)),
        "error": float(np.mean(selected) - np.mean(full)),
        "conditional_sd": math.sqrt(variance) / len(groups),
        "response_count": responses,
        "total_count": population,
        "tokens": int(cost),
        "total_tokens": int(total),
        "token_fraction": cost / total,
    }


def summarize(source, models, runs, output):
    provenance = json.loads((source / "provenance.json").read_text())
    points = defaultdict(dict)
    for row in provenance["sources"]:
        key = f"{row['method']}-{row['lr']}-{row['series']}-u{row['step']}"
        directory = {"models": models, "runs": runs}[row["root"]] / row["directory"]
        tasks = panel(directory, row["scores_sha256"])
        if set(points[key]) & set(tasks):
            raise ValueError(f"Repeated task for {key}")
        points[key].update(tasks)
    summary = []
    for effect in read_csv(source / "paired.csv"):
        domain = effect["domain"]
        key, reference = effect["point"], effect["reference"]
        groups = []
        for task in DOMAINS[domain]:
            group = points[key][task].copy()
            group[:, :, 0] -= points[reference][task][:, :, 0]
            groups.append(group)
        for fraction in (4, 2, 1):
            result = pilot_statistics(groups, fraction)
            if not math.isclose(result["full"], float(effect["delta_score"]), abs_tol=1e-12):
                raise ValueError("Audited mean and screening panel differ")
            summary.append(
                {
                    "point": key,
                    "reference": reference,
                    "domain": domain,
                    "comparison": effect["comparison"],
                    "divisor": fraction,
                    **result,
                }
            )
    write_csv(output, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "models", "runs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summarize(args.source, args.models, args.runs, args.output)


if __name__ == "__main__":
    main()
