# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Estimate fixed stratified heldout subset error from saved per-question RKL."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ("MATH-500", "DAPO", "AMC23", "AIME24", "AIME25", "AIME26")
PLANS = {
    "512": (256, 126, 40, 30, 30, 30),
    "384": (160, 94, 40, 30, 30, 30),
    "256": (96, 48, 28, 28, 28, 28),
    "256-balanced": (128, 64, 16, 16, 16, 16),
    "64": (32, 16, 4, 4, 4, 4),
    "192": (64, 40, 22, 22, 22, 22),
    "128": (48, 24, 14, 14, 14, 14),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    events = args.root / "reuse8/evaluation/events"
    complete = [
        int(p.parent.name.split("-")[1])
        for p in events.glob("outer-*/manifest.json")
        if json.loads(p.read_text())["status"] == "complete"
    ]
    last = max(complete)
    end = last // 8 * 8
    steps = sorted(set([0, 16, 32, 48] + list(range(max(0, end - 24), end + 1))))
    tables = {}
    for step in steps:
        frame = pd.read_parquet(
            events / f"outer-{step:03d}/rkl.parquet",
            columns=["bank", "source_id", "dataset", "rkl_sum", "tokens"],
        )
        frame["rkl"] = frame.rkl_sum / frame.tokens
        tables[step] = frame
    base = tables[steps[-1]]
    reference = {}
    values = {}
    for bank in ("public_initial", "public_teacher"):
        b = base[base.bank == bank].sort_values("source_id")
        ids = b.source_id.tolist()
        values[bank] = np.stack(
            [tables[s].query("bank == @bank").set_index("source_id").loc[ids, "rkl"].to_numpy() for s in steps]
        )
        reference[bank] = b
    rng = np.random.default_rng(42)
    output = {"steps": steps, "repeats": args.repeats, "reference_questions": 886, "plans": {}}
    pairs = [(steps.index(s - 1), steps.index(s)) for s in steps if s - 1 in steps and s > end - 24]
    for name, allocation in PLANS.items():
        result = {
            "questions": sum(allocation),
            "trajectories": 2 * sum(allocation),
            "allocation": dict(zip(SOURCES, allocation, strict=True)),
            "banks": {},
        }
        # Same question subset for both banks and every measured update.
        b = reference["public_initial"]
        weights = np.zeros((len(b), args.repeats))
        for source, n in zip(SOURCES, allocation, strict=True):
            indices = np.flatnonzero(b.dataset.to_numpy() == source)
            for rep in range(args.repeats):
                selected = rng.choice(indices, n, replace=False)
                weights[selected, rep] = len(indices) / (886 * n)
        for bank, v in values.items():
            # Align by source_id across the two fixed trajectory banks.
            bank_base = reference[bank]
            index = b.set_index("source_id").index.get_indexer(bank_base.source_id)
            estimates = v @ weights[index]
            truth = v.mean(axis=1)
            error = estimates - truth[:, None]
            delta_truth = np.array([truth[j] - truth[i] for i, j in pairs])
            delta_est = np.stack([estimates[j] - estimates[i] for i, j in pairs])
            meaningful = np.abs(delta_truth) >= 0.0001
            window = [steps.index(s) for s in range(end - 8, end + 1)]
            rebound_truth = truth[window][-1] - truth[window].min()
            rebound_est = estimates[window][-1] - estimates[window].min(axis=0)
            per_source = {}
            for source, n in zip(SOURCES, allocation, strict=True):
                mask = bank_base.dataset.to_numpy() == source
                source_est = v[-1, mask] @ weights[index][mask] * 886 / mask.sum()
                per_source[source] = float(np.quantile(np.abs(source_est - v[-1, mask].mean()), 0.95))
            result["banks"][bank] = {
                "absolute_rkl_error_p95_latest": float(np.quantile(np.abs(error[-1]), 0.95)),
                "max_absolute_rkl_error_p95_across_steps": float(np.quantile(np.abs(error).max(axis=0), 0.95)),
                "adjacent_delta_error_p95": float(np.quantile(np.abs(delta_est - delta_truth[:, None]), 0.95)),
                "adjacent_sign_accuracy_abs_delta_ge_1e4": float(
                    (np.sign(delta_est[meaningful]) == np.sign(delta_truth[meaningful, None])).mean()
                )
                if meaningful.any()
                else None,
                "meaningful_adjacent_pairs": int(meaningful.sum()),
                "latest_outer_rebound_full": float(rebound_truth),
                "latest_outer_rebound_error_p95": float(np.quantile(np.abs(rebound_est - rebound_truth), 0.95)),
                "source_absolute_error_p95_latest": per_source,
                "response_token_fraction": float(
                    (bank_base.tokens.to_numpy() @ (weights[index] > 0)).mean() / bank_base.tokens.sum()
                ),
            }
        output["plans"][name] = result
        print(name, json.dumps(result["banks"]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
