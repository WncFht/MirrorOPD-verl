# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare frozen-batch reuse with refreshed training on the same compact bank."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BANKS = ("public_initial", "public_teacher")


def read(path):
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            result.setdefault(int(row["step"]), {}).update(row["data"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    output = root / "analysis/reuse-stages"
    output.mkdir(parents=True, exist_ok=True)
    parent = read(root / "shared/heldout-256-64-history.jsonl")
    for step, data in read(root / "reuse8/metrics.jsonl").items():
        parent.setdefault(step, {}).update(data)
    result = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for column, (arm, origin) in enumerate((("long0", 0), ("long160", 160))):
        rows = read(root / arm / "metrics.jsonl")
        stage = {"origin_update": origin, "banks": {}, "training": {}}
        for row, bank in enumerate(BANKS):
            key = f"eval/rkl_256_64/{bank}/all/question_mean"
            points = [(s - origin, d[key]) for s, d in sorted(rows.items()) if key in d]
            if [s for s, _ in points] != list(range(129)):
                raise ValueError(f"Incomplete long-reuse curve: {arm}/{bank}")
            values = np.array([v for _, v in points])
            base = values[0]
            delta = np.diff(values)
            refreshed = [(k, parent[origin + k][key]) for k in range(129) if key in parent.get(origin + k, {})]
            low = int(values.argmin())
            stage["banks"][bank] = {
                "initial": float(base),
                "final": float(values[-1]),
                "change_percent": float(100 * (values[-1] / base - 1)),
                "minimum_inner": low,
                "minimum": float(values[low]),
                "final_minus_minimum": float(values[-1] - values[low]),
                "negative_adjacent_steps": int(sum(delta < 0)),
                "positive_adjacent_steps": int(sum(delta > 0)),
                "refreshed_final": parent[origin + 128][key],
                "refreshed_change_percent": 100 * (parent[origin + 128][key] / base - 1),
                "points": [{"inner": k, "rkl": v} for k, v in points],
            }
            axis = axes[row, column]
            axis.plot(range(129), 100 * (values / base - 1), label="One batch, reuse128")
            axis.plot(
                [k for k, _ in refreshed],
                [100 * (v / base - 1) for _, v in refreshed],
                label="Refresh every8 (parent)",
            )
            axis.axhline(0, color="gray", linewidth=0.7)
            axis.set_title(f"Start update{origin}: {bank.removeprefix('public_')} bank")
            axis.set_ylabel("Heldout RKL change vs own start (%)")
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        for label, step in (("first_pre_update", origin + 1), ("last_pre_update", origin + 128)):
            data = rows[step]
            stage["training"][label] = {
                k: data.get(k) for k in ("distill/teacher_rkl", "distill/valid_tokens", "optim/actor/grad_norm_preclip")
            }
        stage["ess"] = "not recorded; cannot reconstruct intermediate ratios from scalar RKL"
        # Paired endpoint changes within each fixed source and bank.
        events = root / arm / "evaluation-256-64/events"
        keys = ["bank", "source_id", "dataset", "sample_index"]
        columns = keys + ["rkl_sum", "tokens"]
        a = pd.read_parquet(events / f"outer-{origin:03d}/rkl.parquet", columns=columns)
        b = pd.read_parquet(events / f"outer-{origin + 128:03d}/rkl.parquet", columns=columns)
        for frame in (a, b):
            frame["question_rkl"] = frame.rkl_sum / frame.tokens
        paired = a[keys + ["question_rkl"]].merge(
            b[keys + ["question_rkl"]], on=keys, validate="one_to_one", suffixes=("_initial", "_final")
        )
        paired["delta"] = paired.question_rkl_final - paired.question_rkl_initial
        stage["paired_by_source"] = [
            {
                "bank": bank,
                "source": source,
                "n": len(group),
                "initial": group.question_rkl_initial.mean(),
                "final": group.question_rkl_final.mean(),
                "mean_delta": group.delta.mean(),
                "question_increased_count": int(sum(group.delta > 0)),
            }
            for (bank, source), group in paired.groupby(["bank", "dataset"])
        ]
        result[arm] = stage
    for axis in axes[-1]:
        axis.set_xlabel("Additional optimizer updates")
    fig.tight_layout()
    fig.savefig(output / "reuse-stage-comparison.png", dpi=170)
    plt.close(fig)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
