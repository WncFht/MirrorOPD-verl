# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantify survivor-KV retention costs and same-token numerical differences."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.critical_report import score_rows
from examples.mirroropd.benchmarks.gpu_scheduling.analysis.decoder_report import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = analyze(args.root, args.output)
    comparisons = []
    for scope, counts in (("frozen", (8, 2)), ("real", (8,))):
        for count in counts:
            row = dict(scope=scope, teacher_count=count, modes={}, frozen_equivalence=[])
            for prune in (False, True):
                selected = [
                    r
                    for r in source["records"]
                    if r["name"].startswith(scope + "-")
                    and r["config"]["teacher_count"] == count
                    and r["config"]["cohort_prune"] == prune
                ]
                if not selected:
                    continue
                row["modes"][str(prune)] = dict(
                    repeats=len(selected),
                    collection_seconds=[r["summary"]["activation_plus_collection_seconds"] for r in selected],
                    generated_tokens=[r["summary"]["generated_tokens"] for r in selected],
                    retained_tokens=[r["summary"]["retained_tokens"] for r in selected],
                    forwarded_tokens=[r["summary"]["forwarded_tokens"] for r in selected],
                    cache_hit_chunks=[r["score_cache_hit_chunks"] for r in selected],
                    score_chunks=[r["score_chunks"] for r in selected],
                    prune_stream_elapsed=[r["worker_stream_elapsed_sum"].get("cohort_prune", 0) for r in selected],
                )
            if len(row["modes"]) == 2:
                before, after = (row["modes"][m] for m in ("False", "True"))
                row["median_ratios_prune_over_drop"] = {
                    name: float(np.median(after[name]) / np.median(before[name]))
                    for name in ("collection_seconds", "generated_tokens", "retained_tokens", "forwarded_tokens")
                }
            if scope == "frozen":
                for repeat in (0, 1):
                    before = args.root / f"frozen-t{count}-pruneFalse-r{repeat}"
                    after = args.root / f"frozen-t{count}-pruneTrue-r{repeat}"
                    if not all((p / "summary.json").exists() for p in (before, after)):
                        continue
                    old, new = score_rows(before), score_rows(after)
                    common = sorted(old.keys() & new.keys())
                    old_values, new_values = np.array([old[k] for k in common]), np.array([new[k] for k in common])
                    cuts = []
                    for path in (before, after):
                        cuts.append(
                            {r["id"]: r["retained"] for r in json.loads((path / "trajectories.json").read_text())}
                        )
                    row["frozen_equivalence"].append(
                        dict(
                            repeat=repeat,
                            common_token_rows=len(common),
                            coverage_before=len(old),
                            coverage_after=len(new),
                            common_rows_bitwise=bool(np.array_equal(old_values, new_values)),
                            field_max_absolute_error=np.abs(old_values - new_values).max(axis=0).tolist(),
                            changed_retained_lengths=sum(length != cuts[1][owner] for owner, length in cuts[0].items()),
                            trajectories=len(cuts[0]),
                        )
                    )
            comparisons.append(row)
    result = dict(
        scope="Two reverse-order repeats, same frozen input tokens or real generation; no actor or quality claim.",
        numerical_note=(
            "KV row selection preserves stored values; changed forward grouping can change later BF16 outputs."
        ),
        comparisons=comparisons,
    )
    (args.output / "cohort.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
