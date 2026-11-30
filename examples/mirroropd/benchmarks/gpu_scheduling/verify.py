# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare GPU-produced statistics on exactly identical frozen trajectory tokens."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(case):
    rows = {r["id"]: r for r in json.loads((case / "trajectories.json").read_text())}
    fragments = json.loads((case / "scores.json").read_text())
    values = {
        key: np.concatenate([r["values"] for r in sorted(fragments, key=lambda r: r["offset"]) if r["id"] == key])
        for key in rows
    }
    return rows, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, action="append", default=None)
    args = parser.parse_args()
    rows, values = load(args.reference)
    result = []
    for candidate in args.candidate:
        other, data = load(candidate)
        if set(other) != set(rows) or any(other[key]["sha256"] != rows[key]["sha256"] for key in rows):
            raise ValueError(f"Different GPU-generated trajectory input in {candidate}; not a matched numerical test")
        error = np.concatenate([np.abs(values[key] - data[key]) for key in rows])
        delta = []
        cuts = {budget: [] for budget in args.budget or (128.0, 512.0, 2048.0)}
        for key in rows:
            reference = np.maximum(values[key][:, 6], 0).cumsum()
            checked = np.maximum(data[key][:, 6], 0).cumsum()
            delta.append(float(np.max(np.abs(reference - checked))))
            for budget, differences in cuts.items():
                a, b = np.flatnonzero(reference > budget), np.flatnonzero(checked > budget)
                differences.append(int(b[0] if len(b) else len(checked)) - int(a[0] if len(a) else len(reference)))
        result.append(
            dict(
                candidate=str(candidate),
                tokens=len(error),
                max_abs_error_by_field=error.max(axis=0).tolist(),
                mean_abs_error_by_field=error.mean(axis=0).tolist(),
                max_cumulative_R_error=max(delta),
                stop_length_difference={
                    str(budget): dict(
                        changed_rows=sum(d != 0 for d in differences),
                        max_absolute_tokens=max(map(abs, differences)),
                        per_row_tokens=differences,
                    )
                    for budget, differences in cuts.items()
                },
                near_equal_is_not_bitwise_equal=True,
            )
        )
    args.output.write_text(json.dumps(dict(reference=str(args.reference), comparisons=result), indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
