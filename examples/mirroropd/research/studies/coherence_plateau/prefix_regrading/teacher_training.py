# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the sampler bindings and pair teacher and current responses by prompt IDs."""

import argparse
import gzip
from pathlib import Path

import orjson
import pandas as pd


def get(root, name, k):
    result = {}
    for f in (root / f"{name}-fkl" / "rollouts" / "raw" / f"outer-{k:06}").glob("*.json.gz"):
        with gzip.open(f) as stream:
            row = orjson.loads(stream.read())
        assert row["submission_outer"] == k and row["configured_sampling"] == dict(
            n=1, response_length=16384, temperature=1.0, top_k=-1, top_p=1.0
        )
        binding = row["rollout_policy"]
        if name == "teacher":
            assert binding["resolved_mode"] == "single" and not binding["has_current"]
            assert "Qwen3-4B-Instruct-2507" in binding["bindings"]["model"]["path"]
        else:
            assert binding is None and row["min_weight_version"] == row["max_weight_version"] == k - 1
        q = tuple(row["prompt_ids"])
        assert q not in result
        length = len(row["response_ids"])
        assert length == sum(row["response_mask"]) and length <= 16384
        result[q] = [length, row["finish_reason"] == "stop"]
    assert len(result) == 64
    return result


def run(root, out):
    rows = []
    for k in range(6, 11):
        first = get(root, "teacher", k)
        second = get(root, "current", k)
        assert first.keys() == second.keys()
        for q in first:
            rows.append([k, *first[q], *second[q]])
    x = pd.DataFrame(rows, columns=["outer", "T", "T_stop", "C", "C_stop"])
    x.assign(slot=x.groupby("outer").cumcount()).to_csv(out / "paired_lengths.csv", index=False)
    summary = []
    for cap in [2048, 4096, 7168, 8192, 12288, 16384]:
        y = x[["T", "C"]].clip(upper=cap)
        weights = y / y.groupby(x.outer).transform("sum")
        tv = (weights["T"] - weights["C"]).abs().groupby(x.outer).sum() / 2
        for k in ["T", "C"]:
            summary.append(
                dict(
                    source=k,
                    cap=cap,
                    mean=y[k].mean(),
                    median=y[k].median(),
                    beyond_pct=100 * x[k].gt(cap).mean(),
                    tail_mass_pct=100 * (x[k] - y[k]).sum() / x[k].sum(),
                    stop_pct=100 * (x[k + "_stop"] & x[k].le(cap)).mean(),
                    weight_tv=tv.mean(),
                    longer_pct=100 * (x[k] > x["C" if k == "T" else "T"]).mean(),
                )
            )
    pd.DataFrame(summary).to_csv(out / "train.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
