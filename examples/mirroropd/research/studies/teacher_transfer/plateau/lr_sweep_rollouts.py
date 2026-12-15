# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the feedback hypothesis against matched current-policy training prompts."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import lr_rollout_quality, quality

RUNS = {
    "fkl-1e-5": "qwen-fkl-lr1e5-u240-20261214",
    "fkl-1e-4": "qwen-fkl-lr1e4-u240-20261214",
    "rkl-2e-6": "qwen-rkl-lr2e6-u160-20261214-v2",
    "fkl-3e-6": "qwen-fkl-lr3e-6-u160-20261214",
    "rkl-3e-6": "qwen-rkl-lr3e-6-u160-20261214",
}
SEED = 20261215


def load_one(spec):
    arm, root = spec
    data = lr_rollout_quality.collect({arm: root}, start=1, end=15)[arm]
    expected = list(range(4 if arm.endswith("3e-6") else 1, 16 if arm in ("fkl-1e-4", "fkl-1e-5") else 11))
    if sorted(data.outer.unique()) != expected or (data.groupby("outer").size() != 256).any():
        raise ValueError(f"Missing outer or row for {arm}")
    if (data.min_weight_version != data.max_weight_version).any() or (data.min_weight_version != data.outer - 1).any():
        raise ValueError(f"Unexpected behavior policy version in {arm}")
    return data


def describe(group):
    metrics = quality.transform(quality.row_metrics(group).mean(0))
    return {
        **dict(zip(quality.COLUMNS, metrics, strict=True)),
        "n": len(group),
        "token_on_repeat": group.loc[group["repeat"], "n"].sum() / group.n.sum(),
    }


def summarize(frames, output, draws):
    rng = np.random.default_rng(SEED)
    by_outer = []
    paired = []
    groups = []
    for name, data in frames.items():
        for outer, frame in data.groupby("outer"):
            by_outer.append({"arm": name, "outer": outer, "generating_update": (outer - 1) * 16, **describe(frame)})
    windows = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 15), (4, 10)]
    for start, stop in windows:
        candidates = {}
        for name, data in frames.items():
            rows = data[data.outer.between(start, stop)]
            if len(rows) != 256 * (stop - start + 1):
                continue
            groups.append({"arm": name, "first_outer": start, "last_outer": stop, **describe(rows)})
            candidates[name] = rows
        for name, control in [
            ("fkl-1e-4", "fkl-1e-5"),
            ("fkl-1e-5", "fkl-3e-6"),
            ("fkl-3e-6", "rkl-3e-6"),
            ("rkl-3e-6", "rkl-2e-6"),
            ("fkl-1e-5", "rkl-2e-6"),
            ("fkl-1e-4", "rkl-2e-6"),
        ]:
            if name not in candidates or control not in candidates:
                continue
            a, b = candidates[name], candidates[control]
            if set(a.prompt) != set(b.prompt):
                print("Unmatched prompt sets", start, stop, name, control, len(set(a.prompt) & set(b.prompt)))
                continue
            result = quality.paired(a, b, rng, draws=draws)
            identical = (a.response_hash.to_numpy() == b.response_hash.to_numpy()).sum()
            paired.append(
                result.assign(
                    first_outer=start, last_outer=stop, arm=name, control=control, identical_answers=identical
                )
            )
    pd.DataFrame(by_outer).to_csv(output / "by-outer.csv", index=False)
    pd.DataFrame(groups).to_csv(output / "by-window.csv", index=False)
    pd.concat(paired).to_csv(output / "paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    sources = {name: args.models / path for name, path in RUNS.items()}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        frames = dict(zip(sources, pool.map(load_one, sources.items()), strict=True))
    for name, frame in frames.items():
        frame.to_csv(args.output / f"{name}.csv.gz", index=False)
    summarize(frames, args.output, args.draws)
    settings = {
        "arms": RUNS,
        "sampling_seed": SEED,
        "bootstrap_draws": args.draws,
        "resampling": "prompt within outer",
        "policy_update": "16 * (outer - 1)",
        "target": "integer equality with last boxed answer",
        "clean": "box match and finish reason stop",
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
