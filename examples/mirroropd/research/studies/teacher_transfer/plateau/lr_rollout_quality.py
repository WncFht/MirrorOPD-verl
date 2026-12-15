# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit training-rollout answer proxies and termination for the RKL LR sweep.

The answer indicators are conservative numeric-box/last-number matches to the
training row's supplied target. They are proxies for rollout quality, not a
held-out task evaluation and not a causal test of policy feedback.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json

import numpy as np
import orjson
import pandas as pd

from examples.mirroropd import paths

from . import quality, rollouts

STORE = paths.REPO_ROOT.parent / "mirroropd_store" / "models"
ARMS = {
    "rkl-2e-6": STORE / "qwen-rkl-lr2e6-u160-20261214-v2",
    "rkl-3e-6": STORE / "qwen-rkl-lr3e-6-u160-20261214",
}
OUT = paths.REPO_ROOT.parent / "mirroropd_store/analyses/lr-plateau-20261214/rollout-quality"


def collect(arms=None, *, start=4, end=9) -> dict[str, pd.DataFrame]:
    frames = {}
    for arm, path in (ARMS if arms is None else arms).items():
        raw_root = path / "rollouts" / "raw"
        if not raw_root.is_dir():
            raise FileNotFoundError(raw_root)
        records = []
        for group in sorted(raw_root.glob("outer-*")):
            outer = int(group.name.split("-")[-1])
            if not start <= outer <= end:
                continue
            text_path = path / "rollouts" / f"{outer}.jsonl"
            if not text_path.is_file():
                raise FileNotFoundError(text_path)
            decoded_rows = [orjson.loads(line) for line in text_path.read_bytes().splitlines()]
            decoded = {row["uid"].split("_")[0]: row for row in decoded_rows}
            if len(decoded) != len(decoded_rows):
                raise ValueError(f"Ambiguous text UID at {text_path}")
            joined = []
            for raw_path in sorted(group.glob("*.json.gz")):
                with gzip.open(raw_path, "rb") as stream:
                    raw = orjson.loads(stream.read())
                answer = decoded.get(raw["uid"])
                if answer is None:
                    continue
                response = raw["response_ids"]
                if not response or answer["step"] != outer or raw["submission_outer"] != outer:
                    raise ValueError(f"Incompatible rollout record {raw_path}")
                logprobs = np.asarray(raw["response_logprobs"], dtype=float)
                if logprobs.shape != (len(response),) or not np.isfinite(logprobs).all():
                    raise ValueError(f"Missing behavior log-probabilities in {raw_path}")
                joined.append(
                    {
                        "arm": arm,
                        "outer": outer,
                        "prompt": hashlib.sha256(np.asarray(raw["prompt_ids"], dtype="<i4").tobytes()).hexdigest(),
                        "target_hash": hashlib.sha256(str(answer["gts"]).encode()).hexdigest(),
                        "input_hash": hashlib.sha256(answer["input"].encode()).hexdigest(),
                        "n": len(response),
                        "response_hash": hashlib.sha256(np.asarray(response, dtype="<i4").tobytes()).hexdigest(),
                        "min_weight_version": raw["min_weight_version"],
                        "max_weight_version": raw["max_weight_version"],
                        "stop": raw["finish_reason"] == "stop",
                        "cap": raw["finish_reason"] == "length",
                        "repeat": raw["finish_reason"] == "repetition",
                        "nll": -float(logprobs.mean()),
                        "dup16": rollouts.repeated_fraction(response),
                        **rollouts.answer_proxies(answer["output"], answer["gts"]),
                    }
                )
            if len(joined) != len(decoded_rows) or len({row["prompt"] for row in joined}) != len(joined):
                print(
                    f"Skipping incomplete outer arm={arm} outer={outer} joined={len(joined)} "
                    f"expected={len(decoded_rows)}",
                    flush=True,
                )
                continue
            records.extend(joined)
        frame = pd.DataFrame(records)
        if not frame.numeric_target.all():
            raise ValueError(f"Non-numeric training targets found in {arm}")
        frames[arm] = frame.sort_values(["outer", "prompt"], ignore_index=True)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=20_000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = collect()

    # A resumed 3e-6 arm begins from update 48. Compare complete shared
    # rollouts, paired by exact prompt and target hashes.
    common = {}
    for name, frame in frames.items():
        selected = frame.loc[frame.outer.between(4, 9)].copy()
        if len(selected) != 6 * 256 or selected.prompt.nunique() != len(selected):
            raise ValueError(f"Unexpected paired rollout coverage for {name}: {len(selected)}")
        common[name] = selected

    details = []
    seed = 20261214
    for a, b in [("rkl-3e-6", "rkl-2e-6")]:
        result = quality.paired(common[a], common[b], np.random.default_rng(seed), draws=args.draws)
        result.insert(0, "baseline", b)
        result.insert(0, "candidate", a)
        details.append(result)

    per_outer = []
    for arm, frame in common.items():
        for outer, group in frame.groupby("outer"):
            values = quality.transform(quality.row_metrics(group).mean(0))
            per_outer.append(
                dict(
                    arm=arm,
                    outer=int(outer),
                    n=len(group),
                    **dict(zip(quality.COLUMNS, values, strict=True)),
                )
            )

    pd.concat(details, ignore_index=True).to_csv(OUT / "paired-answer-proxies.csv", index=False)
    pd.DataFrame(per_outer).to_csv(OUT / "by-outer.csv", index=False)
    settings = {
        "arms": {name: str(path.resolve()) for name, path in ARMS.items()},
        "paired_outer_ids": list(range(4, 10)),
        "updates_covered": "outer 4–9; policy versions correspond to updates 48–128 before each outer update",
        "paired_rollouts_per_arm": 6 * 256,
        "matching": "exact prompt digest and target digest, checked by quality.paired",
        "answer_proxy": "numeric boxed final answer and final number compared to training target",
        "bootstrap_draws": args.draws,
        "bootstrap_seed": seed,
        "limits": [
            "Training-rollout correctness proxies do not estimate held-out task accuracy.",
            "Length, stop, repeat and correctness shifts are observational and confounded by prompt difficulty "
            "and model state.",
            "The comparison has one seed and does not identify the causal effect of autoregressive feedback.",
        ],
    }
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
    print(pd.concat(details, ignore_index=True).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
