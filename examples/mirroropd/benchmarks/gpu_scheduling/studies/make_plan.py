# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Expand a frozen prompt/model seed plan into explicitly bounded GPU ablations."""

import argparse
import json
from pathlib import Path

from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import device_roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-plan", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--cap", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--stop-budget", type=float, default=128.0)
    args = parser.parse_args()
    plan = json.loads(args.seed_plan.read_text())
    plan["cases"] = []
    placements = [
        (8, "phased"),
        (8, "resident_round"),
        (8, "resident_pipeline"),
        (1, "split_pipeline"),
        (2, "split_pipeline"),
        (4, "split_pipeline"),
    ]
    for ti, teacher in enumerate(args.teacher):
        for count, placement in placements:
            # Chunk-no-stop isolates chunk/repeated-check overhead from savings
            # attributable to a signal. Prefix replay isolates scorer KV cost.
            modes = [
                ("whole", 0, None, False),
                ("whole-single", 0, None, False),
                ("chunk-control", 128, None, placement != "phased"),
                ("stop", 128, args.stop_budget, placement != "phased"),
            ]
            if placement != "phased":
                modes.append(("chunk-replay", 128, None, False))
            for repeat in range(args.repeats):
                for mode, chunk, budget, cache in modes[:: (-1 if repeat % 2 else 1)]:
                    plan["cases"].append(
                        dict(
                            name=f"t{ti}-{placement}-{count}-{mode}-r{repeat}",
                            teacher=str(teacher.resolve()),
                            teacher_count=count,
                            placement=placement,
                            score_cache=cache,
                            score_batch_size=1 if cache or mode == "whole-single" else 4,
                            cap=args.cap,
                            batch=args.batch,
                            chunk=chunk,
                            budget=budget,
                            # Whole and chunk lengths are fixed controls. Greedy
                            # is a scheduling control, not the behavior-R proof.
                            temperature=0.0,
                            ignore_eos=True,
                        )
                    )
    plan["cases"] = [case | device_roles(case["teacher_count"]) for case in plan["cases"]]
    args.output.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
