# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute isolated GPU workers; submit through HyperQueue for recovery."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

METHODS = ("none", "prefix", "prefix_sn", "minpro_state", "geometric_state", "vespo_state2", "ess80", "window128")


def run_group(args, jobs, label):
    active = []
    children = []
    try:
        for device, extra in jobs:
            log = (args.output / f"{label}-{device}.log").open("a")
            command = [
                sys.executable,
                "-u",
                "-m",
                "examples.mirroropd.research.studies.learning_signal.off_policy.branch_probe",
                "--run",
                str(args.run),
                "--data",
                str(args.data),
                "--output",
                str(args.output),
                *extra,
            ]
            child = subprocess.Popen(
                command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)), stdout=log, stderr=subprocess.STDOUT
            )
            children.append(child)
            active.append((child, log))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError(f"Worker failed in {label}; inspect per-worker logs")
            time.sleep(2)
        if any(child.returncode for child in children):
            raise RuntimeError(f"Worker failed in {label}")
    finally:
        for child, log in active:
            if child.poll() is None:
                child.terminate()
            log.close()
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("teacher", "smoke", "train"), required=True)
    p.add_argument("--outers", type=int, nargs="+", default=[30, 31, 32])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--smoke-limit", type=int, default=2)
    p.add_argument("--smoke-response", type=int, default=128)
    p.add_argument("--parallel-outers", action="store_true", help="Run all outer/method pairs together, at most eight")
    args = p.parse_args()
    if len(args.methods) * (len(args.outers) if args.parallel_outers else 1) > 8:
        p.error("A worker group may use at most eight GPUs")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "teacher":
        run_group(args, [(d, ["--phase", "teacher", "--worker", str(d)]) for d in range(8)], "teacher")
    elif args.stage == "smoke":
        run_group(
            args,
            [
                (
                    d,
                    [
                        "--phase",
                        "branch",
                        "--method",
                        method,
                        "--steps",
                        "1",
                        "--limit",
                        str(args.smoke_limit),
                        "--max-response",
                        str(args.smoke_response),
                    ],
                )
                for d, method in enumerate(args.methods)
            ],
            "smoke",
        )
    else:
        groups = [args.outers] if args.parallel_outers else [[outer] for outer in args.outers]
        for outers in groups:
            run_group(
                args,
                [
                    (
                        d,
                        [
                            "--phase",
                            "branch",
                            "--outer",
                            str(outer),
                            "--method",
                            method,
                            "--steps",
                            str(args.steps),
                            "--swanlab",
                        ],
                    )
                    for d, (outer, method) in enumerate((outer, method) for outer in outers for method in args.methods)
                ],
                "train-outer" + "-".join(map(str, outers)),
            )
    (args.output / f"{args.stage}-complete.json").write_text(
        json.dumps(dict(stage=args.stage, completed=time.time())) + "\n"
    )


if __name__ == "__main__":
    main()
