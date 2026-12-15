# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Submit saved-token extraction and its CPU analysis as a native HQ graph."""

import argparse
import os
import sys
from pathlib import Path

from gpu_guard.scheduler import submit_graph, wait_job

from examples.mirroropd.research.core.io import read


def run(args):
    plan_path = args.plan.resolve()
    root = plan_path.parent
    module = "examples.mirroropd.research.studies.rollout_sources.latent_state"
    tasks, analyses = [], []
    for pair in read(plan_path)["pairs"]:
        index = len(tasks)
        command = [sys.executable, "-m", module, "extract", "--plan", str(plan_path), "--pair", pair]
        tasks.append(
            dict(
                id=index,
                command=[
                    sys.executable,
                    "-m",
                    "gpu_guard",
                    "run",
                    "--log",
                    str(root / f"extract-{pair}.log"),
                    "--",
                    *command,
                ],
                log=str(root / f"hq-{index}.log"),
                resources={"cpus": 6, "mem": 65536, "gpus/nvidia": 1},
            )
        )
        if not args.extract_only:
            analyses.append(index + 1)
            tasks.append(
                dict(
                    id=index + 1,
                    deps=[index],
                    command=[
                        str(args.analysis_python),
                        "-m",
                        module,
                        "analyze",
                        "--plan",
                        str(plan_path),
                        "--pair",
                        pair,
                    ],
                    log=str(root / f"analyze-{pair}.log"),
                    env={"CUDA_VISIBLE_DEVICES": ""},
                    resources={"cpus": 8, "mem": 65536},
                )
            )
    if analyses:
        tasks.append(
            dict(
                id=len(tasks),
                deps=analyses,
                command=[
                    str(args.analysis_python),
                    "-m",
                    module,
                    "report",
                    "--plan",
                    str(plan_path),
                    "--output",
                    str(args.output),
                ],
                log=str(root / "report.log"),
                env={"CUDA_VISIBLE_DEVICES": ""},
                resources={"cpus": 2, "mem": 8192},
            )
        )
    receipt = submit_graph(
        tasks,
        name=root.name,
        cwd=Path.cwd(),
        environment=dict(
            os.environ,
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            TOKENIZERS_PARALLELISM="false",
        ),
        output=root,
    )
    return wait_job(receipt["job_id"], stop_paths=[root / "STOP"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--analysis-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extract-only", action="store_true")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
