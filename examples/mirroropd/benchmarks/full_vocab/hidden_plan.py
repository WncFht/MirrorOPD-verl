# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve guarded decoder-capture and paired-score experiments as one DAG.

This builder does not submit work. Score tasks require their capture task to
succeed; neither failed capture nor failed numerical checks are retried here.
"""

import argparse
import json
from pathlib import Path


def build(matrix, root, python):
    root = root.resolve()
    plans = {name: json.loads((matrix / f"{name}-plan.json").read_text()) for name in ("g1", "g2", "g3", "g4", "moe")}
    tasks, captures = [], {}

    def add(name, module, arguments, dependencies=(), memory=65536):
        target = root / name
        task = dict(
            id=len(tasks),
            command=[
                python,
                "-m",
                "gpu_guard",
                "run",
                "--log",
                str(target / "worker.log"),
                "--",
                python,
                "-m",
                module,
                *arguments,
            ],
            log=str(target / "hq.log"),
            priority=5,
            resources={"cpus": 12, "mem": memory, "gpus/nvidia": 1},
            deps=list(dependencies),
        )
        tasks.append(task)
        return task["id"], target / "results"

    settings = [
        ("ds-graph-fp32", "g1", True, "float32", 1, 1024, 2048, 128),
        ("qwen17-graph-model", "g3", True, "model", 0, 512, 2048, 128),
        ("qwen17-graph-fp32", "g3", True, "float32", 1, 1024, 4096, 128),
        ("qwen17-eager-fp32", "g3", False, "float32", 1, 1024, 4096, 128),
        ("qwen4-graph-fp32", "g4", True, "float32", 1, 1024, 4096, 512),
        ("qwen17-graph-long", "g3", True, "float32", 1, 2048, 16384, 512),
    ]
    for name, pair, graph, dtype, temperature, length, session, chunk in settings:
        arguments = [
            "--model",
            plans[pair]["student"],
            "--output",
            str(root / name / "results"),
            "--head-dtype",
            dtype,
            "--temperature",
            str(temperature),
            "--length",
            str(length),
            "--session-tokens",
            str(session),
            "--session-chunk",
            str(chunk),
        ]
        if graph:
            arguments.append("--graph")
        captures[name] = add(name, "examples.mirroropd.benchmarks.full_vocab.probe_decode_hidden", arguments)
    for pair, name in (
        ("g1", "ds-graph-fp32"),
        ("g2", "ds-graph-fp32"),
        ("g3", "qwen17-graph-fp32"),
        ("g4", "qwen4-graph-fp32"),
        ("moe", "qwen17-graph-fp32"),
    ):
        dependency, capture = captures[name]
        add(
            f"score-{pair}",
            "examples.mirroropd.benchmarks.full_vocab.probe_captured_score",
            [
                "--capture",
                str(capture / "capture-r0.pt"),
                "--teacher",
                plans[pair]["cases"][0]["teacher"],
                "--output",
                str(root / f"score-{pair}" / "results"),
            ],
            dependencies=[dependency],
            memory=131072,
        )
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.matrix, args.root, args.python), indent=2) + "\n")


if __name__ == "__main__":
    main()
