# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resume bound historical evaluations only after successful owned training."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from examples.mirroropd.launchers import checkpoint_accuracy
from examples.mirroropd.launchers.evaluation_runtime import PYTHON
from examples.mirroropd.launchers.offline_evaluation import workload
from verl.trainer.evaluation.jsonl import dump

from ..reuse_budget.reuse_validation import validate_completion


def read(path):
    return json.loads(Path(path).read_text())


def prepare(root, source, training):
    """Validate bound models/questions without changing historical outputs."""
    root, source, training = [Path(p).resolve() for p in (root, source, training)]
    if root.exists():
        raise FileExistsError(root)
    pending, audit, completed = [], [], []
    for task in read(source / "request.json")["tasks"]:
        path = Path(task["config"])
        config = read(path)
        if (Path(config["output"]) / "complete.json").exists():
            completed.append(task["label"])
            continue
        config, questions, datasets, _, _ = workload(path)
        coverage = {name: sum(q["dataset"] == name for q in questions) * spec.n for name, spec in datasets.items()}
        if coverage != {"MATH-500": 2000, "AMC23": 640, "AIME24": 480}:
            raise ValueError(f"Unexpected benchmark coverage: {coverage}")
        pending.append(task)
        audit.append(
            dict(
                label=task["label"],
                config=str(path),
                config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                questions=config["questions"],
                model=config["model"],
                coverage=coverage,
            )
        )
    if not pending:
        raise ValueError("No unfinished historical checkpoints")
    receipt = read(training / "hq-job.json")
    root.mkdir(parents=True)
    dump(root / "request.json", dict(tasks=pending))
    dump(
        root / "audit.json",
        dict(
            source=str(source),
            completed_preserved=completed,
            pending=audit,
            progress=checkpoint_accuracy.progress(pending),
        ),
    )
    dump(
        root / "campaign-plan.json",
        dict(
            predecessor=dict(job=receipt["job_id"], server_uid=receipt["server_uid"], root=str(training)),
            arms=["justrl-excess-r512", "qwen4bi-excess-r512"],
            order="successful R512 training and verified GPU reclaim -> resume historical evaluations",
            resume="original bound configs, models, questions, responses and scores; no regeneration of saved slots",
            user_authorized_resumption=True,
        ),
    )


def gate(root):
    """A CPU-only dependency; failure prevents every evaluation task starting."""
    from gpu_guard.scheduler import server_dir, wait_job

    plan = read(root / "campaign-plan.json")
    previous = plan["predecessor"]
    if read(server_dir() / "hq-current/access.json")["server_uid"] != previous["server_uid"]:
        raise RuntimeError("HQ server identity changed")
    if wait_job(previous["job"]) != 0:
        raise RuntimeError("Preceding owned training failed; backlog remains blocked")
    evidence = {}
    for arm in plan["arms"]:
        run = Path(previous["root"]) / arm
        read(run / "training-completed.json")
        evidence[arm] = validate_completion(
            run, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64}
        )
    dump(root / "predecessor-gate.json", dict(state="complete", time=time.time(), evidence=evidence))


def submit(root, cluster_tools):
    source = Path(__file__).resolve().parents[5]
    task = dict(
        id=0,
        phase="gate",
        label="wait-for-r512-training",
        command=[str(PYTHON), "-m", __spec__.name, "--root", str(root), "gate"],
        log=str(root / "predecessor-gate.log"),
        env={"CUDA_VISIBLE_DEVICES": ""},
        resources={"cpus": 1, "mem": 4096},
    )
    return checkpoint_accuracy.submit(
        root,
        gate=task,
        environment={"PYTHONPATH": f"{source}:{Path(cluster_tools).resolve()}", "MIRROR_EVAL_PYTHON": str(PYTHON)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--cluster-tools", type=Path)
    parser.add_argument("action", choices=("prepare", "gate", "submit"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.source, args.training)
    elif args.action == "gate":
        gate(args.root)
    else:
        print(json.dumps(submit(args.root, args.cluster_tools)))


if __name__ == "__main__":
    main()
