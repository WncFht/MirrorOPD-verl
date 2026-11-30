# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, receipt-driven handoff from explicit infra experiments to evaluations.

Only jobs and checkpoints in the supplied plan are owned. No GPU process is
restarted or canceled. A submission intent without a receipt needs reconciliation,
never a second submission. Waiting uses no GPU reservation.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import tomllib
from gpu_guard import identity, lock, read, write
from gpu_guard.scheduler import job_status, server_dir, submit_graph


def inspect_job(receipt):
    """Bind native history to its server and require reclaim for every started task."""
    access = read(server_dir() / "hq-current/access.json")
    if access["server_uid"] != receipt["server_uid"] or server_dir().resolve() != Path(receipt["server_dir"]).resolve():
        raise RuntimeError("Server identity changed; reconcile saved campaign receipts")
    status = job_status(receipt["job_id"])
    terminal = status["state"] in {"complete", "failed"}
    executions = status["executions"]
    # Finished GPU tasks cannot be certified by an empty or partial receipt list.
    required = {
        f"{receipt['server_uid']}:{receipt['job_id']}:{t['id']}"
        for t in status["tasks"]
        if t["state"] == "finished" or bool(t.get("started_at"))
    }
    restored = {e["key"] for e in executions if e.get("occupancy_restored")}
    reclaimed = required <= restored and all(e.get("occupancy_restored") for e in executions)
    return status, terminal and reclaimed


def submit_training(plan, root):
    from examples.mirroropd.launchers.evaluation_runtime import ROOT

    output = root / "training"
    if (output / "hq-job.json").exists():
        return read(output / "hq-job.json")
    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Training handoff needs the existing SwanLab credential in its environment")
    source = Path(plan["training_case"])
    if not (source / "summary.json").exists() or not (source / "labels").is_dir():
        raise RuntimeError("Training collection finished without frozen trajectories and labels")
    env = tomllib.loads(Path(plan["runtime_workflow"]).read_text())["task"][0]["env"]
    env.update(SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"], SWANLAB_MODE="cloud")
    python = str(ROOT / ".venv-vllm028/bin/python")
    student = plan["student"]
    tasks, arms = [], []
    for seed in plan["seeds"]:
        for rule, budget in plan["arms"]:
            index = len(tasks)
            name = f"seed{seed}-{rule}-b{budget}"
            target = output / name
            command = [
                python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=8",
                "-m",
                "examples.mirroropd.benchmarks.gpu_scheduling.studies.prefix_training",
                "--case",
                str(source),
                "--student",
                student,
                "--output",
                str(target),
                "--rule",
                rule,
                "--budget",
                str(budget),
                "--seed",
                str(seed),
                "--token-budget",
                "32768",
                "--swanlab",
            ]
            tasks.append(
                dict(
                    id=index,
                    deps=[index - 1] if index else [],
                    priority=4,
                    command=[python, "-m", "gpu_guard", "run", "--log", str(output / f"{name}.log"), "--", *command],
                    log=str(output / f"hq-{name}.log"),
                    resources={"cpus": 144, "mem": 1048576, "gpus/nvidia": 8},
                )
            )
            arms.append(dict(seed=seed, rule=rule, budget=budget, output=str(target), task=index))
    write(root / "training-arms.json", arms)
    return submit_graph(tasks, name=root.name + "-training", cwd=ROOT, environment=env, output=output)


def prepare_recovery(plan, root):
    from examples.mirroropd.launchers.checkpoint_accuracy import prepare

    tasks = []
    for item in read(Path(plan["recovery_inventory"])):
        target = root / "recovery" / item["label"]
        config = target / "evaluation.json"
        if not config.exists():
            prepare(target, Path(item["checkpoint"]), item["update"], item["label"], Path(plan["dataset_root"]))
        tasks.append(dict(label=item["label"], config=str(config)))
        write(root / "request-recovery.json", dict(tasks=tasks))
    return tasks


def evaluation_request(plan, recovery):
    tasks = []
    labels, paths = set(), set()
    for request in [*plan["evaluation_requests"], None]:
        for item in recovery if request is None else read(Path(request))["tasks"]:
            path = str(Path(item["config"]).resolve())
            if path in paths:
                continue
            if item["label"] in labels:
                raise ValueError(f"Duplicate evaluation label: {item['label']}")
            labels.add(item["label"])
            paths.add(path)
            tasks.append(dict(label=item["label"], config=path))
    return dict(tasks=tasks)


def prepare_training_readouts(plan, root, *, label_prefix="prefix16k"):
    from examples.mirroropd.launchers.checkpoint_accuracy import prepare_model

    tasks = []
    for arm in read(root / "training-arms.json"):
        output = Path(arm["output"])
        summary = read(output / "summary.json", {})
        if not summary.get("complete") or not summary.get("weight_change_verified_all_ranks"):
            continue  # Failed arms remain in native history; never present them as trained models.
        update = summary["applied_updates"]
        if read(output / "checkpoint/snapshot.json")["applied_update"] != update:
            raise ValueError("Training readout checkpoint and applied optimizer update disagree")
        label = f"{label_prefix}-seed{arm['seed']}-{arm['rule']}{arm['budget']}-u{update}"
        target = root / "training-readouts" / label
        if not (target / "evaluation.json").exists():
            prepare_model(target, output / "checkpoint/actor/huggingface", label, Path(plan["dataset_root"]))
            source = read(target / "source.json")
            write(
                target / "source.json",
                dict(source, optimizer_update=update, training_summary=str(output / "summary.json")),
            )
        tasks.append(dict(label=label, config=str(target / "evaluation.json")))
    write(root / "request-training-readouts.json", dict(tasks=tasks))
    return tasks


def publish_training_reports(plan, root):
    from examples.mirroropd.benchmarks.gpu_scheduling.analysis.training_report import analyze, publish

    for report in plan.get("training_reports", []):
        done = root / f"published-{report['name']}.json"
        if done.exists() or not Path(report["receipt"]).exists():
            continue
        _, reclaimed = inspect_job(read(Path(report["receipt"])))
        if not reclaimed:
            continue
        sources = [
            Path(path)
            for path in report["sources"]
            if read(Path(path), {}).get("complete") and read(Path(path), {}).get("weight_change_verified_all_ranks")
        ]
        if not sources:
            write(done, dict(time=time.time(), complete_runs=0))
            continue
        output = Path(report["output"])
        data = analyze(sources, output)
        publish(data, output, Path(report["document"]), Path(report["assets"]), report["name"])
        write(done, dict(time=time.time(), complete_runs=len(sources)))


def run(plan, root, seconds):
    import psutil

    from examples.mirroropd.launchers.checkpoint_accuracy import submit

    started = time.monotonic()
    if (root / "evaluations/observation-final.json").exists():
        return
    with lock(root / "handoff.lock", wait=False):
        write(root / "process.json", dict(process=identity(psutil.Process()), started=time.time()))
        training = None
        while time.monotonic() - started < seconds:
            statuses, ready = {}, True
            for path in plan["experiment_receipts"]:
                receipt = read(Path(path))
                status, reclaimed = inspect_job(receipt)
                statuses[str(receipt["job_id"])] = dict(state=status["state"], terminal_reclaimed=reclaimed)
                ready &= reclaimed
                if path == plan["collection_receipt"] and reclaimed and training is None:
                    if status["state"] != "complete":
                        raise RuntimeError("Owned cap16K collection failed; training source needs diagnosis")
                    training = submit_training(plan, root)
            if training:
                status, reclaimed = inspect_job(training)
                statuses["training"] = dict(state=status["state"], terminal_reclaimed=reclaimed)
                ready &= reclaimed
            else:
                ready = False
            publish_training_reports(plan, root)
            write(root / "progress.json", dict(time=time.time(), jobs=statuses, phase="waiting_experiments"))
            if ready and Path(plan["preparation_receipt"]).exists():
                break
            time.sleep(20)
        else:
            raise TimeoutError("Bounded handoff expired; no experiment or observer restarted")
        recovery = prepare_recovery(plan, root) + prepare_training_readouts(plan, root)
        for extra in plan.get("extra_training_roots", []):
            recovery += prepare_training_readouts(plan, Path(extra["root"]), label_prefix=extra["label_prefix"])
        evaluation = root / "evaluations"
        if not (evaluation / "hq-job.json").exists():
            write(evaluation / "request.json", evaluation_request(plan, recovery))
            submit(evaluation)
        write(root / "progress.json", dict(time=time.time(), phase="evaluating", root=str(evaluation)))
        # Replaces this process: no detached/duplicate observer, same bounded budget.
        remaining = max(1, int(seconds - (time.monotonic() - started)))
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "examples.mirroropd.tools.checkpoint_accuracy_observer",
                "--root",
                str(evaluation),
                "--seconds",
                str(remaining),
                "--thread",
                plan["thread"],
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=172800)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.root.mkdir(parents=True, exist_ok=True)
    try:
        run(read(args.plan), args.root.resolve(), args.seconds)
    except Exception as error:
        write(args.root / "error.json", dict(time=time.time(), error=repr(error)))
        raise


if __name__ == "__main__":
    main()
