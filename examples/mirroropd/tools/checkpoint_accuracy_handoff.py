# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare and queue declared checkpoint evaluations after owned training ends.

The manifest names every checkpoint and its actual optimizer coordinate. The
existing export, benchmark, GPU scheduler and inspection implementations own
their respective work. An explicit request receipt prevents ambiguous resubmits.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from gpu_guard import lock, write
from gpu_guard.scheduler import server_dir, wait_job

from examples.mirroropd.launchers import checkpoint_accuracy as evaluation


def execute(manifest, *, thread=None, remote=None, wait_for_completion=False):
    plan = json.loads(manifest.read_text())
    labels = [item["label"] for item in plan["checkpoints"]]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Checkpoint labels must be nonempty and unique")
    root = Path(plan["output"])
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / "handoff.lock", wait=False):
        access = json.loads((server_dir() / "hq-current/access.json").read_text())
        if access["server_uid"] != plan["server_uid"] or server_dir().resolve() != Path(plan["server_dir"]).resolve():
            raise RuntimeError("Training scheduler identity changed; reconcile before continuing")
        for job in plan["after_jobs"]:
            write(root / "handoff-state.json", {"phase": "waiting_for_training", "job": job, "time": time.time()})
            if wait_job(job) != 0:
                raise RuntimeError(f"Owned training job {job} failed; no checkpoint evaluation submitted")
        if (root / "hq-submit.json").exists():
            raise FileExistsError("Evaluation submission already attempted; reconcile existing receipt")
        tasks = []
        for item in plan["checkpoints"]:
            target = root / "checkpoints" / item["label"]
            config = target / "evaluation.json"
            if config.exists():
                recorded = json.loads((target / "source.json").read_text())
                if recorded["checkpoint"] != item["checkpoint"] or recorded["optimizer_update"] != item["update"]:
                    raise ValueError(f"Prepared checkpoint identity differs: {target}")
            else:
                write(root / "handoff-state.json", {"phase": "exporting", "checkpoint": item, "time": time.time()})
                evaluation.prepare(
                    target,
                    Path(item["checkpoint"]),
                    item["update"],
                    item["label"],
                    Path(plan["dataset_root"]),
                )
            tasks.append({"label": item["label"], "config": str(config)})
        write(root / "request.json", {"tasks": tasks, "protocol": "MATH500x4 AMC23x16 AIME24x16"})
        receipt = evaluation.submit(root)
        write(root / "handoff-state.json", {"phase": "evaluating", "job": receipt["job_id"], "time": time.time()})
        command = [
            sys.executable,
            "-m",
            "examples.mirroropd.tools.checkpoint_accuracy_observer",
            "--root",
            str(root),
            "--seconds",
            str(7 * 86400),
        ]
        if thread:
            command += ["--thread", thread]
        if remote:
            command += ["--remote", remote]
        with (root / "observer.log").open("a") as log:
            subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if wait_for_completion:
            if wait_job(receipt["job_id"]) != 0:
                raise RuntimeError("Checkpoint evaluation failed; dependent training must remain blocked")
            for item in tasks:
                config = json.loads(Path(item["config"]).read_text())
                if not (Path(config["output"]) / "complete.json").exists():
                    raise RuntimeError(f"Checkpoint evaluation has no completion receipt: {item['label']}")
            write(
                root / "handoff-state.json",
                {"phase": "complete", "job": receipt["job_id"], "checkpoints": len(tasks), "time": time.time()},
            )
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"))
    parser.add_argument("--remote", default=os.environ.get("CODEX_QUEUE_REMOTE"))
    parser.add_argument(
        "--wait-for-completion", action="store_true", help="Block dependent work until all scores complete"
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        print(
            json.dumps(
                execute(
                    args.manifest.resolve(),
                    thread=args.thread,
                    remote=args.remote,
                    wait_for_completion=args.wait_for_completion,
                )
            ),
            flush=True,
        )
    except Exception as error:
        plan = json.loads(args.manifest.read_text())
        write(Path(plan["output"]) / "handoff-error.json", {"error": repr(error), "time": time.time()})
        raise


if __name__ == "__main__":
    main()
