# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Scientific absorption work list executed by HyperQueue and frozen package code.

Tasks explicitly name job ID, phase, input attempt and output attempt. A queue
owns its own lock/STOP and never discovers or takes over other supervisors.
"""

import argparse
import fcntl
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

from gpu_guard.scheduler import job_status, submit_gpu, wait_job

from examples.mirroropd.research.core.io import dump, read
from examples.mirroropd.research.runtime.processes import identity
from examples.mirroropd.research.runtime.source import freeze

MODULE = "examples.mirroropd.research.studies.teacher_transfer.spectral.absorption"


def initialize(root, manifest, prompts, tasks, repo, *, stop_paths=()):
    """Create immutable inputs/source and a fresh mutable task ledger.

    Imported evidence stays in its original attempt. New workers can reuse bank,
    reference and direction files via read-only-by-convention links; gradients
    always have a fresh output directory. Completed old stages are linked whole.
    """
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "manifest.json", manifest)
    dump(root / "prompts.json", prompts)
    dump(root / "plan.json", tasks)
    dump(root / "settings.json", dict(stop_paths=[str(p) for p in stop_paths]))
    freeze(repo, root / "source")
    hashes = {
        str(path.relative_to(root / "source")): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "source").rglob("*.py")
    }
    dump(root / "source-hashes.json", hashes)
    dump(root / "queue.json", {"jobs": [dict(task, task_id=i, status="pending") for i, task in enumerate(tasks)]})


def update(root, mutate):
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(root / "queue.json")
        result = mutate(state)
        dump(root / "queue.json", state)
        return result


def claim(root, lane):
    def change(state):
        settings = read(root / "settings.json") if (root / "settings.json").exists() else {}
        if any(path.exists() for path in [root / "STOP", *map(Path, settings.get("stop_paths", []))]):
            return None
        for task in state["jobs"]:
            if task["status"] != "pending":
                continue
            if task.get("ready_file") and not Path(task["ready_file"]).exists():
                continue
            task.update(
                status="running",
                lane=lane,
                started_at=time.time(),
                worker_identity=identity(os.getpid()),
                heartbeat_at=time.time(),
            )
            return dict(task)
        return None

    return update(root, change)


def reconcile_running(root):
    """Classify abandoned tasks without retrying, signalling or deleting attempts.

    A matching live worker or child blocks supervisor takeover. Legacy tasks
    without process identities require review, rather than assuming they died.
    """

    def change(state):
        live, interrupted, unknown = [], [], []
        for task in state["jobs"]:
            if task["status"] != "running":
                continue
            records = [task.get("worker_identity"), task.get("child_identity")]
            if any(record and identity(record[0]) == record for record in records):
                live.append(task["task_id"])
                continue
            if not task.get("worker_identity"):
                unknown.append(task["task_id"])
                continue
            task.update(
                status="interrupted",
                interrupted_at=time.time(),
                reason="Recorded worker and child identities exited; attempt preserved; explicit retry required",
            )
            interrupted.append(task["task_id"])
        return dict(live=live, interrupted=interrupted, unknown=unknown)

    result = update(root, change)
    dump(root / "recovery" / f"inspection-{time.time_ns()}.json", result)
    return result


def prepare_attempt(task):
    destination = Path(task["output_attempt"])
    if destination.exists():
        raise FileExistsError(f"Preserve previous attempt; supply a new output_attempt: {destination}")
    destination.mkdir(parents=True)
    if task.get("input_attempt"):
        source = Path(task["input_attempt"])
        for name in (
            "banks.json",
            "reference.pt",
            "matrix-index.json",
            "directions",
            "scores",
            "no-edit-gate.json",
            "interventions-complete.json",
        ):
            path = source / name
            if path.exists():
                (destination / name).symlink_to(path.absolute(), target_is_directory=path.is_dir())
        for complete in (source / "gradients").glob("*/complete.json"):
            target = destination / "gradients" / complete.parent.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(complete.parent.absolute(), target_is_directory=True)
    dump(destination / "inputs.json", task)
    return destination


def worker(root, lane):
    # Runs inside one guard. The source snapshot precedes the workspace on imports.
    for relative, expected in read(root / "source-hashes.json").items():
        if hashlib.sha256((root / "source" / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed frozen source: {relative}")
    while True:
        task = claim(root, lane)
        if task is None:
            state = read(root / "queue.json")["jobs"]
            stops = [root / "STOP", *map(Path, read(root / "settings.json").get("stop_paths", []))]
            if any(path.exists() for path in stops):
                return
            if any(t["status"] == "pending" for t in state) and any(t["status"] == "running" for t in state):
                time.sleep(2)
                continue
            return
        code = None
        try:
            out = prepare_attempt(task)
            command = [
                sys.executable,
                "-c",
                "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                "runpy.run_module(sys.argv.pop(1),run_name='__main__')",
                str(root / "source"),
                MODULE,
                "--run-root",
                str(root),
                "--job",
                str(task["job_id"]),
                "--attempt",
                str(out),
                "--phase",
                task["phase"],
                "--projection",
                task.get("projection", "cpu-reference"),
            ]
            if task.get("module"):
                command = [
                    sys.executable,
                    "-c",
                    "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                    "runpy.run_module(sys.argv.pop(1),run_name='__main__')",
                    str(root / "source"),
                    task["module"],
                    *[value.replace("{attempt}", str(out)) for value in task.get("arguments", [])],
                ]
            else:
                for stop in read(root / "settings.json").get("stop_paths", []):
                    command += ["--stop-path", stop]
            import subprocess

            dump(out / "command.json", dict(argv=command, started_at=time.time()))
            with (out / "command.log").open("x") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

                def started(state, task=task, child=child):
                    state["jobs"][task["task_id"]].update(child_identity=identity(child.pid), heartbeat_at=time.time())

                try:
                    update(root, started)
                    last_heartbeat = time.monotonic()
                    while child.poll() is None:
                        if time.monotonic() - last_heartbeat >= 10:

                            def heartbeat(state, task=task):
                                state["jobs"][task["task_id"]]["heartbeat_at"] = time.time()

                            update(root, heartbeat)
                            last_heartbeat = time.monotonic()
                        stops = [root / "STOP", *map(Path, read(root / "settings.json").get("stop_paths", []))]
                        if any(path.exists() for path in stops):
                            child.terminate()
                            break
                        time.sleep(1)
                    code = child.wait(timeout=90)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=90)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=30)
            marker = "interventions-complete.json" if task["phase"] == "interventions" else "complete.json"
            complete = code == 0 and (out / task.get("complete_marker", marker)).exists()
            dump(out / "exit.json", dict(returncode=code, complete=complete, finished_at=time.time()))
            if not complete:
                raise RuntimeError(f"Incomplete task {task['task_id']}: returncode={code}")
        except Exception:
            complete = False
            dump(root / "errors" / f"task-{task['task_id']}.json", dict(error=traceback.format_exc()))

        def finish(state, task=task, complete=complete, code=code):
            state["jobs"][task["task_id"]].update(
                status="complete" if complete else "failed", returncode=code, finished_at=time.time()
            )

        update(root, finish)


def run(root, repo, workers):
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery = reconcile_running(root)
        if recovery["live"] or recovery["unknown"]:
            raise RuntimeError(f"Existing scientific workers prevent takeover: {recovery}")
        settings = read(root / "settings.json")
        stops = [root / "STOP", *map(Path, settings.get("stop_paths", []))]
        receipts = []
        for lane in range(workers):
            receipts.append(
                submit_gpu(
                    [sys.executable, "-m", MODULE + ".queue", "worker", "--run-root", str(root), "--lane", str(lane)],
                    output=root / "lanes" / str(lane),
                    cwd=repo,
                )
            )
        for receipt in receipts:
            wait_job(receipt["job_id"], stop_paths=stops)
        state = read(root / "queue.json")
        dump(
            root / "exit.json",
            dict(
                queue=state,
                finished_at=time.time(),
                occupancy_restored=all(job_status(r["job_id"])["occupancy_restored"] for r in receipts),
                complete=all(t["status"] == "complete" for t in state["jobs"]),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "recover"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--lane", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "recover":
        with (args.run_root / "supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(reconcile_running(args.run_root))
    elif args.mode == "worker":
        worker(args.run_root, args.lane)
    else:
        if not args.repo or args.workers < 1:
            parser.error("run requires --repo and positive --workers")
        run(args.run_root, args.repo, args.workers)


if __name__ == "__main__":
    main()
