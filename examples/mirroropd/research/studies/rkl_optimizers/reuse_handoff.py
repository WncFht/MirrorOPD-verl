# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replace only the idle campaign coordinator after fork8 commits its final state."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .reuse_compare import ROOT, _env, atomic, run_campaign

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.reuse_handoff"


def identity(process):
    return {"pid": process.pid, "created": process.create_time()}


def matched(value):
    try:
        process = psutil.Process(value["pid"])
        return process if process.create_time() == value["created"] else None
    except psutil.NoSuchProcess:
        return None


def verify_final(root):
    arm = root / "fork8"
    marker = int((arm / "checkpoints/latest_checkpointed_iteration.txt").read_text())
    checkpoint = arm / "checkpoints" / f"global_step_{marker}"
    if json.loads((checkpoint / "trainer_state.json").read_text())["actor_optimizer_step"] != 640:
        raise RuntimeError("fork8 did not commit update640")
    for kind in ("model", "optim", "extra_state"):
        if len(list((checkpoint / "actor").glob(f"{kind}_world_size*"))) != 8:
            raise RuntimeError("fork8 final checkpoint incomplete")
    for name in ("data.pt", "reuse_control.json"):
        if not (checkpoint / name).is_file():
            raise RuntimeError("fork8 final recovery state incomplete")
    manifest = json.loads((arm / "evaluation-256-64/events/outer-640/manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["metadata"]["coverage"]["valid_rows"] != 320:
        raise RuntimeError("fork8 final readout incomplete")


def wait_for_fork(root):
    state = json.loads((root / "handoff.json").read_text())
    coordinator = matched(state["coordinator"])
    try:
        while True:
            trainer = matched(state["trainer"])
            if trainer is None:
                raise RuntimeError("fork8 trainer vanished without exit status")
            if trainer.status() == psutil.STATUS_ZOMBIE:
                # A stopped parent cannot reap its child, so Linux retains exit status.
                fields = Path(f"/proc/{trainer.pid}/stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[49]) != 0:
                    raise RuntimeError(f"fork8 exited with wait status {fields[49]}")
                break
            time.sleep(15)
        verify_final(root)
        atomic(root / "fork8/training-completed.json", {"updates": 640, "time": time.time()})
        state.update(state="ready", time=time.time())
        atomic(root / "handoff.json", state)
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), time=time.time())
        atomic(root / "handoff.json", state)
        atomic(root / "campaign-status.json", {"state": "failed", "arm": "fork8", "error": repr(exc)})
        raise
    finally:
        # It has no active trainer now. The existing reservation wrapper cleans
        # its owned Ray children and restores old occupancy before the successor.
        if coordinator is not None:
            coordinator.kill()


def install(root):
    state = json.loads((root / "campaign-status.json").read_text())
    if state.get("state") != "training" or state.get("arm") != "fork8":
        raise RuntimeError("Install handoff only while fork8 is active")
    if (root / "handoff.json").exists():
        raise RuntimeError("Handoff already installed; inspect its state")
    old_owner = matched(json.loads((root / "launch.json").read_text()))
    if old_owner is None:
        raise RuntimeError("Original queue owner is absent")
    from gpu_queue import checked_status, matching, read

    receipt = read(root / "queue-job.json")
    if not receipt:
        raise RuntimeError("Handoff requires the campaign's gpu_queue job receipt")
    checked_status(receipt["resource"])
    job = read(Path(receipt["resource"]) / "jobs" / f"{receipt['job_id']}.json")
    if str(root) not in job["command"]:
        raise RuntimeError("Queue receipt belongs to another campaign")
    coordinator = matching(job.get("process"))
    if coordinator is None:
        raise RuntimeError("Campaign job process is absent")
    trainer = next(p for p in coordinator.children() if p.cmdline()[-2:] == ["--arm", "fork8"])
    old_monitor = psutil.Process(json.loads((root / "monitor.json").read_text())["pid"])
    if "watch" not in old_monitor.cmdline() or str(root) not in old_monitor.cmdline():
        raise RuntimeError("Monitor identity differs")
    env = _env(root)
    handoff = {
        "state": "waiting_for_fork8",
        "coordinator": identity(coordinator),
        "trainer": identity(trainer),
        "time": time.time(),
    }
    # Suspend only the parent waiting in subprocess.run. Its fork8 child keeps running.
    coordinator.suspend()
    atomic(root / "handoff.json", handoff)
    log = (root / "supervisor.log").open("a")
    successor = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gpu_queue",
            "submit",
            "--inherit-env",
            "--cwd",
            str(Path.cwd()),
            "--log",
            str(root / "queue-worker.log"),
            "--receipt",
            str(root / "queue-job.json"),
            "--wait",
            "--gpus",
            "0,1,2,3,4,5,6,7",
            "--",
            sys.executable,
            "-m",
            MODULE,
            "--root",
            str(root),
            "continue",
        ],
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    # Stop the obsolete outer launcher so it cannot publish a stale failure when
    # the old reservation wrapper exits. Terminating it does not signal its children.
    old_owner.terminate()
    old_monitor.terminate()
    atomic(root / "launch.json", {**identity(psutil.Process(successor.pid)), "time": time.time()})
    watcher = subprocess.Popen(
        [sys.executable, "-m", MODULE, "--root", str(root), "wait"],
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    handoff["watcher"] = identity(psutil.Process(watcher.pid))
    atomic(root / "handoff.json", handoff)
    monitor = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare",
            "--root",
            str(root),
            "watch",
            "--owner",
            str(root / "launch.json"),
        ],
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=(root / "monitor.log").open("a"),
        stderr=subprocess.STDOUT,
    )
    atomic(root / "monitor.json", {**identity(psutil.Process(monitor.pid)), "time": time.time()})
    return handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("install", "wait", "continue"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "install":
        print(json.dumps(install(root)))
    elif args.action == "wait":
        wait_for_fork(root)
    else:
        if json.loads((root / "handoff.json").read_text())["state"] != "ready":
            raise RuntimeError("No successful fork8 handoff; restore occupancy")
        run_campaign(root)


if __name__ == "__main__":
    main()
