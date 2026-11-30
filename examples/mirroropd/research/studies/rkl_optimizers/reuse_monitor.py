# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Conditional 20-minute notifications, silent while no owned trainer is alive."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
from gpu_guard import lock, scope, write
from gpu_guard.inspection import decision
from gpu_guard.service import state_root

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare"


def owned_trainers(root):
    result = []
    for process in psutil.process_iter(["pid", "cmdline", "create_time", "status"]):
        try:
            args = process.info["cmdline"] or []
            if (
                MODULE in args
                and str(Path(root).resolve()) in args
                and "train" in args
                and "--arm" in args
                and args.index("--arm") + 1 < len(args)
                and process.uids().real == os.getuid()
                and process.info["status"] != psutil.STATUS_ZOMBIE
            ):
                result.append(
                    {"pid": process.pid, "created": process.info["create_time"], "arm": args[args.index("--arm") + 1]}
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def atomic(path, data):
    write(path, data)


def notify(root, reason, active, previous, *, remote=None, context=""):
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread:
        raise RuntimeError("Missing Codex thread; cannot deliver inspection hook")
    message = (
        "[Conditional 20-minute training inspection, explicitly requested by user] "
        f"Inspect {root}; execution_host={socket.gethostname()}; reason={reason}; live={active}; previous={previous}. "
        "Only selected/delegated sweep arms belong to the sweep queue; exclude unrelated campaign arms from ETA. "
        "Recheck owned trainer processes and GPU state first. If our experiment is no longer running, "
        "do not restart periodic hooks or unrelated jobs. "
        f"Read monitor/{socket.gethostname()}/inspection-latest.json/progress_summary, "
        "campaign-plan.json and weight-sweep-plan.json. Prioritize a concise per-outer comparison table: "
        "both-bank heldout RKL; signed RKL reduction relative to the fixed initial readout and separately "
        "relative to THIS outer inner0 (label both references explicitly); generated rollout tokens per outer; "
        "mean generated response length; mean retained training-prefix length and retained-token fraction; "
        "outer wall time, rollout wall time and update_actor wall time. Update time may include heldout scoring: "
        "state that accounting and report evaluation time separately without double counting. "
        "Compare these same quantities with completed relevant experiments (JustRL B128/full and selected budgets), "
        "aligning model pair, fixed heldout, optimizer update and outer index; use only observed matching points. "
        "Distinguish generated length from retained length: full generation followed by training-prefix selection "
        "does not save already-spent rollout time. Use completed outers for timing; label partial outers. "
        "Keep process/GPU utilization/memory/ownership, actual applied updates, heldout initial256+teacher64 coverage, "
        "finiteness, checkpoints, SwanLab link and active/selected-queue ETA as brief secondary information. "
        "Include queued selected arms and startup overhead in ETA, and state cross-pair estimation limitations. "
        "Only expand ESS, weight moments, gradients or rebound details when relevant or anomalous; "
        "missing metrics are not recorded, never substitute coverage for ESS or invent timings. "
        "On failure diagnose our experiment and verify legacy gpu_occupy_old.sh guardian promptly "
        "reclaimed all8 GPUs, recording time to reclaim; if unrelated jobs own GPUs do not stop them. "
        "Exit checks are one-time failure/completion checks; stay silent in the queue. "
        "Monitor policy is controlled by reuse_monitor.py, not the obsolete reuse_compare watch."
    )
    message += context
    command = ["codex", "queue", "--thread", thread]
    if remote:
        command += ["--remote", remote]
    result = subprocess.run(
        [*command, "--message", message, "--resume"], check=True, timeout=60, capture_output=True, text=True
    )
    if "warning" in (result.stdout + result.stderr).lower():
        raise RuntimeError(result.stdout + result.stderr)


def tick(root, directory, saved, *, now, interval=1200, exit_grace=120, remote=None):
    """One persisted inspection transition; failed delivery remains due for retry."""
    current_scope = scope()
    if saved.get("scope") != current_scope:
        saved = {}
    last_hook = saved.get("last_hook", now)
    previous, ended_at = saved.get("previous"), saved.get("ended_at")
    live = owned_trainers(root)
    active = live[0] if live else None
    if active:
        if previous is None:
            last_hook = now
        previous, ended_at = active, None
    elif previous and ended_at is None:
        ended_at = now
    occupancy = read(state_root() / "status.json")
    record = {
        "time": now,
        "scope": current_scope,
        "active": active,
        "occupancy": occupancy,
        "interval": interval,
    }
    action = decision(active, previous, now, last_hook, ended_at, interval=interval, exit_grace=exit_grace)
    if action:
        try:
            command = [sys.executable, "-m", MODULE, "--root", str(root), "inspect"]
            sweep = read(root / "weight-sweep-plan.json")
            if sweep and sweep.get("kind") != "prefix_budget_longrun":
                command.append("--sweep-only")
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=90,
                check=True,
            )
            atomic(directory / "inspection-latest.json", json.loads(result.stdout))
            notify(root, action, active, previous, remote=remote)
            last_hook = now
            record["hook_sent"] = action
            if action == "exit_check":
                previous, ended_at = None, None
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            record["error"] = repr(exc)
    record.update(last_hook=last_hook, previous=previous, ended_at=ended_at)
    atomic(directory / "state.json", record)
    return record


def monitor(root, *, directory=None, interval=1200, exit_grace=120, remote=None, job=None):
    """One monitor per host and experiment, across process restarts."""
    root = Path(root).resolve()
    directory = Path(directory) if directory else root / "monitor" / socket.gethostname()
    directory.mkdir(parents=True, exist_ok=True)
    # A state override must not bypass the host/run singleton.
    with lock(root / "monitor" / socket.gethostname() / "monitor.lock", wait=False):
        saved = read(directory / "state.json")
        while True:
            saved = tick(
                root, directory, saved, now=time.time(), interval=interval, exit_grace=exit_grace, remote=remote
            )
            if job is not None:
                from gpu_guard.scheduler import job_status

                status = job_status(job)
                if status["state"] not in {"running", "queued", "waiting"} and not saved.get("previous"):
                    return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--interval", type=float, default=1200)
    parser.add_argument("--exit-grace", type=float, default=120)
    parser.add_argument("--remote", default=os.environ.get("CODEX_QUEUE_REMOTE"))
    parser.add_argument("--job", type=int, help="Exit after this owned HQ job and its final exit inspection")
    args = parser.parse_args()
    if args.interval <= 0 or args.exit_grace < 0:
        parser.error("interval must be positive and exit-grace nonnegative")
    monitor(
        args.root,
        directory=args.state_dir,
        interval=args.interval,
        exit_grace=args.exit_grace,
        remote=args.remote,
        job=args.job,
    )


if __name__ == "__main__":
    main()
