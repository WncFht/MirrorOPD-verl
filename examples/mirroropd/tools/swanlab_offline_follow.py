# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Incrementally sync explicit offline training runs without changing trainers."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from verl.trainer.evaluation.jsonl import dump


def last_step(path):
    """Ignore a live writer's incomplete final line and retain transport steps."""
    step = 0
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                step = max(step, int(json.loads(line)["step"]))
    return step


def follow(root, arms, *, interval=120):
    from gpu_guard import lock
    from gpu_guard.scheduler import hq, server_dir

    receipt = json.loads((root / "hq-job.json").read_text())
    output = root / "swanlab-sync"
    output.mkdir(exist_ok=True)
    cursor = output / "state.json"
    state = json.loads(cursor.read_text()) if cursor.exists() else {}
    with lock(output / "follow.lock", wait=False):
        while True:
            access = json.loads((server_dir() / "hq-current/access.json").read_text())
            if access["server_uid"] != receipt["server_uid"]:
                raise RuntimeError("Training HQ server identity changed")
            rows = hq("task", "list", receipt["job_id"]).get(str(receipt["job_id"]), [])
            if not rows:
                raise RuntimeError("Training HQ history unavailable")
            terminal = all(row["state"] in {"finished", "failed", "canceled", "aborted"} for row in rows)
            failed = False
            for arm in arms:
                run = root / arm
                logs = sorted((run / "swanlog").glob("run-*"))
                if not logs:
                    continue
                if len(logs) != 1:
                    raise ValueError(f"Ambiguous offline run for {arm}")
                end = last_step(run / "metrics.jsonl")
                previous = state.get(arm, {})
                if previous.get("end_step") == end and not terminal:
                    continue
                run_id = logs[0].name.rsplit("-", 1)[1]
                if previous.get("run_id", run_id) != run_id:
                    raise ValueError("Offline run identity changed")
                command = [
                    sys.executable,
                    "-m",
                    "swanlab",
                    "sync",
                    str(logs[0]),
                    "--id",
                    run_id,
                    "--start-step",
                    str(max(0, previous.get("end_step", 0) - 1)),
                    "--end-step",
                    str(end),
                ]
                with (output / f"{arm}.log").open("a") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
                if result.returncode:
                    failed = True
                    dump(output / "error.json", dict(time=time.time(), arm=arm, returncode=result.returncode))
                    continue  # Keep the previous acknowledged cursor and retry.
                state[arm] = dict(run_id=run_id, end_step=end, time=time.time(), source=str(logs[0]))
                dump(cursor, state)
                print(json.dumps(dict(arm=arm, **state[arm])), flush=True)
            if terminal and not failed:
                if any((root / arm / "swanlog").exists() and arm not in state for arm in arms):
                    raise RuntimeError("Terminal training has unsynchronized SwanLab logs")
                dump(output / "completed.json", dict(time=time.time(), arms=state))
                return
            for _ in range(max(1, int(interval / 30))):
                time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arm", required=True, action="append")
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    if args.interval < 30 or any(Path(arm).name != arm for arm in args.arm):
        parser.error("Require interval >=30 and explicit arm directory names")
    follow(args.root.resolve(), args.arm, interval=args.interval)


if __name__ == "__main__":
    main()
