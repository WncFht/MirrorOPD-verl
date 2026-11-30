# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One terminal inspection hook for explicitly owned GPU experiments, silent in queue."""

import argparse
import os
import subprocess
import time
from pathlib import Path

from gpu_guard import lock, read, write

from examples.mirroropd.benchmarks.gpu_scheduling.studies.training_handoff import inspect_job


def watch(root, receipts, thread, seconds):
    with lock(root / "observer.lock", wait=False):
        if (root / "delivered.json").exists():
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            statuses, terminal = {}, True
            try:
                for receipt in receipts:
                    status, reclaimed = inspect_job(read(receipt))
                    statuses[str(receipt)] = status
                    terminal &= reclaimed
                write(root / "inspection-latest.json", dict(time=time.time(), jobs=statuses, terminal=terminal))
                if terminal:
                    message = (
                        f"[User-authorized GPU experiment completion inspection] root={root}. "
                        f"Receipts: {', '.join(map(str, receipts))}. "
                        "Inspect the saved workload configurations, results and guardian reclaim receipts. "
                        "Diagnose owned failures and report actual completed work; preserve results and "
                        "unrelated jobs. This is a once-only terminal hook; do not restart it."
                    )
                    command = ["codex", "queue", "--thread", thread, "--message", message, "--resume"]
                    if os.environ.get("CODEX_QUEUE_REMOTE"):
                        command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
                    if "warning" in (result.stdout + result.stderr).lower():
                        raise RuntimeError(result.stdout + result.stderr)
                    write(root / "delivered.json", dict(time=time.time(), receipts=list(map(str, receipts))))
                    return
            except Exception as error:
                write(root / "error.json", dict(time=time.time(), error=repr(error)))
            time.sleep(20)
        write(root / "expired.json", dict(time=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"))
    parser.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    if not args.thread:
        parser.error("An explicit thread or CODEX_THREAD_ID is required")
    watch(args.root.resolve(), [p.resolve() for p in args.receipt], args.thread, args.seconds)


if __name__ == "__main__":
    main()
