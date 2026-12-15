# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Yield the evaluation lease after one complete checkpoint; retain resumable rows."""

import argparse
import json
import time
from pathlib import Path

from gpu_guard import lock, read
from gpu_guard.scheduler import hq, job_status, wait_job
from gpu_guard.status import status as guardian_status

from ..reuse_budget.reuse_compare import atomic
from ..reuse_budget.reuse_handoff import campaign_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    with lock(args.root / "training-handoff.lock", wait=False):
        tasks = json.loads((args.root / "request.json").read_text())["tasks"]
        deadline = time.monotonic() + 168 * 3600
        while time.monotonic() < deadline:
            receipt = campaign_receipt(args.root)
            if str(receipt["job_id"]) != args.job:
                raise RuntimeError("Job identity changed; reconcile the saved evaluation receipt")
            guardian_status(args.state)
            job = job_status(args.job)
            if job["state"] not in {"running", "queued"}:
                return
            complete = [
                t["label"] for t in tasks if (Path(read(Path(t["config"]))["output"]) / "complete.json").exists()
            ]
            if complete and job["state"] == "running":
                hq("job", "cancel", args.job)
                wait_job(args.job)
                atomic(
                    args.root / "training-handoff.json",
                    dict(
                        completed=complete,
                        job=args.job,
                        time=time.time(),
                        action="Cancel owned resumable evaluation; queued training leases run next",
                    ),
                )
                return
            time.sleep(30)
        atomic(args.root / "training-handoff-timeout.json", dict(time=time.time()))


if __name__ == "__main__":
    main()
