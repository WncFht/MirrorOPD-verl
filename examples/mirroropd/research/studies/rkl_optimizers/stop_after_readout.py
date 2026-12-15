# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One-time user-requested stop after an already running trainer's exact readout."""

import argparse
import time
from pathlib import Path

from gpu_guard import read, write
from gpu_guard.scheduler import hq, job_status, wait_job
from gpu_guard.service import state_root
from gpu_guard.status import status as guardian_status

from examples.mirroropd.research.studies.reuse_budget.reuse_handoff import campaign_receipt


def run(root, arm, job_id, target):
    state = state_root()
    out = root / "stop-at-update.json"
    write(out, dict(state="watching", target=target, job_id=job_id, pid=__import__("os").getpid()))
    deadline = time.monotonic() + 4 * 3600
    while time.monotonic() < deadline:
        receipt = campaign_receipt(root)
        if str(receipt["job_id"]) != str(job_id):
            raise RuntimeError("Stop request does not match the saved campaign job")
        job = job_status(job_id)
        if job.get("state") != "running":
            write(out, dict(state="exited_before_stop", job_state=job.get("state"), target=target))
            return
        guardian_status(state)
        if not any(r.get("state") == "running" for r in job["executions"]):
            raise RuntimeError("Our trainer is no longer the queue owner")
        manifest = read(root / arm / "evaluation-256-64/events" / f"outer-{target:03d}" / "manifest.json") or {}
        if manifest.get("status") == "complete":
            metrics = manifest["metadata"]["metrics"]
            for bank, n in [("public_initial", 256), ("public_teacher", 64)]:
                if metrics.get(f"eval/rkl_256_64/{bank}/all/valid_rows") != n:
                    raise RuntimeError("Terminal readout coverage incomplete")
            hq("job", "cancel", job_id)
            write(out, dict(state="cancel_requested", target=target, time=time.time(), job_id=job_id))
            wait_job(job_id)
            result = job_status(job_id)
            checkpoints = root / arm / "checkpoints"
            marker = checkpoints / "latest_checkpointed_iteration.txt"
            checkpoint_state = (
                read(checkpoints / f"global_step_{int(marker.read_text())}" / "trainer_state.json")
                if marker.exists()
                else {}
            )
            checkpoint_update = (checkpoint_state or {}).get("actor_optimizer_step")
            evidence = dict(
                state="stopped_at_requested_update",
                target=target,
                time=time.time(),
                job_id=job_id,
                occupancy_restored=result.get("occupancy_restored"),
                reclaim_seconds=result.get("reclaim_seconds"),
                terminal_model_checkpoint=checkpoint_update == target,
                latest_checkpoint_update=checkpoint_update,
                reason="User shortened live run; terminal readout and last scheduled checkpoint retained",
            )
            write(out, evidence)
            write(root / arm / "training-stopped-by-user.json", evidence)
            write(root / "campaign-status.json", dict(state="stopped_by_user", arm=arm, updates=target))
            return
        time.sleep(0.25)
    raise TimeoutError("Finite stop observer expired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.arm, args.job_id, args.target)


if __name__ == "__main__":
    main()
