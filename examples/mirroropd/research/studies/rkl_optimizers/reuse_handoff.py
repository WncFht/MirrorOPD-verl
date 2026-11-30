# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replace only the idle campaign coordinator after fork8 commits its final state."""

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
from gpu_guard.scheduler import job_status, server_dir

from .reuse_compare import ROOT, _env, run_campaign

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.reuse_handoff"


def identity(process):
    return {"pid": process.pid, "created": process.create_time()}


def campaign_receipt(root):
    """Require this run's explicit receipt on the currently selected HQ server."""
    from gpu_guard import read

    receipt = read(root / "hq-job.json")
    if not receipt:
        raise RuntimeError("Native HyperQueue receipt required")
    access = read(server_dir() / "hq-current/access.json")
    if access["server_uid"] != receipt["server_uid"] or server_dir().resolve() != Path(receipt["server_dir"]).resolve():
        raise RuntimeError("Server identity changed; reconcile the saved campaign receipt")
    return receipt


def matched(value):
    """Match recorded trainer/coordinator PID and creation time, including zombies."""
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


def install(root):
    """Wait for the committed checkpoint, cancel the owned job, then queue continuation."""
    from gpu_guard.scheduler import hq, submit_gpu, wait_job

    while True:
        receipt = campaign_receipt(root)
        if (root / "fork8/training-completed.json").exists():
            break
        if job_status(receipt["job_id"])["state"] not in {"queued", "running"}:
            raise RuntimeError("Campaign ended before fork8 committed")
        time.sleep(5)
    verify_final(root)
    hq("job", "cancel", receipt["job_id"])
    wait_job(receipt["job_id"])
    return submit_gpu(
        [sys.executable, "-m", MODULE, "--root", str(root), "continue"],
        output=root / "continuation",
        cwd=ROOT,
        environment=_env(root),
        gpu_count=8,
        cpus=120,
        memory_mib=1048576,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("install", "continue"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "install":
        print(json.dumps(install(root)))
    else:
        verify_final(root)
        run_campaign(root)


if __name__ == "__main__":
    main()
