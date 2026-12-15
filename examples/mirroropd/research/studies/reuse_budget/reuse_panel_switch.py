# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Move the live campaign to compact evaluation at a committed checkpoint."""

import argparse
import json
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf

from .reuse_compare import ARMS, atomic, launch
from .reuse_monitor import notify
from .reuse_panel import prepare, reproject

PROJECT = "MirrorOPD-reuse-compare-20261124"


def configure(root):
    panel = prepare(root)
    for name, _ in ARMS:
        path = root / name / "config.yaml"
        backup = path.with_name("config-full-panel.yaml")
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        config = OmegaConf.load(path)
        config.trainer.project_name = PROJECT
        config.trainer.evaluation.compact_panel = str(root / "shared/heldout-256-64.json")
        config.trainer.evaluation.output = str(root / name / "evaluation-256-64")
        if name == "reuse8":
            config.trainer.resume_mode = "auto"
        OmegaConf.save(config, path)
        setting = root / name / "setting.json"
        original = json.loads(setting.read_text())
        original["heldout_compact"] = {k: v for k, v in panel.items() if k not in {"banks", "baseline"}}
        original["heldout_compact"]["selection"] = str(root / "shared/heldout-256-64.json")
        original["swanlab_project"] = PROJECT
        atomic(setting, original)
    return panel


def committed(root, update):
    checkpoint_root = root / "reuse8/checkpoints"
    marker = checkpoint_root / "latest_checkpointed_iteration.txt"
    if not marker.exists():
        return None
    folder = checkpoint_root / f"global_step_{int(marker.read_text().strip())}"
    progress = folder / "trainer_state.json"
    if not progress.exists():
        return None
    state = json.loads(progress.read_text())
    if state["actor_optimizer_step"] != update:
        raise RuntimeError(f"Unexpected checkpoint optimizer progress: {state}")
    for kind in ("model", "optim", "extra_state"):
        if len(list((folder / "actor").glob(f"{kind}_world_size*"))) != 8:
            return None
    if not (folder / "data.pt").exists():
        raise RuntimeError("Committed checkpoint has no dataloader state")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--update", type=int, default=160)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.update % 160:
        parser.error("Switch must use a normal 160-update checkpoint boundary")
    panel = configure(root)
    owner = json.loads((root / "launch.json").read_text())
    process = psutil.Process(owner["pid"])
    if process.create_time() != owner["created"]:
        raise RuntimeError("Campaign supervisor identity changed")
    atomic(root / "panel-switch.json", {"state": "waiting_for_checkpoint", "update": args.update, "project": PROJECT})
    while True:
        folder = committed(root, args.update)
        if folder:
            break
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            raise RuntimeError("Campaign exited before the switch checkpoint; guardian retains all GPUs")
        time.sleep(0.5)
    atomic(root / "panel-switch.json", {"state": "checkpoint_committed", "checkpoint": str(folder)})
    from gpu_guard.scheduler import hq, job_status, wait_job

    from .reuse_handoff import campaign_receipt

    receipt = campaign_receipt(root)
    if not receipt:
        raise RuntimeError("No queue job receipt; this switch requires a HyperQueue-managed campaign")
    if not any(str(root) in task["command"] for task in receipt["tasks"]):
        raise RuntimeError("Refuse to cancel an unrelated queue job")
    hq("job", "cancel", receipt["job_id"])
    wait_job(receipt["job_id"])
    result = job_status(receipt["job_id"])
    if not result.get("occupancy_restored"):
        raise RuntimeError("Guardian did not restore its GPU allocation")
    # No new training is allowed until both the checkpoint and cleanup are committed.
    reproject(root, panel)
    deadline = time.monotonic() + 30
    while process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
        if time.monotonic() >= deadline:
            raise RuntimeError("Old supervisor did not exit")
        time.sleep(0.5)
    atomic(root / "panel-switch.json", {"state": "relaunching", "checkpoint": str(folder), "project": PROJECT})
    launch(root)
    atomic(
        root / "panel-switch.json",
        {"state": "launched", "checkpoint": str(folder), "resume_update": args.update, "project": PROJECT},
    )
    notify(
        root,
        "panel_switch",
        None,
        None,
        context=(" Compact 256/64 panel and new SwanLab project launched from update160; verify startup and coverage."),
    )


if __name__ == "__main__":
    main()
