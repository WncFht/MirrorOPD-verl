# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Commit teacher560, then resume its native state with fresh current-student data."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf

from .reuse_compare import _env, atomic
from .reuse_handoff import identity, matched
from .reuse_monitor import owned_trainers, read
from .reuse_queue_handoff import verify

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.reuse_source_switch"


def install(root):
    root = root.resolve()
    path = root / "teacher-source-switch.json"
    if path.exists():
        raise RuntimeError("Switch already registered; inspect its state")
    live = next(p for p in owned_trainers(root) if p["arm"] == "teacher_rollout")
    trainer = matched(live)
    coordinator = trainer.parent()
    if "reuse_weight_sweep" not in " ".join(coordinator.cmdline()):
        raise RuntimeError("Unexpected trainer supervisor")
    source = root / "teacher_rollout/checkpoints/global_step_140"
    run = root / "teacher_to_current"
    run.mkdir()
    config = OmegaConf.load(root / "teacher_rollout/config.yaml")
    config.rollout_policy.model = {"kind": "current"}
    config.trainer.experiment_name = "math-teacher480-560-current560-640-20261126"
    config.trainer.default_local_dir = str(run / "checkpoints")
    config.trainer.evaluation.output = str(run / "evaluation-256-64")
    config.trainer.resume_from_path = str(source)
    config.ray_kwargs.ray_init._temp_dir = "/tmp/teacher_to_current-20261126"
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
    env.WANDB_DIR = str(run / "tracking")
    OmegaConf.save(config, run / "config.yaml")
    setting = read(root / "teacher_rollout/setting.json")
    setting.update(
        name="teacher_to_current",
        source_checkpoint=str(source),
        rollout_source="current",
        branch_start_update=560,
        additional_updates=80,
        comparison="teacher480-560 then current-student560-640; native optimizer retained",
    )
    atomic(run / "setting.json", setting)
    for name in ("campaign-plan.json", "weight-sweep-plan.json"):
        plan = read(root / name)
        atomic(root / name.replace(".json", "-before-source-switch.json"), plan)
        key = "arms" if name == "campaign-plan.json" else "before_arms"
        index = next(i for i, item in enumerate(plan[key]) if item[0] == "teacher_rollout")
        plan[key].insert(index + 1, ["teacher_to_current", 1])
        if name == "weight-sweep-plan.json":
            plan["queue_order"] = (
                "teacher_rollout until560 -> teacher_to_current until640 -> all18 sweeps -> online -> reuse16"
            )
        atomic(root / name, plan)
    state = {
        "state": "waiting_for_checkpoint560",
        "trainer": live,
        "coordinator": identity(coordinator),
        "switch_update": 560,
        "target_update": 640,
        "requested_at": time.time(),
    }
    atomic(path, state)
    # Freeze only the Python queue supervisor; its trainer and Ray workers keep running.
    # A fresh supervisor will read the newly published queue after legacy cleanup.
    coordinator.suspend()
    with (root / "teacher-source-switch.log").open("a") as log:
        watcher = subprocess.Popen(
            [sys.executable, "-m", MODULE, "--root", str(root), "watch"],
            env=_env(root),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state["watcher"] = identity(psutil.Process(watcher.pid))
    atomic(path, state)
    return state


def watch(root):
    path = root / "teacher-source-switch.json"
    state = read(path)
    coordinator = matched(state["coordinator"])
    try:
        while True:
            if matched(state["trainer"]) is None:
                raise RuntimeError("Teacher trainer exited before checkpoint560")
            source = root / "teacher_rollout/checkpoints/global_step_140"
            marker = source.parent / "latest_checkpointed_iteration.txt"
            committed = marker.exists() and marker.read_text().strip() == "140"
            if committed and read(source / "trainer_state.json").get("actor_optimizer_step") == 560:
                verify(root, "teacher_rollout", 560)
                break
            time.sleep(1)
        # Stop only our reservation's supervisor. Its existing guardian wrapper
        # cleans the owned trainer/Ray tree and restores occupancy before handoff.
        atomic(
            root / "teacher_rollout/training-completed.json",
            {
                "updates": 560,
                "time": time.time(),
                "reason": "user-requested source switch",
                "continued_by": "teacher_to_current",
            },
        )
        config_path = root / "teacher_rollout/config.yaml"
        config = OmegaConf.load(config_path)
        OmegaConf.save(config, config_path.with_name("config-before-source-switch.yaml"))
        config.trainer.total_training_steps = 560
        config.trainer.update_budget.total = 560
        config.trainer.update_budget.eval_every = 560
        OmegaConf.save(config, config_path)
        setting = read(root / "teacher_rollout/setting.json")
        setting.update(updates=560, additional_updates=80, continued_by="teacher_to_current")
        atomic(root / "teacher_rollout/setting.json", setting)
        state.update(state="checkpoint560_verified", committed_at=time.time())
        atomic(path, state)
        coordinator.kill()
        command = [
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
            "examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep",
            "--root",
            str(root),
            "run",
        ]
        child = subprocess.Popen(command, env=_env(root), start_new_session=True)
        state.update(state="continuation_queued", successor=identity(psutil.Process(child.pid)))
        atomic(path, state)
        thread = os.environ.get("CODEX_THREAD_ID")
        if thread:
            subprocess.run(
                [
                    "codex",
                    "queue",
                    "--thread",
                    thread,
                    "--message",
                    f"[User-requested source switch] Inspect {root}/teacher-source-switch.json. "
                    "Teacher checkpoint560 verified; current-student continuation560-640 queued with native optimizer. "
                    "Verify handoff, source identity, fresh64/reuse1/no IS or normalization, "
                    "complete heldout and guardian; repair our failures.",
                    "--resume",
                ],
                check=True,
                timeout=60,
            )
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), time=time.time())
        atomic(path, state)
        if coordinator is not None and coordinator.is_running():
            coordinator.kill()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("install", "watch"))
    args = parser.parse_args()
    if args.action == "install":
        print(install(args.root))
    else:
        watch(args.root.resolve())


if __name__ == "__main__":
    main()
