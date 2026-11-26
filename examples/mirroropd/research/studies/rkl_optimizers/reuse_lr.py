# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare a native-AdamW LR fork and insert it at a live study arm boundary."""

import argparse
import fcntl
import json
import math
import os
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import PerInnerReadout, _phase, atomic
from .reuse_forks import checkpoint_view
from .reuse_queue_handoff import verify

ARM = "reuse16_lr5x"
ORIGIN = 640
TARGET = 960
LR = 5e-6


class LRReadout(PerInnerReadout):
    """Keep local branch coordinates and require the requested reuse budget."""

    def validate(self, trainer, **kwargs):
        if trainer.reuse_controller.current != 16 or trainer.update_budget.total != TARGET:
            raise ValueError("LR fork requires reuse16 and target960")
        if trainer.config.actor_rollout_ref.actor.optim.lr != LR:
            raise ValueError("LR fork config must use5e-6")
        return super().validate(trainer, **kwargs)

    def on_optimizer_update(self, trainer):
        metrics = super().on_optimizer_update(trainer)
        metrics["step/branch_update"] = trainer.actor_optimizer_step - ORIGIN
        metrics["step/branch_outer"] = (trainer.actor_optimizer_step - ORIGIN - 1) // 16 + 1
        return metrics


def change_lr(optimizer, extra, lr):
    """Change only optimizer/scheduler LR fields, retaining moments and progress."""
    scheduler = extra["lr_scheduler"]
    if scheduler["base_lrs"] != [1e-6] or scheduler["_last_lr"] != [1e-6]:
        raise ValueError("Expected a constant1e-6 source scheduler")
    if any(group["lr"] != 1e-6 for group in optimizer["param_groups"]):
        raise ValueError("Expected source AdamW LR1e-6")
    for group in optimizer["param_groups"]:
        group["lr"] = lr
        group["initial_lr"] = lr
    scheduler["base_lrs"] = [lr] * len(scheduler["base_lrs"])
    scheduler["_last_lr"] = [lr] * len(scheduler["_last_lr"])


def prepare(root):
    import torch

    root = Path(root).resolve()
    run = root / ARM
    if run.exists():
        raise RuntimeError("LR fork already exists; inspect its config and queue state")
    source = root / "fork8/checkpoints/global_step_80"
    verify(root, "fork8", ORIGIN)
    config = OmegaConf.load(root / "reuse16/config.yaml")
    config.actor_rollout_ref.actor.optim.lr = LR
    config.actor_rollout_ref.actor.optim.lr_warmup_steps = 0
    config.actor_rollout_ref.actor.optim.lr_warmup_steps_ratio = 0.0
    config.actor_rollout_ref.actor.optim.lr_scheduler_type = "constant"
    config.actor_rollout_ref.actor.ppo_epochs = 16
    config.rollout_policy.model = {"kind": "current"}
    config.trainer.total_training_steps = TARGET
    config.trainer.update_budget = {"total": TARGET, "eval_every": TARGET, "save_every": 160}
    config.trainer.experiment_name = "math-reuse16-lr5x-from640-plus320-20261126"
    config.trainer.default_local_dir = str(run / "checkpoints")
    config.trainer.evaluation.output = str(run / "evaluation-256-64")
    config.trainer.evaluation._target_ = f"{__package__}.reuse_lr.LRReadout"
    config.ray_kwargs.ray_init._temp_dir = "/tmp/reuse16-lr5x-from640-20261126"
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
    env.WANDB_DIR = str(run / "tracking")
    view = root / "shared/lr-checkpoints" / ARM / source.name
    checkpoint_view(source, view, config, ORIGIN)
    # Break hardlinks before changing LR. Model tensors, moments and RNG stay native.
    for rank in range(8):
        actor = view / "actor"
        optim_path = actor / f"optim_world_size_8_rank_{rank}.pt"
        extra_path = actor / f"extra_state_world_size_8_rank_{rank}.pt"
        optimizer = torch.load(optim_path, map_location="cpu", weights_only=False)
        extra = torch.load(extra_path, map_location="cpu", weights_only=False)
        change_lr(optimizer, extra, LR)
        for path, payload in ((optim_path, optimizer), (extra_path, extra)):
            temporary = path.with_suffix(".preparing")
            torch.save(payload, temporary)
            temporary.replace(path)
        del optimizer, extra
    atomic(view / "lr-override.json", {"source_lr": 1e-6, "target_lr": LR, "ranks": 8})
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(view)
    run.mkdir()
    OmegaConf.save(config, run / "config.yaml")
    atomic(
        run / "setting.json",
        {
            "name": ARM,
            "reuse": 16,
            "branch_start_update": ORIGIN,
            "updates": TARGET,
            "additional_updates": 320,
            "additional_outers": 20,
            "source_checkpoint": str(source),
            "source_arm": "fork8",
            "lr": LR,
            "source_lr": 1e-6,
            "optimizer": "native AdamW moments/step/RNG/sampler; only LR fields overridden",
            "rollout_source": "current; fresh64 each outer, reused16",
            "heldout": "fixed initial256+teacher64; every applied update, including branch inner0",
            "comparison": "exploratory single LR branch; no new control; not historical reuse16 continuation",
            "weighting": "none; no IS or batch normalization",
        },
    )
    return run


def initialize(root):
    """Validate the prepared fork; never let generic fork initialization replace it."""
    root = Path(root)
    config = OmegaConf.load(root / ARM / "config.yaml")
    view = Path(config.trainer.resume_from_path)
    if not (view / "lr-override.json").is_file():
        raise RuntimeError("LR fork checkpoint was not prepared")
    if config.trainer.update_budget.total != TARGET or config.actor_rollout_ref.actor.optim.lr != LR:
        raise RuntimeError("LR fork config differs from prepared settings")


def verify_readouts(root):
    rows = {}
    for line in (Path(root) / ARM / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        rows.setdefault(record["step"], {}).update(record["data"])
    for step in range(ORIGIN, TARGET + 1):
        data = rows.get(step, {})
        for bank, count in (("public_initial", 256), ("public_teacher", 64)):
            stem = f"eval/rkl_256_64/{bank}/all"
            if data.get(f"{stem}/valid_rows") != count or data.get(f"{stem}/invalid_rows") != 0:
                raise RuntimeError(f"Incomplete LR fork heldout at {step}/{bank}")
        if step > ORIGIN:
            if data.get("optim/actor/update_applied") != 1 or data.get("optim/actor/lr") != LR:
                raise RuntimeError(f"LR fork applied progress or actual LR differs at {step}")
            for key in ("distill/teacher_rkl", "optim/actor/grad_norm_preclip"):
                if not math.isfinite(data.get(key, float("nan"))):
                    raise RuntimeError(f"Nonfinite LR fork metric at {step}/{key}")


def enqueue(root):
    from .reuse_handoff import matched
    from .reuse_monitor import owned_trainers

    root = Path(root).resolve()
    path = root / "lr-priority.json"
    if path.exists():
        raise RuntimeError("Priority already registered")
    live = owned_trainers(root)
    if len(live) != 1:
        raise RuntimeError("Require exactly one owned active trainer")
    trainer = matched(live[0])
    parent = trainer.parent()
    if "reuse_weight_sweep" not in " ".join(parent.cmdline()):
        raise RuntimeError("Unexpected active study supervisor")
    plan = json.loads((root / "weight-sweep-plan.json").read_text())
    sequence = plan.get("before_arms", []) + plan["arms"]
    position = next(i for i, (arm, _) in enumerate(sequence) if arm == live[0]["arm"])
    before = next(arm for arm, _ in sequence[position + 1 :] if not (root / arm / "training-completed.json").exists())
    initialize(root)
    # Publish the arm only after its config and complete resume payload are ready.
    campaign_path = root / "campaign-plan.json"
    campaign = json.loads(campaign_path.read_text())
    at = next(i for i, (arm, _) in enumerate(campaign["arms"]) if arm == live[0]["arm"])
    campaign["arms"].insert(at + 1, [ARM, 16])
    atomic(campaign_path, campaign)
    atomic(
        path,
        {
            "state": "queued",
            "arm": ARM,
            "after_arm": live[0]["arm"],
            "before_arm": before,
            "requested_at": time.time(),
            "supervisor": {"pid": parent.pid, "created": parent.create_time()},
            "note": "next trainer entry executes priority inside existing reservation before its own arm",
        },
    )
    plan["priority_arms"] = [[ARM, 16]]
    plan["queue_order"] = f"{live[0]['arm']} -> {ARM} (20 outer) -> remaining sweeps -> reuse16"
    atomic(root / "weight-sweep-plan.json", plan)
    return json.loads(path.read_text())


def run_pending(root, requested_arm):
    """The live supervisor keeps its lease; its next child runs priority first."""
    root = Path(root).resolve()
    path = root / "lr-priority.json"
    if not path.exists() or requested_arm == ARM:
        return
    with (root / "lr-priority.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text())
        if state["state"] == "complete":
            return
        if state["state"] != "queued" or requested_arm != state["before_arm"]:
            raise RuntimeError("Priority must run before the registered next arm; inspect handoff state")
        if not (root / state["after_arm"] / "training-completed.json").is_file():
            raise RuntimeError("Preceding arm has not committed")
        # A direct manual invocation must not execute alongside the existing trainer.
        import psutil
        import setproctitle

        parent = psutil.Process().parent()
        if parent.pid != state["supervisor"]["pid"] or parent.create_time() != state["supervisor"]["created"]:
            raise RuntimeError("Priority entry must be a child of the registered reservation supervisor")
        original_title = setproctitle.getproctitle()
        try:
            # This process waits for the priority trainer; monitors must not count
            # its deferred --arm as a second active trainer.
            setproctitle.setproctitle(f"mirroropd-priority-entry {root} deferred={requested_arm}")
            state.update(state="training", started_at=time.time(), entry_pid=os.getpid())
            atomic(path, state)
            atomic(root / "weight-sweep-status.json", {"state": "training", "arm": ARM, "time": time.time()})
            _phase(root, "train", arm=ARM)
            verify(root, ARM, TARGET)
            verify_readouts(root)
            state.update(state="complete", completed_at=time.time())
            atomic(path, state)
            atomic(
                root / "weight-sweep-status.json",
                {"state": "training", "arm": requested_arm, "time": time.time()},
            )
        except BaseException as exc:
            state.update(state="failed", error=repr(exc), time=time.time())
            atomic(path, state)
            raise
        finally:
            setproctitle.setproctitle(original_title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "enqueue", "resume-queue"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "resume-queue":
        resume_queue(args.root)
    else:
        print(prepare(args.root) if args.action == "prepare" else enqueue(args.root))


def resume_queue(root):
    """One finite resource wait after a user stop; never terminate external owners."""
    import sys

    from gpu_queue import checked_status, default_state

    from .reuse_weight_sweep import launch

    root = Path(root).resolve()
    path = root / "queue-resumption.json"
    state = {"state": "waiting_for_available_gpus", "started_at": time.time(), "pid": os.getpid()}
    atomic(path, state)
    deadline = time.monotonic() + 86400
    try:
        while time.monotonic() < deadline:
            try:
                checked_status(default_state())
                break
            except RuntimeError:
                pass
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
            gpus = [tuple(int(v.strip()) for v in line.split(",")) for line in result.stdout.splitlines()]
            if len(gpus) == 8 and all(memory < 256 and utilization == 0 for _, memory, utilization in gpus):
                result = subprocess.run(
                    [sys.executable, "-m", "gpu_queue", "start", "--gpus", "0,1,2,3,4,5,6,7"], check=False
                )
                if result.returncode == 0:
                    break
            time.sleep(15)
        else:
            raise TimeoutError("GPU availability wait exceeded24 hours; no external jobs were stopped")
        owner = launch(root)
        state.update(state="submitted", submitted_at=time.time(), owner=owner)
        atomic(path, state)
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), time=time.time())
        atomic(path, state)
        raise


if __name__ == "__main__":
    main()
