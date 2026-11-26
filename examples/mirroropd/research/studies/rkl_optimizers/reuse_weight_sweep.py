# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare raw-weight OPD sweeps: two native checkpoints, 32 updates per arm."""

import argparse
import hashlib
import json
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import ROOT, PerInnerReadout, _env, _phase, atomic, run_campaign
from .reuse_long import initialize

VARIANTS = (
    *((f"power{int(a * 100)}", "power_prefix", {"prefix_power": a}) for a in (0.25, 0.5, 0.75)),
    *(
        (f"vespoprefix{c}{d}", "vespo_prefix", {"prefix_gamma_shape": c, "prefix_gamma_rate": d})
        for c, d in ((2, 3), (3, 2), (2, 1))
    ),
)


RATIONAL_VARIANTS = tuple(
    (f"rational{label}", "rational_prefix", {"prefix_rational_lambda": strength})
    for label, strength in (("third", 1 / 3), ("1", 1.0), ("3", 3.0))
)


class SweepReadout(PerInnerReadout):
    """Validate one common64 rollout and exactly 32 optimizer updates."""

    def validate(self, trainer, **kwargs):
        if len(trainer.train_dataset) != 64 or trainer.reuse_controller.current != 32:
            raise ValueError("Sweep requires common64 prompts and fixed reuse32")
        return super().validate(trainer, **kwargs)

    def on_optimizer_update(self, trainer):
        if not hasattr(self, "rollout_step"):
            self.rollout_step = trainer.global_steps
        if trainer.global_steps != self.rollout_step:
            raise ValueError("Sweep must not refresh the training rollout")
        metrics = super().on_optimizer_update(trainer)
        setting = json.loads((Path(trainer.config.trainer.default_local_dir).parent / "setting.json").read_text())
        inner = trainer.actor_optimizer_step - setting["branch_start_update"]
        if not 1 <= inner <= 32:
            raise ValueError("Sweep requires exactly32 updates")
        metrics.update({"step/inner": inner, "step/branch_update": inner})
        return metrics


def prepare(root, *, variants=VARIANTS, append=False):
    root = Path(root).resolve()
    previous = json.loads((root / "weight-sweep-plan.json").read_text()) if append else None
    if append:
        status_path = root / "weight-sweep-status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get("state") not in ("queued", None):
            raise RuntimeError("Append settings only before the sweep loads its arm list")
    names = [f"sweep{origin}_{label}" for origin in (0, 160) for label, _, _ in variants]
    if any((root / name).exists() for name in names):
        raise ValueError("Refuse to overwrite an existing sweep")
    arms = []
    for origin in (0, 160):
        baseline = root / f"long{origin}"
        for label, mode, parameters in variants:
            name = f"sweep{origin}_{label}"
            run = root / name
            run.mkdir()
            config = OmegaConf.load(baseline / "config.yaml")
            setting = json.loads((baseline / "setting.json").read_text())
            full = config.distillation.distillation_loss.full_vocab
            full.prefix_weighting = mode
            for key, value in parameters.items():
                full[key] = value
            total = origin + 32
            config.trainer.total_training_steps = total
            config.trainer.update_budget = {"total": total, "eval_every": total, "save_every": total}
            config.actor_rollout_ref.actor.ppo_epochs = 32
            config.trainer.experiment_name = f"math-{name}-reuse32-20261126"
            config.trainer.default_local_dir = str(run / "checkpoints")
            config.trainer.evaluation.output = str(run / "evaluation-256-64")
            config.trainer.evaluation._target_ = f"{__package__}.reuse_weight_sweep.SweepReadout"
            config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
            config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
            config.ray_kwargs.ray_init._temp_dir = f"/tmp/{name}-20261126"
            setting.update(
                name=name,
                reuse=32,
                updates=total,
                additional_updates=32,
                weighting={"mode": mode, "parameters": parameters, "normalization": "none", "clipping": "none"},
                heldout="initial256+teacher64; inner0..32",
                baseline_note="existing long/exact/geometric runs provide inner0..32; no duplicate baseline training",
                rollout_comparison="same common64 prompts and seed; fresh rollout per arm, not guaranteed identical",
            )
            OmegaConf.save(config, run / "config.yaml")
            atomic(run / "setting.json", setting)
            initialize(root, name)
            arms.append([name, 32])
    plan = {
        "status": "prepared_not_launched",
        "arms": arms,
        "count": len(arms),
        "total_updates": 32 * len(arms),
        "normalization": "none",
        "periodic_hooks": "disabled_by_user",
        "excluded": {
            "geometric_sequence": "implemented, no training per user preference",
            "vespo_sequence": "implemented, no training per user preference",
            "baselines": "use existing unweighted, exact and geometric trajectories through inner32",
            "pearson_prefix": "reference only; intrinsic normalization excluded from raw comparison",
            "conditional_budget": "reference only; production full behavior-vocab divergence is not wired",
        },
        "selection": (
            "compare initial-bank endpoint and minimum, rebound, both banks, ESS and gradient scale; exploratory"
        ),
    }
    if previous is not None:
        atomic(root / "weight-sweep-plan-before-rational.json", previous)
        plan["arms"] = previous["arms"] + arms
        plan["count"] = len(plan["arms"])
        plan["total_updates"] = 32 * plan["count"]
        plan["rational"] = {
            "lambda": [1 / 3, 1.0, 3.0],
            "local_strength": [0.75, 0.5, 0.25],
            "calibration": "h(1)=1 only; no batch mean or fitted multiplier",
            "matched_power": "compare lambda 1/3,1,3 against alpha .75,.5,.25 respectively",
        }
    atomic(root / "weight-sweep-plan.json", plan)
    return plan


def sweep_arms(plan):
    """Resolve explicit delegation without relying on a magic campaign length."""
    declared = plan.get("before_arms", []) + plan["arms"]
    names = [name for name, _ in declared]
    if len(names) != len(set(names)) or any(
        not isinstance(name, str)
        or Path(name).name != name
        or name in (".", "..")
        or not isinstance(reuse, int)
        or isinstance(reuse, bool)
        or reuse <= 0
        for name, reuse in declared
    ):
        raise ValueError("Arms must have unique directory names and positive integer reuse")
    selected = plan.get("selected_arms")
    if selected is None and not plan.get("continue_campaign"):
        selected = plan.get("delegation", {}).get("remaining_arms")
    if selected is None:
        return declared
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(names):
        raise ValueError("Selected arms must be a nonempty unique subset of the plan")
    reuse_by_name = dict(declared)
    return [(name, reuse_by_name[name]) for name in selected]


@contextmanager
def writer_lock(root):
    """An atomic shared-directory lease prevents concurrent cross-host writers.

    A crashed writer leaves evidence and fails closed. Remove its lease only
    after verifying the recorded job and process on the execution host.
    """
    import os

    lease = Path(root) / ".weight-sweep-writer"
    try:
        lease.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Sweep output already leased; inspect {lease / 'owner.json'}") from exc
    try:
        atomic(
            lease / "owner.json",
            {
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "job_id": os.environ.get("GPU_QUEUE_JOB_ID"),
                "time": time.time(),
            },
        )
        yield
    finally:
        (lease / "owner.json").unlink(missing_ok=True)
        lease.rmdir()


def run(root):
    """Execute selected arms only inside a host-local eight-GPU queue lease."""
    import os

    if not os.environ.get("GPU_QUEUE_JOB_ID"):
        raise RuntimeError("Weight sweep must be submitted through gpu_queue")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 8 or len(set(visible)) != 8 or any(not v.isdigit() for v in visible):
        raise RuntimeError("Weight sweep requires an explicit eight-GPU reservation")
    root = Path(root).resolve()
    plan = json.loads((root / "weight-sweep-plan.json").read_text())
    arms = sweep_arms(plan)
    state = root / "weight-sweep-status.json"
    with writer_lock(root):
        try:
            if plan.get("continue_campaign"):
                handoff = json.loads((root / "sweep-priority-handoff.json").read_text())
                if handoff.get("state") != "ready":
                    raise RuntimeError("Reuse2 did not commit successfully; keep occupancy instead of starting sweep")
            for arm, _ in arms:
                if (root / arm / "training-completed.json").exists():
                    continue
                atomic(state, {"state": "training", "arm": arm, "time": time.time()})
                _phase(root, "train", arm=arm)
            atomic(state, {"state": "complete", "time": time.time()})
            if plan.get("continue_campaign"):
                run_campaign(root)
        except BaseException as exc:
            atomic(state, {"state": "failed", "error": repr(exc), "time": time.time()})
            raise


def launch(root):
    """Submit one durable, idempotent job; no waiting supervisor or hook process."""
    from gpu_queue import default_state, read, scope, submit

    root = Path(root).resolve()
    plan = json.loads((root / "weight-sweep-plan.json").read_text())
    arms = sweep_arms(plan)
    state = default_state()
    owner_path = root / f"weight-sweep-launch-{socket.gethostname()}.json"
    owner = read(owner_path, {})
    if owner.get("scope") == scope():
        job = read(state / "jobs" / f"{owner['job_id']}.json", {})
        if job.get("state") in {"queued", "running", "restoring"}:
            if owner.get("arms") != arms and owner.get("arms") != [list(a) for a in arms]:
                raise RuntimeError("An active sweep has a different arm selection")
            return owner
    selection = hashlib.sha256(json.dumps(arms).encode()).hexdigest()[:16]
    # A new explicit launch after a terminal job is a deliberate new submission.
    generation = owner.get("job_id", "initial")
    job_id = submit(
        state,
        command=[sys.executable, "-m", __spec__.name, "--root", str(root), "run"],
        gpus=tuple(range(8)),
        cwd=ROOT,
        log=root / "queue-worker.log",
        env=_env(root),
        key=f"weight-sweep:{root}:{selection}:{generation}",
    )
    owner = {"job_id": job_id, "state": str(state), "scope": scope(), "arms": arms, "time": time.time()}
    atomic(owner_path, owner)
    atomic(root / f"queue-job-{socket.gethostname()}.json", {"job_id": job_id, "state": str(state)})
    return owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "action", choices=("prepare", "prepare-rational", "run", "launch"), nargs="?", default="prepare"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.root), indent=2))
    elif args.action == "prepare-rational":
        print(json.dumps(prepare(args.root, variants=RATIONAL_VARIANTS, append=True), indent=2))
    elif args.action == "launch":
        print(json.dumps(launch(args.root)))
    else:
        run(args.root)


if __name__ == "__main__":
    main()
