# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh fixed-source rollouts from a common late student and native optimizer."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import PerInnerReadout, atomic
from .reuse_forks import checkpoint_view
from .reuse_monitor import owned_trainers, read

SOURCES = {"initial_rollout": "initial", "teacher_rollout": "teacher", "teacher_to_current": "current"}
OBSERVATION_TIMES = (0, 300, 600, 1200, 1800)


class SourceReadout(PerInnerReadout):
    """Reject source drift, rollout reuse and changes to the unweighted objective."""

    def validate(self, trainer, **kwargs):
        arm = Path(trainer.config.trainer.default_local_dir).parent.name
        expected = SOURCES[arm]
        self.continuation_origin = 560 if arm == "teacher_to_current" else 480
        if (
            trainer.rollout_policy.mode != "single"
            or trainer.rollout_policy.model.kind != expected
            or trainer.reuse_controller.current != 1
            or trainer.config.distillation.distillation_loss.full_vocab.prefix_weighting != "none"
        ):
            raise ValueError("Fixed-source comparison requires the registered frozen source, reuse1 and no IS")
        return super().validate(trainer, **kwargs)

    def on_optimizer_update(self, trainer):
        previous = getattr(self, "previous_rollout_step", None)
        if previous is not None and trainer.global_steps != previous + 1:
            raise ValueError("Each fixed-source update must use a fresh rollout batch")
        self.previous_rollout_step = trainer.global_steps
        metrics = super().on_optimizer_update(trainer)
        if getattr(self, "continuation_origin", None) == 560:
            metrics["step/branch_update"] = trainer.actor_optimizer_step - 560
        return metrics


def initialize(root, arm):
    """Fork intentionally; normal subsequent resumes retain strict identity checks."""
    from verl.experimental.rollout_policy.identity import bind_policy, save_bindings, verify_resume_bindings
    from verl.experimental.rollout_policy.plan import RolloutPolicyConfig
    from verl.experimental.rollout_policy.validation import validate_policy

    root = Path(root).resolve()
    run = root / arm
    config = OmegaConf.load(run / "config.yaml")
    setting = read(run / "setting.json")
    source = Path(setting["source_checkpoint"])
    view = root / "shared/source-checkpoints" / arm / source.name
    origin = setting.get("branch_start_update", 480)
    checkpoint_view(source, view, config, origin)
    # Bind the new experiment, not a continuation of the parent's rollout policy.
    binding_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    binding_config.trainer.resume_mode = "disable"
    policy = RolloutPolicyConfig.parse(OmegaConf.to_container(config.rollout_policy, resolve=True))
    bindings, state = bind_policy(binding_config, policy)
    provenance = {
        "parent": str(source.resolve()),
        "parent_optimizer_update": origin,
        "rollout_source": SOURCES[arm],
        "new_rollout_state": state,
        "retained": "model, native optimizer, scheduler, RNG, dataloader and applied update count",
        "reason": "explicit user-requested new experiment with a different frozen rollout source",
    }
    record = view / "source-fork.json"
    if record.exists():
        if read(record) != provenance:
            raise ValueError("Existing fixed-source fork has different provenance")
        verify_resume_bindings(view, state)
    else:
        # save_bindings replaces the inode, including when a parent has this file.
        save_bindings(view, state)
        atomic(record, provenance)
    marker = run / "checkpoints/latest_checkpointed_iteration.txt"
    resume = view
    if marker.exists():
        own = marker.parent / f"global_step_{int(marker.read_text())}"
        progress = read(own / "trainer_state.json").get("actor_optimizer_step")
        if not isinstance(progress, int) or not origin <= progress <= config.trainer.update_budget.total:
            raise ValueError("Invalid fixed-source resume progress")
        verify_resume_bindings(own, state)
        resume = own
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(resume)
    validate_policy(config, policy=policy, bindings=bindings)
    OmegaConf.save(config, run / "config.yaml")
    return config


def prepare(root):
    root = Path(root).resolve()
    status = read(root / "weight-sweep-status.json")
    if status.get("state") != "queued":
        raise RuntimeError("Insert source arms only before the successor loads its queue")
    if any((root / arm).exists() for arm in SOURCES):
        raise ValueError("Refuse to overwrite fixed-source experiments")
    source = root / "reuse8/checkpoints/global_step_60"
    for arm, kind in list(SOURCES.items())[:2]:
        run = root / arm
        run.mkdir()
        config = OmegaConf.load(root / "online/config.yaml")
        config.rollout_policy.model = {"kind": kind}
        config.distillation.distillation_loss.full_vocab.prefix_weighting = "none"
        config.actor_rollout_ref.actor.ppo_epochs = 1
        config.trainer.total_training_steps = 640
        config.trainer.update_budget = {"total": 640, "eval_every": 640, "save_every": 40}
        config.trainer.experiment_name = f"math-{arm}-from480-plus160-20261126"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.trainer.evaluation._target_ = f"{__package__}.reuse_sources.SourceReadout"
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        env.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{arm}-20261126"
        setting = read(root / "online/setting.json")
        setting.update(
            name=arm,
            source_checkpoint=str(source),
            rollout_source=kind,
            reuse=1,
            branch_start_update=480,
            additional_updates=160,
            updates=640,
            weighting={"mode": "none", "normalization": "none", "clipping": "none"},
            comparison="fresh fixed-source off-policy data; same resumed student, optimizer and prompt stream",
            checkpoint_every_updates=40,
            ess="not recorded: unweighted objective; do not report uniform applied weights as prefix-IS ESS",
        )
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
        initialize(root, arm)
    campaign = read(root / "campaign-plan.json")
    atomic(root / "campaign-plan-before-sources.json", campaign)
    arms = [[arm, 1] for arm in list(SOURCES)[:2]]
    index = next(i for i, item in enumerate(campaign["arms"]) if item[0] == "reuse2") + 1
    campaign["arms"][index:index] = arms
    campaign["fixed_sources"] = list(SOURCES)[:2]
    sweep = read(root / "weight-sweep-plan.json")
    atomic(root / "weight-sweep-plan-before-sources.json", sweep)
    sweep["before_arms"] = arms
    sweep["queue_order"] = "reuse2 -> initial_rollout -> teacher_rollout -> all18 sweep arms -> online -> reuse16"
    # Publish only after both complete forks passed validation.
    atomic(root / "campaign-plan.json", campaign)
    atomic(root / "weight-sweep-plan.json", sweep)
    atomic(root / "source-rollout-plan.json", {"arms": arms, "additional_updates": 320, "state": "queued"})
    return arms


def observation_action(state, *, live, applied, now, complete=False):
    """Start timing only once an actual applied update is observed."""
    if complete and not state.get("finished"):
        return "completed"
    if live and applied > 480:
        if "started_at" not in state:
            state["started_at"] = now
        elapsed = now - state["started_at"]
        notified = state.get("notified", [])
        due = [second for second in OBSERVATION_TIMES if second <= elapsed and second not in notified]
        if due:
            return max(due)
    return None


def observe(root):
    """One startup observation per arm, in addition to the existing periodic monitor."""
    root = Path(root).resolve()
    path = root / "source-start-observation.json"
    state = read(path)
    while True:
        live = {item["arm"]: item for item in owned_trainers(root)}
        for arm in list(SOURCES)[:2]:
            item = state.setdefault(arm, {"notified": []})
            if item.get("finished"):
                continue
            applied = 480
            metric_path = root / arm / "metrics.jsonl"
            if metric_path.exists():
                for line in metric_path.read_text().splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("data", {}).get("optim/actor/update_applied") == 1:
                        applied = max(applied, row["step"])
            action = observation_action(
                item,
                live=arm in live,
                applied=applied,
                now=time.time(),
                complete=(root / arm / "training-completed.json").exists(),
            )
            item.update(applied_update=applied, live=live.get(arm), checked_at=time.time())
            if action is None:
                continue
            atomic(path, state)
            message = (
                f"[User-requested fixed-source startup observation] Inspect {root}, arm={arm}, "
                f"milestone={action}, source-start-observation.json. Observe first30 minutes AFTER actual "
                "optimizer updates begin; queue/startup excluded. Check current owned process and all8 GPUs, "
                "source-fork.json and immutable rollout_plans: generator must be fixed initial/teacher, "
                "learner from480 with native optimizer; fresh64 responses each update, reuse1, no IS or "
                "batch normalization. Check every-update heldout initial256+teacher64 (320 valid), "
                "applied/skipped updates, finite loss/gradient, current-student evaluation, initial TIM, "
                "SwanLab URL and progress/ETA. Compare common480 baseline and both-bank heldout changes. "
                "ESS is not recorded for these unweighted arms; do not substitute coverage or uniform weights. "
                "Diagnose and repair our failures; never stop unrelated jobs. On failure verify legacy "
                "gpu_occupy_old.sh reclaims all8 available GPUs and record delay. Existing conditional20min "
                "monitor remains enabled. This notification is a finite startup observation, not a new periodic hook."
            )
            try:
                subprocess.run(
                    ["codex", "queue", "--thread", os.environ["CODEX_THREAD_ID"], "--message", message, "--resume"],
                    check=True,
                    timeout=60,
                )
                if isinstance(action, int):
                    item["notified"] = [s for s in OBSERVATION_TIMES if s <= action]
                    if action == 1800:
                        item["finished"] = True
                else:
                    item["finished"] = True
                item.pop("error", None)
            except (OSError, subprocess.SubprocessError) as exc:
                item["error"] = repr(exc)
            atomic(path, state)
        atomic(path, state)
        if all(item.get("finished") for item in state.values()):
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "observe"))
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.root)))
    else:
        observe(args.root)


if __name__ == "__main__":
    main()
