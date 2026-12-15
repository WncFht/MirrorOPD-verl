# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare explicit continuation forks, retaining immutable checkpoint tensors."""

import argparse
import json
import os
import shutil
from pathlib import Path

from omegaconf import OmegaConf

PLAN = (("reuse8", 8), ("fork8", 8), ("reuse2", 2), ("online", 1), ("reuse16", 16))


def checkpoint_view(source, destination, config, expected_update):
    """Hard-link frozen payloads; write new control metadata without touching source."""
    from verl.trainer.ppo.v1.reuse import build_training_control, save_training_control

    source, destination = Path(source), Path(destination)
    state = json.loads((source / "trainer_state.json").read_text())
    if state["actor_optimizer_step"] != expected_update:
        raise ValueError("Fork checkpoint optimizer update differs")
    for kind in ("model", "optim", "extra_state"):
        if len(list((source / "actor").glob(f"{kind}_world_size*"))) != 8:
            raise ValueError(f"Fork checkpoint lacks complete {kind} shards")
    for name in ("data.pt", "reuse_control.json"):
        if not (source / name).exists():
            raise ValueError(f"Fork checkpoint lacks {name}")
    provenance = {
        "source": str(source.resolve()),
        "source_update": expected_update,
        "target_budget": OmegaConf.to_container(config.trainer.update_budget),
        "target_reuse": config.actor_rollout_ref.actor.ppo_epochs,
        "retained": ["model", "optimizer", "scheduler", "rng", "dataloader", "optimizer_progress"],
    }
    if destination.exists():
        if json.loads((destination / "fork.json").read_text()) != provenance:
            raise ValueError("Existing fork has different provenance")
        return destination
    temporary = destination.with_name(destination.name + ".preparing")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, temporary, copy_function=os.link)
    # These files must have independent inodes before any metadata is changed.
    (temporary / "reuse_control.json").unlink()
    budget, controller = build_training_control(config)
    save_training_control(temporary, budget, controller, expected_update)
    (temporary / "fork.json").write_text(json.dumps(provenance, indent=2) + "\n")
    temporary.rename(destination)
    return destination


def initialize_arm(root, arm):
    root = Path(root)
    plan = json.loads((root / "fork-plan.json").read_text())
    run = root / arm
    config = OmegaConf.load(run / "config.yaml")
    if arm == "reuse8":
        source = root / "reuse8/checkpoints/global_step_20"
        expected = 160
    else:
        source = root / "reuse8/checkpoints/global_step_60"
        expected = plan["fork_update"]
    view = root / "shared/fork-checkpoints" / arm / source.name
    # Subsequent resumes use that arm's own committed checkpoint, if available.
    marker = run / "checkpoints/latest_checkpointed_iteration.txt"
    if marker.exists():
        own = run / "checkpoints" / f"global_step_{int(marker.read_text())}"
        if json.loads((own / "trainer_state.json").read_text())["actor_optimizer_step"] > expected:
            view = own
    if view.parent == root / "shared/fork-checkpoints" / arm:
        checkpoint_view(source, view, config, expected)
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(view.resolve())
    OmegaConf.save(config, run / "config.yaml")
    return config


def prepare(root):
    root = Path(root).resolve()
    base = OmegaConf.load(root / "reuse8/config.yaml")
    original = root / "reuse8/config-before-forks.yaml"
    if not original.exists():
        OmegaConf.save(base, original)
    plan = {"fork_update": 480, "additional_updates": 160, "arms": [name for name, _ in PLAN], "parent": "reuse8"}
    for name, reuse in PLAN:
        run = root / name
        run.mkdir(exist_ok=True)
        path = run / "config.yaml"
        if path.exists() and name != "reuse8":
            backup = run / "config-from-initial.yaml"
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
        config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        total = 480 if name == "reuse8" else 640
        config.trainer.total_training_steps = total
        config.trainer.update_budget = {"total": total, "eval_every": total, "save_every": 160}
        config.actor_rollout_ref.actor.ppo_epochs = reuse
        config.trainer.experiment_name = (
            f"math-{name}-{'parent480' if name == 'reuse8' else 'from480-plus160'}-20261124"
        )
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{name}-fork480-20261124"
        config.trainer.resume_mode = "resume_path"
        config.trainer.resume_from_path = str(
            root / "shared/fork-checkpoints" / name / ("global_step_20" if name == "reuse8" else "global_step_60")
        )
        OmegaConf.save(config, path)
        setting = run / "setting.json"
        previous = json.loads(setting.read_text()) if setting.exists() else {}
        previous.update(
            name=name,
            reuse=reuse,
            updates=total,
            branch_start_update=0 if name == "reuse8" else 480,
            additional_updates=480 if name == "reuse8" else 160,
            comparison="common-checkpoint continuation; not independent from-initial training",
        )
        setting.write_text(json.dumps(previous, indent=2, ensure_ascii=False) + "\n")
    (root / "fork-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    initialize_arm(root, "reuse8")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root)))


if __name__ == "__main__":
    main()
