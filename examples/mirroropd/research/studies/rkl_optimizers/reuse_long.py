# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One frozen rollout batch reused128 times at initial,160 and480 policies."""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import PerInnerReadout, atomic
from .reuse_forks import checkpoint_view

STAGES = (("long0", 0), ("long160", 160), ("long480", 480))


class LongReuseReadout(PerInnerReadout):
    """Report local inner coordinates independently of restored optimizer count."""

    def validate(self, trainer, **kwargs):
        if len(trainer.train_dataset) != 64 or trainer.reuse_controller.current != 128:
            raise ValueError("Require exactly64 valid training prompts and reuse128")
        return super().validate(trainer, **kwargs)

    def on_optimizer_update(self, trainer):
        if not hasattr(self, "rollout_step"):
            self.rollout_step = trainer.global_steps
        if trainer.global_steps != self.rollout_step:
            raise ValueError("Long reuse must not refresh the training rollout")
        metrics = super().on_optimizer_update(trainer)
        origin = json.loads((Path(trainer.config.trainer.default_local_dir).parent / "setting.json").read_text())[
            "branch_start_update"
        ]
        inner = trainer.actor_optimizer_step - origin
        if not 1 <= inner <= 128:
            raise ValueError("Long reuse requires exactly128 updates of one rollout batch")
        metrics["step/inner"] = inner
        metrics["step/branch_update"] = inner
        return metrics


def initialize(root, arm):
    root = Path(root)
    run = root / arm
    config = OmegaConf.load(run / "config.yaml")
    setting = json.loads((run / "setting.json").read_text())
    origin = setting["branch_start_update"]
    if origin:
        source = Path(setting["source_checkpoint"])
        view = root / "shared/long-checkpoints" / arm / source.name
        checkpoint_view(source, view, config, origin)
        # Same64 prompts for all stages: intentionally reset the sampler only.
        (view / "data.pt").unlink(missing_ok=True)
        provenance = json.loads((view / "fork.json").read_text())
        provenance["sampler_reset"] = "fixed common64 prompt panel; original source data.pt retained"
        # Preserve the base fork provenance for idempotent checkpoint_view checks.
        atomic(view / "sampler-reset.json", {"reason": provenance["sampler_reset"]})
        config.trainer.resume_mode = "resume_path"
        config.trainer.resume_from_path = str(view.resolve())
    else:
        config.trainer.resume_mode = "disable"
        config.trainer.resume_from_path = None
    OmegaConf.save(config, run / "config.yaml")
    return config


def prepare(root):
    import pandas as pd

    root = Path(root).resolve()
    base = OmegaConf.load(root / "fork8/config.yaml")
    panel = root / "shared/reuse128-prompts.parquet"
    train = pd.read_parquet(base.data.train_files[0])
    selected = train.sample(n=64, random_state=42)
    if panel.exists():
        if not pd.read_parquet(panel).equals(selected.reset_index(drop=True)):
            raise ValueError("Existing common prompt panel differs")
    else:
        selected.reset_index(drop=True).to_parquet(panel, index=False)
    atomic(
        root / "shared/reuse128-prompt-selection.json",
        {
            "source": base.data.train_files[0],
            "row_indices": selected.index.tolist(),
            "seed": 42,
            "count": 64,
            "selection": "pandas.sample; no metric-based selection",
        },
    )
    sources = {
        160: root / "shared/fork-checkpoints/reuse8/global_step_20",
        480: root / "reuse8/checkpoints/global_step_60",
    }
    for arm, origin in STAGES:
        run = root / arm
        run.mkdir(exist_ok=True)
        config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        total = origin + 128
        config.trainer.total_training_steps = total
        # No intermediate budget boundary may split the single128-update RPC.
        config.trainer.update_budget = {"total": total, "eval_every": total, "save_every": total}
        config.actor_rollout_ref.actor.ppo_epochs = 128
        config.data.train_files = [str(panel)]
        config.data.shuffle = False
        config.trainer.experiment_name = f"math-reuse128-from{origin}-20261125"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.trainer.evaluation._target_ = (
            "examples.mirroropd.research.studies.rkl_optimizers.reuse_long.LongReuseReadout"
        )
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{arm}-reuse128-20261125"
        OmegaConf.save(config, run / "config.yaml")
        atomic(
            run / "setting.json",
            {
                "name": arm,
                "reuse": 128,
                "branch_start_update": origin,
                "updates": total,
                "additional_updates": 128,
                "source_checkpoint": str(sources[origin]) if origin else None,
                "common_prompts": str(panel),
                "sampler": "reset to common64",
                "optimizer": "fresh AdamW" if origin == 0 else "restore native AdamW+scheduler+RNG",
                "heldout": "initial256+teacher64, every inner0..128",
            },
        )
        initialize(root, arm)
    arms = [("reuse8", 8), ("fork8", 8)] + [(a, 128) for a, _ in STAGES]
    arms += [("reuse2", 2), ("online", 1), ("reuse16", 16)]
    atomic(root / "campaign-plan.json", {"arms": arms, "long_reuse": [a for a, _ in STAGES]})
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root)))


if __name__ == "__main__":
    main()
