# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare an isolated common480 online continuation; execute inside HyperQueue."""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import ROOT, _env, atomic
from .reuse_forks import checkpoint_view

DEFAULT_CAMPAIGN = ROOT / "runs/reuse-compare-20261124"


def configure(campaign, output, label):
    """Copy settings, retaining shared read-only inputs and isolating writable paths."""
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if output == campaign or campaign in output.parents:
        raise ValueError("Use a separate output root, outside the primary campaign")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", label):
        raise ValueError("Label must be 1..64 ASCII letters, digits, hyphens or underscores")
    config = OmegaConf.load(campaign / "online/config.yaml")
    run = output / "online"
    config.trainer.experiment_name = f"math-online-from480-plus160-{label}"
    config.trainer.default_local_dir = str(run / "checkpoints")
    config.trainer.evaluation.output = str(run / "evaluation-256-64")
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(output / "shared/fork-checkpoints/online/global_step_60")
    config.trainer.total_training_steps = 640
    config.trainer.update_budget = {"total": 640, "eval_every": 640, "save_every": 160}
    config.actor_rollout_ref.actor.ppo_epochs = 1
    config.rollout_policy.model = {"kind": "current"}
    config.ray_kwargs.ray_init._temp_dir = f"/tmp/mirroropd-online-{label}"
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
    env.WANDB_DIR = str(run / "tracking")
    env.SWANLAB_LOG_DIR = str(run / "swanlog")
    env.SMOKE_RAY_TMPDIR = str(config.ray_kwargs.ray_init._temp_dir)
    for key, suffix in [
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("HF_DATASETS_CACHE", "datasets"),
    ]:
        env[key] = str(output / "cache" / suffix)
    return config


def prepare(campaign, output, label):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    config = configure(campaign, output, label)
    output.mkdir(parents=True, exist_ok=False)
    run = output / "online"
    run.mkdir()
    source = campaign / "reuse8/checkpoints/global_step_60"
    checkpoint_view(source, Path(config.trainer.resume_from_path), config, 480)
    OmegaConf.save(config, run / "config.yaml")
    setting = json.loads((campaign / "online/setting.json").read_text())
    setting.update(
        name="online",
        branch_start_update=480,
        additional_updates=160,
        updates=640,
        execution_host=socket.gethostname(),
        primary_campaign=str(campaign),
        source_checkpoint=str(source),
        label=label,
        rollout_source="current",
        reuse=1,
    )
    atomic(run / "setting.json", setting)
    atomic(
        output / "remote-online.json",
        {
            "state": "prepared",
            "campaign": str(campaign),
            "output": str(output),
            "label": label,
            "prepared_host": socket.gethostname(),
        },
    )
    return output


def verify(output):
    """Require native checkpoint and every-update bank coverage before completion."""
    run = Path(output).resolve() / "online"
    from .reuse_validation import validate_completion

    evidence = validate_completion(run, origin=480, target=640, banks={"public_initial": 256, "public_teacher": 64})
    atomic(run / "training-completed.json", dict(evidence, host=socket.gethostname()))
    return Path(evidence["checkpoint"])


def run(output):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Submit this command through HyperQueue; raw GPU launch is refused")
    output = Path(output).resolve()
    config = OmegaConf.load(output / "online/config.yaml")
    env = _env(output, output / "online")
    env["SMOKE_RAY_TMPDIR"] = config.ray_kwargs.ray_init._temp_dir
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare",
            "--root",
            str(output),
            "train",
            "--arm",
            "online",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default=socket.gethostname())
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.campaign, args.output, args.label))
    elif args.action == "run":
        print(run(args.output))
    else:
        print(verify(args.output))


if __name__ == "__main__":
    main()
