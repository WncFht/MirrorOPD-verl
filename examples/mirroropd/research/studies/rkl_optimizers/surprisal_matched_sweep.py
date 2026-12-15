# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare four NLL-only, globally R-budget-matched ablations; never start GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from ..reuse_budget.reuse_compare import atomic
from .topk_matched_sweep import bind_runtime_source, short_ray_temp


def prepare(root, baseline_root, source):
    root, baseline_root, source = [Path(p).resolve() for p in (root, baseline_root, source)]
    if root.exists():
        raise FileExistsError(f"Refuse to overwrite {root}")
    pending = []
    for pair, baseline in (("justrl", "justrl-budget1024"), ("qwen4bi", "qwen4bi-full")):
        old = baseline_root / baseline
        for mode in ("hard", "soft"):
            name = f"{pair}-nll-{mode}-match-r512"
            run = root / name
            config = OmegaConf.load(old / "config.yaml")
            setting = json.loads((old / "setting.json").read_text())
            panel = Path(setting["heldout_panel"])
            if hashlib.sha256(panel.read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
                raise ValueError(f"Fixed heldout changed: {panel}")
            full = "distillation.distillation_loss.full_vocab."
            changes = {
                full + "training_prefix_budget": 512.0 if mode == "hard" else None,
                full + "training_prefix_signal": "s_match_r" if mode == "hard" else "r",
                full + "teacher_excess_budget": 512.0 if mode == "soft" else None,
                full + "teacher_excess_signal": "s_match_r" if mode == "soft" else "p",
                full + "prefix_weighting": "none",
                full + "prefix_normalization": "none",
                full + "prefix_statistics": False,
                full + "prefix_statistics_topk": [],
                full + "training_prefix_max_relative_residual": 0.01,
                "trainer.experiment_name": f"{name}-{root.name}",
                "trainer.default_local_dir": str(run / "checkpoints"),
                "trainer.evaluation.output": str(run / "evaluation-256-64"),
                "trainer.resume_mode": "disable",
                "trainer.resume_from_path": None,
                "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
                "ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR": str(run / "tracking"),
                "ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_MODE": "cloud",
                "ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_LOG_DIR": str(run / "swanlog"),
                "ray_kwargs.ray_init._temp_dir": short_ray_temp(root, name),
            }
            for key, value in changes.items():
                OmegaConf.update(config, key, value, force_add=True)
            bind_runtime_source(config, source)
            setting.update(
                name=name,
                budget=512 if mode == "hard" else None,
                teacher_excess_budget=512 if mode == "soft" else None,
                teacher_excess_signal="s_match_r" if mode == "soft" else "p",
                training_prefix_signal="s_match_r" if mode == "hard" else "r",
                baseline_config=str(old / "config.yaml"),
                source=str(source),
                runtime_source=str(source),
                config_overrides=changes,
                calibration=dict(
                    signal="cumulative teacher NLL; no entropy subtraction or length averaging",
                    reference="same fresh rollout R512",
                    scope="one shared B per global outer batch, frozen across reuse",
                    quantity="retained tokens" if mode == "hard" else "raw exclusive weight mass",
                    normalization="retained-token mean" if mode == "hard" else "original valid-token mean",
                ),
                initialization="original weights and fresh optimizer, no continuation",
                launch_state="prepared; requires frozen source and guarded CUDA validation before submission",
            )
            pending.append((name, run, config, setting))
    root.mkdir(parents=True)
    for _, run, config, setting in pending:
        run.mkdir()
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
    plan = dict(
        state="prepared_not_submitted",
        source=str(source),
        arms=[[name, 16] for name, *_ in pending],
        selected_arms=[name for name, *_ in pending],
        predecessor_root=str(root.parent / "expected-excess-r512-global-normalized-20261202"),
        order="checkpoint evaluations -> existing global-normalized R512 training -> these four ablations",
        reference_budget=512,
        calibration="per outer, same-rollout R512, global real rows only",
        heldout="exact historical initial256+teacher64 within each pair",
        required_before_submission=["freeze source", "guarded CUDA validation", "online SwanLab relay"],
    )
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    prepare(args.root, args.baseline_root, args.source)
