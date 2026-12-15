# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare two self-normalized branches matched to the original sweep160."""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import atomic
from .reuse_long import initialize


def prepare(root, source):
    root, source = Path(root).resolve(), Path(source).resolve()
    if root.exists():
        raise FileExistsError(f"Refuse to overwrite experiment: {root}")
    root.mkdir(parents=True)
    (root / "shared").mkdir()
    (root / "shared/bootstrap").symlink_to(source / "shared/bootstrap", target_is_directory=True)
    arms = []
    for kernel in ("power25", "rational3"):
        baseline = source / f"sweep160_{kernel}"
        name = f"sweep160_{kernel}_normalized"
        run = root / name
        run.mkdir()
        config = OmegaConf.load(baseline / "config.yaml")
        setting = json.loads((baseline / "setting.json").read_text())
        config.distillation.distillation_loss.full_vocab.prefix_normalization = "batch_mean"
        config.trainer.experiment_name = f"math-{name}-reuse32-20261127"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        env.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/run/mopd-snis27-{kernel}"
        setting.update(name=name, matched_raw_arm=str(baseline))
        setting["weighting"].update(
            normalization="batch_mean",
            normalization_scope="all valid loss tokens, all DP ranks and accumulated micro-batches per optimizer step",
            normalization_execution=(
                "detached global mass; rescale accumulated pure-RKL gradients before clipping/AdamW"
            ),
        )
        setting["metrics_note"] = (
            "prefix weight moments/underflow and weighted_surrogate describe the pre-normalization kernel; "
            "normalization_mean records its global token mean; normalized_surrogate and actor loss use SNIS; "
            "ESS and relative loss-position mass are invariant to the global scalar"
        )
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
        initialize(root, name)
        arms.append([name, 32])
    atomic(root / "campaign-plan.json", {"arms": arms})
    atomic(
        root / "weight-sweep-plan.json",
        {
            "status": "prepared_not_launched",
            "arms": arms,
            "count": 2,
            "total_updates": 64,
            "normalization": "batch_mean",
            "source": str(source),
            "baseline": "long160 and original raw sweep160_power25/sweep160_rational3, inner0..32",
            "periodic_hooks": "reuse_monitor.py; conditional 1200 seconds, silent while queued",
            "continue_campaign": False,
        },
    )
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.source)))


if __name__ == "__main__":
    main()
