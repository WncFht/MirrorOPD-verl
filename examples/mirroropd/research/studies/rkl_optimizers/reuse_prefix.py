# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact, unnormalized prefix-IS continuations of the three reuse128 stages."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf

from .reuse_compare import atomic
from .reuse_forks import checkpoint_view
from .reuse_long import STAGES


def initialize(root, arm):
    """Keep stage-native optimizer/RNG; reset only the fixed-panel sampler."""
    root = Path(root)
    run = root / arm
    config = OmegaConf.load(run / "config.yaml")
    setting = json.loads((run / "setting.json").read_text())
    origin = setting["branch_start_update"]
    if origin:
        source = Path(setting["source_checkpoint"])
        view = root / "shared/exact-checkpoints" / arm / source.name
        checkpoint_view(source, view, config, origin)
        (view / "data.pt").unlink(missing_ok=True)
        atomic(view / "sampler-reset.json", {"reason": "same common64 panel as unweighted reuse128"})
        config.trainer.resume_mode = "resume_path"
        config.trainer.resume_from_path = str(view.resolve())
    else:
        config.trainer.resume_mode = "disable"
        config.trainer.resume_from_path = None
    OmegaConf.save(config, run / "config.yaml")
    return config


def prepare(root):
    root = Path(root).resolve()
    for baseline, origin in STAGES:
        arm = f"exact{origin}"
        run = root / arm
        if run.exists():
            raise ValueError(f"Refuse to overwrite existing experiment: {run}")
        run.mkdir()
        config = OmegaConf.load(root / baseline / "config.yaml")
        setting = json.loads((root / baseline / "setting.json").read_text())
        config.distillation.distillation_loss.full_vocab.prefix_weighting = "exact"
        config.trainer.experiment_name = f"math-exact-prefix-from{origin}-reuse128-20261125"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{arm}-prefix128-20261125"
        setting.update(
            name=arm,
            baseline=baseline,
            prefix_weighting={
                "kernel": "exact exp(exclusive cumulative current-minus-actual-behavior logprob)",
                "normalization": "none",
                "clipping": "none; fail explicitly on nonfinite or FP32 overflow",
                "gradient": "detached weights; local full-vocabulary reverse KL semi-gradient",
                "scan_dtype": "float64",
                "applied_dtype": "float32; underflow recorded",
                "readout": "production V2 action logprob, same forward hidden, chunked full head projection",
                "ess": "(sum w)^2 / (N sum w^2), one response per prompt at fixed prefix horizons",
                "termination": "absorbing continuation in fixed-horizon diagnostics; original loss reduction retained",
            },
            comparison="same prompts, seed, stage-native optimizer, LR and token reduction as baseline",
        )
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
        initialize(root, arm)
    path = root / "campaign-plan.json"
    old = json.loads(path.read_text())
    atomic(root / "campaign-plan-before-exact.json", old)
    remaining = [a for a in old["arms"] if not (root / a[0] / "training-completed.json").exists()]
    new = [[f"exact{origin}", 128] for _, origin in STAGES]
    completed = [a for a in old["arms"] if (root / a[0] / "training-completed.json").exists()]
    atomic(path, {**old, "arms": completed + new + remaining, "exact_prefix": [a[0] for a in new]})
    return new + remaining


def notify_start(root):
    """One notification when a queued experiment starts; no periodic hooks.

    Resume the user's session to perform the requested active 30-minute check.
    Waiting for GPUs does not count as training observation.
    """
    import psutil

    root = Path(root).resolve()
    marker = root / "exact-start-observation.json"
    if marker.exists() and json.loads(marker.read_text()).get("notified"):
        return
    owner = json.loads((root / "exact-reservation-launch.json").read_text())
    thread = os.environ["CODEX_THREAD_ID"]
    while True:
        path = root / "exact0/metrics.jsonl"
        records = []
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        updates = [r for r in records if r.get("data", {}).get("optim/actor/update_applied") == 1]
        failed = False
        try:
            process = psutil.Process(owner["pid"])
            failed = process.create_time() != owner["created"] or process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            failed = True
        if updates or failed:
            state = {
                "state": "training_started" if updates else "supervisor_exited",
                "time": time.time(),
                "notified": False,
                "first_observed_update": updates[0]["step"] if updates else None,
                "owner": owner,
                "periodic_hooks": "disabled_by_user",
            }
            atomic(marker, state)
            message = (
                "[One-time exact prefix IS startup observation, explicitly requested by user] "
                "Inspect runs/reuse-compare-20261124/exact-start-observation.json. "
                "The user stopped reuse2 and requested exact0, exact160, exact480 (each128 updates), "
                "then reuse2, online, reuse16. Actively observe for30 minutes AFTER training starts; "
                "do not count the GPU queue or startup. Check every-inner heldout initial256+teacher64, "
                "actual optimizer progress, detached unnormalized unclipped exclusive prefix IS, "
                "fixed-horizon ESS, weight scale and finiteness, initial TIM and SwanLab URL. "
                "Diagnose/repair own experiment failures; never stop unrelated jobs. "
                "Keep periodic20-minute hooks disabled. On terminal failure verify legacy occupancy "
                "restored all8 GPUs unless occupied by an unrelated authorized job. "
                "This is a ONE-TIME readiness notification, not a periodic hook."
            )
            result = subprocess.run(
                ["codex", "queue", "--thread", thread, "--message", message, "--resume"], check=False
            )
            state.update(notified=result.returncode == 0, notification_exit_code=result.returncode)
            atomic(marker, state)
            return
        atomic(marker, {"state": "waiting_for_first_update", "notified": False, "time": time.time(), "owner": owner})
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--notify-start", action="store_true")
    args = parser.parse_args()
    if args.notify_start:
        notify_start(args.root)
    else:
        print(json.dumps(prepare(args.root)))


if __name__ == "__main__":
    main()
