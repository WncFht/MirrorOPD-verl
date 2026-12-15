# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the R1/JustRL reuse16 run with live prefix stopping diagnostics."""

import argparse
import json
import socket
import time
from pathlib import Path

from gpu_guard.scheduler import job_status
from omegaconf import OmegaConf

from ..reuse_budget.reuse_compare import ROOT, atomic

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.r1_justrl"


def prepare(root):
    source = ROOT / "runs/r1-polaris-unweighted-reuse16-480u-20261127-glrm7"
    teacher = ROOT.parent / "model/hub/hbx--JustRL-DeepSeek-1.5B/0637e4096c789c67f9eecbe8355e0bdeddede1c2"
    if not (teacher / "config.json").exists():
        raise FileNotFoundError(teacher)
    root.mkdir(exist_ok=False)
    run = root / "reuse8"
    run.mkdir()
    (root / "shared").mkdir()
    config = OmegaConf.load(source / "reuse8/config.yaml")
    config = OmegaConf.create(OmegaConf.to_yaml(config).replace(str(source), str(root)))
    config.distillation.teacher_models.teacher_model.model_path = str(teacher)
    config.actor_rollout_ref.model.external_lib = [
        "examples.mirroropd.research.studies.reuse_budget.teacher_student_trace"
    ]
    config.trainer.evaluation._target_ = (
        "examples.mirroropd.research.studies.reuse_budget.prefix_stopping_metrics.PrefixStoppingReadout"
    )
    config.trainer.experiment_name = f"r1-justrl-unweighted-reuse16-480u-{socket.gethostname()}"
    config.ray_kwargs.ray_init._temp_dir = "/run/mopd-r1-justrl-r16-glrm7"
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    env.MIRROR_TEACHER_STUDENT_TRACE_DIR = str(run / "student-traces")
    # Preserve selection IDs/prompts, but generate and score a fresh teacher bank
    # for this model pair. Never reuse Polaris responses or RKL baselines.
    panel = json.loads((source / "shared/heldout-256-64.json").read_text())
    panel.pop("baseline", None)
    atomic(root / "shared/heldout-256-64.json", panel)
    OmegaConf.save(config, run / "config.yaml")
    setting = json.loads((source / "reuse8/setting.json").read_text())
    setting.update(
        label="R1-Distill-Qwen-1.5B / JustRL-DeepSeek-1.5B unweighted reuse16",
        historical_reference="New matched-setting JustRL run, not the historical Polaris pair",
        teacher=str(teacher),
        baseline_config=str(source / "reuse8/config.yaml"),
        diagnostic="Native teacher/current student action logs before each update; behavior stored separately",
        trace_states="inner0..15 before each optimizer update; no post-update inner16 on old batch",
        swanlab_metrics="prefix_stopping/{native,legal}/{one_sided,two_sided,absolute_increments}/a{threshold}",
    )
    atomic(run / "setting.json", setting)
    atomic(root / "campaign-plan.json", dict(arms=[["reuse8", 16]], continue_campaign=False))
    atomic(
        root / "diagnostic-plan.json",
        dict(
            host=socket.gethostname(),
            student=str(config.actor_rollout_ref.model.path),
            teacher=str(teacher),
            updates=480,
            reuse=16,
            outers=30,
            responses_per_outer=64,
            thresholds=[0.5, 1, 2, 4, 8, 16, 32, 128, 256, 512],
            primary="S_n=sum_{j=1}^n(log native teacher - log native current student)",
            secondary="Both distributions conditioned on identical generation-legal token IDs",
            criteria=["S_n < -a", "abs(S_n) > a", "sum(abs(log q_j - log p_j)) > a"],
            retained="Includes first crossing token; no crossing keeps real response length and is censored",
            metrics=[
                "retained_mean",
                "retained_p25",
                "retained_median",
                "retained_p75",
                "hit_fraction",
                "retained_fraction_mean",
                "token_saving_fraction",
            ],
            coordinate=(
                "Captured before update k+1 at model k; logged at optimizer step k+1, with explicit before/inner"
            ),
            training="Unchanged full responses, unweighted full-vocab reverse KL; no actual truncation",
            interpretation=(
                "Pathwise diagnostics on current-rollout samples, not per-trajectory TV or proof of on-policy"
            ),
            bootstrap="New initial and JustRL response banks; same heldout selection IDs as Polaris",
        ),
    )


def watch(root, state, job):
    from gpu_guard import lock
    from gpu_guard.status import status as guardian_status

    from ..reuse_budget.reuse_monitor import tick

    directory = root / "monitor" / socket.gethostname()
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory / "monitor.lock", wait=False):
        saved = {}
        deadline = time.monotonic() + 168 * 3600
        while time.monotonic() < deadline:
            guardian_status(state)
            record = job_status(job)
            terminal = record["state"] in {"complete", "failed", "cancelled", "interrupted", "start_failed"}
            if record["state"] != "queued":
                saved = tick(root, directory, saved, now=time.time())
            if terminal and not saved.get("previous"):
                atomic(
                    directory / "terminal-receipt.json",
                    {k: record.get(k) for k in ("state", "returncode", "occupancy_restored", "reclaim_seconds")},
                )
                return
            time.sleep(30)
        atomic(directory / "timeout.json", dict(time=time.time(), hours=168))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "watch"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root.resolve())
    else:
        watch(args.root.resolve(), args.state, args.job)


if __name__ == "__main__":
    main()
