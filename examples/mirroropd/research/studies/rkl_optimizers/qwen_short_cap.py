# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the matched Qwen unweighted/reuse16 run with a 1024 response cap."""

import argparse
import json
import socket
from pathlib import Path

from omegaconf import OmegaConf

from ..reuse_budget.prefix_stopping_metrics import THRESHOLDS
from ..reuse_budget.reuse_compare import ROOT, atomic


def copy_fresh_panel(source, destination):
    """Reuse bank selection, computing baselines from this fresh run's actor."""
    panel = json.loads(Path(source).read_text())
    panel.pop("baseline", None)
    atomic(destination, panel)


def prepare(root):
    source = ROOT / "runs/unweighted-reuse16-480u-20261127-glrm7"
    baseline = source / "unweighted_reuse16/config.yaml"
    root.mkdir(exist_ok=False)
    run = root / "reuse8"
    run.mkdir()
    shared = root / "shared"
    shared.mkdir()
    original = OmegaConf.load(baseline)
    config = OmegaConf.create(
        OmegaConf.to_yaml(original).replace(str(source), str(root)).replace("/unweighted_reuse16/", "/reuse8/")
    )
    config.actor_rollout_ref.rollout.response_length = 1024
    config.data.max_response_length = 1024
    # Keep evaluation generation at7168 and keep max_model_len unchanged:
    # only the training response cap is the scientific intervention.
    bootstrap = Path(original.trainer.evaluation.bootstrap)
    if json.loads((bootstrap / "manifest.json").read_text())["status"] != "complete":
        raise ValueError("Matched Qwen bootstrap is incomplete")
    (shared / "bootstrap").symlink_to(bootstrap, target_is_directory=True)
    copy_fresh_panel(original.trainer.evaluation.compact_panel, shared / "heldout-256-64.json")
    config.trainer.evaluation.compact_panel = str(shared / "heldout-256-64.json")
    config.trainer.evaluation._target_ = (
        "examples.mirroropd.research.studies.reuse_budget.prefix_stopping_metrics.PrefixStoppingReadout"
    )
    config.actor_rollout_ref.model.external_lib = [
        "examples.mirroropd.research.studies.reuse_budget.teacher_student_trace"
    ]
    config.ray_kwargs.ray_init.runtime_env.env_vars.MIRROR_TEACHER_STUDENT_TRACE_DIR = str(run / "student-traces")
    config.ray_kwargs.ray_init._temp_dir = "/run/mopd-qwen-cap1024-r16-glrm7"
    config.trainer.experiment_name = f"qwen-unweighted-reuse16-cap1024-480u-{socket.gethostname()}"
    OmegaConf.save(config, run / "config.yaml")
    setting = json.loads(baseline.with_name("setting.json").read_text())
    setting.update(
        name="reuse8",
        label="Qwen3-1.7B / Qwen3-4B-Instruct-2507 unweighted reuse16 cap1024",
        baseline_config=str(baseline),
        response_cap=1024,
        baseline_response_cap=7168,
        diagnostic="Teacher/current student action logs before every update; behavior recorded separately",
        trace_states="inner0..15 before update; unchanged full-vocab loss, no threshold truncation",
        scientific_change="Training response cap7168 to1024 only; heldout banks/protocol unchanged",
    )
    atomic(run / "setting.json", setting)
    atomic(root / "campaign-plan.json", dict(arms=[["reuse8", 16]], continue_campaign=False))
    atomic(
        root / "diagnostic-plan.json",
        dict(
            student=str(config.actor_rollout_ref.model.path),
            teacher=str(config.distillation.teacher_models.teacher_model.model_path),
            updates=480,
            reuse=16,
            outers=30,
            responses_per_outer=64,
            training_response_cap=1024,
            thresholds=list(THRESHOLDS),
            signal="S_n=sum_{j<=n}(log teacher(y_j|history)-log current_student(y_j|history))",
            criteria=["S_n < -a", "abs(S_n) > a", "sum(abs(log q_j-log p_j)) > a"],
            capture="Raw native and legal-support teacher/current/behavior logprob; IDs; optimizer/outer/inner",
            reporting="prefix_stopping/* scalar metrics via normal file and SwanLab logger after each update",
            censoring=(
                "Retain crossing token; no hit keeps actual length. Length1024 may be cap-censored, not converged"
            ),
            training="No dynamic threshold stopping; only the fixed response cap changes",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve())


if __name__ == "__main__":
    main()
