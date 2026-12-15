# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Queue one Qwen shared-length-cap ablation against existing R512 and Top16."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from ..reuse_budget.reuse_compare import atomic
from ..reuse_budget.reuse_validation import validate_completion
from .topk_matched_sweep import bind_runtime_source, short_ray_temp

ARM = "qwen4bi-fixed-cap-match-r512"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.fixed_cap_matched_sweep"


def prepare(root, baseline_root, source, predecessor_root):
    root, baseline_root, source, predecessor_root = map(Path, (root, baseline_root, source, predecessor_root))
    if root.exists():
        raise FileExistsError(root)
    baseline = baseline_root / "qwen4bi-budget512"
    config = OmegaConf.load(baseline / "config.yaml")
    setting = json.loads((baseline / "setting.json").read_text())
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Historical heldout changed")
    run = root / ARM
    full = "distillation.distillation_loss.full_vocab."
    changes = {
        full + "training_prefix_signal": "fixed_match_r",
        full + "training_prefix_budget": 512.0,
        full + "training_prefix_max_relative_residual": 0.01,
        full + "teacher_excess_budget": None,
        full + "prefix_weighting": "none",
        full + "prefix_normalization": "none",
        full + "prefix_statistics": False,
        full + "prefix_statistics_topk": [],
        "trainer.experiment_name": f"{ARM}-{root.name}",
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.evaluation.output": str(run / "evaluation-256-64"),
        "trainer.resume_mode": "disable",
        "trainer.resume_from_path": None,
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
        "ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR": str(run / "tracking"),
        "ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_MODE": "cloud",
        "ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_LOG_DIR": str(run / "swanlog"),
        "ray_kwargs.ray_init._temp_dir": short_ray_temp(root, ARM),
    }
    for key, value in changes.items():
        OmegaConf.update(config, key, value, force_add=True)
    bind_runtime_source(config, source)
    for name in ("fixed_cap", "target_tokens", "residual_tokens", "relative_residual"):
        config.trainer.swanlab_metrics[f"distill/prefix_selection/{name}"] = {"name": f"prefix/{name}"}
    run.mkdir(parents=True)
    OmegaConf.save(config, run / "config.yaml")
    setting.update(
        name=ARM,
        baseline="qwen4bi-budget512",
        budget=512,
        runtime_source=str(source),
        training_prefix_signal="fixed_match_r",
        config_overrides=changes,
        selection=dict(
            rule="fixed_cap_global_match_r_v1",
            reference="same fresh global batch R512",
            scope="one integer L per outer; keep min(response_length,L)",
            tie_break="lower_length_cap",
            max_relative_residual=0.01,
            frozen_across_reuse=True,
            normalization="retained-token mean",
        ),
        interpretation="allocation-rule ablation; own on-policy trajectories, no rollout time saving",
    )
    atomic(run / "setting.json", setting)
    previous = json.loads((predecessor_root / "hq-job.json").read_text())
    plan = dict(
        source=str(source),
        arms=[[ARM, 16]],
        selected_arms=[ARM],
        predecessor=dict(root=str(predecessor_root), job=previous["job_id"], server_uid=previous["server_uid"]),
        comparisons=[str(baseline), str(baseline_root / "qwen4bi-top16-match-r512")],
        order="checkpoint evaluations -> global-normalized R512 -> fixed-cap CUDA validation -> Qwen fixed-cap",
        reference_budget=512,
        heldout="unchanged Qwen initial256+teacher64",
        initialization="historical initial student and fresh optimizer; 10 outer / reuse16 / 160 updates",
    )
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)


def gate(root):
    from gpu_guard.scheduler import server_dir, wait_job

    plan = json.loads((root / "campaign-plan.json").read_text())
    previous = plan["predecessor"]
    access = json.loads((server_dir() / "hq-current/access.json").read_text())
    if access["server_uid"] != previous["server_uid"] or wait_job(previous["job"]) != 0:
        raise RuntimeError("Predecessor failed or scheduler identity changed")
    old = Path(previous["root"])
    for arm in json.loads((old / "campaign-plan.json").read_text())["selected_arms"]:
        validate_completion(old / arm, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64})
        if not (old / arm / "training-completed.json").is_file():
            raise RuntimeError(f"Missing predecessor completion: {arm}")
    atomic(root / "predecessor-gate.json", dict(state="complete", time=time.time(), **previous))


def validate_gpu(root):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Guarded CUDA validation requires assigned GPU")
    repo = Path(__file__).resolve().parents[5]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(repo / "tests/trainer/distillation/test_fixed_cap_matching.py")],
        check=True,
    )
    atomic(root / "gpu-validation.json", dict(state="complete", time=time.time(), device=torch.cuda.get_device_name()))


def compare(root):
    """Write observed matching outer endpoints; require identical frozen panels."""
    from ..reuse_budget.reweight_outer_report import BANKS, load, signature

    plan = json.loads((root / "campaign-plan.json").read_text())
    runs = [root / ARM, *map(Path, plan["comparisons"])]
    reference = signature(runs[0])
    evidence, series = {}, {}
    for run in runs:
        if not reference.equals(signature(run)):
            raise ValueError(f"Fixed heldout trajectory/measure mismatch: {run}")
        points, digest = load(run)
        series[run.name] = points
        evidence[run.name] = dict(run=str(run), metrics_sha256=digest)
    rows = []
    text = [
        "# Qwen：固定 cap、R512 与 Top16",
        "",
        "同 pair、固定 initial256+teacher64；每 outer 16 次更新。表内为 initial / teacher RKL。",
        "",
        "| Outer | Update | " + " | ".join(series) + " |",
        "| ---: | ---: | " + " | ".join("---:" for _ in series) + " |",
    ]
    for outer in range(11):
        step = outer * 16
        cells = []
        for name, points in series.items():
            values = points.get(step)
            cells.append(" / ".join(f"{v:.5f}" for v in values) if values else "—")
            if values:
                rows.append(dict(outer=outer, update=step, method=name, **dict(zip(BANKS, values, strict=True))))
        text.append(f"| {outer} | {step} | " + " | ".join(cells) + " |")
    atomic(root / "outer-comparison.json", dict(sources=evidence, rows=rows))
    (root / "outer-comparison.md").write_text("\n".join(text) + "\n")


def run_arm(root):
    if not (root / "gpu-validation.json").is_file():
        raise RuntimeError("Missing CUDA validation")
    run = root / ARM
    setting = json.loads((run / "setting.json").read_text())
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Fixed heldout changed")
    config = OmegaConf.load(run / "config.yaml")
    env = dict(os.environ, **dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    env.update(
        RAY_ADDRESS="local",
        SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir,
        SWANLAB_LAUNCHER=sys.executable,
        PYTHONUNBUFFERED="1",
    )
    env.pop("SWANLAB_API_KEY", None)
    atomic(root / "campaign-status.json", dict(state="training", arm=ARM, time=time.time()))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.research.studies.reuse_budget.reuse_compare",
            "--root",
            str(root),
            "train",
            "--arm",
            ARM,
        ],
        cwd=setting["runtime_source"],
        env=env,
        check=True,
    )
    evidence = validate_completion(run, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64})
    atomic(run / "training-completed.json", dict(evidence, time=time.time()))
    compare(root)
    atomic(root / "campaign-status.json", dict(state="complete", arm=ARM, time=time.time()))


def submit(root):
    from gpu_guard.scheduler import submit_graph

    plan = json.loads((root / "campaign-plan.json").read_text())
    env = dict(OmegaConf.load(root / ARM / "config.yaml").ray_kwargs.ray_init.runtime_env.env_vars)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    tasks = []
    for i, action in enumerate(("gate", "validate-gpu", "run-arm")):
        cmd = [sys.executable, "-m", MODULE, "--root", str(root), action]
        if i:
            cmd = [sys.executable, "-m", "gpu_guard", "run", "--log", str(root / f"stage-{i}-worker.log"), "--", *cmd]
        tasks.append(
            dict(
                id=i,
                deps=[i - 1] if i else [],
                command=cmd,
                log=str(root / f"stage-{i}.log"),
                resources={"cpus": 1, "mem": 4096}
                if i == 0
                else {
                    "cpus": 12 if i == 1 else 120,
                    "mem": 131072 if i == 1 else 1048576,
                    "gpus/nvidia": 1 if i == 1 else 8,
                },
            )
        )
    receipt = submit_graph(tasks, name=root.name, cwd=plan["source"], environment=env, output=root)
    atomic(root / "campaign-status.json", dict(state="queued", time=time.time(), **receipt))
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("action", choices=("prepare", "gate", "validate-gpu", "run-arm", "submit"))
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--predecessor-root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.root.resolve(), args.baseline_root.resolve(), args.source.resolve(), args.predecessor_root.resolve()
        )
    else:
        try:
            {"gate": gate, "validate-gpu": validate_gpu, "run-arm": run_arm, "submit": submit}[args.action](
                args.root.resolve()
            )
        except Exception:
            if args.action != "submit":
                atomic(args.root / "campaign-status.json", dict(state="failed", stage=args.action, time=time.time()))
            raise


if __name__ == "__main__":
    main()
