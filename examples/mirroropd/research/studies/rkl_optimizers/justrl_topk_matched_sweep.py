# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Queue JustRL Top16 with the historical R512 budget and fixed heldout."""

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
from .topk_matched_sweep import bind_runtime_source, short_ray_temp, validate

ARM = "justrl-top16-match-r512"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.justrl_topk_matched_sweep"


def prepare(root, baseline, source, predecessor):
    if root.exists():
        raise FileExistsError(root)
    config = OmegaConf.load(baseline / "config.yaml")
    setting = json.loads((baseline / "setting.json").read_text())
    if setting["pair"] != "justrl" or setting["budget"] != 512:
        raise ValueError("Expected historical JustRL R512 baseline")
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Historical heldout changed")
    run = root / ARM
    full = "distillation.distillation_loss.full_vocab."
    changes = {
        full + "training_prefix_signal": "topk_match_r",
        full + "training_prefix_budget": 512.0,
        full + "training_prefix_topk": 16,
        full + "training_prefix_overlap": 0.7,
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
    for name in ("topk_budget", "target_tokens", "residual_tokens", "relative_residual"):
        config.trainer.swanlab_metrics[f"distill/prefix_selection/{name}"] = {"name": f"prefix/{name}"}
    run.mkdir(parents=True)
    OmegaConf.save(config, run / "config.yaml")
    setting.update(
        name=ARM,
        baseline=str(baseline),
        source=str(source),
        runtime_source=str(source),
        config_overrides=changes,
        selection=dict(
            rule="topk_global_match_r_v1",
            k=16,
            eta=0.7,
            reference_budget=512,
            reference="counterfactual R512 on this arm's own fresh logical batch",
            threshold="shared integer; nearest retained-token total; lower threshold breaks ties",
            max_relative_residual=0.01,
            fail_on_unreachable=True,
            frozen_across_reuse=True,
            normalization="retained-token mean",
        ),
        initialization="historical initial student and fresh optimizer; no checkpoint continuation",
        interpretation="allocation ablation; full rollout generation precedes prefix selection",
    )
    atomic(run / "setting.json", setting)
    previous = json.loads((predecessor / "hq-job.json").read_text())
    plan = dict(
        source=str(source),
        arms=[[ARM, 16]],
        selected_arms=[ARM],
        predecessor=dict(root=str(predecessor), job=previous["job_id"], server_uid=previous["server_uid"]),
        baseline=str(baseline),
        heldout="unchanged JustRL initial256+teacher64",
        initialization="original student; fresh optimizer; batch64; reuse16; 10 outer; 160 updates",
        order="existing checkpoint evaluation and verified reclaim -> CUDA matcher validation -> JustRL Top16",
    )
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)


def gate(root):
    from gpu_guard.scheduler import server_dir, wait_job

    from examples.mirroropd.tools.checkpoint_accuracy_observer import inspect

    previous = json.loads((root / "campaign-plan.json").read_text())["predecessor"]
    access = json.loads((server_dir() / "hq-current/access.json").read_text())
    if access["server_uid"] != previous["server_uid"] or wait_job(previous["job"]) != 0:
        raise RuntimeError("Predecessor evaluation failed or scheduler identity changed")
    old = Path(previous["root"])
    if not inspect(old):
        raise RuntimeError("Predecessor guardian reclaim not yet verified")
    progress = json.loads((old / "inspection-latest.json").read_text())["progress"]
    if not all(v["complete"] and v["responses"] == v["scores"] == 3120 for v in progress.values()):
        raise RuntimeError("Predecessor checkpoint coverage incomplete")
    atomic(root / "predecessor-gate.json", dict(state="complete", time=time.time(), **previous))


def validate_gpu(root):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA matcher validation requires an assigned GPU")
    repo = Path(__file__).resolve().parents[5]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(repo / "tests/trainer/distillation/test_topk_prefix_selection.py")],
        check=True,
    )
    atomic(root / "gpu-validation.json", dict(state="complete", time=time.time()))


def run_arm(root):
    if not (root / "gpu-validation.json").is_file():
        raise RuntimeError("Missing CUDA validation")
    run = root / ARM
    setting = json.loads((run / "setting.json").read_text())
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Fixed heldout changed")
    config = OmegaConf.load(run / "config.yaml")
    env = dict(os.environ, **dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    env.update(RAY_ADDRESS="local", SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir, PYTHONUNBUFFERED="1")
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
    evidence = validate(root, arm=ARM)
    atomic(run / "training-completed.json", dict(evidence, time=time.time()))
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
        resources = (
            {"cpus": 1, "mem": 4096}
            if i == 0
            else {
                "cpus": 12 if i == 1 else 120,
                "mem": 131072 if i == 1 else 1048576,
                "gpus/nvidia": 1 if i == 1 else 8,
            }
        )
        tasks.append(
            dict(id=i, deps=[i - 1] if i else [], command=cmd, log=str(root / f"stage-{i}.log"), resources=resources)
        )
    receipt = submit_graph(tasks, name=root.name, cwd=plan["source"], environment=env, output=root)
    atomic(root / "campaign-status.json", dict(state="queued", time=time.time(), **receipt))
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("action", choices=("prepare", "gate", "validate-gpu", "run-arm", "submit"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--predecessor", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root, args.baseline.resolve(), args.source.resolve(), args.predecessor.resolve())
    else:
        try:
            {"gate": gate, "validate-gpu": validate_gpu, "run-arm": run_arm, "submit": submit}[args.action](root)
        except Exception:
            if args.action != "submit":
                atomic(root / "campaign-status.json", dict(state="failed", stage=args.action, time=time.time()))
            raise


if __name__ == "__main__":
    main()
