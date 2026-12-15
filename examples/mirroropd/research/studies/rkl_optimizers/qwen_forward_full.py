# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Train Qwen Full with optimized forward KL, matched to historical reverse Full."""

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

ARM = "qwen4bi-forward-kl-full"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_forward_full"


def check_panel(setting):
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Fixed Qwen heldout changed")


def prepare(root, baseline, source):
    if root.exists():
        raise FileExistsError(root)
    setting = json.loads((baseline / "setting.json").read_text())
    if setting["pair"] != "qwen4bi" or setting["budget"] is not None or setting["updates"] != 160:
        raise ValueError("Expected actual Qwen Full 160-update baseline")
    check_panel(setting)
    config = OmegaConf.load(baseline / "config.yaml")
    run = root / ARM
    changes = {
        "distillation.distillation_loss.loss_mode": "full_forward_kl",
        "distillation.distillation_loss.mirror": None,
        "trainer.experiment_name": f"{ARM}-{root.name}",
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.evaluation.output": str(run / "evaluation-256-64"),
        "trainer.validation_data_dir": str(run / "validation"),
        "trainer.resume_mode": "disable",
        "trainer.resume_from_path": None,
        "ray_kwargs.ray_init._temp_dir": short_ray_temp(root, ARM),
    }
    operational_env = dict(
        VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
        WANDB_DIR=str(run / "tracking"),
        SWANLAB_MODE="cloud",
        SWANLAB_LOG_DIR=str(run / "swanlog"),
        RAY_enable_worker_prestart="0",
        RAY_prestart_worker_first_driver="0",
        TRITON_CACHE_DIR=str(root / "cache/triton"),
        TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
        VLLM_CACHE_ROOT=str(root / "cache/vllm"),
    )
    for key, value in operational_env.items():
        changes[f"ray_kwargs.ray_init.runtime_env.env_vars.{key}"] = value
    for key, value in changes.items():
        OmegaConf.update(config, key, value, force_add=True)
    bind_runtime_source(config, source)
    run.mkdir(parents=True)
    OmegaConf.save(config, run / "config.yaml")
    setting.update(
        name=ARM,
        baseline=str(baseline),
        source=str(source),
        runtime_source=str(source),
        objective="KL(teacher || student)",
        config_overrides=changes,
        initialization="original Qwen student; fresh AdamW, not RKL checkpoint continuation",
    )
    atomic(run / "setting.json", setting)
    plan = dict(
        source=str(source),
        baseline=str(baseline),
        arms=[[ARM, 16]],
        selected_arms=[ARM],
        kind="prefix_budget_longrun",
        heldout="unchanged initial256+teacher64",
        scientific_changes=["full-vocabulary reverse KL -> full-vocabulary forward KL"],
        matched="Qwen3-1.7B/Qwen3-4B-Instruct-2507; batch64; reuse16; 10 outers; lr1e-6; cap16384",
        comparison="same fixed histories and applied update; fresh rollouts diverge as student changes",
    )
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)
    atomic(
        root / "automation-policy.json",
        dict(
            user_authorized=True,
            instructions=(
                "Scope ONLY Qwen forward-KL Full and its comparisons. Diagnose and retry failed OWNED work; "
                "preserve outputs, settings and heldout; never restart healthy trainers or unrelated jobs. "
                "SwanLab online. One 1200s active hook, silent queued, one terminal check. "
                "At completion verify guardian all8 reclaim and handoff-state/error in evaluation root. "
                "Compare RKL Full at matching outer/applied update: both heldout banks, signed reductions "
                "from fixed initial and this outer inner0, generated/retained length and tokens, "
                "completed-outer rollout/update_actor/outer time; heldout time included in update_actor "
                "must not be counted twice. Missing metrics stay missing. "
                "Prioritize exact first10/100/5%, prefix-position and high-KL weak-gradient token comparisons. "
                "Benchmark evaluation may follow mechanistic analysis. All10 checkpoints must eventually "
                "receive MATH500x4 AMC23x16 AIME24x16. Do not change active frozen source."
            ),
        ),
    )


def validate_gpu(root):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Forward KL validation requires an assigned GPU")
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/trainer/distillation/test_forward_vocab_on_gpu.py"], check=True
    )
    atomic(root / "gpu-validation.json", dict(state="complete", time=time.time()))


def run_arm(root):
    if not (root / "gpu-validation.json").exists():
        raise RuntimeError("Missing forward KL CUDA preflight")
    run = root / ARM
    setting = json.loads((run / "setting.json").read_text())
    check_panel(setting)
    config = OmegaConf.load(run / "config.yaml")
    env = dict(os.environ, **dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    if not env.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online tracking credential was not propagated")
    env.update(RAY_ADDRESS="local", SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir, PYTHONUNBUFFERED="1")
    atomic(root / "campaign-status.json", dict(state="training", time=time.time(), arm=ARM))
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
        cwd=setting["source"],
        env=env,
        check=True,
    )
    evidence = validate_completion(run, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64})
    atomic(run / "training-completed.json", dict(evidence, time=time.time()))
    atomic(root / "campaign-status.json", dict(state="complete", time=time.time(), arm=ARM))


def submit(root):
    from gpu_guard.scheduler import submit_graph

    plan = json.loads((root / "campaign-plan.json").read_text())
    env = dict(OmegaConf.load(root / ARM / "config.yaml").ray_kwargs.ray_init.runtime_env.env_vars)
    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online tracking credential unavailable; no job submitted")
    env.update(
        SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"],
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    tasks = []
    for i, action in enumerate(["validate-gpu", "run-arm"]):
        command = [
            sys.executable,
            "-m",
            "gpu_guard",
            "run",
            "--log",
            str(root / f"stage-{i}-worker.log"),
            "--",
            sys.executable,
            "-m",
            MODULE,
            "--root",
            str(root),
            action,
        ]
        tasks.append(
            dict(
                id=i,
                deps=[0] if i else [],
                command=command,
                log=str(root / f"stage-{i}.log"),
                resources={
                    "cpus": 12 if i == 0 else 120,
                    "mem": 131072 if i == 0 else 1048576,
                    "gpus/nvidia": 1 if i == 0 else 8,
                },
            )
        )
    receipt = submit_graph(tasks, name=root.name, cwd=plan["source"], environment=env, output=root)
    atomic(root / "campaign-status.json", dict(state="queued", time=time.time(), **receipt))
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("action", choices=["prepare", "submit", "validate-gpu", "run-arm"])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == "prepare":
            prepare(root, args.baseline.resolve(), args.source.resolve())
        else:
            {"submit": submit, "validate-gpu": validate_gpu, "run-arm": run_arm}[args.action](root)
    except Exception:
        if args.action in {"validate-gpu", "run-arm"}:
            atomic(root / "campaign-status.json", dict(state="failed", stage=args.action, time=time.time()))
        raise


if __name__ == "__main__":
    main()
