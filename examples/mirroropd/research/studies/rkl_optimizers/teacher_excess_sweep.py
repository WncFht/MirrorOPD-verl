# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Queue frozen teacher-excess B512 ablations after the owned checkpoint evaluations."""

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

ARMS = (("justrl-excess-r512", "justrl-budget1024"), ("qwen4bi-excess-r512", "qwen4bi-full"))


def prepare(root, baseline_root, source, *, normalization="none", predecessor_root=None):
    root, baseline_root, source = [Path(p).resolve() for p in (root, baseline_root, source)]
    if root.exists():
        raise FileExistsError(f"Refuse to overwrite sweep: {root}")
    if normalization not in ("none", "batch_mean"):
        raise ValueError("Normalization must be none or batch_mean")
    pending = []
    for name, baseline in ARMS:
        old = baseline_root / baseline
        config = OmegaConf.load(old / "config.yaml")
        setting = json.loads((old / "setting.json").read_text())
        panel = Path(setting["heldout_panel"])
        if hashlib.sha256(panel.read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
            raise ValueError(f"Historical heldout changed: {panel}")
        run = root / name
        changes = {
            "distillation.distillation_loss.full_vocab.teacher_excess_budget": 512.0,
            "distillation.distillation_loss.full_vocab.teacher_excess_signal": "r",
            "distillation.distillation_loss.full_vocab.training_prefix_budget": None,
            "distillation.distillation_loss.full_vocab.prefix_weighting": "none",
            "distillation.distillation_loss.full_vocab.prefix_normalization": normalization,
            "distillation.distillation_loss.full_vocab.prefix_statistics": False,
            "distillation.distillation_loss.full_vocab.prefix_statistics_topk": [],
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
            budget=None,
            teacher_excess_budget=512,
            teacher_excess_signal="r",
            behavior_verified=False,
            forward_implementation=config.actor_rollout_ref.actor.fsdp_config.forward_implementation,
            baseline_config=str(old / "config.yaml"),
            runtime_source=str(source),
            baseline_source=setting.get("source"),
            baseline_source_commit=setting.get("source_commit"),
            source=str(source),
            source_manifest=str(root / "source-manifest.json"),
            weighting={
                "signal": "R",
                "reference": "teacher; expectation under pre-update reconstructed rollout distribution",
                "rule": "exp(-R_previous/512)",
                "exclusive": True,
                "frozen_across_reuse": True,
                "normalization": normalization,
                "denominator": (
                    "global optimizer-batch weight mass"
                    if normalization == "batch_mean"
                    else "original valid response tokens"
                ),
            },
            config_overrides=changes,
            initialization="original model weights; fresh optimizer; no checkpoint continuation",
            tracking="SwanLab online plus file metrics; authenticated queued workers",
        )
        pending.append((run, config, setting))
    root.mkdir(parents=True)
    for run, config, setting in pending:
        run.mkdir()
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
    plan = dict(
        source=str(source),
        predecessor=dict(job=119, server_uid="ERbOYp", root=str(baseline_root / "qwen50-evaluations")),
        arms=[[name, 16] for name, _ in ARMS],
        selected_arms=[name for name, _ in ARMS],
        order="all 50 evaluations and reclaim receipts -> guarded CUDA validation -> JustRL -> Qwen",
        heldout="exact historical initial256+teacher64 within each pair; no cross-pair mixing",
    )
    plan["normalization"] = normalization
    if predecessor_root is not None:
        previous = Path(predecessor_root).resolve()
        receipt = json.loads((previous / "hq-job.json").read_text())
        plan["predecessor"] = dict(job=receipt["job_id"], server_uid=receipt["server_uid"], root=str(previous))
        plan["order"] = "all selected checkpoint evaluations and verified reclaim -> CUDA validation -> JustRL -> Qwen"
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)


def gate(root):
    """CPU-only external predecessor gate; never reserve a GPU while waiting."""
    from gpu_guard.scheduler import server_dir, wait_job

    plan = json.loads((root / "campaign-plan.json").read_text())
    predecessor = plan["predecessor"]
    access = json.loads((server_dir() / "hq-current/access.json").read_text())
    if access["server_uid"] != predecessor["server_uid"]:
        raise RuntimeError("HQ server identity changed; predecessor cannot be inferred")
    if wait_job(predecessor["job"]) != 0:
        raise RuntimeError("Owned checkpoint evaluation failed; no new experiment starts")
    evaluation = Path(predecessor["root"])
    request = json.loads((evaluation / "request.json").read_text())
    completed = []
    for task in request["tasks"]:
        config = json.loads(Path(task["config"]).read_text())
        result = Path(config["output"])
        receipt = json.loads((result / "complete.json").read_text())
        if receipt.get("responses") != 3120 or receipt.get("scores") != 3120:
            raise RuntimeError(f"Incomplete predecessor checkpoint: {task['label']}")
        completed.append(task["label"])
    if not completed:
        raise RuntimeError("Predecessor has no checkpoint tasks")
    atomic(
        root / "predecessor-gate.json",
        dict(state="complete", time=time.time(), checkpoints=len(completed), job=predecessor["job"], labels=completed),
    )
    validate_logging(root)


def validate_logging(root):
    """Exercise the actual logger without a TTY before reserving any GPU."""
    for arm, _ in ARMS:
        config = OmegaConf.load(root / arm / "config.yaml")
        if config.ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_MODE != "cloud":
            raise ValueError("Queued training requires SwanLab online in the Ray worker environment")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SWANLAB_MODE="cloud", OMP_NUM_THREADS="1")
    env["SWANLAB_LOG_DIR"] = str(root / "logging-preflight")
    if not env.get("SWANLAB_API_KEY"):
        raise RuntimeError("SwanLab online credential missing")
    code = (
        "from verl.utils.tracking import Tracking; "
        "logger = Tracking(project_name='mirroropd-preflight', experiment_name='online-startup', "
        "default_backend=['swanlab'], config={}); logger.log({'preflight/ok': 1}, step=0); "
        "logger.finish()"
    )
    with (root / "logging-preflight.log").open("w") as stream:
        subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=180,
        )
    atomic(root / "logging-validation.json", dict(state="complete", time=time.time(), mode="cloud", tty=False))


def validate_gpu(root):
    import torch

    from verl.trainer.distillation.prefix_statistics import paired_statistics

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA validation cannot be skipped before training")
    source = Path(json.loads((root / "campaign-plan.json").read_text())["source"])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/trainer/distillation/test_teacher_excess.py",
            "tests/trainer/distillation/test_prefix_normalization_on_cpu.py",
            "--junitxml",
            str(root / "gpu-validation.xml"),
        ],
        cwd=source,
        check=True,
    )
    # Compare only reduction overhead at realistic vocabulary width; this is not
    # an end-to-end training throughput measurement or a prediction of speedup.
    z = torch.randn(128, 151936, device="cuda", dtype=torch.float32)
    actions = torch.arange(128, device="cuda")
    p = z + torch.randn_like(z) * 0.5

    def dense():
        logq = z.log_softmax(-1)
        q = logq.exp()
        u = (-logq + (q * logq).sum(-1, keepdim=True)).clamp_min(0)
        return ((p.softmax(-1) - q) * u).sum(-1).clamp_min(0)

    torch.testing.assert_close(paired_statistics(p, z, actions)[:, 6].clamp_min(0), dense(), atol=2e-5, rtol=2e-5)
    timings = {}
    for name, compute in (
        ("fused", lambda: paired_statistics(p, z, actions)[:, 6].clamp_min(0)),
        ("dense_pseudocode", dense),
    ):
        for _ in range(3):
            compute()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(10):
            compute()
        end.record()
        end.synchronize()
        timings[name] = dict(
            milliseconds_per_128_rows=begin.elapsed_time(end) / 10,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    atomic(
        root / "gpu-validation.json",
        dict(state="complete", time=time.time(), device=torch.cuda.get_device_name(), reduction_only_benchmark=timings),
    )


def run_arm(root, arm):
    if arm not in [name for name, _ in ARMS] or not (root / "gpu-validation.json").is_file():
        raise ValueError("An explicitly selected, GPU-validated arm is required")
    run = root / arm
    setting = json.loads((run / "setting.json").read_text())
    if hashlib.sha256(Path(setting["heldout_panel"]).read_bytes()).hexdigest() != setting["heldout_panel_sha256"]:
        raise ValueError("Fixed heldout changed before execution")
    config = OmegaConf.load(run / "config.yaml")
    env = dict(os.environ)
    env.update(dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    env.update(
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAY_ADDRESS="local",
        SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir,
        SWANLAB_LOG_DIR=str(run / "swanlog"),
        SWANLAB_LAUNCHER=sys.executable,
        SWANLAB_MODE="cloud",
    )
    # Ray actors receive their explicit runtime_env, separately from the driver.
    if config.ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_MODE != env["SWANLAB_MODE"]:
        raise ValueError("Driver and Ray worker SwanLab modes disagree")
    if not env.get("SWANLAB_API_KEY"):
        raise RuntimeError("SwanLab online credential missing")
    atomic(root / "campaign-status.json", dict(state="training", arm=arm, time=time.time()))
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.mirroropd.research.studies.reuse_budget.reuse_compare",
                "--root",
                str(root),
                "train",
                "--arm",
                arm,
            ],
            cwd=setting["runtime_source"],
            env=env,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        atomic(
            root / "campaign-status.json", dict(state="failed", arm=arm, time=time.time(), returncode=error.returncode)
        )
        raise
    evidence = validate_completion(run, origin=0, target=160, banks={"public_initial": 256, "public_teacher": 64})
    atomic(run / "training-completed.json", dict(evidence, time=time.time()))
    atomic(
        root / "campaign-status.json",
        dict(state="complete" if arm == ARMS[-1][0] else "between_arms", arm=arm, time=time.time()),
    )


def submit(root):
    from gpu_guard.scheduler import submit_graph

    plan = json.loads((root / "campaign-plan.json").read_text())
    source = Path(plan["source"])
    config = OmegaConf.load(root / ARMS[0][0] / "config.yaml")
    env = dict(config.ray_kwargs.ray_init.runtime_env.env_vars)
    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("SwanLab online credential missing; not submitting")
    env.update(SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"], SWANLAB_MODE="cloud")
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    module = "examples.mirroropd.research.studies.rkl_optimizers.teacher_excess_sweep"
    tasks = []
    for i, action in enumerate(("gate", "validate-gpu", *[a for a, _ in ARMS])):
        command = [sys.executable, "-m", module, "--root", str(root)]
        command += [action] if i < 2 else ["run-arm", "--arm", action]
        if i:
            command = [
                sys.executable,
                "-m",
                "gpu_guard",
                "run",
                "--log",
                str(root / f"stage-{i}-worker.log"),
                "--",
                *command,
            ]
        tasks.append(
            dict(
                id=i,
                deps=[i - 1] if i else [],
                command=command,
                log=str(root / f"stage-{i}.log"),
                resources={"cpus": 1, "mem": 4096}
                if not i
                else {
                    "cpus": 12 if i == 1 else 120,
                    "mem": 131072 if i == 1 else 1048576,
                    "gpus/nvidia": 1 if i == 1 else 8,
                },
            )
        )
    receipt = submit_graph(tasks, name=root.name, cwd=source, environment=env, output=root)
    atomic(root / "campaign-status.json", dict(state="queued", time=time.time(), **receipt))
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "gate", "validate-gpu", "run-arm", "submit"))
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--normalization", choices=("none", "batch_mean"), default="none")
    parser.add_argument("--predecessor-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(
            root,
            args.baseline_root,
            args.source,
            normalization=args.normalization,
            predecessor_root=args.predecessor_root,
        )
    elif args.action == "run-arm":
        run_arm(root, args.arm)
    else:
        try:
            {"gate": gate, "validate-gpu": validate_gpu, "submit": submit}[args.action](root)
        except Exception:
            if args.action in ("gate", "validate-gpu"):
                atomic(root / "campaign-status.json", dict(state="failed", stage=args.action, time=time.time()))
            raise


if __name__ == "__main__":
    main()
