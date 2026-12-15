# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched Qwen KL/LR controls with dual fixed-bank readouts only at outer boundaries."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from ..reuse_budget.reuse_compare import atomic
from ..reuse_budget.reuse_validation import validate_completion
from .qwen_forward_full import check_panel
from .topk_matched_sweep import bind_runtime_source, short_ray_temp

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_kl_outer"
UPDATES = 160
BATCH = 64
ARMS = (
    ("qwen4bi-fkl-outer-lr1e6", "full_forward_kl", 1e-6),
    ("qwen4bi-fkl-outer-lr3e7", "full_forward_kl", 3e-7),
    ("qwen4bi-rkl-outer-lr1e6", "mirror", 1e-6),
)


def read(path):
    return json.loads(Path(path).read_text())


def prepare(root, baseline, source, repository):
    if root.exists():
        raise FileExistsError(root)
    setting = read(baseline / "setting.json")
    check_panel(setting)
    if setting["pair"] != "qwen4bi" or setting["budget"] is not None:
        raise ValueError("Expected Qwen Full baseline")
    root.mkdir(parents=True)
    for arm, objective, lr in ARMS:
        run = root / arm
        run.mkdir()
        config = OmegaConf.load(baseline / "config.yaml")
        changes = {
            "actor_rollout_ref.actor.optim.lr": lr,
            "data.train_batch_size": BATCH,
            "actor_rollout_ref.actor.ppo_mini_batch_size": BATCH,
            "trainer.total_training_steps": UPDATES,
            "trainer.update_budget.total": UPDATES,
            "trainer.update_budget.eval_every": UPDATES,
            "distillation.distillation_loss.loss_mode": objective,
            "trainer.experiment_name": f"{arm}-{root.name}",
            "trainer.default_local_dir": str(run / "checkpoints"),
            "trainer.evaluation.output": str(run / "evaluation-256-64"),
            "trainer.evaluation.heldout_cadence": "outer",
            "trainer.validation_data_dir": str(run / "validation"),
            "trainer.rollout_data_dir": str(run / "rollouts"),
            "trainer.resume_mode": "disable",
            "trainer.resume_from_path": None,
            "ray_kwargs.ray_init._temp_dir": short_ray_temp(root, arm),
        }
        if objective == "full_forward_kl":
            changes["distillation.distillation_loss.mirror"] = None
        for key, value in changes.items():
            OmegaConf.update(config, key, value, force_add=True)
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        for key in ["SWANLAB_RUN_ID", "SWANLAB_API_KEY"]:
            env.pop(key, None)
        env.update(
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
            SWANLAB_MODE="cloud",
            SWANLAB_LOG_DIR=str(run / "swanlog"),
            WANDB_DIR=str(run / "tracking"),
            RAY_enable_worker_prestart="0",
            RAY_prestart_worker_first_driver="0",
            TRITON_CACHE_DIR=str(root / "cache/triton"),
            TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
            VLLM_CACHE_ROOT=str(root / "cache/vllm"),
        )
        bind_runtime_source(config, source)
        OmegaConf.save(config, run / "config.yaml")
        atomic(
            run / "setting.json",
            dict(
                setting,
                name=arm,
                source=str(source),
                runtime_source=str(source),
                baseline=str(baseline),
                objective=objective,
                lr=lr,
                batch=BATCH,
                updates=UPDATES,
                additional_updates=UPDATES,
                outers=UPDATES // 16,
                checkpoint_policy="every16 updates; all model snapshots, latest full recovery",
                config_overrides=changes,
                heldout_cadence="initial plus completed outer only; dual RKL/FKL",
                initialization="original student and fresh AdamW",
            ),
        )
    plan = dict(
        source=str(source),
        repository=str(repository),
        baseline=str(baseline),
        arms=[[arm, 16] for arm, _, _ in ARMS],
        selected_arms=[arm for arm, _, _ in ARMS],
        kind="prefix_budget_longrun",
        updates=UPDATES,
        batch=BATCH,
        heldout_updates=list(range(0, UPDATES + 1, 16)),
        heldout="unchanged fixed initial256+teacher64, original population source weighting",
        question="Does reducing FKL step size improve fixed-history FKL/RKL without losing math accuracy?",
        comparison="same current frozen source, fresh optimizer; rollouts diverge across arms",
        expected_heldout_states=UPDATES // 16 + 1,
        tracking="SwanLab online",
    )
    atomic(root / "campaign-plan.json", plan)
    atomic(root / "weight-sweep-plan.json", plan)
    atomic(
        root / "automation-policy.json",
        dict(
            user_authorized=True,
            instructions=(
                "Scope only this Qwen FKL/RKL learning-rate control and its 30 checkpoint evaluations. "
                "Read heldout RKL and FKL at initial and completed outer only; no inner scoring. "
                "Preserve all successful outputs and fixed histories; "
                "do not stop unrelated jobs or change frozen source. "
                "Diagnose and retry failed owned work only from compatible committed checkpoints. "
                "SwanLab online. One 1200-second active hook; queued silent; one terminal check. "
                "Verify guardian reclaim before resubmission. All saved checkpoints eventually get "
                "MATH500x4 AMC23x16 AIME24x16; reconcile handoff errors and update actual repository accuracy report."
            ),
        ),
    )
    atomic(root / "campaign-status.json", dict(state="prepared", time=time.time()))


def preflight(root):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/trainer/distillation/test_forward_vocab_on_gpu.py",
            "tests/trainer/distillation/test_dual_kl_readout_on_gpu.py",
        ],
        check=True,
    )
    atomic(root / "gpu-validation.json", dict(state="complete", time=time.time()))


def run_arm(root, arm):
    if arm not in {a[0] for a in ARMS} or not (root / "gpu-validation.json").is_file():
        raise ValueError("Unknown arm or missing CUDA validation")
    run = root / arm
    setting = read(run / "setting.json")
    check_panel(setting)
    config = OmegaConf.load(run / "config.yaml")
    if config.trainer.evaluation.heldout_cadence != "outer":
        raise ValueError("Inner heldout scoring was not authorized")
    env = dict(os.environ, **dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    if not env.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online credential absent")
    env.update(RAY_ADDRESS="local", SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir)
    atomic(root / "campaign-status.json", dict(state="training", arm=arm, time=time.time()))
    subprocess.run(
        [sys.executable, "-m", f"{__package__}.reuse_compare", "--root", str(root), "train", "--arm", arm],
        cwd=setting["source"],
        env=env,
        check=True,
    )
    evidence = validate_completion(
        run,
        origin=0,
        target=UPDATES,
        banks={"public_initial": 256, "public_teacher": 64},
        readout_steps=list(range(0, UPDATES + 1, 16)),
    )
    events = sorted((run / "evaluation-256-64/events").glob("*/manifest.json"))
    if len(events) != UPDATES // 16 + 1:
        raise ValueError("Missing initial or completed-outer readouts")
    for path in events:
        event = read(path)
        metrics = event["metadata"]["metrics"]
        for bank, n in (("public_initial", 256), ("public_teacher", 64)):
            stem = f"eval/fkl_256_64/{bank}/all"
            if metrics.get(stem + "/valid_rows") != n or metrics.get(stem + "/invalid_rows") != 0:
                raise ValueError("Incomplete FKL bank")
    atomic(run / "training-completed.json", dict(evidence, dual_kl_states=len(events), time=time.time()))
    atomic(root / "campaign-status.json", dict(state="arm_complete", arm=arm, time=time.time()))


def handoff(root):
    # Frozen source snapshots do not contain the repository's virtualenv.
    os.environ["MIRROR_EVAL_PYTHON"] = sys.executable
    from examples.mirroropd.launchers import checkpoint_accuracy as evaluation

    plan, manifest = read(root / "campaign-plan.json"), read(root / "checkpoint-manifest.json")
    out = Path(manifest["output"])
    out.mkdir(exist_ok=True)
    try:
        for arm, _, _ in ARMS:
            read(root / arm / "training-completed.json")
        for item in manifest["checkpoints"]:
            atomic(out / "handoff-state.json", dict(phase="exporting", label=item["label"], time=time.time()))
            target = out / "checkpoints" / item["label"]
            if not (target / "evaluation.json").exists():
                evaluation.prepare(
                    target, Path(item["checkpoint"]), item["update"], item["label"], Path(manifest["dataset_root"])
                )
            identity = read(target / "source.json")
            if identity["checkpoint"] != item["checkpoint"] or identity["optimizer_update"] != item["update"]:
                raise ValueError("Checkpoint export identity differs")
        tasks = [
            dict(label=i["label"], config=str(out / "checkpoints" / i["label"] / "evaluation.json"))
            for i in manifest["checkpoints"]
        ]
        atomic(out / "request.json", dict(tasks=tasks))
        atomic(out / "automation-policy.json", read(root / "automation-policy.json"))
        environment = dict(
            PYTHONPATH=f"{plan['source']}:{Path(plan['repository']).parent}/cluster_tools",
            MIRROR_EVAL_PYTHON=sys.executable,
            SWANLAB_MODE="cloud",
        )
        receipt = evaluation.submit(out, environment=environment)
        atomic(out / "handoff-state.json", dict(phase="evaluating", job=receipt["job_id"], time=time.time()))
        observer_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=f"{plan['repository']}:{Path(plan['repository']).parent}/cluster_tools",
        )
        command = [
            sys.executable,
            "-m",
            "examples.mirroropd.launchers.checkpoint_accuracy_observer",
            "--root",
            str(out),
        ]
        with (out / "observer.log").open("ab") as log:
            observer = subprocess.Popen(
                command,
                cwd=plan["repository"],
                env=observer_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        atomic(out / "observer-receipt.json", dict(pid=observer.pid, interval=1200, command=command))
        atomic(root / "handoff-state.json", dict(phase="evaluating", output=str(out), job=receipt["job_id"]))
        atomic(root / "campaign-status.json", dict(state="complete", time=time.time()))
    except Exception as exc:
        atomic(out / "handoff-error.json", dict(error=repr(exc), time=time.time()))
        raise


def submit(root):
    from gpu_guard.scheduler import submit_graph

    plan = read(root / "campaign-plan.json")
    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online credential unavailable; no submission")
    config = OmegaConf.load(root / ARMS[0][0] / "config.yaml")
    env = dict(config.ray_kwargs.ray_init.runtime_env.env_vars)
    env.update(
        PYTHONPATH=f"{plan['source']}:{Path(plan['repository']).parent}/cluster_tools",
        SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"],
        SWANLAB_MODE="cloud",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    for key in ("CODEX_THREAD_ID", "CODEX_QUEUE_REMOTE"):
        if key in os.environ:
            env[key] = os.environ[key]
    tasks = []
    stages = [("preflight", None), *[("run-arm", arm) for arm, _, _ in ARMS], ("handoff", None)]
    if plan.get("after_jobs"):
        stages.insert(0, ("wait-prior", None))
    for i, (action, arm) in enumerate(stages):
        command = [sys.executable, "-m", MODULE, "--root", str(root), action]
        if arm:
            command += ["--arm", arm]
        if action not in {"handoff", "wait-prior"}:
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
        task = dict(
            id=i,
            command=command,
            log=str(root / f"stage-{i}.log"),
            resources={
                "cpus": 1
                if action == "wait-prior"
                else (32 if action == "handoff" else (12 if action == "preflight" else 120)),
                "mem": 8192
                if action == "wait-prior"
                else (262144 if action == "handoff" else (131072 if action == "preflight" else 1048576)),
                **(
                    {"gpus/nvidia": 1 if action == "preflight" else 8}
                    if action not in {"handoff", "wait-prior"}
                    else {}
                ),
            },
        )
        if i:
            task["deps"] = [i - 1]
        if action in {"handoff", "wait-prior"}:
            task["env"] = {"CUDA_VISIBLE_DEVICES": ""}
        tasks.append(task)
    receipt = submit_graph(tasks, name=root.name, cwd=plan["source"], environment=env, output=root)
    out = root.with_name(root.name + "-evaluations")
    manifest = dict(
        server_uid=receipt["server_uid"],
        after_jobs=[receipt["job_id"]],
        output=str(out),
        dataset_root=str(Path(plan["repository"]) / "runs/reuse-compare-20261124/shared/questions"),
        checkpoints=[
            dict(
                label=f"{arm}-u{u:03d}", update=u, checkpoint=str(root / arm / "checkpoints" / f"global_step_{u // 16}")
            )
            for arm, _, _ in ARMS
            for u in range(16, UPDATES + 1, 16)
        ],
    )
    atomic(root / "checkpoint-manifest.json", manifest)
    atomic(root / "campaign-status.json", dict(state="queued", time=time.time(), **receipt))
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("action", choices=["prepare", "submit", "preflight", "run-arm", "handoff"])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--arm")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root, args.baseline.resolve(), args.source.resolve(), args.repository.resolve())
    elif args.action == "run-arm":
        run_arm(root, args.arm)
    else:
        {"submit": submit, "preflight": preflight, "handoff": handoff}[args.action](root)


if __name__ == "__main__":
    main()
