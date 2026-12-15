# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""10-outer (u160) Scheme A Logit-Fusion annealing hysteresis test on Qwen3-1.7B <- Qwen3-4B-Instruct-2507.

Matches the exact baseline setting of runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16
(lr=1e-6 constant, eps=1e-8, betas=[0.9, 0.999], wd=0.01, clip=1.0, batch=256, reuse=16, cap=16384, seed=42),
so existing qwen4bi-rkl-full-b256-r16-u080/u160 serves directly as the pure-student baseline (zero rerun).

Two annealed logit-fusion arms:
  - lf-0.2-to-0: outer 0..4 linearly anneal alpha 0.20 -> 0.00; outer 5..9 pure current (alpha=0.0)
  - lf-0.5-to-0: outer 0..4 linearly anneal alpha 0.50 -> 0.00; outer 5..9 pure current (alpha=0.0)

Usage::

    DRIVER=examples.mirroropd.research.studies.coherence_plateau.plateau_rootcause.qwen_logit_fusion_hysteresis
    .venv-vllm028/bin/python -m "$DRIVER" prepare --root runs/qwen-lf-hysteresis-20261209
    .venv-vllm028/bin/python -m "$DRIVER" submit --root runs/qwen-lf-hysteresis-20261209
    .venv-vllm028/bin/python -m "$DRIVER" summarize --root runs/qwen-lf-hysteresis-20261209
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from examples.mirroropd.paths import REPO_ROOT
from examples.mirroropd.research.studies.reuse_budget.rprox_5outer_pilot import (
    digest,
    freeze_source,
    read,
    require_online,
    verify_source,
    write,
)
from verl.experimental.rollout_policy.plan import RolloutPolicyConfig

REPOSITORY = REPO_ROOT
MODULE = "examples.mirroropd.research.studies.coherence_plateau.plateau_rootcause.qwen_logit_fusion_hysteresis"
BASE_RUN = REPOSITORY / "runs/qwen-full-kl-b256-r16-960u-20261204"
RKL_BASELINE = BASE_RUN / "qwen4bi-rkl-full-b256-r16"

UPDATES, BATCH, REUSE, OUTERS, SAVE_EVERY = 160, 256, 16, 10, 80
HELDOUT_STEPS = list(range(0, UPDATES + 1, REUSE))

ARMS = {
    "lf-0.2-to-0": dict(base=RKL_BASELINE, start_alpha=0.2, anneal_outers=5, loss_label="Full-RKL"),
    "lf-0.5-to-0": dict(base=RKL_BASELINE, start_alpha=0.5, anneal_outers=5, loss_label="Full-RKL"),
}


def execution_env(root, arm=None):
    plan = read(root / "campaign-plan.json")
    config = OmegaConf.load(root / (arm or plan["selected_arms"][0]) / "config.yaml")
    env = dict(os.environ, **dict(config.ray_kwargs.ray_init.runtime_env.env_vars))
    env.update(
        SWANLAB_MODE="cloud",
        RAY_ADDRESS="local",
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        SMOKE_RAY_TMPDIR=config.ray_kwargs.ray_init._temp_dir,
    )
    return env


def verify_dual_kl(run):
    states = {}
    for path in (run / "evaluation-256-64/events").glob("*/manifest.json"):
        event = read(path)
        if event.get("status") != "complete":
            continue
        meta = event["metadata"]
        metrics = meta["metrics"]
        for kind in ("rkl", "fkl"):
            for bank, n in (("public_initial", 256), ("public_teacher", 64)):
                stem = f"eval/{kind}_256_64/{bank}/all/"
                if (
                    metrics.get(stem + "valid_rows") != n
                    or metrics.get(stem + "invalid_rows") != 0
                    or not math.isfinite(metrics.get(stem + "question_mean", math.nan))
                ):
                    raise ValueError(f"Incomplete dual KL: {path}: {stem}")
        step = meta["optimizer_steps"]
        if step in states:
            raise ValueError(f"Duplicate KL coordinate u{step}")
        states[step] = metrics
    if set(states) != set(HELDOUT_STEPS):
        raise ValueError(f"Expected outer-only KL states {HELDOUT_STEPS}, got {sorted(states)}")
    return states


def prepare(root, *, arms=None, source=None, repository=REPOSITORY):
    """Resolve fresh configs without GPU allocation; freeze source outside repo and /tmp."""
    import pyarrow.parquet as pq

    root, repository = Path(root).resolve(), Path(repository).resolve()
    selected = list(ARMS if arms is None else arms)
    if not selected or len(set(selected)) != len(selected) or set(selected) - ARMS.keys():
        raise ValueError("Select unique known arms")
    if root.exists():
        raise FileExistsError(root)

    original = read(repository / "runs/prefix-budget-followup-20261201/qwen4bi-full/setting.json")
    rkl_base = OmegaConf.load(RKL_BASELINE / "config.yaml")
    paths = [Path(p) for p in rkl_base.data.train_files]
    if sum(pq.ParquetFile(p).metadata.num_rows for p in paths) != 16919:
        raise ValueError("Expected the cleaned deduplicated 16,919-row DAPO pool")
    panel = Path(rkl_base.trainer.evaluation.compact_panel)
    if digest(panel) != original["heldout_panel_sha256"]:
        raise ValueError("Fixed heldout panel changed")

    if source is None:
        source = repository.parent / "frozen-sources" / root.name
        freeze_source(repository, source)
    source = Path(source).resolve()
    verify_source(source)
    root.mkdir(parents=True)

    for arm in selected:
        spec = ARMS[arm]
        run = root / arm
        run.mkdir()
        base = OmegaConf.load(spec["base"] / "config.yaml")
        config = OmegaConf.create(OmegaConf.to_container(base, resolve=False))
        ray_dir = "/dev/shm/rp-lf-" + hashlib.sha256(str(run).encode()).hexdigest()[:10]

        rp_dict = {
            "mode": "token_mixture",
            "model": None,
            "left": {"kind": "current"},
            "right": {"kind": "teacher"},
            "right_weight": {
                "kind": "linear",
                "start": float(spec["start_alpha"]),
                "end": 0.0,
                "steps": int(spec["anneal_outers"]),
                "clock": "outer_step",
            },
            "fusion_space": "logit",
            "micro_batch_size": 4,
            "deadline_seconds": 3600.0,
            "drain_seconds": 60.0,
            "execution": {
                "backend": "vllm_fusion",
                "tensor_parallel_size": 1,
                "max_num_seqs": 32,
                "kv_cache_memory_bytes": 40 * 1024**3,
                "enforce_eager": False,
            },
        }
        parsed_rp = RolloutPolicyConfig.parse(rp_dict)
        schedule_preview = [round(parsed_rp.right_weight.resolve(o, o * REUSE), 4) for o in range(OUTERS)]

        changes = {
            "data.train_batch_size": BATCH,
            "actor_rollout_ref.actor.ppo_mini_batch_size": BATCH,
            "actor_rollout_ref.actor.ppo_epochs": REUSE,
            "rollout_policy": rp_dict,
            "trainer.total_training_steps": UPDATES,
            "trainer.total_epochs": 1,
            "trainer.update_budget": dict(total=UPDATES, eval_every=SAVE_EVERY, save_every=SAVE_EVERY),
            "trainer.save_freq": SAVE_EVERY,
            "trainer.n_gpus_per_node": 8,
            "trainer.nnodes": 1,
            "trainer.logger": ["console", "swanlab", "file"],
            "trainer.experiment_name": f"{root.name}-{arm}",
            "trainer.default_local_dir": str(run / "checkpoints"),
            "trainer.resume_mode": "disable",
            "trainer.resume_from_path": None,
            "trainer.evaluation.output": str(run / "evaluation-256-64"),
            "trainer.evaluation.heldout_cadence": "outer",
            "trainer.evaluation.branch_start_update": 0,
            "trainer.rollout_data_dir": str(run / "rollouts"),
            "trainer.validation_data_dir": str(run / "validation"),
            "ray_kwargs.ray_init._temp_dir": ray_dir,
            "ray_kwargs.ray_init.runtime_env.py_executable": str(repository / ".venv-vllm028/bin/python"),
        }
        for key, value in changes.items():
            OmegaConf.update(config, key, value, force_add=True)
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        for key in ("SWANLAB_API_KEY", "SWANLAB_RUN_ID", "WANDB_MODE"):
            env.pop(key, None)
        env.update(
            SWANLAB_MODE="cloud",
            SWANLAB_LOG_DIR=str(run / "swanlog"),
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
            VERL_ROLLOUT_IPC_NAMESPACE=str(run),
            WANDB_DIR=str(run / "tracking"),
            PYTHONPATH=f"{source}:{repository.parent}/cluster_tools",
            TRITON_CACHE_DIR=str(root / "cache/triton"),
            TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
            VLLM_CACHE_ROOT=str(root / "cache/vllm"),
        )
        OmegaConf.save(config, run / "config.yaml")
        write(
            run / "setting.json",
            dict(
                original,
                name=arm,
                loss_label=spec["loss_label"],
                start_alpha=spec["start_alpha"],
                anneal_outers=spec["anneal_outers"],
                schedule_preview=schedule_preview,
                source=str(source),
                runtime_source=str(source),
                updates=UPDATES,
                batch=BATCH,
                reuse=REUSE,
                outers=OUTERS,
                save_every=SAVE_EVERY,
                initialization="original student and fresh AdamW (Scheme A: matches qwen4bi-rkl-full-b256-r16)",
                config_overrides=changes,
            ),
        )

    plan = dict(
        source=str(source),
        repository=str(repository),
        selected_arms=selected,
        updates=UPDATES,
        batch=BATCH,
        reuse=REUSE,
        outers=OUTERS,
        save_every=SAVE_EVERY,
        raw_training_rows=16919,
        train_data=[dict(path=str(p), sha256=digest(p)) for p in paths],
        heldout_updates=HELDOUT_STEPS,
        on_online_error="raise",
        tracking="SwanLab online",
        arms=[[arm, REUSE] for arm in selected],
    )
    write(root / "campaign-plan.json", plan)
    return plan


def run_arm(root, arm):
    require_online()
    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    if arm not in plan["selected_arms"]:
        raise ValueError("Arm was not prepared")
    verify_source(plan["source"])
    run = root / arm
    if (run / "training-completed.json").exists() or any((run / "checkpoints").glob("global_step_*")):
        raise FileExistsError("Fresh arms cannot restart existing training; preserve committed outputs")
    start = time.time()
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.research.studies.reuse_budget.reuse_compare",
        "--root",
        str(root),
        "train",
        "--arm",
        arm,
    ]
    with (run / "trainer.log").open("x") as stream:
        subprocess.run(
            command,
            cwd=plan["source"],
            env=execution_env(root, arm),
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    from examples.mirroropd.research.studies.reuse_budget.reuse_validation import validate_completion

    evidence = validate_completion(
        run, origin=0, target=UPDATES, banks={"public_initial": 256, "public_teacher": 64}, readout_steps=HELDOUT_STEPS
    )
    verify_dual_kl(run)
    archives = list((run / "rollouts/raw").glob("outer-*/*.json.gz"))
    if not archives:
        raise ValueError("Missing pre-filter token rollout archive")
    for path in archives:
        row = json.loads(gzip.decompress(path.read_bytes()))
        if not row["prompt_ids"] or len(row["response_ids"]) != len(row["response_mask"]):
            raise ValueError(f"Invalid rollout archive: {path}")
        for field in ("response_logprobs", "min_weight_version", "max_weight_version", "rollout_policy"):
            if field not in row:
                raise ValueError(f"Missing rollout provenance {field}: {path}")
    text = (run / "trainer.log").read_text(errors="replace")
    links = re.findall(r"https://swanlab.cn/[^\s\x1b]+/runs/[^\s\x1b]+", text)
    uploaded = "Upload complete:" in text
    if not links or not uploaded or "Upload did not finish:" in text or "Failed to report run finish" in text:
        raise RuntimeError("Training finished but SwanLab cloud link/upload is unverified; preserve outputs")
    write(
        run / "training-completed.json",
        dict(
            evidence,
            elapsed_seconds=time.time() - start,
            rollout_records=len(archives),
            swanlab_links=sorted(set(links)),
            swanlab_upload_verified=uploaded,
        ),
    )


def submit(root, *, priority=0, submit_dir=None):
    """Submit independent 8-GPU tasks (default priority=0 so they queue cleanly behind active probes)."""
    require_online()
    from gpu_guard.scheduler import submit_graph

    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    verify_source(plan["source"])
    python = str(Path(plan["repository"]) / ".venv-vllm028/bin/python")
    tasks = []
    for i, arm in enumerate(plan["selected_arms"]):
        command = [python, "-m", MODULE, "run-arm", "--root", str(root), "--arm", arm]
        tasks.append(
            dict(
                id=i,
                label=arm,
                phase="train",
                priority=priority,
                deps=[],
                command=[python, "-m", "gpu_guard", "run", "--log", str(root / arm / "worker.log"), "--", *command],
                log=str(root / arm / "train.log"),
                resources={"cpus": 120, "mem": 1048576, "gpus/nvidia": 8},
            )
        )
    env = execution_env(root)
    keys = set(OmegaConf.load(root / plan["selected_arms"][0] / "config.yaml").ray_kwargs.ray_init.runtime_env.env_vars)
    keys.update({"SWANLAB_API_KEY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONUNBUFFERED"})
    out = root if submit_dir is None else Path(submit_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return submit_graph(tasks, name=root.name, cwd=plan["source"], environment={k: env[k] for k in keys}, output=out)


def summarize(root):
    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    summary = {}
    for arm in plan["selected_arms"]:
        run = root / arm
        rows = {}
        if (run / "evaluation-256-64/events").exists():
            for path in sorted((run / "evaluation-256-64/events").glob("*/manifest.json")):
                ev = read(path)
                if ev.get("status") != "complete":
                    continue
                m = ev["metadata"]["metrics"]
                u = ev["metadata"]["optimizer_steps"]
                rows[u] = dict(
                    rkl_i=m["eval/rkl_256_64/public_initial/all/question_mean"],
                    rkl_t=m["eval/rkl_256_64/public_teacher/all/question_mean"],
                    fkl_i=m["eval/fkl_256_64/public_initial/all/question_mean"],
                    fkl_t=m["eval/fkl_256_64/public_teacher/all/question_mean"],
                )
        done = read(run / "training-completed.json") if (run / "training-completed.json").exists() else None
        summary[arm] = dict(
            completed=done is not None,
            swanlab_links=done.get("swanlab_links", []) if done else [],
            elapsed_seconds=done.get("elapsed_seconds") if done else None,
            heldout=rows,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--root", type=Path, required=True)
    p_prep.add_argument("--arms", nargs="+", default=None)
    p_prep.add_argument("--source", type=Path, default=None)
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--root", type=Path, required=True)
    p_sub.add_argument("--priority", type=int, default=0)
    p_sub.add_argument("--submit-dir", type=Path, default=None)
    p_run = sub.add_parser("run-arm")
    p_run.add_argument("--root", type=Path, required=True)
    p_run.add_argument("--arm", required=True)
    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        plan = prepare(args.root, arms=args.arms, source=args.source)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    elif args.cmd == "submit":
        res = submit(args.root, priority=args.priority, submit_dir=args.submit_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "run-arm":
        run_arm(args.root, args.arm)
    elif args.cmd == "summarize":
        summarize(args.root)


if __name__ == "__main__":
    main()
