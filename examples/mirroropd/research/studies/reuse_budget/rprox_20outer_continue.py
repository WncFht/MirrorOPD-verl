# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Continue five priority u80 arms to u320 on eight H800s with native execution.

Preparation is CPU only and never modifies the pilot runs. Typical sequence::

    DRIVER=examples.mirroropd.research.studies.reuse_budget.rprox_20outer_continue
    python -m "$DRIVER" prepare --root runs/rprox-20outer
    python -m "$DRIVER" submit --root runs/rprox-20outer
    python -m "$DRIVER" prepare-evaluation --root runs/rprox-20outer
    python -m "$DRIVER" submit-evaluation --root runs/rprox-20outer
    python -m "$DRIVER" summarize --root runs/rprox-20outer

Use --checkpoints global_step_11 global_step_14 global_step_20 to export
intermediate snapshots too. Submission is always explicit. A frozen source can
be supplied with --source; otherwise prepare creates a new snapshot under /tmp.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf

from . import rprox_5outer_pilot as pilot
from .reuse_validation import validate_completion

REPOSITORY = pilot.REPOSITORY
MODULE = "examples.mirroropd.research.studies.reuse_budget.rprox_20outer_continue"
ORIGIN, UPDATES, OUTERS = 80, 320, 20
HELDOUT_STEPS = tuple(range(80, 321, 16))
BUDGET = {"total": 320, "eval_every": 320, "save_every": 48}
ARMS = {
    "eopd": "rprox-5outer-pilot-20261206-eopd",
    "prox-eopd": "rprox-5outer-pilot-20261206-eopd",
    "rprox-bhatt": "rprox-5outer-pilot-20261206-v4",
    "decoupled-rprox-bhatt": "rprox-5outer-pilot-20261206-v4",
    "rprox-fkl": "rprox-5outer-pilot-20261206-v4",
}
read, write = pilot.read, pilot.write


def select_arms(arms, available):
    selected = list(available if arms is None else arms)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError("Select unique prepared arms")
    return [arm for arm in available if arm in selected]


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def verify_resume(checkpoint):
    evidence = pilot.checkpoint_step(checkpoint, expected=ORIGIN)
    # A retained model-only snapshot cannot restore AdamW or the data iterator.
    if "trainer_state.json" not in evidence:
        raise ValueError(f"Missing native trainer state: {checkpoint}")
    for name in ("data.pt", "reuse_control.json"):
        if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise ValueError(f"Missing native recovery payload: {checkpoint / name}")
    for kind in ("model", "optim", "extra_state"):
        files = list((checkpoint / "actor").glob(f"{kind}_world_size*"))
        expected = {f"{kind}_world_size_8_rank_{rank}.pt" for rank in range(8)}
        if {p.name for p in files} != expected or any(not p.stat().st_size for p in files):
            raise ValueError(f"Incomplete native {kind} checkpoint: {checkpoint}")
    state = read(checkpoint / "reuse_control.json")
    if state.get("version") != 1 or state.get("completed") != ORIGIN or "controller" not in state:
        raise ValueError(f"Invalid u80 reuse control: {checkpoint}")
    return evidence, state


def prepare(root, *, arms=None, source=None, repository=REPOSITORY, dataset_root=pilot.QUESTIONS):
    """Clone recovery payloads and extend only their budget, preserving pilot inputs."""
    root, repository = Path(root).resolve(), Path(repository).resolve()
    selected = select_arms(arms, ARMS)
    # Guard even against accidentally choosing a nested output in a pilot tree.
    for campaign in set(ARMS.values()):
        if root.is_relative_to(repository / "runs" / campaign):
            raise ValueError("Continuation output must be outside original pilot directories")
    if root.exists():
        raise FileExistsError(root)
    inputs = {}
    for arm in selected:
        original = repository / "runs" / ARMS[arm] / arm
        checkpoint = original / "checkpoints/global_step_5"
        evidence, state = verify_resume(checkpoint)
        inputs[arm] = (original, checkpoint, evidence, state, OmegaConf.load(original / "config.yaml"))
    if source is None:
        source = Path(tempfile.mkdtemp(prefix="rprox-20outer-", dir="/tmp")) / "source"
        pilot.freeze_source(repository, source)
    source = Path(source).resolve()
    pilot.verify_source(source)
    root.mkdir(parents=True)
    sources = {}
    for arm, (original, checkpoint, evidence, state, config) in inputs.items():
        run = root / arm
        resume = run / "resume_from/global_step_5"
        shutil.copytree(checkpoint, resume, copy_function=link_or_copy)
        # write() replaces the directory entry atomically: never write through a hardlink.
        write(resume / "reuse_control.json", dict(state, budget=BUDGET))
        changes = {
            "trainer.resume_mode": "resume_path",
            "trainer.resume_from_path": str(resume),
            "trainer.del_local_ckpt_after_load": False,
            "trainer.total_training_steps": UPDATES,
            "trainer.update_budget": BUDGET,
            "trainer.save_freq": 48,
            "trainer.checkpoint_callback_class": (
                "examples.mirroropd.research.studies.reuse_budget.reuse_compare.KeepModelSnapshots"
            ),
            "trainer.total_epochs": 1,
            "trainer.n_gpus_per_node": 8,
            "trainer.nnodes": 1,
            "trainer.logger": ["console", "swanlab", "file"],
            "trainer.experiment_name": f"{root.name}-{arm}",
            "trainer.default_local_dir": str(run / "checkpoints"),
            "trainer.evaluation.output": str(run / "evaluation-256-64"),
            "trainer.evaluation.heldout_cadence": "outer",
            "trainer.evaluation.branch_start_update": ORIGIN,
            "trainer.val_before_train": True,
            "trainer.rollout_data_dir": str(run / "rollouts"),
            "trainer.validation_data_dir": str(run / "validation"),
            "actor_rollout_ref.actor.fsdp_config.forward_implementation": "native",
            "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 65536,
            "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": 65536,
            "actor_rollout_ref.rollout.routing_policy": "least_inflight",
            "distillation.distillation_loss.full_vocab.backend": "precompute_fused",
            "distillation.distillation_loss.full_vocab.token_chunk_size": 512,
            "distillation.distillation_loss.full_vocab.vocab_chunk_size": 8192,
            "distillation.distillation_loss.full_vocab.async_write": True,
            "distillation.distillation_loss.full_vocab.prefetch": True,
            "ray_kwargs.ray_init._temp_dir": "/tmp/rp20-" + hashlib.sha256(str(run).encode()).hexdigest()[:12],
            "ray_kwargs.ray_init.runtime_env.py_executable": str(repository / ".venv-vllm028/bin/python"),
        }
        for key, value in changes.items():
            OmegaConf.update(config, key, value, merge=False, force_add=True)
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        for key in ("SWANLAB_API_KEY", "SWANLAB_RUN_ID", "WANDB_MODE"):
            env.pop(key, None)
        env.update(
            SWANLAB_MODE="cloud",
            SWANLAB_LOG_DIR=str(run / "swanlog"),
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
            WANDB_DIR=str(run / "tracking"),
            PYTHONPATH=f"{source}:{repository.parent}/cluster_tools",
            LD_LIBRARY_PATH=(
                f"{repository}/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat"
                ":/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
            ),
            MIRROROPD_HIDDEN_CACHE_MAX_BYTES="4294967296",
            TRITON_CACHE_DIR=str(root / "cache/triton"),
            TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
            VLLM_CACHE_ROOT=str(root / "cache/vllm"),
        )
        OmegaConf.save(config, run / "config.yaml")
        setting = read(original / "setting.json") if (original / "setting.json").exists() else {}
        sources[arm] = dict(checkpoint=str(checkpoint), config=str(original / "config.yaml"), evidence=evidence)
        write(
            run / "setting.json",
            dict(
                setting,
                name=arm,
                source=str(source),
                runtime_source=str(source),
                source_checkpoint=str(checkpoint),
                branch_start_update=ORIGIN,
                updates=UPDATES,
                additional_updates=UPDATES - ORIGIN,
                outers=OUTERS,
                batch=pilot.BATCH,
                reuse=pilot.REUSE,
                initialization="native u80 checkpoint including AdamW and data iterator",
                config_overrides=changes,
            ),
        )
    plan = dict(
        source=str(source),
        repository=str(repository),
        selected_arms=selected,
        arms=[[arm, pilot.REUSE] for arm in selected],
        sources=sources,
        source_update=ORIGIN,
        updates=UPDATES,
        outers=OUTERS,
        heldout_updates=HELDOUT_STEPS,
        on_online_error="raise",
        tracking="SwanLab online",
        dataset_root=str(Path(dataset_root).resolve()),
    )
    write(root / "campaign-plan.json", plan)
    return plan


def verify_outputs(run):
    evidence = validate_completion(
        run, origin=80, target=320, banks={"public_initial": 256, "public_teacher": 64}, readout_steps=HELDOUT_STEPS
    )
    states = set()
    for path in (run / "evaluation-256-64/events").glob("*/manifest.json"):
        event = read(path)
        if event.get("status") != "complete":
            continue
        meta = event["metadata"]
        step = meta["optimizer_steps"]
        if step in states:
            raise ValueError(f"Duplicate KL coordinate u{step}")
        states.add(step)
        for kind in ("rkl", "fkl"):
            for bank, count in (("public_initial", 256), ("public_teacher", 64)):
                stem = f"eval/{kind}_256_64/{bank}/all/"
                metrics = meta["metrics"]
                if (
                    metrics.get(stem + "valid_rows") != count
                    or metrics.get(stem + "invalid_rows") != 0
                    or not math.isfinite(metrics.get(stem + "question_mean", math.nan))
                ):
                    raise ValueError(f"Incomplete dual KL: {path}: {stem}")
    if states != set(HELDOUT_STEPS):
        raise ValueError(f"Expected outer-only dual KL at {HELDOUT_STEPS}, got {sorted(states)}")
    archives = list((run / "rollouts/raw").glob("outer-*/*.json.gz"))
    outers = set()
    for path in archives:
        outer = int(path.parent.name.removeprefix("outer-"))
        row = json.loads(gzip.decompress(path.read_bytes()))
        if outer <= 5 or row.get("submission_outer") != outer:
            raise ValueError(f"Wrong continuation rollout outer: {path}")
        outers.add(outer)
        if not row["prompt_ids"] or not row["response_ids"] or len(row["response_ids"]) != len(row["response_mask"]):
            raise ValueError(f"Invalid unpadded rollout tokens: {path}")
        for field in ("response_logprobs", "min_weight_version", "max_weight_version", "rollout_policy"):
            if field not in row:
                raise ValueError(f"Missing rollout provenance {field}: {path}")
        if row["response_logprobs"] is not None and len(row["response_logprobs"]) != len(row["response_ids"]):
            raise ValueError(f"Behavior logprobs do not align: {path}")
    if outers != set(range(6, OUTERS + 1)):
        raise ValueError(f"Missing continuation pre-filter rollout archives: {sorted(outers)}")
    text = (run / "trainer.log").read_text(errors="replace")
    links = re.findall(r"https://swanlab.cn/[^\s\x1b]+/runs/[^\s\x1b]+", text)
    if (
        not links
        or "Upload complete:" not in text
        or any(failure in text for failure in ("Upload did not finish:", "Failed to report run finish"))
    ):
        raise RuntimeError("SwanLab cloud link/upload is unverified; preserve outputs")
    return dict(evidence, rollout_records=len(archives), swanlab_links=sorted(set(links)), swanlab_upload_verified=True)


def run_arm(root, arm):
    root = Path(root).resolve()
    pilot.require_online()
    plan = read(root / "campaign-plan.json")
    if arm not in plan["selected_arms"]:
        raise ValueError("Arm was not prepared")
    pilot.verify_source(plan["source"])
    run = root / arm
    if (run / "training-completed.json").exists() or any((run / "checkpoints").glob("global_step_*")):
        raise FileExistsError("Continuation already has training outputs; preserve them")
    verify_resume(run / "resume_from/global_step_5")
    started = time.time()
    with (run / "trainer.log").open("x") as stream:
        subprocess.run(
            [sys.executable, "-m", f"{__package__}.reuse_compare", "--root", str(root), "train", "--arm", arm],
            cwd=plan["source"],
            env=pilot.execution_env(root, arm),
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    write(run / "training-completed.json", dict(verify_outputs(run), elapsed_seconds=time.time() - started))


def submit(root):
    """Submit serial priority arms, reserving eight GPUs for each training task."""
    root = Path(root).resolve()
    pilot.require_online()
    from gpu_guard.scheduler import submit_graph

    plan = read(root / "campaign-plan.json")
    pilot.verify_source(plan["source"])
    python = str(Path(plan["repository"]) / ".venv-vllm028/bin/python")
    tasks = []
    for i, arm in enumerate(plan["selected_arms"]):
        command = [python, "-m", MODULE, "run-arm", "--root", str(root), "--arm", arm]
        tasks.append(
            dict(
                id=i,
                label=arm,
                phase="train",
                deps=[i - 1] if i else [],
                command=[python, "-m", "gpu_guard", "run", "--log", str(root / arm / "worker.log"), "--", *command],
                log=str(root / arm / "train.log"),
                resources={"cpus": 120, "mem": 1048576, "gpus/nvidia": 8},
            )
        )
    env = pilot.execution_env(root)
    keys = set(OmegaConf.load(root / plan["selected_arms"][0] / "config.yaml").ray_kwargs.ray_init.runtime_env.env_vars)
    keys.update({"SWANLAB_API_KEY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONUNBUFFERED"})
    return submit_graph(tasks, name=root.name, cwd=plan["source"], environment={k: env[k] for k in keys}, output=root)


def prepare_evaluation(root, arms=None, domains=None, checkpoints=None):
    """Export u320 by default, or the explicitly requested retained snapshots."""
    from examples.mirroropd.launchers import checkpoint_accuracy

    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    pilot.verify_source(plan["source"])
    selected = select_arms(arms, plan["selected_arms"])
    names = list(["global_step_20"] if checkpoints is None else checkpoints)
    if not names or len(set(names)) != len(names):
        raise ValueError("Select unique checkpoints")
    for name in names:
        if not re.fullmatch(r"global_step_(?:[6-9]|1[0-9]|20)", name):
            raise ValueError(f"Not a continuation checkpoint: {name}")
    selected_domains = list(pilot.DOMAINS if domains is None else domains)
    tasks = []
    for arm in selected:
        for name in names:
            update = int(name.removeprefix("global_step_")) * pilot.REUSE
            checkpoint = root / arm / "checkpoints" / name
            pilot.checkpoint_step(checkpoint, expected=update)
            label = f"{arm}-u{update}"
            dest = root / "multidomain" / label
            identity = dict(label=label, domains=selected_domains, checkpoint=str(checkpoint), update=update)
            if (dest / "evaluation.json").exists():
                if read(dest / "source.json") != identity:
                    raise ValueError("Existing evaluation has a different checkpoint identity")
            else:
                dest.mkdir(parents=True, exist_ok=True)
                model = dest / "model"
                if not (dest / "native").exists():
                    checkpoint_accuracy.pin(checkpoint, dest / "native", update)
                with (dest / "export.log").open("w") as stream:
                    subprocess.run(
                        [
                            str(Path(plan["repository"]) / ".venv-vllm028/bin/python"),
                            "-m",
                            "verl.model_merger",
                            "merge",
                            "--backend",
                            "fsdp",
                            "--local_dir",
                            str(dest / "native"),
                            "--target_dir",
                            str(model),
                        ],
                        cwd=plan["source"],
                        env=pilot.execution_env(root, arm),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                write(dest / "source.json", identity)
                pilot.bind_multidomain_model(dest, model, Path(plan["dataset_root"]), domains=selected_domains)
            tasks.append(dict(label=label, config=str(dest / "evaluation.json")))
    write(root / "multidomain/request.json", dict(tasks=tasks, domains=selected_domains))
    return tasks


def summarize(root):
    """Read local artifacts only; incomplete results remain missing."""
    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    targets = {f"{arm}-u320": arm for arm in plan["selected_arms"]}
    request = root / "multidomain/request.json"
    if request.exists():
        for task in read(request)["tasks"]:
            arm = task["label"].rsplit("-u", 1)[0]
            if arm in plan["selected_arms"]:
                targets[task["label"]] = arm
    rows = []
    for label, arm in targets.items():
        run = root / arm
        heldout = []
        for path in sorted((run / "evaluation-256-64/events").glob("*/manifest.json")):
            event = read(path)
            meta = event.get("metadata", {})
            if event.get("status") == "complete" and meta.get("optimizer_steps") in HELDOUT_STEPS:
                heldout.append(
                    dict(
                        update=meta["optimizer_steps"],
                        metrics={
                            k: v
                            for k, v in meta["metrics"].items()
                            if k.startswith(("eval/rkl_256_64/", "eval/fkl_256_64/"))
                        },
                    )
                )
        timing = defaultdict(dict)
        metrics = run / "metrics.jsonl"
        for line in metrics.read_text().splitlines() if metrics.exists() else []:
            data = json.loads(line).get("data", {})
            step = data.get("step/update", data.get("step/optimizer"))
            if step is not None and ORIGIN < step <= UPDATES:
                for key, value in data.items():
                    if key.startswith("perf/timing/") and isinstance(value, int | float):
                        timing[key][step] = value
        dest = root / "multidomain" / label
        accuracy = None
        if (dest / "results/complete.json").exists():
            accuracy = pilot.score_metrics(dest / "results/scores.jsonl", read(dest / "questions.json"))
        marker = run / "training-completed.json"
        rows.append(
            dict(
                label=label,
                heldout=sorted(heldout, key=lambda s: s["update"]),
                timing_seconds={k: sum(v.values()) for k, v in timing.items()},
                training=read(marker) if marker.exists() else None,
                accuracy=accuracy,
            )
        )
    write(root / "comparison.json", dict(rows=rows, heldout_updates=HELDOUT_STEPS))
    lines = ["| Checkpoint | KL states | Training verified | Avg@k / Pass@k |", "| --- | --- | --- | --- |"]
    for row in rows:
        accuracy = (
            "; ".join(
                f"{name}: {v['avg_at_k']:.2%} / {v['pass_at_k']:.2%}" for name, v in (row["accuracy"] or {}).items()
            )
            or "—"
        )
        lines.append(f"| {row['label']} | {len(row['heldout'])} | {row['training'] is not None} | {accuracy} |")
    text = "\n".join(lines) + "\n"
    (root / "comparison.md").write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "action",
        choices=(
            "freeze-source",
            "prepare",
            "submit",
            "run-arm",
            "prepare-evaluation",
            "submit-evaluation",
            "summarize",
        ),
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    parser.add_argument("--dataset-root", type=Path, default=pilot.QUESTIONS)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--domains", nargs="+", choices=list(pilot.DOMAINS))
    parser.add_argument("--checkpoints", nargs="+")
    parser.add_argument("--priority", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "freeze-source":
        if args.source is None:
            parser.error("freeze-source requires --source")
        print(pilot.freeze_source(args.repository, args.source))
    elif args.action == "prepare":
        print(
            json.dumps(
                prepare(
                    root, arms=args.arms, source=args.source, repository=args.repository, dataset_root=args.dataset_root
                ),
                indent=2,
            )
        )
    elif args.action == "submit":
        print(json.dumps(submit(root)))
    elif args.action == "run-arm":
        if args.arm is None:
            parser.error("run-arm requires --arm")
        run_arm(root, args.arm)
    elif args.action == "prepare-evaluation":
        print(json.dumps(prepare_evaluation(root, args.arms, args.domains, args.checkpoints)))
    elif args.action == "submit-evaluation":
        print(json.dumps(pilot.submit_evaluation(root, priority=args.priority)))
    else:
        print(summarize(root))


if __name__ == "__main__":
    main()
