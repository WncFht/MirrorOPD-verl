# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh 5-outer, 8-H800 RProx comparison and seven-domain checkpoint readout.

CPU planning never submits work. Typical sequence (all paths may be absolute)::

    DRIVER=examples.mirroropd.research.studies.reuse_budget.rprox_5outer_pilot
    python -m "$DRIVER" prepare --root runs/rprox-pilot
    python -m "$DRIVER" submit --root runs/rprox-pilot
    python -m "$DRIVER" prepare-evaluation --root runs/rprox-pilot
    python -m "$DRIVER" submit-evaluation --root runs/rprox-pilot
    python -m "$DRIVER" summarize --root runs/rprox-pilot

Use --arms NAME [NAME ...] at prepare time for a subset. prepare freezes source
in a fresh /tmp snapshot by default; alternatively freeze-source --source PATH,
then prepare --source PATH. Freeze only after all objective workers have finished.
Evaluation export is a separate CPU step after training; submission is explicit.
Historical u80 model-only snapshots are identified by snapshot.json because the
native retention callback deletes trainer_state.json when demoting old checkpoints.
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

REPOSITORY = Path(__file__).resolve().parents[5]
MODULE = "examples.mirroropd.research.studies.reuse_budget.rprox_5outer_pilot"
BASE_RUN = REPOSITORY / "runs/qwen-full-kl-b256-r16-960u-20261204"
BASELINE = BASE_RUN / "qwen4bi-rkl-full-b256-r16"
QUESTIONS = REPOSITORY / (
    "examples/mirroropd/research-evidence/evaluation-inputs/unified-evaluation-20261031/questions-v2/public"
)
UPDATES, BATCH, REUSE, OUTERS = 80, 256, 16, 5
HELDOUT_STEPS = list(range(0, UPDATES + 1, REUSE))
DOMAINS = {"MATH-500": 500, "AMC23": 40, "AIME24": 30, "AIME25": 30, "LCBv5": 279, "IFEval": 541, "GPQA-Diamond": 198}
RPROX = dict(rprox_alpha=0.5, rprox_lambda=1.0, rprox_power=1.0, rprox_eps=0.1, rprox_decoupled=False)
ARMS = {
    "prox-rkl": dict(
        loss_mode="mirror", mirror=dict(objective="mdpo", estimator="full_vocab", kappa=0.0, eta=0.5, diagnostics=True)
    ),
    "top-d": dict(
        loss_mode="mirror", mirror=dict(objective="mdpo", estimator="full_vocab", kappa=1.0, eta=0.5, diagnostics=True)
    ),
    "eopd": dict(
        loss_mode="full_eopd",
        mirror=None,
        **{"full_vocab.backend": "streaming"},
        rprox_lambda=0.0,
        eopd_entropy_threshold=0.5,
        eopd_fkl_weight=1.0,
    ),
    "prox-eopd": dict(
        loss_mode="full_eopd",
        mirror=None,
        **{"full_vocab.backend": "streaming"},
        rprox_lambda=1.0,
        eopd_entropy_threshold=0.5,
        eopd_fkl_weight=1.0,
    ),
    "full-tv": dict(loss_mode="full_tv", mirror=None, **{"full_vocab.backend": "streaming"}),
    "prox-bhatt": dict(
        loss_mode="rprox_renyi", mirror=None, **{"full_vocab.backend": "streaming"}, **(RPROX | dict(rprox_power=2.0))
    ),
    "decoupled-rprox-bhatt": dict(
        loss_mode="rprox_renyi",
        mirror=None,
        **{"full_vocab.backend": "streaming"},
        **(RPROX | dict(rprox_decoupled=True)),
    ),
    "rprox-fkl": dict(loss_mode="rprox_fkl", mirror=None, **{"full_vocab.backend": "streaming"}, **RPROX),
    "rprox-bhatt": dict(loss_mode="rprox_renyi", mirror=None, **{"full_vocab.backend": "streaming"}, **RPROX),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_source(repository, source):
    """Copy code/configs, excluding models, evidence, environments and run outputs."""
    repository, source = Path(repository).resolve(), Path(source).resolve()
    if source.exists() or source.is_relative_to(repository):
        raise ValueError("Source snapshot must be a new directory outside the repository")
    source.mkdir(parents=True)
    ignore = shutil.ignore_patterns(
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        "*.pyc",
        "research-evidence",
        "docs",
        ".agents",
        ".codex",
        "outputs",
        "runs",
        "wandb",
        "swanlog",
        "node_modules",
    )
    for name in ("verl", "examples", "tests"):
        shutil.copytree(repository / name, source / name, ignore=ignore)
    for path in repository.iterdir():
        if path.is_file() and path.suffix in {".py", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".txt"}:
            shutil.copy2(path, source / path.name)
    files = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
    write(source / "pilot-source.json", dict(repository=str(repository), files=files))
    return source


def verify_source(source):
    source = Path(source)
    for name, expected in read(source / "pilot-source.json")["files"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    # Enforce the online error policy in the copied implementation, not a fictitious config key.
    tracking = (source / "verl/utils/tracking.py").read_text()
    if 'on_online_error="raise"' not in tracking:
        raise ValueError("Frozen tracking implementation must fail on online errors")
    archive = source / "verl/trainer/ppo/v1/rollout_archive.py"
    if not archive.is_file():
        raise ValueError("Frozen source lacks pre-filter rollout token archiving")


def checkpoint_step(checkpoint, expected=80):
    """Check every available native/retention identity; never fabricate trainer state."""
    checkpoint = Path(checkpoint)
    evidence = {}
    for name, key in (("trainer_state.json", "actor_optimizer_step"), ("snapshot.json", "applied_update")):
        if (checkpoint / name).exists():
            evidence[name] = read(checkpoint / name)[key]
    if not evidence or any(v != expected for v in evidence.values()):
        raise ValueError(f"Expected optimizer u{expected}: {checkpoint}: {evidence}")
    return evidence


def require_online():
    if not os.environ.get("SWANLAB_API_KEY", "").strip():
        raise RuntimeError("SWANLAB_API_KEY is required for SwanLab online; refusing to launch")
    os.environ["SWANLAB_MODE"] = "cloud"


def prepare(root, *, arms=None, baseline=BASELINE, source=None, repository=REPOSITORY, dataset_root=QUESTIONS):
    """Resolve fresh configs without credentials, GPU allocation or model loading."""
    import pyarrow.parquet as pq

    root, baseline, repository = Path(root).resolve(), Path(baseline).resolve(), Path(repository).resolve()
    selected = list(ARMS if arms is None else arms)
    if not selected or len(set(selected)) != len(selected) or set(selected) - ARMS.keys():
        raise ValueError("Select unique known arms")
    if root.exists():
        raise FileExistsError(root)
    base = OmegaConf.load(baseline / "config.yaml")
    paths = [Path(p) for p in base.data.train_files]
    if sum(pq.ParquetFile(p).metadata.num_rows for p in paths) != 16919:
        raise ValueError("Expected the cleaned deduplicated 16,919-row DAPO pool")
    if base.data.max_response_length != 16384 or base.actor_rollout_ref.rollout.response_length != 16384:
        raise ValueError("Baseline response cap differs")
    panel = Path(base.trainer.evaluation.compact_panel)
    original = read(repository / "runs/prefix-budget-followup-20261201/qwen4bi-full/setting.json")
    if digest(panel) != original["heldout_panel_sha256"]:
        raise ValueError("Fixed heldout panel changed")
    if source is None:
        source = Path(tempfile.mkdtemp(prefix="rprox-5outer-", dir="/tmp")) / "source"
        freeze_source(repository, source)
    source = Path(source).resolve()
    verify_source(source)
    root.mkdir(parents=True)
    references = {}
    for label, arm in (("full-rkl-u80", "rkl"), ("full-fkl-u80", "fkl")):
        checkpoint = (
            repository / BASE_RUN.relative_to(REPOSITORY) / f"qwen4bi-{arm}-full-b256-r16/checkpoints/global_step_5"
        )
        references[label] = dict(checkpoint=str(checkpoint), update=80, evidence=checkpoint_step(checkpoint))
    for arm in selected:
        run = root / arm
        run.mkdir()
        config = OmegaConf.create(OmegaConf.to_container(base, resolve=False))
        changes = {
            "data.train_batch_size": BATCH,
            "actor_rollout_ref.actor.ppo_mini_batch_size": BATCH,
            "actor_rollout_ref.actor.ppo_epochs": REUSE,
            "actor_rollout_ref.actor.optim.lr": 1e-6,
            "trainer.total_training_steps": UPDATES,
            "trainer.total_epochs": 1,
            "trainer.update_budget": dict(total=UPDATES, eval_every=UPDATES, save_every=REUSE),
            "trainer.save_freq": REUSE,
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
            "ray_kwargs.ray_init._temp_dir": "/tmp/rp-" + hashlib.sha256(str(run).encode()).hexdigest()[:12],
            "ray_kwargs.ray_init.runtime_env.py_executable": str(repository / ".venv-vllm028/bin/python"),
        }
        changes.update({f"distillation.distillation_loss.{k}": v for k, v in ARMS[arm].items()})
        for key, value in changes.items():
            OmegaConf.update(config, key, value, force_add=True)
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        for key in ("SWANLAB_API_KEY", "SWANLAB_RUN_ID", "WANDB_MODE"):
            env.pop(key, None)
        env.update(
            SWANLAB_MODE="cloud",
            SWANLAB_LOG_DIR=str(run / "swanlog"),
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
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
                source=str(source),
                runtime_source=str(source),
                updates=UPDATES,
                batch=BATCH,
                reuse=REUSE,
                outers=OUTERS,
                initialization="original student and fresh AdamW",
                config_overrides=changes,
            ),
        )
    plan = dict(
        source=str(source),
        repository=str(repository),
        baseline=str(baseline),
        selected_arms=selected,
        updates=UPDATES,
        batch=BATCH,
        reuse=REUSE,
        outers=OUTERS,
        raw_training_rows=16919,
        train_data=[dict(path=str(p), sha256=digest(p)) for p in paths],
        heldout_updates=HELDOUT_STEPS,
        on_online_error="raise",
        tracking="SwanLab online",
        dataset_root=str(Path(dataset_root).resolve()),
        initial_model=str(Path(base.actor_rollout_ref.model.path).resolve()),
        references=references,
        arms=[[arm, REUSE] for arm in selected],
    )
    write(root / "campaign-plan.json", plan)
    return plan


def bind_multidomain_model(root, model, dataset_root=QUESTIONS, domains=None):
    """Native Qwen chat template for every domain; preserve structured verifier GT."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.accuracy_protocols import SPECS, protocol
    from examples.mirroropd.launchers.offline_evaluation import write_config
    from verl.trainer.evaluation.config import DatasetSpec

    selected_domains = DOMAINS if domains is None else {k: DOMAINS[k] for k in domains}
    root, model, dataset_root = Path(root).resolve(), Path(model).resolve(), Path(dataset_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    questions, specs, protocols = [], {}, {}
    for name, count in selected_domains.items():
        domain, verifier, n = SPECS[name]
        path = dataset_root / f"{name}.parquet"
        rows = pq.read_table(path).to_pylist()
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Incomplete benchmark {name}")
        specs[name] = DatasetSpec(name=name, domain=domain, verifier=verifier, n=n, protocol=domain, path=str(path))
        protocols[domain] = protocol(domain)
        for row in rows:
            if row["dataset"] != name or row["domain"] != domain:
                raise ValueError(f"Wrong dataset/domain in {path}")
            ids = tokenizer.apply_chat_template(
                row["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
            )
            if not ids or len(ids) > protocols[domain].prompt_limit:
                raise ValueError(f"Invalid prompt budget: {name}/{row['id']}")
            questions.append(
                dict(id=row["id"], dataset=name, domain=domain, prompt_ids=ids, ground_truth=row["ground_truth"])
            )
    write(root / "questions.json", questions)
    return write_config(
        root / "evaluation.json",
        model=model,
        questions=root / "questions.json",
        datasets=specs,
        protocols=protocols,
        output=root / "results",
        primary_sample0=("MATH-500",) if "MATH-500" in selected_domains else (),
    )


def prepare_evaluation(root, arms=None, domains=None, *, include_references=True):
    """Export all selected u80 checkpoints, plus optional initial and two matched references."""
    from examples.mirroropd.launchers import checkpoint_accuracy

    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    python = Path(plan["repository"]) / ".venv-vllm028/bin/python"
    out = root / "multidomain"
    selected_arms = plan["selected_arms"] if arms is None else list(arms)
    selected_domains = list(DOMAINS) if domains is None else list(domains)
    targets = (
        {"initial-u0": dict(model=plan["initial_model"], update=0), **plan["references"]} if include_references else {}
    )
    targets.update(
        {
            arm + "-u80": dict(checkpoint=str(root / arm / "checkpoints/global_step_5"), update=80)
            for arm in selected_arms
        }
    )
    tasks = []
    for label, item in targets.items():
        dest = out / label
        identity = dict(label=label, domains=selected_domains, **item)
        if "checkpoint" in item:
            checkpoint_step(item["checkpoint"])
        if (dest / "evaluation.json").exists():
            if read(dest / "source.json") != identity:
                raise ValueError("Existing evaluation has a different checkpoint identity")
        else:
            dest.mkdir(parents=True, exist_ok=True)
            model = Path(item.get("model", dest / "model"))
            if "checkpoint" in item:
                if not (dest / "native").exists():
                    checkpoint_accuracy.pin(Path(item["checkpoint"]), dest / "native", 80)
                with (dest / "export.log").open("w") as stream:
                    subprocess.run(
                        [
                            str(python),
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
                        env=execution_env(root),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            write(dest / "source.json", identity)
            bind_multidomain_model(dest, model, Path(plan["dataset_root"]), domains=selected_domains)
        tasks.append(dict(label=label, config=str(dest / "evaluation.json")))
    write(out / "request.json", dict(tasks=tasks, domains=selected_domains))
    return tasks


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


def verify_dual_kl(run, expected_steps=HELDOUT_STEPS):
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
    if set(states) != set(expected_steps):
        raise ValueError(f"Expected outer-only KL states {expected_steps}, got {sorted(states)}")
    return states


def run_arm(root, arm):
    require_online()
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
    from .reuse_validation import validate_completion

    evidence = validate_completion(
        run, origin=0, target=80, banks={"public_initial": 256, "public_teacher": 64}, readout_steps=HELDOUT_STEPS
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
        if row["response_logprobs"] is not None and len(row["response_logprobs"]) != len(row["response_ids"]):
            raise ValueError(f"Behavior logprobs do not align: {path}")
    # SwanLab prints the cloud URL after a successful online initialization/upload.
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


def submit(root):
    """Explicit serial eight-GPU HQ graph; no auto submission from preparation."""
    require_online()
    from gpu_guard.scheduler import submit_graph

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
                deps=[i - 1] if i else [],
                command=[python, "-m", "gpu_guard", "run", "--log", str(root / arm / "worker.log"), "--", *command],
                log=str(root / arm / "train.log"),
                resources={"cpus": 120, "mem": 1048576, "gpus/nvidia": 8},
            )
        )
    env = execution_env(root)
    # Pass only explicit deployment settings to HQ, not the caller's whole environment.
    keys = set(OmegaConf.load(root / plan["selected_arms"][0] / "config.yaml").ray_kwargs.ray_init.runtime_env.env_vars)
    keys.update({"SWANLAB_API_KEY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONUNBUFFERED"})
    return submit_graph(tasks, name=root.name, cwd=plan["source"], environment={k: env[k] for k in keys}, output=root)


def score_metrics(path, questions):
    """Empirical Avg@k and Pass@k, requiring every question/sample slot exactly once."""
    from examples.mirroropd.launchers.accuracy_protocols import SPECS

    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    groups = defaultdict(dict)
    expected = {(q["dataset"], q["id"]): set(range(SPECS[q["dataset"]][2])) for q in questions}
    for row in rows:
        key, index = (row["dataset"], row["source_id"]), row["sample_index"]
        score = row["score"]
        if row.get("status", "ok") not in {"ok", "missing_final_answer"}:
            raise ValueError("Unresolved verifier failure cannot become an incorrect answer")
        if key not in expected or index not in expected[key] or index in groups[key] or not 0 <= score <= 1:
            raise ValueError("Foreign, duplicate or invalid score")
        groups[key][index] = score
    if set(groups) != set(expected) or any(set(groups[k]) != v for k, v in expected.items()):
        raise ValueError("Incomplete scores; partial results cannot be compared")
    present_domains = [name for name in DOMAINS if any(q["dataset"] == name for q in questions)]
    result = {}
    for name in present_domains:
        selected = [list(v.values()) for (dataset, _), v in groups.items() if dataset == name]
        result[name] = dict(
            k=SPECS[name][2],
            questions=len(selected),
            avg_at_k=sum(sum(v) / len(v) for v in selected) / len(selected),
            pass_at_k=sum(any(s > 0 for s in v) for v in selected) / len(selected),
        )
    return result


def submit_evaluation(root, *, priority=0):
    """Use the checkpoint launcher DAG convention with the frozen source cwd."""
    from gpu_guard.scheduler import submit_graph

    from examples.mirroropd.launchers.evaluation_runtime import runtime_env
    from examples.mirroropd.launchers.offline_evaluation import read_config

    plan = read(root / "campaign-plan.json")
    verify_source(plan["source"])
    out = root / "multidomain"
    python = str(Path(plan["repository"]) / ".venv-vllm028/bin/python")
    tasks = []
    for item in read(out / "request.json")["tasks"]:
        config, _, _ = read_config(item["config"])
        dest = Path(config["output"])
        if (dest / "complete.json").exists():
            continue
        command = [python, "-u", "-m", "examples.mirroropd.launchers.offline_evaluation", "--config", item["config"]]
        deps = []
        if not (dest / "generation-complete.json").exists():
            task_id = len(tasks)
            deps = [task_id]
            tasks.append(
                dict(
                    id=task_id,
                    label=item["label"],
                    phase="generate",
                    priority=priority,
                    deps=[],
                    command=[
                        python,
                        "-m",
                        "gpu_guard",
                        "run",
                        "--log",
                        str(dest / "generate.log"),
                        "--",
                        *command,
                        "--phase",
                        "generate",
                    ],
                    log=str(out / f"hq-{task_id}-generate.log"),
                    resources={"cpus": 6, "mem": 32768, "gpus/nvidia": 1},
                )
            )
        tasks.append(
            dict(
                id=len(tasks),
                label=item["label"],
                phase="score",
                deps=deps,
                priority=10,
                command=command + ["--phase", "score"],
                log=str(dest / "score.log"),
                env={"CUDA_VISIBLE_DEVICES": ""},
                resources={"cpus": 12, "mem": 65536, "graders": 1},
            )
        )
    if not tasks:
        raise ValueError("All evaluation configurations already complete")
    environment = dict(
        runtime_env(out),
        PYTHONPATH=f"{plan['source']}:{Path(plan['repository']).parent}/cluster_tools",
        VLLM_PLUGINS="",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        MIRROROPD_LCB_INPUT_MIB="512",
        NLTK_DATA="/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/cache/nltk",
        OPENCOMPASS_ROOT="/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/backends/opencompass",
    )
    return submit_graph(tasks, name=out.name, cwd=plan["source"], environment=environment, output=out)


def summarize(root):
    plan = read(root / "campaign-plan.json")
    rows = []
    labels = ["initial-u0", "full-rkl-u80", "full-fkl-u80", *[a + "-u80" for a in plan["selected_arms"]]]
    for label in labels:
        arm = label.removesuffix("-u80")
        run = root / arm if arm in plan["selected_arms"] else None
        if label in plan["references"]:
            run = Path(plan["references"][label]["checkpoint"]).parents[1]
        item = dict(label=label, heldout=[], timing_seconds={}, accuracy=None, evaluation_summary=None)
        if run is not None:
            for path in sorted((run / "evaluation-256-64/events").glob("*/manifest.json")):
                event = read(path)
                if event.get("status") == "complete" and event["metadata"]["optimizer_steps"] in HELDOUT_STEPS:
                    meta = event["metadata"]
                    item["heldout"].append(
                        dict(
                            update=meta["optimizer_steps"],
                            metrics={
                                k: v
                                for k, v in meta["metrics"].items()
                                if k.startswith(("eval/rkl_256_64/", "eval/fkl_256_64/"))
                            },
                        )
                    )
            logs = run / "metrics.jsonl"
            timing = defaultdict(dict)
            for line in logs.read_text().splitlines() if logs.exists() else []:
                data = json.loads(line).get("data", {})
                step = data.get("step/update", data.get("step/optimizer"))
                if step is None or step > UPDATES:
                    continue
                for key, value in data.items():
                    if key.startswith("perf/timing/") and isinstance(value, int | float):
                        timing[key][step] = value
            item["timing_seconds"] = {k: sum(v.values()) for k, v in timing.items()}
            if (run / "training-completed.json").exists():
                item["training"] = read(run / "training-completed.json")
        dest = root / "multidomain" / label
        for name in ("summary.json", "metrics.json"):
            if (dest / "results" / name).exists():
                item["evaluation_summary"] = read(dest / "results" / name)
                break
        if (dest / "results/complete.json").exists():
            item["accuracy"] = score_metrics(dest / "results/scores.jsonl", read(dest / "questions.json"))
        rows.append(item)
    write(
        root / "comparison.json",
        dict(
            rows=rows,
            heldout_updates=HELDOUT_STEPS,
            accuracy="Empirical Avg@k / Pass@k; missing results remain missing",
        ),
    )
    header = ["Checkpoint", "KL states", "Outer sec", "initial RKL/FKL", "teacher RKL/FKL", *DOMAINS]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]

    def number(value):
        return "—" if value is None else f"{value:.3f}"

    for row in rows:
        final = next((s["metrics"] for s in row["heldout"] if s["update"] == 80), {})
        kl = [
            " / ".join(number(final.get(f"eval/{kind}_256_64/{bank}/all/question_mean")) for kind in ("rkl", "fkl"))
            for bank in ("public_initial", "public_teacher")
        ]
        cells = [
            row["label"],
            str(len(row["heldout"])),
            number(row["timing_seconds"].get("perf/timing/outer_step_seconds")),
            *kl,
        ]
        cells += [
            "—"
            if row["accuracy"] is None or name not in row["accuracy"]
            else f"{row['accuracy'][name]['avg_at_k']:.2%} / {row['accuracy'][name]['pass_at_k']:.2%}"
            for name in DOMAINS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    text = "Avg@k / Pass@k (k=4/16/16/16/10/1/4 in column order). KL columns show u80.\n\n" + "\n".join(lines) + "\n"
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
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--dataset-root", type=Path, default=QUESTIONS)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--domains", nargs="+", choices=list(DOMAINS))
    parser.add_argument("--no-references", action="store_true")
    parser.add_argument("--priority", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "freeze-source":
        if args.source is None:
            parser.error("freeze-source requires --source")
        print(freeze_source(args.repository, args.source))
    elif args.action == "prepare":
        print(
            json.dumps(
                prepare(
                    root,
                    arms=args.arms,
                    baseline=args.baseline,
                    source=args.source,
                    repository=args.repository,
                    dataset_root=args.dataset_root,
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
        print(
            json.dumps(
                prepare_evaluation(
                    root, arms=args.arms, domains=args.domains, include_references=not args.no_references
                )
            )
        )
    elif args.action == "submit-evaluation":
        print(json.dumps(submit_evaluation(root, priority=args.priority)))
    else:
        print(summarize(root))


if __name__ == "__main__":
    main()
