# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare checkpoint readouts and schedule explicit evaluation configurations."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from verl.trainer.evaluation.config import DatasetSpec
from verl.trainer.evaluation.jsonl import dump

from .accuracy_protocols import DATASETS, protocol
from .evaluation_runtime import PYTHON, ROOT, runtime_env
from .offline_evaluation import read_config, write_config


def read(path):
    return json.loads(path.read_text())


def pin(checkpoint, target, update):
    """Preserve model shards before training retention can remove their names."""
    identities = {}
    for name, key in (("trainer_state.json", "actor_optimizer_step"), ("snapshot.json", "applied_update")):
        path = checkpoint / name
        if path.exists():
            identities[name] = read(path)[key]
    if not identities or any(value != update for value in identities.values()):
        raise ValueError(f"Wrong optimizer coordinate: {checkpoint}")
    files = sorted((checkpoint / "actor").glob("model_world_size_*_rank_*.pt"))
    coordinates = [re.fullmatch(r"model_world_size_(\d+)_rank_(\d+)\.pt", p.name) for p in files]
    worlds = {int(m[1]) for m in coordinates if m}
    if (
        len(worlds) != 1
        or {int(m[2]) for m in coordinates if m} != set(range(next(iter(worlds), 0)))
        or any(path.stat().st_size == 0 for path in files)
    ):
        raise ValueError(f"Incomplete model: {checkpoint}")
    target.mkdir(parents=True)
    for path in files + [checkpoint / "actor/fsdp_config.json"]:
        os.link(path, target / path.name)
    shutil.copytree(checkpoint / "actor/huggingface", target / "huggingface")
    for name in identities:
        shutil.copy2(checkpoint / name, target / name)


def bind_model(root, model, dataset_root):
    """Freeze benchmark prompts using the evaluated model's native template."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    questions = []
    specs = {}
    for name, (count, n) in DATASETS.items():
        source = dataset_root / f"{name}.parquet"
        rows = pq.read_table(source).to_pylist()
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Incomplete benchmark: {name}")
        specs[name] = DatasetSpec(
            name=name, domain="math", verifier="math", n=n, protocol="math", path=str(source.resolve())
        )
        for row in rows:
            ids = tokenizer.apply_chat_template(
                row["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
            )
            if not ids or len(ids) > protocol("math").prompt_limit:
                raise ValueError("Invalid prompt budget")
            questions.append(
                dict(id=row["id"], dataset=name, domain="math", prompt_ids=ids, ground_truth=row["ground_truth"])
            )
    dump(root / "questions.json", questions)
    write_config(
        root / "evaluation.json",
        model=model,
        questions=root / "questions.json",
        datasets=specs,
        protocols={"math": protocol("math")},
        output=root / "results",
        primary_sample0=("MATH-500",),
    )


def prepare(root, checkpoint, update, label, dataset_root):
    root = root.resolve()
    if root.exists():
        raise FileExistsError("Prepare into a new output directory")
    root.mkdir(parents=True)
    pin(checkpoint.resolve(), root / "native", update)
    with (root / "export.log").open("w") as stream:
        subprocess.run(
            [
                str(PYTHON),
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(root / "native"),
                "--target_dir",
                str(root / "model"),
            ],
            cwd=ROOT,
            env=dict(os.environ, **runtime_env(root)),
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    bind_model(root, root / "model", dataset_root)
    dump(
        root / "source.json",
        dict(
            label=label,
            checkpoint=str(checkpoint),
            optimizer_update=update,
            prompt_template="checkpoint chat template; enable_thinking=False",
        ),
    )


def prepare_model(root, model, label, dataset_root):
    root = root.resolve()
    if root.exists():
        raise FileExistsError("Prepare into a new output directory")
    root.mkdir(parents=True)
    bind_model(root, model.resolve(), dataset_root)
    dump(root / "source.json", dict(label=label, model=str(model.resolve()), optimizer_update=0))


def progress(tasks):
    output = {}
    for task in tasks:
        if not Path(task["config"]).exists():
            output[task["label"]] = dict(responses=0, scores=0, complete=False, preparing=True)
            continue
        config, _, _ = read_config(task["config"])
        folder = Path(config["output"])
        counts = {}
        for name in ("responses", "scores"):
            path = folder / f"{name}.jsonl"
            with path.open() if path.exists() else open(os.devnull) as stream:
                counts[name] = sum(1 for line in stream if line.strip())
        output[task["label"]] = counts | {"complete": (folder / "complete.json").exists()}
    return output


def submit(root, *, gate=None, environment=None):
    """Submit one generation/score DAG to the shared HyperQueue worker."""
    from gpu_guard.scheduler import submit_graph

    if gate is not None and (gate.get("id") != 0 or gate.get("phase") != "gate"):
        raise ValueError("Evaluation gate must be explicit task zero with phase=gate")
    tasks = [gate] if gate is not None else []
    barrier = [0] if gate is not None else []
    selected = 0
    for item in read(root / "request.json")["tasks"]:
        path = Path(item["config"]).resolve()
        config, _, _ = read_config(path)
        dest = Path(config["output"])
        if (dest / "complete.json").exists():
            continue
        selected += 1
        command = [str(PYTHON), "-u", "-m", "examples.mirroropd.launchers.offline_evaluation", "--config", str(path)]
        dependencies = barrier
        if not (dest / "generation-complete.json").exists():
            task_id = len(tasks)
            dependencies = [task_id]
            tasks.append(
                dict(
                    id=task_id,
                    label=item["label"],
                    phase="generate",
                    deps=barrier,
                    command=[
                        str(PYTHON),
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
                    log=str(root / f"hq-{task_id}-generate.log"),
                    resources={"cpus": 6, "mem": 32768, "gpus/nvidia": 1},
                )
            )
        task_id = len(tasks)
        tasks.append(
            dict(
                id=task_id,
                label=item["label"],
                phase="score",
                priority=10,
                deps=dependencies,
                command=command + ["--phase", "score"],
                log=str(dest / "score.log"),
                env={"CUDA_VISIBLE_DEVICES": ""},
                resources={"cpus": 12, "mem": 65536, "graders": 1},
            )
        )
    if not selected:
        raise ValueError("All evaluation configurations already complete")
    return submit_graph(
        tasks,
        name=root.name,
        cwd=ROOT,
        environment=dict(
            runtime_env(root), VLLM_PLUGINS="", VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false"
        )
        | (environment or {}),
        output=root,
    )


def refresh(root):
    """Project native HQ task state for reports; preserve final task evidence."""
    import hashlib
    import time

    from gpu_guard.scheduler import hq, server_dir
    from gpu_guard.service import state_root

    receipt = read(root / "hq-job.json")
    access = read(server_dir() / "hq-current/access.json")
    if access["server_uid"] != receipt["server_uid"] or server_dir().resolve() != Path(receipt["server_dir"]).resolve():
        raise RuntimeError("HyperQueue server identity changed; reconcile saved outputs and receipts")
    jobs = hq("task", "list", receipt["job_id"])
    rows = jobs.get(str(receipt["job_id"]), [])
    if not rows:
        raise RuntimeError("HQ task history unavailable; reconcile saved receipt before resubmitting")
    states = {row["id"]: row for row in rows}
    execution = dict(time=time.time(), waiting=[], active={}, grading_waiting=[], grading={}, finished={})
    for item in read(root / "request.json")["tasks"]:
        if (Path(read(Path(item["config"]))["output"]) / "complete.json").exists():
            execution["finished"][item["label"]] = dict(returncode=0)
    for task in receipt["tasks"]:
        if task.get("phase") == "gate":
            continue
        row = states[task["id"]]
        label = task["label"]
        if row["state"] == "running":
            if task["phase"] == "score":
                execution["grading"][label] = dict(phase="score")
            else:
                key = hashlib.sha256(f"{receipt['server_uid']}:{receipt['job_id']}:{task['id']}".encode()).hexdigest()
                record_path = state_root() / "executions" / f"{key}.json"
                record = read(record_path) if record_path.exists() else {}
                gpu = ",".join(record.get("gpus", [f"task-{task['id']}"]))
                execution["active"][gpu] = dict(label=label, phase="generate", pid=record.get("process", {}).get("pid"))
        elif row["state"] == "waiting":
            target = "waiting" if task["phase"] == "generate" else "grading_waiting"
            execution[target].append(label)
        elif row["state"] in {"failed", "canceled", "aborted"}:
            execution["finished"][label] = dict(
                returncode=1, phase=task["phase"], state=row["state"], error=row.get("error")
            )
    dump(root / "execution.json", execution)
    dump(root / "hq-tasks.json", dict(time=time.time(), tasks=rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare-model", "submit", "refresh"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--update", type=int)
    parser.add_argument("--label")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if any(v is None for v in (args.checkpoint, args.update, args.label, args.dataset_root)):
            parser.error("prepare requires checkpoint, update, label and dataset-root")
        prepare(args.root, args.checkpoint, args.update, args.label, args.dataset_root)
    elif args.action == "prepare-model":
        if any(v is None for v in (args.model, args.label, args.dataset_root)):
            parser.error("prepare-model requires model, label and dataset-root")
        prepare_model(args.root, args.model, args.label, args.dataset_root)
    else:
        print(json.dumps(submit(args.root.resolve()) if args.action == "submit" else refresh(args.root.resolve())))


if __name__ == "__main__":
    main()
