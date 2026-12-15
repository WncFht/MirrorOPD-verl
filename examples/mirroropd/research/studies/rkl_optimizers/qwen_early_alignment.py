# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact short-prefix Qwen readouts on the original fixed heldout histories."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..reuse_budget.prefix_alignment_report import ROOT, sources

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_early_alignment"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prepare(root):
    from verl.trainer.evaluation.artifacts import ArtifactStore
    from verl.trainer.evaluation.trajectory import load_trajectories, trajectory_index

    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        raise FileExistsError("Reuse existing bound diagnostic plan")
    baseline = ROOT / "runs/prefix-budget-followup-20261201/qwen4bi-full"
    config = yaml.safe_load((baseline / "config.yaml").read_text())
    panel = pd.read_parquet(baseline / "evaluation-256-64/events/outer-000/rkl.parquet")
    selected = set(panel.id)
    bootstrap = Path(config["trainer"]["evaluation"]["bootstrap"])
    refs = []
    for bank, child in (("public_initial", "initial"), ("public_teacher", "teacher")):
        refs.extend(r for r in trajectory_index(ArtifactStore(bootstrap / child), bank=bank) if r["id"] in selected)
    if {r["id"] for r in refs} != selected:
        raise ValueError("Original fixed histories not covered")
    rows = load_trajectories(refs)
    originals = panel.set_index("id")
    prepared = []
    for row in sorted(rows, key=lambda r: r["id"]):
        old = originals.loc[row["id"]]
        if len(row["response_ids"]) != old.tokens or not all(row["response_mask"]):
            raise ValueError("Fixed historical tokens or mask differ")
        n = int(old.tokens)
        decile = int(np.count_nonzero((2 * np.arange(n) + 1) * 10 < 2 * n))
        prepared.append(
            dict(
                id=row["id"],
                source_id=row["source_id"],
                bank=row["bank"],
                dataset=row["dataset"],
                full_length=n,
                prompt_ids=row["prompt_ids"],
                response_ids=row["response_ids"][: max(min(100, n), decile)],
                decile_length=decile,
            )
        )
    pd.DataFrame(prepared).to_parquet(root / "histories.parquet", index=False)
    tasks = []
    for pair, method, relative, _ in sources():
        if pair != "qwen4bi":
            continue
        models = []
        for update in (80, 160):
            if method in ("Soft normalized", "Fixed-cap"):
                label = "r512-globalnorm" if method == "Soft normalized" else "fixedcap-match-r512"
                path = (
                    ROOT
                    / "runs/r512-globalnorm-fixedcap-all-checkpoints-20261203/checkpoints"
                    / f"qwen4bi-{label}-u{update:03d}/model"
                )
            elif method == "Soft raw":
                path = (
                    ROOT / f"runs/r512-soft-20-evaluations-20261202/checkpoints/qwen4bi-excess-r512-u{update:03d}/model"
                )
            else:
                arm = Path(relative).name
                path = (
                    ROOT
                    / f"runs/prefix-budget-followup-20261201/qwen50-evaluations/checkpoints/{arm}-u{update:03d}/model"
                )
            if not (path / "config.json").exists():
                raise FileNotFoundError(path)
            models.append(dict(update=update, path=str(path)))
        if method == "Full":
            models.insert(0, dict(update=0, path=config["actor_rollout_ref"]["model"]["path"]))
        tasks.append(dict(method=method, run=str(ROOT / "runs" / relative), models=models))
    plan = dict(
        tasks=tasks,
        teacher=config["distillation"]["teacher_models"]["teacher_model"]["model_path"],
        initial=config["actor_rollout_ref"]["model"]["path"],
        histories_sha256=hashlib.sha256((root / "histories.parquet").read_bytes()).hexdigest(),
        readout="native full-distribution RKL; no termination coarsening, fixed original token histories",
        windows=["first10", "first100", "first5percent", "first10percent"],
        created=time.time(),
    )
    write(root / "plan.json", plan)
    return plan


def worker(root, index):
    import gc

    import torch

    from examples.mirroropd.research.backends.hf_models import hidden, load
    from verl.trainer.distillation.evaluation import score_rkl_rows
    from verl.utils.linear import project

    plan = json.loads((root / "plan.json").read_text())
    if hashlib.sha256((root / "histories.parquet").read_bytes()).hexdigest() != plan["histories_sha256"]:
        raise ValueError("Bound histories changed")
    task = plan["tasks"][index]
    rows = pd.read_parquet(root / "histories.parquet").to_dict("records")
    for row in rows:
        row["prompt_ids"] = row["prompt_ids"].tolist()
        row["response_ids"] = row["response_ids"].tolist()
    torch.cuda.set_device(0)
    teacher = load(path=plan["teacher"])
    teacher_hidden = {}
    with torch.inference_mode():
        for row in rows:
            teacher_hidden[row["id"]] = hidden(teacher, [row], pad_id=151643).cpu()
        tw = teacher.get_output_embeddings().weight.detach().clone()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    for model in task["models"]:
        target = root / f"task-{index}/u{model['update']:03d}.parquet"
        if target.exists():
            continue
        actor = load(path=model["path"])
        records = []
        started = time.time()
        with torch.inference_mode():
            for i, row in enumerate(rows):
                hs = hidden(actor, [row], pad_id=151643)
                ht = teacher_hidden[row["id"]].to("cuda")
                sw = actor.get_output_embeddings().weight
                rkl = score_rkl_rows(hs, sw, ht, tw, token_chunk=128)
                metrics = {
                    k: []
                    for k in [
                        "student_entropy",
                        "teacher_entropy",
                        "top1_agree",
                        "student_action_lp",
                        "teacher_action_lp",
                    ]
                }
                for start in range(0, len(hs), 128):
                    stop = start + 128
                    lp = project(hs[start:stop], sw).log_softmax(-1)
                    lq = project(ht[start:stop], tw).log_softmax(-1)
                    action = torch.tensor(row["response_ids"][start:stop], device="cuda")[:, None]
                    values = [
                        -(lp.exp() * lp).sum(-1),
                        -(lq.exp() * lq).sum(-1),
                        (lp.argmax(-1) == lq.argmax(-1)).float(),
                        lp.gather(-1, action)[:, 0],
                        lq.gather(-1, action)[:, 0],
                    ]
                    for key, value in zip(metrics, values, strict=True):
                        metrics[key].extend(value.cpu().tolist())
                record = {k: row[k] for k in ["id", "source_id", "bank", "dataset", "full_length", "decile_length"]}
                record.update(method=task["method"], update=model["update"], rkl=rkl.cpu().tolist(), **metrics)
                if not np.isfinite(record["rkl"]).all() or min(record["rkl"]) < -1e-5:
                    raise ValueError("Invalid per-token KL")
                records.append(record)
                if (i + 1) % 32 == 0:
                    write(
                        root / f"task-{index}/progress.json",
                        dict(
                            method=task["method"], update=model["update"], rows=i + 1, total=len(rows), time=time.time()
                        ),
                    )
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".tmp")
        pd.DataFrame(records).to_parquet(temp, index=False)
        temp.replace(target)
        write(
            target.with_suffix(".json"),
            dict(rows=len(records), seconds=time.time() - started, model=model, time=time.time()),
        )
        del actor
        gc.collect()
        torch.cuda.empty_cache()
    write(root / f"task-{index}/complete.json", dict(method=task["method"], time=time.time()))


def submit(root):
    import sys

    from gpu_guard.scheduler import submit_graph

    plan = json.loads((root / "plan.json").read_text())
    config = yaml.safe_load((Path(plan["tasks"][0]["run"]) / "config.yaml").read_text())
    env = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    env.update(
        PYTHONPATH=f"{ROOT}:{ROOT.parent}/cluster_tools",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        SWANLAB_MODE="cloud",
    )
    tasks = []
    for i, _ in enumerate(plan["tasks"]):
        cmd = [
            sys.executable,
            "-m",
            "gpu_guard",
            "run",
            "--log",
            str(root / f"task-{i}/worker.log"),
            "--",
            sys.executable,
            "-m",
            MODULE,
            "--root",
            str(root),
            "--task",
            str(i),
            "worker",
        ]
        tasks.append(
            dict(
                id=i, command=cmd, log=str(root / f"hq-{i}.log"), resources={"cpus": 6, "mem": 32768, "gpus/nvidia": 1}
            )
        )
    receipt = submit_graph(tasks, name=root.name, cwd=ROOT, environment=env, output=root)
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", type=int)
    parser.add_argument("action", choices=["prepare", "submit", "worker"])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "submit":
        submit(root)
    else:
        worker(root, args.task)


if __name__ == "__main__":
    main()
