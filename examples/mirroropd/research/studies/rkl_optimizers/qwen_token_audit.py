# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect candidate probabilities and exact logit gradients at early fixed histories."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..reuse_budget.prefix_alignment_report import ROOT
from .qwen_early_alignment import write

SOURCE = ROOT / "runs/qwen-early-alignment-20261203"
RUN = ROOT / "runs/qwen-early-token-audit-20261203/retry1"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_token_audit"


def prepare():
    original = json.loads((SOURCE / "plan.json").read_text())
    selections = [(0, [0, 80, 160]), (2, [80, 160]), (7, [160])]
    tasks = []
    for index, updates in selections:
        source = original["tasks"][index]
        tasks.append(dict(method=source["method"], models=[m for m in source["models"] if m["update"] in updates]))
    plan = dict(
        source=str(SOURCE),
        teacher=original["teacher"],
        initial=original["initial"],
        histories_sha256=original["histories_sha256"],
        tasks=tasks,
        first_tokens=100,
    )
    if (RUN / "plan.json").exists():
        raise FileExistsError("Diagnostic plan already exists")
    write(RUN / "plan.json", plan)


def distribution_audit(zp, zq, *, topk=4):
    """Full native RKL and gradient, plus both distributions' leading candidates."""
    import torch

    lp, lq = zp.double().log_softmax(-1), zq.double().log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    width = zp.shape[-1]
    delta = lp - lq[:, :width]
    contributions = p * delta
    kl = contributions.sum(-1)
    gradient = p * (delta - kl[:, None])
    pi, qi = lp.topk(topk, dim=-1).indices, lq.topk(topk, dim=-1).indices
    if int(qi.max()) >= width:
        raise ValueError("Teacher top candidate outside student native support")
    ids = torch.cat([pi, qi], dim=-1)
    head = torch.gather(p, 1, pi[:, :1])[:, 0]
    return dict(
        rkl=kl,
        student_top_id=pi[:, 0],
        teacher_top_id=qi[:, 0],
        student_top_prob=head,
        teacher_at_student_top=q.gather(1, pi[:, :1])[:, 0],
        student_at_teacher_top=p.gather(1, qi[:, :1])[:, 0],
        teacher_top_prob=q.gather(1, qi[:, :1])[:, 0],
        student_entropy=-(p * lp).sum(-1),
        teacher_entropy=-(q * lq).sum(-1),
        reverse_gradient_l1=gradient.abs().sum(-1),
        reverse_gradient_l2=gradient.square().sum(-1).sqrt(),
        forward_gradient_l1=(p - q[:, :width]).abs().sum(-1),
        positive_kl=contributions.clamp_min(0).sum(-1),
        negative_kl=contributions.clamp_max(0).sum(-1),
        candidate_ids=ids,
        candidate_student_lp=lp.gather(1, ids),
        candidate_teacher_lp=lq.gather(1, ids),
        candidate_contribution=contributions.gather(1, ids),
        candidate_gradient=gradient.gather(1, ids),
        gradient_sum=gradient.sum(-1),
    )


def worker(index):
    import hashlib

    import torch
    from transformers import AutoTokenizer

    from examples.mirroropd.research.backends.hf_models import hidden, load
    from verl.utils.linear import project

    plan = json.loads((RUN / "plan.json").read_text())
    if hashlib.sha256((SOURCE / "histories.parquet").read_bytes()).hexdigest() != plan["histories_sha256"]:
        raise ValueError("Bound histories changed")
    task = plan["tasks"][index]
    rows = pd.read_parquet(SOURCE / "histories.parquet").to_dict("records")
    for row in rows:
        row["prompt_ids"] = row["prompt_ids"].tolist()
        row["response_ids"] = row["response_ids"][:100].tolist()
    tokenizer = AutoTokenizer.from_pretrained(plan["initial"], local_files_only=True)
    other = AutoTokenizer.from_pretrained(plan["teacher"], local_files_only=True)
    other_vocab = other.get_vocab()
    mapping = [(k, v, other_vocab.get(k)) for k, v in tokenizer.get_vocab().items() if other_vocab.get(k) != v]
    if mapping:
        raise ValueError(f"Tokenizer ID mappings differ: {len(mapping)}")
    write(
        RUN / f"task-{index}/tokenizer-check.json",
        dict(equal_student_mapping=True, student_vocab=len(tokenizer), teacher_vocab=len(other)),
    )
    teacher = load(path=plan["teacher"])
    cache = {}
    with torch.inference_mode():
        for row in rows:
            cache[row["id"]] = hidden(teacher, [row], pad_id=151643).cpu()
        tw = teacher.get_output_embeddings().weight.detach().clone()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    for model in task["models"]:
        target = RUN / f"task-{index}/u{model['update']:03d}.parquet"
        if target.exists():
            continue
        actor = load(path=model["path"])
        records = []
        with torch.inference_mode():
            for ri, row in enumerate(rows):
                hs = hidden(actor, [row], pad_id=151643)
                ht = cache[row["id"]].to("cuda")
                sw = actor.get_output_embeddings().weight
                for start in range(0, len(hs), 16):
                    zs = project(hs[start : start + 16], sw)
                    zt = project(ht[start : start + 16], tw)
                    values = {k: v.cpu().numpy() for k, v in distribution_audit(zs, zt).items()}
                    for j in range(len(zs)):
                        pos = start + j
                        record = {k: row[k] for k in ["id", "bank", "dataset", "full_length"]}
                        record.update(
                            method=task["method"],
                            update=model["update"],
                            position=pos + 1,
                            action_id=row["response_ids"][pos],
                        )
                        for key, value in values.items():
                            record[key] = value[j].tolist()
                        records.append(record)
                if (ri + 1) % 32 == 0:
                    write(
                        RUN / f"task-{index}/progress.json",
                        dict(method=task["method"], update=model["update"], rows=ri + 1),
                    )
        frame = pd.DataFrame(records)
        if not np.isfinite(frame.rkl).all() or frame.rkl.min() < -1e-8 or frame.gradient_sum.abs().max() > 1e-9:
            raise ValueError("KL/gradient validation failed")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(target)
        del actor
        gc.collect()
        torch.cuda.empty_cache()
    write(RUN / f"task-{index}/complete.json", dict(method=task["method"]))


def submit():
    import sys

    from gpu_guard.scheduler import submit_graph

    plan = json.loads((RUN / "plan.json").read_text())
    original = json.loads((SOURCE / "plan.json").read_text())
    config = yaml.safe_load((Path(original["tasks"][0]["run"]) / "config.yaml").read_text())
    env = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    env.update(
        PYTHONPATH=f"{ROOT}:{ROOT.parent}/cluster_tools",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        SWANLAB_MODE="online",
    )
    tasks = []
    for i in range(len(plan["tasks"])):
        command = [
            sys.executable,
            "-m",
            "gpu_guard",
            "run",
            "--log",
            str(RUN / f"task-{i}/worker.log"),
            "--",
            sys.executable,
            "-m",
            MODULE,
            "--task",
            str(i),
            "worker",
        ]
        tasks.append(
            dict(
                id=i,
                command=command,
                log=str(RUN / f"hq-{i}.log"),
                resources={"cpus": 6, "mem": 32768, "gpus/nvidia": 1},
            )
        )
    result = submit_graph(tasks, name=RUN.name, cwd=ROOT, environment=env, output=RUN)
    print(json.dumps(dict(job_id=result["job_id"], server_uid=result["server_uid"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "worker"])
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "submit":
        submit()
    else:
        worker(args.task)
