# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolated target-token fitting probes; never export or replace campaign checkpoints."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from ..reuse_budget.prefix_alignment_report import ROOT
from .qwen_early_alignment import write
from .qwen_token_audit import RUN as AUDIT
from .qwen_token_audit import SOURCE

RUN = ROOT / "runs/qwen-early-token-probe-20261203/retry1"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_token_probe"


def prepare():
    source = json.loads((SOURCE / "plan.json").read_text())
    a = pd.read_parquet(AUDIT / "task-1/u160.parquet")
    b = pd.read_parquet(AUDIT / "task-0/u000.parquet")
    a = a.merge(b[["id", "position", "rkl"]], on=["id", "position"], suffixes=["", "_before"])
    early = a[a.position <= 30].copy()
    groups = [
        (
            "saturated",
            early[(early.rkl > 5) & (early.rkl_before > 5) & (early.reverse_gradient_l1 < 0.01)].nlargest(20, "rkl"),
            4,
        ),
        (
            "regressed",
            early[(early.rkl - early.rkl_before > 4) & (early.reverse_gradient_l1 > 0.1)].nlargest(20, "rkl"),
            2,
        ),
        (
            "ordinary_disagreement",
            early[(early.rkl > 1) & (early.rkl < 5) & (early.reverse_gradient_l1 > 0.2)].sample(
                frac=1, random_state=42
            ),
            2,
        ),
    ]
    picked, seen = [], set()
    for label, frame, count in groups:
        for r in frame.itertuples():
            source_id = r.id.split(":", 1)[1]
            if source_id in seen:
                continue
            seen.add(source_id)
            picked.append(dict(id=r.id, position=r.position, group=label, role="fit"))
            count -= 1
            if count == 0:
                break
    candidates = early[(early.rkl > 1) & ~early.id.map(lambda x: x.split(":", 1)[1]).isin(seen)]
    for r in candidates.sample(frac=1, random_state=18).itertuples():
        source_id = r.id.split(":", 1)[1]
        if source_id in seen:
            continue
        seen.add(source_id)
        picked.append(dict(id=r.id, position=r.position, group="unfitted_control", role="control"))
        if sum(x["role"] == "control" for x in picked) == 8:
            break
    plan = dict(
        checkpoint=source["tasks"][2]["models"][-1]["path"],
        teacher=source["teacher"],
        initial=source["initial"],
        cases=picked,
        steps=32,
        tasks=[
            dict(objective="reverse", lr=1e-6),
            dict(objective="reverse", lr=1e-5),
            dict(objective="forward", lr=1e-6),
        ],
        scope="Diagnostic fitting of selected heldout contexts; no benchmark or exported trained model",
    )
    if (RUN / "plan.json").exists():
        raise FileExistsError("Probe plan already exists")
    write(RUN / "plan.json", plan)


def worker(index):
    import gc
    import time

    import swanlab
    import torch

    from examples.mirroropd.research.backends.hf_models import hidden, load
    from verl.utils.linear import project

    plan = json.loads((RUN / "plan.json").read_text())
    task = plan["tasks"][index]
    torch.manual_seed(42)
    histories = pd.read_parquet(SOURCE / "histories.parquet").set_index("id")
    rows = []
    for case in plan["cases"]:
        r = histories.loc[case["id"]]
        rows.append(
            dict(**case, prompt_ids=r.prompt_ids.tolist(), response_ids=r.response_ids[: case["position"]].tolist())
        )
    teacher = load(path=plan["teacher"])
    teacher_logits = []
    with torch.inference_mode():
        for r in rows:
            h = hidden(teacher, [r], pad_id=151643)[-1:]
            teacher_logits.append(project(h, teacher.get_output_embeddings().weight).cpu())
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    actor = load(path=plan["checkpoint"], trainable=True)
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    original = json.loads((SOURCE / "plan.json").read_text())
    config = yaml.safe_load((Path(original["tasks"][0]["run"]) / "config.yaml").read_text())
    key = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"].get("SWANLAB_API_KEY")
    if key:
        swanlab.login(api_key=key)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name=f"qwen-target-probe-{task['objective']}-{task['lr']}",
        id=f"qwentokenprobe{index}20261203",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / f"task-{index}/swanlog"),
        config=plan | dict(task=task),
    )
    write(RUN / f"task-{index}/swanlab.json", dict(url=run.url, state="running"))
    optimizer = torch.optim.AdamW(
        actor.parameters(), lr=task["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
    )
    targets = [i for i, r in enumerate(rows) if r["role"] == "fit"]
    traces = []

    def scores(step):
        actor.eval()
        with torch.inference_mode():
            for i, r in enumerate(rows):
                h = hidden(actor, [r], pad_id=151643)[-1:]
                z = project(h, actor.get_output_embeddings().weight).double()
                lp = z.log_softmax(-1)
                lq = teacher_logits[i].to(z.device).double().log_softmax(-1)
                p = lp.exp()
                delta = lp - lq[:, : len(lp[0])]
                kl = (p * delta).sum(-1)
                g = p * (delta - kl[:, None])
                ti = lq.argmax(-1)
                traces.append(
                    dict(
                        id=r["id"],
                        position=r["position"],
                        role=r["role"],
                        group=r["group"],
                        step=step,
                        rkl=kl.item(),
                        student_at_teacher_top=p[0, ti].item(),
                        top1_agree=(lp.argmax(-1) == ti).item(),
                        reverse_gradient_l1=g.abs().sum().item(),
                    )
                )
        frame = pd.DataFrame(traces)
        temp = RUN / f"task-{index}/trace.tmp"
        frame.to_parquet(temp, index=False)
        temp.replace(temp.with_name("trace.parquet"))
        now = frame[frame.step == step]
        metrics = {f"{role}/rkl": g.rkl.mean() for role, g in now.groupby("role")}
        swanlab.log(metrics, step=step)
        write(RUN / f"task-{index}/progress.json", dict(step=step, **metrics))

    scores(0)
    started = time.time()
    optimization = []
    for step in range(1, plan["steps"] + 1):
        actor.get_decoder().train()
        optimizer.zero_grad(set_to_none=True)
        total = 0
        for i in targets:
            r = rows[i]
            h = hidden(actor, [r], pad_id=151643)[-1:]
            z = project(h, actor.get_output_embeddings().weight)
            with torch.no_grad():
                lp = z.double().log_softmax(-1)
                lq = teacher_logits[i].to(z.device).double().log_softmax(-1)
                p, q = lp.exp(), lq.exp()[:, : z.shape[-1]]
                delta = lp - lq[:, : z.shape[-1]]
                kl = (p * delta).sum(-1)
                gradient = p * (delta - kl[:, None]) if task["objective"] == "reverse" else p - q
                total += kl.item() / len(targets)
            z.backward((gradient / len(targets)).to(z.dtype))
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite diagnostic gradient")
        optimizer.step()
        optimization.append(dict(step=step, rkl_before_update=total, grad_norm=norm.item()))
        if step in (1, 4, 8, 16, 32):
            scores(step)
    write(RUN / f"task-{index}/optimization.json", optimization)
    swanlab.finish()
    write(RUN / f"task-{index}/swanlab.json", dict(url=run.url, state="complete"))
    write(RUN / f"task-{index}/complete.json", dict(seconds=time.time() - started, task=task))


def submit():
    import os
    import sys

    from gpu_guard.scheduler import submit_graph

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
    if os.environ.get("SWANLAB_API_KEY"):
        env["SWANLAB_API_KEY"] = os.environ["SWANLAB_API_KEY"]
    tasks = []
    for i in range(3):
        cmd = [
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
            dict(id=i, command=cmd, log=str(RUN / f"hq-{i}.log"), resources={"cpus": 6, "mem": 65536, "gpus/nvidia": 1})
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
