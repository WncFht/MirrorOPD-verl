# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-owned DAPO rollouts and fused full-vocabulary token diagnostics."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, ROOT
from .qwen_plateau_tokens import write

RUN = ROOT / "runs/qwen-b256-onpolicy-logratio"
TRAIN = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
EVAL = TRAIN.with_name(TRAIN.name + "-evaluations")
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_onpolicy_groups"
UPDATES = tuple(range(96, 961, 96))
EPSILONS = (0.2, 0.5, 0.8, 1.5, 3.0)
GAMMAS = (0.01, 0.1, 0.5)
GROUPS = ("A_weak", "A_strong", "B_weak", "B_strong", "C_weak", "C_strong")
COLORS = ("#a9cee4", "#2879ad", "#c7dac1", "#4b8655", "#efc398", "#cf6b31")
DATA = OWNER / "data/onpolicy-logratio"
FIG = OWNER / "figures/onpolicy-logratio"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def classify(ell, gradient, epsilon=0.8, gamma=0.1):
    side = np.where(ell > epsilon, "A", np.where(ell < -epsilon, "C", "B"))
    return np.char.add(np.char.add(side, "_"), np.where(gradient < gamma, "weak", "strong"))


def prepare():
    import yaml
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.offline_evaluation import write_config
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
    from verl.trainer.evaluation.jsonl import dump

    if (RUN / "plan.json").exists():
        raise FileExistsError("Existing plan; resume its tasks instead of overwriting")
    cfg = yaml.safe_load((TRAIN / "qwen4bi-rkl-full-b256-r16/config.yaml").read_text())
    source = Path(cfg["data"]["train_files"][0])
    raw = pd.read_parquet(source)
    baseline = read(ROOT / "runs/qwen-b256-plateau-cpu-span/plan.json")
    tokenizer = AutoTokenizer.from_pretrained(baseline["models"][0]["path"], local_files_only=True)
    selected = []
    # Uniform deterministic permutation, then the original prompt-length eligibility rule.
    for index in np.random.default_rng(260933791).permutation(len(raw)):
        row = raw.iloc[int(index)]
        prompt = row.prompt.tolist() if hasattr(row.prompt, "tolist") else row.prompt
        ids = tokenizer.apply_chat_template(
            prompt, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
        )
        if len(ids) > 4096:
            continue
        selected.append(
            dict(
                id=f"DAPO:row-{index}",
                dataset="DAPO",
                domain="math",
                prompt_ids=ids,
                ground_truth=row.reward_model["ground_truth"],
                source_row=int(index),
            )
        )
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError("Insufficient eligible prompts")
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / "questions.json").exists():
        if read(RUN / "questions.json") != selected:
            raise ValueError("Preserve incompatible prepared prompts")
    else:
        dump(RUN / "questions.json", selected)
    protocol = GenerationProtocol(
        temperature=1,
        top_p=1,
        top_k=-1,
        max_new_tokens=16384,
        prompt_limit=4096,
        seed=42,
        model_family="qwen3",
        template_json='{"enable_thinking": false}',
    )
    models = []
    for arm in ("rkl", "fkl"):
        for update in UPDATES:
            name = f"{arm}-u{update:03d}"
            folder = EVAL / "checkpoints" / f"qwen4bi-{arm}-full-b256-r16-u{update:03d}"
            origin = read(folder / "source.json")
            if origin["optimizer_update"] != update:
                raise ValueError("Checkpoint update mismatch")
            dest = RUN / name
            # Content-bound config validates the complete HF snapshot, not just its directory name.
            if (dest / "evaluation.json").exists():
                from examples.mirroropd.launchers.offline_evaluation import workload

                bound, existing_questions, _, protocols, _ = workload(dest / "evaluation.json")
                if (
                    existing_questions != selected
                    or bound["model"]["path"] != str((folder / "model").resolve())
                    or protocols["train"].metadata() != protocol.metadata()
                ):
                    raise ValueError("Preserve incompatible prepared workload")
            else:
                bound = write_config(
                    dest / "evaluation.json",
                    model=folder / "model",
                    questions=RUN / "questions.json",
                    datasets={
                        "DAPO": DatasetSpec(
                            name="DAPO", domain="math", path=str(source), verifier="math", n=1, protocol="train"
                        )
                    },
                    protocols={"train": protocol},
                    output=dest / "generation",
                    canonical=False,
                )
            models.append(
                dict(
                    arm=arm,
                    update=update,
                    name=name,
                    model=bound["model"],
                    config=str(dest / "evaluation.json"),
                    source_sha256=sha(folder / "source.json"),
                )
            )
    from examples.mirroropd.launchers.offline_evaluation import model_inventory

    teacher = str(Path(baseline["teacher"]).resolve())
    write(
        RUN / "plan.json",
        dict(
            models=models,
            teacher=teacher,
            teacher_inventory=model_inventory(teacher),
            updates=UPDATES,
            prompts=128,
            n=1,
            train_source=str(source),
            train_sha256=sha(source),
            questions_sha256=sha(RUN / "questions.json"),
            protocol=protocol.metadata(),
            selection_seed=260933791,
            scope="New checkpoint-owned DAPO rollouts, not recovered historical training batches",
            score_precision="BF16 decoder/projection, FP32 normalization and reduction",
            projection_chunk=128,
            epsilon=0.8,
            gamma=0.1,
            source_sha256=sha(Path(__file__)),
        ),
    )
    write(
        RUN / "automation-policy.json",
        dict(
            user_authorized=True,
            scope="20 Qwen checkpoints, 128 shared DAPO prompts each; new on-policy rollout and forward",
            preserve="All existing training/evaluation outputs and unrelated jobs",
            tracking="SwanLab online, fail on online errors",
            queued="silent",
            terminal="check once; do not restart monitoring",
        ),
    )
    print("Prepared 20 checkpoints x 128 fresh DAPO rollouts")


def tracking(spec, phase):
    import swanlab
    import yaml

    cfg = yaml.safe_load((TRAIN / "qwen4bi-rkl-full-b256-r16/config.yaml").read_text())
    key = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"].get("SWANLAB_API_KEY")
    if key:
        swanlab.login(api_key=key)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name=f"onpolicy-{spec['name']}-{phase}",
        id=f"opdgroups{spec['arm']}{spec['update']}{phase}20261206",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / spec["name"] / f"swanlog-{phase}"),
        config=dict(arm=spec["arm"], update=spec["update"], phase=phase, plan_sha256=sha(RUN / "plan.json")),
    )
    write(RUN / spec["name"] / f"swanlab-{phase}.json", dict(url=run.url, state="running"))
    return run, swanlab


def generate(index):
    spec = read(RUN / "plan.json")["models"][index]
    dest = RUN / spec["name"]
    if (dest / "generation/generation-complete.json").exists():
        return
    run, swanlab = tracking(spec, "generate")
    started = time.time()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.launchers.offline_evaluation",
            "--config",
            spec["config"],
            "--phase",
            "generate",
        ],
        cwd=ROOT,
        check=True,
    )
    swanlab.log({"generation_seconds": time.time() - started, "checkpoint_update": spec["update"]})
    swanlab.finish()
    write(dest / "swanlab-generate.json", dict(url=run.url, state="complete"))


def token_readout(lp, lq, token):
    import torch

    p, q = lp.exp(), lq.exp()
    delta = lp - lq
    r, f = (p * delta).sum(-1), -(q * delta).sum(-1)
    gr, gf = p * (delta - r[:, None]), p - q
    values = torch.stack(
        [
            lq.gather(1, token)[:, 0] - lp.gather(1, token)[:, 0],
            lp.gather(1, token)[:, 0],
            lq.gather(1, token)[:, 0],
            r,
            f,
            gr.abs().sum(-1),
            gf.abs().sum(-1),
            gr.gather(1, token)[:, 0],
            gf.gather(1, token)[:, 0],
        ],
        dim=1,
    )
    return values


def forward(index):
    import torch

    from examples.mirroropd.launchers.offline_evaluation import model_inventory, workload
    from examples.mirroropd.research.backends.hf_models import hidden, load

    plan = read(RUN / "plan.json")
    spec = plan["models"][index]
    dest = RUN / spec["name"]
    if (dest / "forward-complete.json").exists():
        for path, expected in read(dest / "forward-complete.json")["shards"].items():
            if sha(path) != expected:
                raise ValueError("Successful shard changed")
        return
    _, questions, _, _, _ = workload(spec["config"])
    if model_inventory(plan["teacher"]) != plan["teacher_inventory"]:
        raise ValueError("Teacher snapshot changed")
    if not (dest / "generation/generation-complete.json").exists():
        raise ValueError("Generation must be committed before forwarding")
    responses = [json.loads(line) for line in (dest / "generation/responses.jsonl").read_text().splitlines() if line]
    prompts = {q["id"]: q for q in questions}
    # Evaluation response IDs identify samples; source_id identifies the question.
    responses = [dict(r, id=r.get("source_id", r["id"]), original_id=r["id"]) for r in responses]
    if len(responses) != plan["prompts"] or len({r["id"] for r in responses}) != plan["prompts"]:
        raise ValueError("Incomplete or repeated prompt cohort")
    run, swanlab = tracking(spec, "forward")
    actor, teacher = load(path=spec["model"]["path"]), load(path=plan["teacher"])
    started, shards = time.time(), {}
    with torch.inference_mode():
        for number, response in enumerate(sorted(responses, key=lambda r: r["id"])):
            path = dest / "tokens" / f"{number:03d}.parquet"
            identity = hashlib.sha256(
                json.dumps([prompts[response["id"]], response], sort_keys=True).encode()
            ).hexdigest()
            if path.with_suffix(".json").exists():
                receipt = read(path.with_suffix(".json"))
                if receipt["response_identity"] != identity or receipt["sha256"] != sha(path):
                    raise ValueError("Resume shard identity changed")
                shards[str(path)] = receipt["sha256"]
                continue
            ids = response["response_ids"]
            if not ids:
                raise ValueError("Empty rollout; preserve evidence and diagnose")
            row = dict(prompt_ids=prompts[response["id"]]["prompt_ids"], response_ids=ids)
            # Each decoder visits the full prefix once. No per-token model forward or vocab cache on disk.
            hp = hidden(actor, [row], pad_id=151643)
            hq = hidden(teacher, [row], pad_id=151643)
            chunks = []
            for start in range(0, len(ids), plan["projection_chunk"]):
                end = min(start + plan["projection_chunk"], len(ids))
                lp = (hp[start:end] @ actor.get_output_embeddings().weight.T).float().log_softmax(-1)
                lq = (hq[start:end] @ teacher.get_output_embeddings().weight.T).float().log_softmax(-1)
                token = torch.tensor(ids[start:end], device=lp.device)[:, None]
                values = token_readout(lp, lq, token)
                values = values.cpu().numpy()  # One synchronized transfer per projection chunk.
                if not np.isfinite(values).all() or values[:, 3:5].min() < -1e-4:
                    raise ValueError("Nonfinite/negative KL in forward")
                frame = pd.DataFrame(
                    values,
                    columns=[
                        "ell",
                        "action_logp",
                        "action_logq",
                        "rkl",
                        "fkl",
                        "r_l1",
                        "f_l1",
                        "action_r_gradient",
                        "action_f_gradient",
                    ],
                )
                frame["position"] = np.arange(start + 1, end + 1)
                frame["token_id"] = ids[start:end]
                chunks.append(frame)
            tokens = pd.concat(chunks, ignore_index=True)
            tokens["id"], tokens["response_tokens"] = response["id"], len(ids)
            tokens["finish_reason"] = str(response.get("finish_reason"))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.parquet")
            tokens.to_parquet(temporary, index=False)
            temporary.replace(path)
            write(path.with_suffix(".json"), dict(response_identity=identity, sha256=sha(path), tokens=len(tokens)))
            shards[str(path)] = sha(path)
            del hp, hq, lp, lq
            swanlab.log(
                {
                    "completed_responses": number + 1,
                    "tokens": len(tokens),
                    "mean_rkl": float(tokens.rkl.mean()),
                    "mean_fkl": float(tokens.fkl.mean()),
                    "elapsed_seconds": time.time() - started,
                },
                step=number,
            )
            write(
                dest / "progress.json", dict(responses=number + 1, total=plan["prompts"], seconds=time.time() - started)
            )
            print(spec["name"], number + 1, "/", plan["prompts"], flush=True)
    swanlab.finish()
    write(dest / "swanlab-forward.json", dict(url=run.url, state="complete"))
    write(
        dest / "forward-complete.json",
        dict(
            shards=shards,
            seconds=time.time() - started,
            plan_sha256=sha(RUN / "plan.json"),
            responses_sha256=sha(dest / "generation/responses.jsonl"),
        ),
    )


def submit():
    from gpu_guard.scheduler import job_status, submit_graph

    from examples.mirroropd.launchers.evaluation_runtime import runtime_env

    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online SwanLab authentication must be present before submission")
    plan = read(RUN / "plan.json")
    output = RUN
    attempts = [RUN / "hq-job.json"] + sorted(RUN.glob("submission-*/hq-job.json"))
    attempts = [path for path in attempts if path.exists()]
    if attempts:
        previous = read(attempts[-1])
        status = job_status(previous["job_id"])
        if status["state"] not in {"complete", "failed", "canceled", "aborted"} or not status["occupancy_restored"]:
            raise RuntimeError("Prior owned job must be terminal and guardian-reclaimed before retry")
        output = RUN / f"submission-{len(attempts) + 1:03d}"
    tasks, forward_tasks, gate = [], [], None
    for index, spec in enumerate(plan["models"]):
        if (RUN / spec["name"] / "forward-complete.json").exists():
            continue
        generation = None
        for phase in ("generate", "forward"):
            if phase == "generate" and (RUN / spec["name"] / "generation/generation-complete.json").exists():
                continue
            task_id = len(tasks)
            command = [sys.executable, "-m", MODULE, phase, "--task", str(index)]
            deps = ([generation] if generation is not None else []) if phase == "forward" else []
            if gate is not None:
                deps = sorted(set(deps + [gate]))
            tasks.append(
                dict(
                    id=task_id,
                    label=spec["name"],
                    phase=phase,
                    priority=10 if phase == "forward" else 0,
                    deps=deps,
                    command=[
                        sys.executable,
                        "-m",
                        "gpu_guard",
                        "run",
                        "--log",
                        str(output / f"{spec['name']}-{phase}.log"),
                        "--",
                        *command,
                    ],
                    log=str(output / f"hq-{task_id}-{phase}.log"),
                    resources={"cpus": 6, "mem": 65536, "gpus/nvidia": 1},
                )
            )
            if phase == "generate":
                generation = task_id
            else:
                forward_tasks.append(task_id)
                if gate is None:
                    gate = task_id
    tasks.append(
        dict(
            id=len(tasks),
            deps=forward_tasks,
            phase="report",
            command=[sys.executable, "-m", MODULE, "render"],
            log=str(output / "report.log"),
            env={"CUDA_VISIBLE_DEVICES": ""},
            resources={"cpus": 4, "mem": 16384},
        )
    )
    env = runtime_env(RUN) | dict(
        VLLM_PLUGINS="",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        SWANLAB_MODE="online",
        SWANLAB_API_KEY=os.environ["SWANLAB_API_KEY"],
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
    )
    receipt = submit_graph(tasks, name=RUN.name, cwd=ROOT, environment=env, output=output)
    write(output / "execution-source.json", dict(sha256=sha(Path(__file__)), plan_sha256=sha(RUN / "plan.json")))
    (output / "source.py").write_bytes(Path(__file__).read_bytes())
    write(RUN / "latest-submission.json", dict(receipt=str(output / "hq-job.json"), job=receipt["job_id"]))
    print(json.dumps(dict(job_id=receipt["job_id"], server_uid=receipt["server_uid"])))


def tables():
    states, summary = [], []
    plan = read(RUN / "plan.json")
    for spec in plan["models"]:
        dest = RUN / spec["name"]
        receipt = read(dest / "forward-complete.json")
        parts = []
        for name, expected in receipt["shards"].items():
            if sha(name) != expected:
                raise ValueError("Completed token shard changed")
            parts.append(pd.read_parquet(name))
        d = pd.concat(parts, ignore_index=True)
        if d.id.nunique() != plan["prompts"]:
            raise ValueError("Missing prompt coverage")
        # Raw token proportions reproduce the paper's unit. Question-equal weights are a separate diagnostic.
        weights = 1 / d.groupby("id").id.transform("size").to_numpy() / plan["prompts"]
        loss = np.maximum(d[spec["arm"]].to_numpy(), 0)
        summary.append(
            dict(
                arm=spec["arm"],
                update=spec["update"],
                tokens=len(d),
                prompts=d.id.nunique(),
                mean_length=len(d) / plan["prompts"],
                mean_rkl=d.rkl.mean(),
                mean_fkl=d.fkl.mean(),
                mean_own_loss=loss.mean(),
                length_capped=(d.groupby("id").response_tokens.first() >= 16384).sum(),
            )
        )
        for scope in ("position_l1", "coordinate_abs"):
            grad = (
                d[f"{spec['arm'][0]}_l1"].to_numpy()
                if scope == "position_l1"
                else d[f"action_{spec['arm'][0]}_gradient"].abs().to_numpy()
            )
            for eps in EPSILONS:
                for gamma in GAMMAS:
                    labels = classify(d.ell.to_numpy(), grad, eps, gamma)
                    for group in GROUPS:
                        mask = labels == group
                        states.append(
                            dict(
                                arm=spec["arm"],
                                update=spec["update"],
                                scope=scope,
                                epsilon=eps,
                                gamma=gamma,
                                group=group,
                                count=int(mask.sum()),
                                token_share=float(mask.mean()),
                                question_share=float(weights @ mask),
                                own_loss_contribution=float((loss * mask).mean()),
                                own_loss_share=float((loss * mask).sum() / loss.sum()),
                                gradient_share=float((grad * mask).sum() / grad.sum()),
                            )
                        )
    states, summary = pd.DataFrame(states), pd.DataFrame(summary)
    check = states.groupby(["arm", "update", "scope", "epsilon", "gamma"])
    if not np.allclose(check[["token_share", "question_share", "own_loss_share", "gradient_share"]].sum(), 1):
        raise ValueError("Class partitions do not reconcile")
    for (arm, update, *_), part in check:
        expected = summary[(summary.arm == arm) & (summary["update"] == update)].tokens.item()
        if part["count"].sum() != expected:
            raise ValueError("Token count mismatch")
    return states, summary


def render():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    states, summary = tables()
    states.to_csv(DATA / "states.csv", index=False)
    summary.to_csv(DATA / "summary.csv", index=False)
    write(
        DATA / "sources.json",
        dict(
            plan=read(RUN / "plan.json"),
            plan_sha256=sha(RUN / "plan.json"),
            receipts={
                s["name"]: sha(RUN / s["name"] / "forward-complete.json") for s in read(RUN / "plan.json")["models"]
            },
        ),
    )

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=160)
        plt.close(fig)

    main = states[(states.scope == "position_l1") & (states.epsilon == 0.8) & (states.gamma == 0.1)]
    for measure in ("token_share", "own_loss_share", "gradient_share"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
        for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
            bottom = np.zeros(len(UPDATES))
            for group, color in zip(GROUPS, COLORS, strict=True):
                d = main[(main.arm == arm) & (main.group == group)].sort_values("update")
                v = 100 * d[measure].to_numpy()
                ax.bar(range(len(UPDATES)), v, bottom=bottom, color=color, label=group)
                bottom += v
            ax.set(
                xticks=range(len(UPDATES)),
                xticklabels=UPDATES,
                ylim=(0, 100),
                xlabel="Applied optimizer updates",
                ylabel="Share (%)",
                title=arm.upper(),
            )
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6)
        fig.suptitle(
            f"Checkpoint-owned DAPO rollouts: {measure}\nell=log(q/p), epsilon=.8; own logit gradient L1 threshold=.1"
        )
        save(fig, f"composition-{measure}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        d = main[main.arm == arm].copy()
        d["side"] = d.group.str[0]
        for side, color in (("A", COLORS[1]), ("B", COLORS[3]), ("C", COLORS[5])):
            series = d[d.side == side].groupby("update").token_share.sum().reindex(UPDATES)
            ax.plot(UPDATES, 100 * series, "o-", label=side, color=color)
        ax.set(title=arm.upper(), xlabel="Applied optimizer updates", ylabel="Generated tokens (%)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Paper categories on newly generated DAPO rollouts: A ell>.8, B |ell|<=.8, C ell<-.8")
    save(fig, "paper-abc")
    for arm in ("rkl", "fkl"):
        for scope in ("position_l1", "coordinate_abs"):
            fig, axes = plt.subplots(len(GAMMAS), len(EPSILONS), figsize=(20, 10), constrained_layout=True)
            for i, gamma in enumerate(GAMMAS):
                for j, eps in enumerate(EPSILONS):
                    ax, bottom = axes[i, j], np.zeros(len(UPDATES))
                    for group, color in zip(GROUPS, COLORS, strict=True):
                        d = states[
                            (states.arm == arm)
                            & (states.scope == scope)
                            & (states.epsilon == eps)
                            & (states.gamma == gamma)
                            & (states.group == group)
                        ].sort_values("update")
                        v = 100 * d.token_share.to_numpy()
                        ax.bar(range(len(UPDATES)), v, bottom=bottom, color=color, label=group)
                        bottom += v
                    ax.set(
                        xticks=range(len(UPDATES)),
                        xticklabels=UPDATES,
                        ylim=(0, 100),
                        title=f"epsilon={eps}, gamma={gamma}",
                    )
                    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=6)
            fig.suptitle(f"{arm.upper()} on-policy DAPO: threshold sensitivity / {scope}; ell=log(q/p)")
            save(fig, f"thresholds-{arm}-{scope}")
    from .qwen_loss_report import main as publish

    publish()
    write(
        RUN / "report-complete.json",
        dict(models=len(summary), tokens=int(summary.tokens.sum()), report=str(OWNER / "token-composition.md")),
    )
    print("Rendered on-policy paper categories in the consolidated report", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "generate", "forward", "render"])
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "submit":
        submit()
    elif args.action == "generate":
        generate(args.task)
    elif args.action == "forward":
        forward(args.task)
    else:
        render()


if __name__ == "__main__":
    main()
