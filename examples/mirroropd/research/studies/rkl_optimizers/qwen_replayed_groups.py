"""Fresh on-policy diagnostics on seed-reconstructed historical training prompt batches."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import qwen_onpolicy_groups as core

RUN = core.ROOT / "runs/qwen-b256-replayed-logratio"
REPLAY = core.ROOT / "runs/qwen-b256-training-prompt-replay"
MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_replayed_groups"
OUTERS = (1, 2, 4, 8, 12, 20, 30, 40, 50, 60)
UPDATES = tuple(16 * (outer - 1) for outer in OUTERS)


def prepare():
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.offline_evaluation import model_inventory, write_config
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol

    if (RUN / "plan.json").exists():
        raise FileExistsError("Resume the committed plan instead of replacing it")
    reconstruction = core.read(REPLAY / "reconstruction.json")
    if core.sha(REPLAY / "batches.jsonl") != reconstruction["batches_sha256"]:
        raise ValueError("Reconstructed prompt schedule changed")
    verification = core.read(REPLAY / "terminal-state-verification.json")
    for arm in ("rkl", "fkl"):
        state = core.TRAIN / f"qwen4bi-{arm}-full-b256-r16/checkpoints/global_step_60/data.pt"
        if not verification[arm]["generator_state_matches"] or core.sha(state) != verification[arm]["sha256"]:
            raise ValueError("Original sampler-state verification changed")
    source = Path(reconstruction["original_data"][0]["path"])
    if core.sha(source) != reconstruction["original_data"][0]["sha256"]:
        raise ValueError("Original training parquet changed")
    batches = {b["outer"]: b for b in map(json.loads, (REPLAY / "batches.jsonl").read_text().splitlines())}
    raw = pd.read_parquet(source)
    if len(raw) != reconstruction["filtered_rows"]:
        raise ValueError("Raw/filtered row mapping needs explicit reconstruction")
    baseline = core.read(core.ROOT / "runs/qwen-b256-plateau-cpu-span/plan.json")
    initial = Path(next(m["path"] for m in baseline["models"] if m["update"] == 0)).resolve()
    teacher = Path(baseline["teacher"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(initial, local_files_only=True)
    protocol = GenerationProtocol(
        temperature=1,
        top_p=1,
        top_k=-1,
        max_new_tokens=16384,
        prompt_limit=4096,
        seed=42,
        model_family="qwen3",
        template_json='{"enable_thinking": false}',
        repetition_detection={"min_pattern_size": 16, "max_pattern_size": 128, "min_count": 8},
    )
    questions = {}
    for outer in OUTERS:
        batch = batches[outer]
        if batch["generation_update"] != 16 * (outer - 1) or len(batch["prompts"]) != 256:
            raise ValueError("Original batch timing/count mismatch")
        cohort = []
        for row in batch["prompts"]:
            original = raw.iloc[row["filtered_index"]]
            prompt = original.prompt.tolist() if hasattr(original.prompt, "tolist") else original.prompt
            if prompt != row["prompt"]:
                raise ValueError("Original row content differs from reconstructed batch")
            ids = tokenizer.apply_chat_template(
                prompt, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
            )
            if len(ids) > 4096:
                raise ValueError("Original prompt eligibility changed")
            cohort.append(
                dict(
                    id=f"DAPO:row-{row['filtered_index']}",
                    dataset="DAPO",
                    domain="math",
                    prompt_ids=ids,
                    ground_truth=original.reward_model["ground_truth"],
                    source_row=row["filtered_index"],
                    source_outer=outer,
                    prompt_sha256=row["prompt_sha256"],
                )
            )
        questions[outer] = cohort
        core.write(RUN / f"questions/outer-{outer:03d}.json", cohort)
    models = []
    for arm in ("rkl", "fkl"):
        for outer, update in zip(OUTERS, UPDATES, strict=True):
            name = f"{arm}-u{update:03d}"
            if update:
                folder = core.EVAL / "checkpoints" / f"qwen4bi-{arm}-full-b256-r16-u{update:03d}"
                origin = core.read(folder / "source.json")
                if origin["optimizer_update"] != update:
                    raise ValueError("Checkpoint coordinates differ")
                model = folder / "model"
            else:
                model = initial
            dest = RUN / name
            bound = write_config(
                dest / "evaluation.json",
                model=model,
                questions=RUN / f"questions/outer-{outer:03d}.json",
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
                    source_outer=outer,
                    source_outer_end_update=16 * outer,
                    questions_sha256=core.sha(RUN / f"questions/outer-{outer:03d}.json"),
                )
            )
    core.write(
        RUN / "plan.json",
        dict(
            models=models,
            teacher=str(teacher),
            teacher_inventory=model_inventory(teacher),
            updates=UPDATES,
            outers=OUTERS,
            prompts=256,
            n=1,
            protocol=protocol.metadata(),
            projection_chunk=128,
            reconstruction=reconstruction,
            terminal_verification=verification,
            epsilon=0.8,
            gamma=0.1,
            source_sha256=core.sha(Path(__file__)),
            core_sha256=core.sha(Path(core.__file__)),
            scope="Original shuffled training prompt batches; fresh answers from each batch's pre-update checkpoint",
            score_precision="BF16 decoder/projection, FP32 normalization/reduction",
            limitation=(
                "Original responses, historical RNG scheduling, masks and early optimizer states are not restored"
            ),
        ),
    )
    core.write(
        RUN / "automation-policy.json",
        dict(
            user_authorized=True,
            interval_seconds=1200,
            queued="silent",
            terminal="one check; no terminal monitor restart",
            instructions=(
                "Scope only this Qwen RKL/FKL original-prompt replay: 10 stages per arm, 256 prompts per stage. "
                "Fresh generation and dual-KL/logit-gradient forward only; no training or inner heldout scoring. "
                "Preserve all successful outputs, old benchmark results, frozen sources and unrelated jobs. "
                "Inspect plan.json, generation/forward progress, owned GPU workers and guardian reclaim. "
                "SwanLab online. Retry failed owned stages only after guardian reclaim; do not restart healthy work. "
                "Render paper-defined token categories and gradient figures, "
                "thresholds in appendix; update repository report. "
                "Report actual checkpoint/response/token coverage "
                "and distinguish reconstructed prompts from original answers."
            ),
        ),
    )
    print("Prepared 20 stages x 256 original prompts; generation updates:", UPDATES, flush=True)


def tracking(spec, phase):
    import swanlab

    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name=f"replayed-{spec['name']}-{phase}",
        id=f"replaygroups{spec['arm']}{spec['update']}{phase}20261206",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / spec["name"] / f"swanlog-{phase}"),
        config=dict(
            arm=spec["arm"],
            update=spec["update"],
            source_outer=spec["source_outer"],
            phase=phase,
            plan_sha256=core.sha(RUN / "plan.json"),
        ),
    )
    core.write(RUN / spec["name"] / f"swanlab-{phase}.json", dict(url=run.url, state="running"))
    return run, swanlab


def render():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reuse only scientific aggregation; the common publisher owns the prose.
    core.render()
    rows = []
    for spec in core.read(RUN / "plan.json")["models"]:
        total_loss = early_loss = total_grad = early_grad = total_tokens = early_tokens = 0
        for path, expected in core.read(RUN / spec["name"] / "forward-complete.json")["shards"].items():
            if core.sha(path) != expected:
                raise ValueError("Successful shard changed")
            d = pd.read_parquet(path)
            loss = np.maximum(d[spec["arm"]].to_numpy(), 0)
            grad = d[f"{spec['arm'][0]}_l1"].to_numpy()
            early = d.position.to_numpy() <= max(1, int(np.ceil(len(d) * 0.1)))
            total_loss += loss.sum()
            early_loss += loss[early].sum()
            total_grad += grad.sum()
            early_grad += grad[early].sum()
            total_tokens += len(d)
            early_tokens += int(early.sum())
        rows.append(
            dict(
                arm=spec["arm"],
                update=spec["update"],
                source_outer=spec["source_outer"],
                tokens=total_tokens,
                early_token_share=early_tokens / total_tokens,
                early_loss_share=early_loss / total_loss,
                early_gradient_share=early_grad / total_grad,
            )
        )
    early = pd.DataFrame(rows)
    early.to_csv(core.DATA / "early-position.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("early_loss_share", "early_gradient_share"), strict=True):
        for arm in ("rkl", "fkl"):
            d = early[early.arm == arm].sort_values("update")
            ax.plot(d["update"], 100 * d[metric], "o-", label=arm.upper())
        ax.set(xlabel="Pre-rollout optimizer updates", ylabel="Share (%)", title=metric)
        ax.grid(alpha=0.2)
        ax.legend()
    for ext in ("png", "svg", "pdf"):
        fig.savefig(core.FIG / f"early-position.{ext}", dpi=160)
    plt.close(fig)
    from .qwen_loss_report import main as publish

    publish()
    page = core.OWNER / "token-composition.md"
    core.write(
        RUN / "report-complete.json",
        dict(
            models=20,
            responses=5120,
            report=str(page),
            tokens=int(early.tokens.sum()),
            scope="Original prompt schedule resampling",
        ),
    )


def watch():
    from gpu_guard import lock
    from gpu_guard.scheduler import job_status, server_dir

    monitor = Path(os.environ.get("MIRROROPD_REPLAY_MONITOR_DIR", RUN / "monitor"))
    monitor.mkdir(parents=True, exist_ok=True)
    with lock(monitor / "observer.lock", wait=False):
        if (monitor / "terminal-delivered.json").exists():
            return
        saved = (
            core.read(monitor / "hook-state.json")
            if (monitor / "hook-state.json").exists()
            else dict(last_hook=time.time())
        )
        thread = os.environ["CODEX_THREAD_ID"]
        while True:
            try:
                receipt = core.read(core.read(RUN / "latest-submission.json")["receipt"])
                access = core.read(server_dir() / "hq-current/access.json")
                if access["server_uid"] != receipt["server_uid"]:
                    raise RuntimeError("Scheduler identity changed; reconcile the original receipt")
                status = job_status(receipt["job_id"])
                gpu_ids = {t["id"] for t in receipt["tasks"] if t.get("resources", {}).get("gpus/nvidia", 0)}
                required = {
                    f"{receipt['server_uid']}:{receipt['job_id']}:{t['id']}"
                    for t in status["tasks"]
                    if t["id"] in gpu_ids and t.get("started_at")
                }
                restored = {e["key"] for e in status["executions"] if e.get("occupancy_restored")}
                terminal = status["state"] in {"complete", "failed", "canceled", "aborted"}
                terminal = terminal and status["occupancy_restored"] and required <= restored
                active = any(t["state"] == "running" for t in status["tasks"])
                progress = {}
                for spec in core.read(RUN / "plan.json")["models"]:
                    folder = RUN / spec["name"]
                    progress[spec["name"]] = dict(
                        generated=(folder / "generation/generation-complete.json").exists(),
                        forwarded=(folder / "forward-complete.json").exists(),
                        progress=core.read(folder / "progress.json") if (folder / "progress.json").exists() else None,
                    )
                now = time.time()
                snapshot = dict(
                    time=now,
                    job=receipt["job_id"],
                    server_uid=receipt["server_uid"],
                    terminal=terminal,
                    status=status,
                    progress=progress,
                )
                core.write(monitor / "inspection-latest.json", snapshot)
                core.write(monitor / "hook-state.json", saved)
                if terminal or (active and now - saved["last_hook"] >= 1200):
                    reason = "terminal" if terminal else "periodic"
                    message = (
                        f"[User-authorized 20-minute original-prompt replay inspection] root={RUN}; "
                        f"job={receipt['job_id']}; server_uid={receipt['server_uid']}; reason={reason}. "
                        "Read automation-policy.json, plan.json, monitor/inspection-latest.json "
                        "and stage progress/errors. "
                        "Inspect owned workers, SwanLab online and guardian reclaim. "
                        "Preserve completed results and unrelated jobs. "
                        "Report generation/forward checkpoint, response and token coverage; "
                        "finish paper-defined category plots "
                        "and repository loss/gradient report. Original shuffled prompts, newly sampled answers. "
                        "Diagnose/retry failed owned stages only after reclaim. "
                        "Queued silent; terminal check once, no restart."
                    )
                    command = ["codex", "queue", "--thread", thread, "--message", message, "--resume"]
                    if os.environ.get("CODEX_QUEUE_REMOTE"):
                        command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
                    if "warning" in (result.stdout + result.stderr).lower():
                        raise RuntimeError(result.stdout + result.stderr)
                    saved = dict(last_hook=now, reason=reason, job=receipt["job_id"])
                    core.write(monitor / "hook-state.json", saved)
                    if terminal:
                        core.write(monitor / "terminal-delivered.json", saved)
                        return
            except Exception as error:
                core.write(monitor / "error.json", dict(time=time.time(), error=repr(error)))
            time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "submit", "generate", "forward", "render", "watch"))
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    core.RUN, core.MODULE, core.UPDATES, core.tracking = RUN, MODULE, UPDATES, tracking
    if args.action == "submit":
        core.submit()
    elif args.action == "generate":
        core.generate(args.task)
    elif args.action == "forward":
        core.forward(args.task)
    elif args.action == "watch":
        watch()
    else:
        render()


if __name__ == "__main__":
    main()
