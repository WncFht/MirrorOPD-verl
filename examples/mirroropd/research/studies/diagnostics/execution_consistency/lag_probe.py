# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay full saved histories to separate same-weight TIM from endpoint weight lag."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def worker(args):
    os.environ.update(TIM_RUN=str(args.run), TIM_OUTPUT=str(args.output), VLLM_BATCH_INVARIANT="1")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.initialization import no_init_weights

    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.models.transformers.vllm_aligned import action_logprobs, configure_math, install
    from verl.utils.linear import project

    from .inputs import load_rows
    from .native import merge

    torch.set_num_threads(2)
    configure_math()
    folder = args.run / f"checkpoints/global_step_{args.checkpoint}/actor/huggingface"
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    config._attn_implementation = "flash_attention_2"
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    state = merge(args.checkpoint)
    model.load_state_dict(state, assign=True, strict=True)
    del state
    model.cuda()
    for parameter in model.parameters():
        parameter.data = parameter.data.bfloat16()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    legal = sorted(set(tokenizer.get_vocab().values()))
    if args.arm == "aligned":
        install(model, legal_ids=legal)
    else:
        apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    illegal = torch.tensor(sorted(set(range(config.vocab_size)) - set(legal)), device="cuda")
    model.eval()
    for outer in args.outers:
        target = args.output / f"{args.arm}-checkpoint{args.checkpoint}-rollout{outer}.pt"
        if target.exists():
            continue
        scores = {}
        for number, row in enumerate(load_rows(outer)):
            ids = torch.tensor([row["prompt_ids"] + row["response_ids"]], device="cuda")
            positions = torch.arange(ids.shape[1], device="cuda")[None]
            extra = {}
            if args.arm == "aligned":
                offsets = torch.tensor([0, ids.shape[1]], dtype=torch.int32)
                extra = dict(cu_seqlens=offsets.cuda(), cu_seqlens_cpu=offsets)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.model(ids, position_ids=positions, use_cache=False, **extra).last_hidden_state[0]
                indices = torch.tensor(row["response_mask"], device="cuda").bool().nonzero().flatten()
                selected = hidden[indices + len(row["prompt_ids"]) - 1]
                actions = torch.tensor(row["response_ids"], device="cuda")[indices]
                chunks = []
                for start in range(0, len(actions), 256):
                    with torch.autocast("cuda", enabled=False):
                        logits = project(selected[start : start + 256], model.lm_head.weight)
                        logits.index_fill_(-1, illegal, -torch.inf)
                        chunks.append(action_logprobs(logits, actions[start : start + 256]).cpu())
                scores[row["id"]] = torch.cat(chunks)
            print("SCORED", args.arm, args.checkpoint, outer, number + 1, len(actions), flush=True)
        torch.save(dict(scores=scores), target)


def summary(args):
    os.environ.update(TIM_RUN=str(args.run), TIM_OUTPUT=str(args.output))
    import torch

    from .inputs import load_rows
    from .metrics import compare

    def load(checkpoint, outer, arm="aligned"):
        return torch.load(args.output / f"{arm}-checkpoint{checkpoint}-rollout{outer}.pt", weights_only=True)["scores"]

    def prefix_weights(after, before):
        """Weight at action h uses actions [0,h), restricted to rows surviving h."""
        result = {}
        for horizon in (0, 32, 128, 256, 512, 1024, 2048, 4096, 6144):
            values = [
                (after[k].double() - before[k].double())[:horizon].sum() for k in before if len(before[k]) > horizon
            ]
            if not values:
                continue
            logs = torch.stack(values)

            def stats(logs):
                normalized = logs.softmax(0)
                return dict(
                    ess_fraction=float(1 / (len(logs) * normalized.square().sum())),
                    max_normalized_weight=float(normalized.max()),
                    log_mean_weight=float(logs.logsumexp(0) - torch.tensor(len(logs)).double().log()),
                )

            caps = {}
            for cap in (2.0, 5.0, 10.0):
                threshold = torch.tensor(cap).double().log()
                clipped = logs.clamp(max=threshold)
                caps[str(cap)] = dict(**stats(clipped), fraction_clipped=float((logs > threshold).double().mean()))
            bounded = logs.clamp(min=-0.6931471805599453, max=0.6931471805599453)
            result[str(horizon)] = dict(
                n=len(logs),
                raw=stats(logs),
                logweight_quantiles=torch.quantile(logs, torch.tensor([0.0, 0.5, 1.0]).double()).tolist(),
                upper_clip=caps,
                two_sided_0p5_2=dict(**stats(bounded), fraction_changed=float((logs != bounded).double().mean())),
            )
        return result

    result = dict(
        scope=dict(
            run=str(args.run),
            baseline="runs/tim-full-vocab-50outer-20261121",
            protocol="64 saved full histories per rollout; all valid actions; checkpoints after updates",
            scorer="Production vLLM-aligned backbone and V2 action readout, BF16 parameters/FP32 logits; replica",
            comparison="Runs generated their own histories; native control reuses aligned-run histories and weights",
            lag="Checkpoint endpoints separated by 16 or32 actual updates; no intermediate inner checkpoint replay",
            weighting="Exclusive prefix [0,h), conditional on histories surviving h; no training correction enabled",
        ),
        same_weight={},
        native_control={},
        weight_lag={},
        factorization={},
    )
    for checkpoint in (29, 30, 31):
        outer = checkpoint + 1
        behavior = {r["id"]: r["behavior"] for r in load_rows(outer)}
        result["same_weight"][str(checkpoint)] = compare(load(checkpoint, outer), behavior)
    for outer, old, new in ((30, 29, 30), (30, 29, 31), (31, 30, 31)):
        before, after = load(old, outer), load(new, outer)
        behavior = {r["id"]: r["behavior"] for r in load_rows(outer)}
        label = f"rollout{outer}/checkpoint{new}_vs_{old}"
        result["weight_lag"][label] = dict(
            anchored=compare(after, before),
            behavior_denominator=compare(after, behavior),
            strict_prefix_weights=prefix_weights(after, behavior),
        )
        errors = []
        for key in before:
            mixed = after[key].double() - behavior[key].double()
            tim = before[key].double() - behavior[key].double()
            lag = after[key].double() - before[key].double()
            errors.append(float(((mixed - tim).cumsum(0) - lag.cumsum(0)).abs().max()))
        result["factorization"][label] = dict(max_prefix_logweight_error=max(errors))
    behavior = {r["id"]: r["behavior"] for r in load_rows(31)}
    result["native_control"] = dict(
        vs_behavior=compare(load(30, 31, "native"), behavior),
        vs_aligned=compare(load(30, 31, "native"), load(30, 31)),
    )
    baseline = Path("runs/tim-posttrain-20261121/tim-summary.json")
    if baseline.exists():
        old = json.loads(baseline.read_text())
        result["previous_run"] = {k: old[k] for k in ("same_weight", "weight_drift")}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if not args.plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 4))
    baseline_metric = result.get("previous_run", {}).get("same_weight", {}).get("checkpoint30/native_legal")
    series = [("Aligned, inner0", result["same_weight"]["30"])]
    if baseline_metric:
        series.append(("Previous run, inner0", baseline_metric))
    for name, label in (("16 updates", "rollout30/checkpoint30_vs_29"), ("32 updates", "rollout30/checkpoint31_vs_29")):
        series.append((f"Aligned, {name}", result["weight_lag"][label]["behavior_denominator"]))
    for label, metric in series:
        points = sorted((int(h), 100 * v["ess_fraction"]) for h, v in metric["prefix"].items())
        axis.plot(*zip(*points, strict=True), marker="o", label=label)
    axis.set(xlabel="Prefix length (surviving histories)", ylabel="ESS / N (%)", yscale="log", ylim=(1, 120))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"tim-vs-lag.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--arm", choices=("aligned", "native"), default="aligned")
    parser.add_argument("--outers", type=int, nargs="+", default=[30, 31, 32])
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Also draw figures; requires matplotlib")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summary(args)
    elif args.checkpoint is not None:
        worker(args)
    else:
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        jobs = [(29, "aligned", [30]), (30, "aligned", [30, 31]), (31, "aligned", [30, 31, 32]), (30, "native", [31])]
        for offset in range(0, len(jobs), 2):
            children = []
            for device, (checkpoint, arm, outers) in zip(devices, jobs[offset : offset + 2], strict=True):
                log = (args.output / f"{arm}-{checkpoint}.log").open("w")
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    __name__.replace(
                        "__main__", "examples.mirroropd.research.studies.diagnostics.execution_consistency.lag_probe"
                    ),
                    "--run",
                    str(args.run),
                    "--output",
                    str(args.output),
                    "--checkpoint",
                    str(checkpoint),
                    "--arm",
                    arm,
                    "--outers",
                    *map(str, outers),
                ]
                child = subprocess.Popen(
                    command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), stdout=log, stderr=subprocess.STDOUT
                )
                children.append((child, log))
            codes = []
            for child, log in children:
                codes.append(child.wait())
                log.close()
            if any(codes):
                raise RuntimeError(f"Replay failed: {codes}; inspect worker logs")
        summary(args)


if __name__ == "__main__":
    main()
