# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired fixed-history OPD experiments with real checkpoint Adam state.

Independent GPU replicas preserve original full-batch gradient accumulation,
FP32 masters and BF16 forward. They do not replay FSDP communication ordering.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

from .replay_weights import stats
from .state_weights import make_weights


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def input_row(row, device="cuda"):
    prompt, response = row["prompt_ids"], row["response_ids"]
    ids = torch.tensor([prompt + response], device=device)
    offsets = torch.tensor([0, ids.shape[1]], dtype=torch.int32)
    positions = torch.arange(ids.shape[1], device=device)[None]
    return dict(input_ids=ids, position_ids=positions, cu_seqlens=offsets.to(device), cu_seqlens_cpu=offsets), len(
        prompt
    )


def teacher(args):
    from transformers import AutoModelForCausalLM

    settings = json.loads((args.data / "settings.json").read_text())
    model = (
        AutoModelForCausalLM.from_pretrained(
            settings["teacher"], dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
        )
        .cuda()
        .eval()
    )
    rows = torch.load(args.data / "rows.pt", weights_only=False)
    if args.worker == 0:
        torch.save(model.lm_head.weight.detach().cpu(), args.data / "teacher-head.pt")
    with torch.no_grad():
        for i, row in enumerate(rows):
            path = args.data / "teacher" / f"{i:04d}.pt"
            if i % args.workers != args.worker or path.exists():
                continue
            inputs, start = input_row(row)
            hidden = model.model(inputs["input_ids"], use_cache=False).last_hidden_state[0, start - 1 : -1]
            if not torch.isfinite(hidden).all():
                raise ValueError("Nonfinite teacher hidden")
            torch.save(hidden.cpu(), path)
            print("TEACHER", args.worker, i, len(hidden), flush=True)


def build_model(args, checkpoint):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.initialization import no_init_weights

    from verl.models.transformers.full_vocab import install_full_vocab_adapter
    from verl.models.transformers.vllm_aligned import install

    folder = args.run / f"checkpoints/global_step_{checkpoint}/actor/huggingface"
    hf = AutoConfig.from_pretrained(folder, local_files_only=True)
    hf._attn_implementation = "flash_attention_2"
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(hf, dtype=torch.float32)
    state = torch.load(args.data / f"state{checkpoint}.pt", weights_only=False, map_location="cpu", mmap=True)
    model.load_state_dict(state["model"], assign=False, strict=True)
    model.tie_weights()
    if [n for n, _ in model.named_parameters()] != state["names"]:
        raise ValueError("Restored optimizer parameter order differs")
    model.cuda()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    install(model, legal_ids=sorted(set(tokenizer.get_vocab().values())))
    install_full_vocab_adapter(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    optimizer.load_state_dict(state["optimizer"])
    if {int(s["step"]) for s in optimizer.state.values()} != {checkpoint * 16}:
        raise ValueError("Historical optimizer step not restored")
    del state
    return model, optimizer


def forward(model, row, callback):
    inputs, start = input_row(row)

    def output(hidden, head):
        return head(hidden[0, start - 1 : -1], full_vocab_callback=callback)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inputs, full_vocab_callback=output)


def action_scores(hidden, weight, actions, illegal):
    from verl.models.transformers.vllm_aligned import action_logprobs
    from verl.utils.linear import project

    result = []
    for start in range(0, len(hidden), 256):
        with torch.autocast("cuda", enabled=False):
            logits = project(hidden[start : start + 256], weight.to(hidden.dtype))
            logits.index_fill_(-1, illegal, -torch.inf)
            result.append(action_logprobs(logits, actions[start : start + 256]))
    return torch.cat(result)


def branch(args):
    from verl.models.transformers.vllm_aligned import configure_math
    from verl.trainer.distillation.conditional import ConditionalSupport, conditional_reverse_kl_result
    from verl.trainer.distillation.evaluation import score_rkl_rows
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

    configure_math()
    torch.use_deterministic_algorithms(True)
    from functools import partial

    import flash_attn

    flash_attn.flash_attn_varlen_func = partial(flash_attn.flash_attn_varlen_func, deterministic=True)
    all_rows = torch.load(args.data / "rows.pt", weights_only=False)
    train = [r for r in all_rows if r.get("outer") == args.outer]
    heldout = [r for r in all_rows if r["bank"] != "train"]
    if args.limit:
        train = train[: args.limit]
    if args.max_response:
        train = [
            dict(r, response_ids=r["response_ids"][: args.max_response], behavior=r["behavior"][: args.max_response])
            for r in train
        ]
        heldout = [dict(r, response_ids=r["response_ids"][: args.max_response]) for r in heldout]
    selected_ids = {r["id"] for r in train + heldout}
    teacher_hidden = {
        r["id"]: torch.load(args.data / "teacher" / f"{i:04d}.pt", weights_only=True, mmap=True)
        for i, r in enumerate(all_rows)
        if r["id"] in selected_ids
    }
    teacher_head = torch.load(args.data / "teacher-head.pt", weights_only=True, mmap=True).cuda()
    model, optimizer = build_model(args, args.outer - 1)
    output = args.output / f"outer{args.outer}-{args.method}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        print("ALREADY_COMPLETE", output, flush=True)
        return
    (output / "configuration.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n"
    )
    total_tokens = sum(len(r["response_ids"]) for r in train)
    output_log = output / "metrics.jsonl"
    swan = None
    if args.swanlab:
        import swanlab

        swan = swanlab.init(
            project="MirrorOPD-verl",
            experiment_name=f"OPD-prefix-o{args.outer}-{args.method}",
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            mode="cloud",
            logdir=str(output / "swanlog"),
        )

    mirror_spec = None
    if args.method.startswith("mdpo_"):
        from verl.workers.config.distillation_spec import resolve_distillation_spec

        _, kappa, eta = args.method.split("_")
        mirror_spec = resolve_distillation_spec(
            {
                "loss_mode": "mirror",
                "mirror": {
                    "objective": "mdpo",
                    "kappa": float(kappa[1:].replace("p", ".")),
                    "eta": float(eta[3:].replace("p", ".")),
                    "diagnostics": True,
                },
            }
        )
    initial_hidden = {}
    reference_head = None
    reference_legal = None
    if args.method.startswith("behavior_kl") or args.method == "anchor_kl1" or mirror_spec is not None:
        if args.method.startswith("behavior_kl"):
            illegal_ids = set(model.lm_head._tim_illegal_ids)
            reference_legal = ConditionalSupport.compile(
                (i for i in range(model.config.vocab_size) if i not in illegal_ids),
                width=model.config.vocab_size,
                device=model.lm_head.weight.device,
            )
        reference_head = model.lm_head.weight.detach().to(torch.bfloat16).clone()

    def read_scores(row, capture=False):
        actions = torch.tensor(row["response_ids"], device="cuda")

        def capture_scores(h, w):
            if capture and reference_head is not None:
                initial_hidden[row["id"]] = h.detach().cpu()
            return action_scores(h, w, actions, model.lm_head._tim_illegal)

        return forward(model, row, capture_scores).detach().cpu()

    @torch.no_grad()
    def evaluate(step):
        sums = defaultdict(float)
        tokens = defaultdict(int)
        question_sums = defaultdict(float)
        questions = defaultdict(int)
        details = []
        for row in heldout:
            ht = teacher_hidden[row["id"]][: len(row["response_ids"])].cuda()

            def kl(h, w, ht=ht):
                return score_rkl_rows(h, w.to(h.dtype), ht, teacher_head, token_chunk=128).sum()

            value = float(forward(model, row, kl))
            key = f"{row['bank']}/{row['source']}"
            sums[key] += value
            tokens[key] += len(row["response_ids"])
            question_sums[key] += value / len(row["response_ids"])
            questions[key] += 1
            details.append(
                dict(
                    id=row["id"],
                    source_id=row["source_id"],
                    bank=row["bank"],
                    source=row["source"],
                    tokens=len(row["response_ids"]),
                    rkl=value / len(row["response_ids"]),
                )
            )
        return dict(
            step=step,
            kind="heldout",
            rkl={k: sums[k] / tokens[k] for k in sums},
            tokens=dict(tokens),
            question_rkl={k: question_sums[k] / questions[k] for k in sums},
            questions=dict(questions),
            rows=details,
        )

    model.eval()
    with torch.no_grad():
        initial = [read_scores(r, capture=True) for r in train]
    difference = torch.cat([s - r["behavior"] for s, r in zip(initial, train, strict=True)])
    alignment = dict(
        kind="alignment",
        max_absolute=float(difference.abs().max()),
        different=int((difference != 0).sum()),
        tokens=len(difference),
    )
    append(output_log, alignment)
    if alignment["different"]:
        raise ValueError(f"Initial TIM mismatch: {alignment}")
    start_time = time.monotonic()
    for step in range(args.steps + 1):
        model.eval()
        with torch.no_grad():
            current = initial if step == 0 else [read_scores(r) for r in train]
        deltas = [s.double() - b.double() for s, b in zip(current, initial, strict=True)]
        weights, diagnostic = make_weights(deltas, args.method)
        positions = {}
        for horizon in (32, 128, 512, 1024, 2048, 4096, 6144):
            ds = [d for d in deltas if len(d) > horizon]
            if ds:
                positions[str(horizon)] = dict(
                    n=len(ds),
                    prefix=stats(torch.stack([d[:horizon].sum() for d in ds])),
                    token=stats(torch.stack([d[horizon] for d in ds])),
                    applied=stats(torch.stack([w[horizon].double().log() for w in weights if len(w) > horizon])),
                )
        if step in (0, 1, 2, 4, 8, args.steps):
            torch.save(
                {r["id"]: score for r, score in zip(train, current, strict=True)}, output / f"scores-step{step:02d}.pt"
            )
        record = dict(
            kind="weights",
            step=step,
            outer=args.outer,
            method=args.method,
            diagnostic=diagnostic,
            positions=positions,
            elapsed=time.monotonic() - start_time,
        )
        append(output_log, record)
        print("WEIGHTS", args.outer, args.method, step, json.dumps(diagnostic), flush=True)
        if swan:
            swan.log(
                {
                    "weights/response_ess": diagnostic["response_mean"]["ess_fraction"],
                    "weights/token_ess": diagnostic["applied"]["ess_fraction"],
                    "weights/gamma": diagnostic["gamma"],
                    "weights/mean": diagnostic["mean_weight"],
                },
                step=step,
            )
        if step in (0, 4, 8, args.steps):
            model.eval()
            with torch.no_grad():
                evaluation = evaluate(step)
            append(output_log, evaluation)
            print("HELDOUT", args.method, step, evaluation["rkl"], flush=True)
            if swan:
                swan.log({f"heldout/{k}": v for k, v in evaluation["rkl"].items()}, step=step)
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        model.train()
        loss_sum = 0.0
        weighted_sum = 0.0
        behavior_kl_sum = 0.0
        for row, row_weights, row_delta in zip(train, weights, deltas, strict=True):
            count = len(row["response_ids"])
            ht = teacher_hidden[row["id"]][:count].cuda()

            def objective(h, w, ht=ht, row_weights=row_weights, row=row, row_delta=row_delta):
                nonlocal behavior_kl_sum
                if mirror_spec is not None:
                    from verl.trainer.distillation.full_vocab import full_vocab_objective_result

                    result = full_vocab_objective_result(
                        h,
                        w.to(h.dtype),
                        ht,
                        teacher_head,
                        hq=initial_hidden[row["id"]].cuda(),
                        wq=reference_head,
                        spec=mirror_spec,
                        backend="precompute_fused",
                        token_chunk=128,
                    )
                    behavior_kl_sum += float(result.token_diagnostics["anchor_kl"].sum())
                    return result.loss_sum / (mirror_spec.eta * total_tokens), result.token_diagnostics["teacher_rkl"]
                if args.method.startswith("prefix_full") or args.method == "ctpo_cost":
                    from .prefix_objective import full_prefix_result

                    score_weights = None
                    if args.method == "ctpo_cost":
                        prefix = torch.cat((row_delta.new_zeros(1), row_delta.cumsum(0)[:-1]))
                        lower = -0.025 * torch.arange(len(prefix), dtype=torch.float64).sqrt()
                        score_weights = torch.where(prefix >= lower, prefix.exp(), 0).float().cuda()
                    total, raw = full_prefix_result(
                        h,
                        w.to(h.dtype),
                        ht,
                        teacher_head,
                        row_weights=row_weights.cuda(),
                        actions=torch.tensor(row["response_ids"], device="cuda"),
                        illegal=model.lm_head._tim_illegal,
                        score_weights=score_weights,
                    )
                    return total / total_tokens, raw
                result = full_reverse_kl_result(
                    h,
                    w.to(h.dtype),
                    ht,
                    teacher_head,
                    backend="precompute_fused",
                    token_chunk=128,
                    row_weights=row_weights.cuda(),
                )
                total = result.loss_sum
                if reference_head is not None:
                    coefficient = (
                        1.0
                        if args.method == "anchor_kl1"
                        else float(args.method.removeprefix("behavior_kl").replace("p", "."))
                    )
                    reference_args = (h, w.to(h.dtype), initial_hidden[row["id"]].cuda(), reference_head)
                    if args.method.startswith("behavior_kl"):
                        regularizer = conditional_reverse_kl_result(
                            *reference_args, support_ids=reference_legal, token_chunk=128
                        )
                    else:
                        regularizer = full_reverse_kl_result(
                            *reference_args, backend="precompute_fused", token_chunk=128
                        )
                    total = total + coefficient * regularizer.loss_sum
                    behavior_kl_sum += float(regularizer.loss_sum.detach())
                return total / total_tokens, result.token_kl

            loss, raw = forward(model, row, objective)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite branch loss")
            loss.backward()
            weighted_sum += float(loss.detach())
            loss_sum += float(raw.sum())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite gradient")
        optimizer.step()
        update = dict(
            kind="update",
            step=step + 1,
            rkl=loss_sum / total_tokens,
            weighted_loss=weighted_sum,
            grad_norm=float(norm),
            optimizer_steps=sorted({int(s["step"]) for s in optimizer.state.values()}),
            seconds=time.monotonic() - start_time,
            peak_gb=torch.cuda.max_memory_allocated() / 2**30,
        )
        if reference_head is not None:
            update["behavior_kl"] = behavior_kl_sum / total_tokens
        append(output_log, update)
        print("UPDATE", args.outer, args.method, json.dumps(update), flush=True)
        if swan:
            swan.log(
                {"train/rkl": update["rkl"], "train/weighted_loss": weighted_sum, "train/grad_norm": float(norm)},
                step=step + 1,
            )
    (output / "complete.json").write_text(
        json.dumps(
            dict(
                steps=args.steps,
                outer=args.outer,
                method=args.method,
                seconds=time.monotonic() - start_time,
                training_rows=len(train),
                training_tokens=total_tokens,
                heldout_rows=len(heldout),
            ),
            indent=2,
        )
        + "\n"
    )
    if swan:
        swan.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("teacher", "branch"), required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--outer", type=int, default=30)
    p.add_argument("--method", default="none")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-response", type=int, default=0)
    p.add_argument("--swanlab", action="store_true")
    args = p.parse_args()
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if args.phase == "branch" else "0"
    torch.set_num_threads(2)
    (teacher if args.phase == "teacher" else branch)(args)


if __name__ == "__main__":
    main()
