# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check native causal token pooling as a paged teacher-scoring backend.

Frozen student trajectories are inputs, not teacher-generated continuations.
This checks hidden coverage after prefix-cache hits and cohort churn. Optional
student scoring compares eight statistics and offline cuts, without claiming HF
equivalence or integrating the teacher backend into online generation.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch


def run(args):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Pooling GPU probe requires guardian ownership")
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = Path(__file__).read_bytes()
    (args.output / Path(__file__).name).write_bytes(frozen)
    source_hash = hashlib.sha256(frozen).hexdigest()
    raw = args.trajectories.read_bytes()
    trajectories = json.loads(raw)[:8]
    if len(trajectories) != 8 or any(len(r["response"]) < 2048 for r in trajectories):
        raise ValueError("Pooling probe requires eight complete frozen 2048-token trajectories")
    torch.set_num_threads(4)
    from vllm import LLM, PoolingParams
    from vllm.config import PoolerConfig

    engine = LLM(
        model=str(args.model),
        runner="pooling",
        convert="embed",
        pooler_config=PoolerConfig(task="token_embed", tok_pooling_type="ALL", use_activation=False),
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
        max_num_seqs=16,
        max_model_len=8192,
        gpu_memory_utilization=0.25,
        disable_log_stats=True,
    )

    def encode(prompts):
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = engine.encode(
            [dict(prompt_token_ids=p) for p in prompts],
            pooling_task="token_embed",
            pooling_params=PoolingParams(task="token_embed", skip_reading_prefix_cache=not args.read_prefix_cache),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        return outputs, time.perf_counter() - start

    stages = [(512, list(range(8))), (1024, list(range(6))), (1536, [0, 1, 2, 3, 6, 7]), (2048, list(range(8)))]
    previous, pending, stage_records = {}, [], []
    for end, owners in stages:
        prompts = [trajectories[i]["prompt"] + trajectories[i]["response"][: end - 1] for i in owners]
        outputs, elapsed = encode(prompts)
        stage_records.append(dict(response_end=end, owners=owners, seconds=elapsed))
        for owner, prompt, output in zip(owners, prompts, outputs, strict=True):
            if output.prompt_token_ids != prompt or not output.finished:
                raise ValueError("Pooling output lost input identity or completion")
            begin = len(trajectories[owner]["prompt"]) - 1 + previous.get(owner, 0)
            hidden = output.outputs.data
            inferred_start = len(prompt) - len(hidden)
            # Record a contract failure without pretending the missing prefix
            # can be reconstructed from KV. Later reference scoring diagnoses it.
            pending.append(
                dict(
                    owner=owner,
                    response_end=end,
                    required_start=begin,
                    input_tokens=len(prompt),
                    cached_tokens=output.num_cached_tokens,
                    returned_tokens=len(hidden),
                    pooling_hidden_dtype=str(hidden.dtype),
                    inferred_start=inferred_start,
                    suffix_covered=inferred_start <= begin and len(hidden) <= len(prompt),
                    hidden=hidden.detach().cpu(),
                    prompt=prompt,
                )
            )
            previous[owner] = end
    student = None
    if args.student:
        from transformers import AutoModel

        from verl.trainer.distillation.hidden import FrozenTeacherHead

        student = (
            AutoModel.from_pretrained(args.student, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
            .eval()
            .to("cuda")
        )
        student_head = FrozenTeacherHead(args.student).get(torch.device("cuda"), torch.bfloat16)
        teacher_head = FrozenTeacherHead(str(args.model)).get(torch.device("cuda"), torch.bfloat16)
        if student_head.shape[0] != teacher_head.shape[0]:
            raise ValueError("Pooling signal validation requires aligned vocabulary sizes")
    records, paired = [], {}
    for item in pending:
        hidden, prompt = item.pop("hidden"), item.pop("prompt")
        engine.reset_prefix_cache()
        outputs, elapsed = encode([prompt])
        reference = outputs[0].outputs.data
        if len(reference) != len(prompt):
            raise ValueError("Cold pooling reference did not return the complete input")
        item["cold_reference_seconds"] = elapsed
        item["cold_reference_cached_tokens"] = outputs[0].num_cached_tokens
        if item["suffix_covered"]:
            begin = item["required_start"]
            actual = hidden[begin - item["inferred_start"] :].to("cuda")
            expected = reference[begin:].to("cuda")
            if actual.shape != expected.shape:
                raise ValueError("Cached pooling suffix shape differs from the cold reference")
            difference = (actual.float() - expected.float()).abs()
            item.update(
                compared_tokens=len(actual),
                hidden_max_absolute_error=difference.max().item(),
                hidden_mean_absolute_error=difference.mean().item(),
                reference_mean_hidden_norm=expected.float().norm(dim=-1).mean().item(),
            )
            if student is not None:
                from verl.trainer.distillation.prefix_statistics import paired_statistics
                from verl.utils.linear import project

                with torch.inference_mode():
                    hs = student(input_ids=torch.tensor([prompt], device="cuda"), use_cache=False).last_hidden_state[
                        0, begin:
                    ]
                    start = begin - len(trajectories[item["owner"]]["prompt"]) + 1
                    actions = trajectories[item["owner"]]["response"][start : item["response_end"]]
                    actions = torch.tensor(actions, device="cuda", dtype=torch.long)
                    hot, cold = [], []
                    for offset in range(0, len(actions), 128):
                        end = offset + 128
                        lp = project(hs[offset:end], student_head)
                        hot.append(
                            paired_statistics(
                                lp,
                                project(actual[offset:end].to(teacher_head.dtype), teacher_head),
                                actions[offset:end],
                            )
                        )
                        cold.append(
                            paired_statistics(
                                lp,
                                project(expected[offset:end].to(teacher_head.dtype), teacher_head),
                                actions[offset:end],
                            )
                        )
                    hot, cold = torch.cat(hot).cpu(), torch.cat(cold).cpu()
                item["statistics_max_absolute_error"] = (hot - cold).abs().amax(0).tolist()
                item["projection_operand_dtype"] = str(teacher_head.dtype)
                paired.setdefault(item["owner"], []).append(dict(offset=start, hot=hot, cold=cold))
        records.append(item)
    cuts = []
    if paired:
        for owner, chunks in paired.items():
            chunks.sort(key=lambda chunk: chunk["offset"])
            cursor = 0
            for chunk in chunks:
                if chunk["offset"] != cursor:
                    raise ValueError("Paired pooling comparison has a gap or duplicate")
                cursor += len(chunk["hot"])
            hot = torch.cat([c["hot"] for c in chunks])
            cold = torch.cat([c["cold"] for c in chunks])
            for budget in (128, 512, 2048):
                lengths = []
                for values in (hot, cold):
                    hits = torch.nonzero(values[:, 6].double().clamp_min(0).cumsum(0) > budget).flatten()
                    lengths.append(int(hits[0]) if len(hits) else len(values))
                cuts.append(dict(owner=owner, budget=budget, cached=lengths[0], cold=lengths[1]))
        torch.save(paired, args.output / "paired-statistics.pt")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Pooling probe source changed during execution")
    result = dict(
        complete=True,
        model=str(args.model.resolve()),
        source_sha256=source_hash,
        trajectories_sha256=hashlib.sha256(raw).hexdigest(),
        read_prefix_cache=args.read_prefix_cache,
        student=args.student,
        signal_reference="Same HF student hidden for both teacher paths; not decoder behavior equivalence",
        stopping_comparisons=cuts,
        stages=stage_records,
        records=records,
        all_required_suffixes_covered=all(r["suffix_covered"] for r in records),
        peak_process_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        scope=(
            "Native vLLM causal ALL token pooling; same-backend cold suffix references after cohort churn. "
            "Optional paired GPU statistics use BF16 operands with FP32 projection outputs on both teacher paths. "
            "No HF equivalence, integrated online stopping, actor or end-to-end speedup claim."
        ),
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--read-prefix-cache", action="store_true")
    parser.add_argument("--student", help="Optionally validate eight statistics and R cuts against cold pooling")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
