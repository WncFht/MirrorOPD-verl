# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh-process native/aligned single-GPU forward/backward cost comparison."""

import json
import os
import statistics
import subprocess
import sys
import time

from .paths import KERNEL, MODEL, RUN


def worker(arm):
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if arm == "aligned" else "0"
    import torch
    from transformers import AutoModelForCausalLM

    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

    from .inputs import load_rows

    if arm == "aligned":
        from vllm.model_executor.layers.batch_invariant import init_batch_invariance
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).cuda()
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    if arm == "aligned":
        from .trainable import install

        install(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    records = []
    for response in (128, 2048):
        rows = load_rows(31)[:2]
        sequences = [torch.tensor(r["prompt_ids"] + r["response_ids"][:response], device="cuda") for r in rows]
        tokens = torch.cat(sequences)[None]
        positions = torch.cat([torch.arange(len(s), device="cuda") for s in sequences])[None]
        selected, offset = [], 0
        for row, sequence in zip(rows, sequences, strict=True):
            selected.extend(range(offset + len(row["prompt_ids"]) - 1, offset + len(sequence) - 1))
            offset += len(sequence)
        selected = torch.tensor(selected, device="cuda")
        with torch.no_grad():
            target = model.model(tokens, position_ids=positions, use_cache=False).last_hidden_state[0][selected]
            target = target + torch.randn_like(target) * 0.01
        trials = []
        for trial in range(7):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            hs = model.model(tokens, position_ids=positions, use_cache=False).last_hidden_state[0][selected]
            value = full_reverse_kl_result(
                hs,
                model.lm_head.weight,
                target,
                model.lm_head.weight.detach(),
                backend="precompute_fused",
                token_chunk=64,
                vocab_chunk=8192,
            ).loss_sum / len(selected)
            value.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(value):
                raise ValueError("Nonfinite benchmark loss")
            if trial >= 2:
                trials.append(elapsed)
        item = dict(
            arm=arm,
            response_limit=response,
            sequence_lengths=[len(s) for s in sequences],
            trials_seconds=trials,
            median_seconds=statistics.median(trials),
        )
        records.append(item)
        print("BENCHMARK", json.dumps(item), flush=True)
    (KERNEL / f"benchmark-{arm}.json").write_text(json.dumps(dict(records=records), indent=2) + "\n")


def main():
    arm = os.environ.get("TIM_BENCH_CHILD")
    if arm:
        worker(arm)
        return
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    children = []
    for index, arm in enumerate(("native", "aligned")):
        env = dict(os.environ, TIM_BENCH_CHILD=arm, CUDA_VISIBLE_DEVICES=visible[index])
        env.pop("VLLM_BATCH_INVARIANT", None)
        if arm == "native":
            env.pop("CUBLAS_WORKSPACE_CONFIG", None)
            env.pop("CUBLASLT_WORKSPACE_SIZE", None)
        log = (KERNEL / f"benchmark-{arm}.log").open("w")
        child = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "examples.mirroropd.research",
                "execution_consistency",
                "benchmark",
                "--run",
                str(RUN),
                "--output",
                str(KERNEL.parent),
                "--model",
                str(MODEL),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        children.append((child, log))
    for child, log in children:
        code = child.wait()
        log.close()
        if code:
            raise RuntimeError("Benchmark child failed; inspect per-arm log")
    baseline = json.loads((KERNEL / "benchmark-native.json").read_text())["records"]
    candidate = json.loads((KERNEL / "benchmark-aligned.json").read_text())["records"]
    result = dict(
        scope="BF16 compute parameters, single GPU per arm, full-vocab synthetic frozen target, "
        "activation checkpointing, no optimizer/communication/rollout",
        comparisons=[
            dict(
                response_limit=a["response_limit"],
                native_seconds=a["median_seconds"],
                aligned_seconds=b["median_seconds"],
                ratio=b["median_seconds"] / a["median_seconds"],
            )
            for a, b in zip(baseline, candidate, strict=True)
        ],
    )
    (KERNEL / "trainable-performance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
