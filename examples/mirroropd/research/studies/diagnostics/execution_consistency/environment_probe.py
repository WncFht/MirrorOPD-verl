# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the target environment with NCCL/FA backward and actual vLLM generation."""

import argparse
import json
import math
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def distributed(output):
    import torch
    import torch.distributed as dist
    from flash_attn import flash_attn_func

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    value = torch.tensor([rank + 1.0], device="cuda")
    dist.all_reduce(value)
    q, k, v = [torch.randn(1, 129, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    hidden = flash_attn_func(q, k, v, causal=True)
    hidden.float().square().mean().backward()
    finite = all(bool(torch.isfinite(x.grad).all()) for x in (q, k, v))
    passed = value.item() == 3 and finite
    report = dict(rank=rank, all_reduce=float(value), fa_backward_finite=finite, gpu=torch.cuda.get_device_name())
    (output / f"distributed-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()
    if not passed:
        raise RuntimeError(f"Distributed environment probe failed: {report}")


def serving(model, output):
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(model),
        dtype="bfloat16",
        hf_overrides={"head_dtype": "float32"},
        tensor_parallel_size=1,
        enforce_eager=True,
        gpu_memory_utilization=0.25,
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        attention_config={"backend": "TRITON_ATTN"},
        enable_prefix_caching=False,
    )
    responses = engine.generate(
        ["The capital of France is", "Calculate 2 + 3:"],
        SamplingParams(temperature=1, top_p=1, top_k=-1, max_tokens=8, logprobs=1, seed=42),
    )
    tokens = [len(x.outputs[0].token_ids) for x in responses]
    finite = all(
        math.isfinite(scores[token].logprob)
        for response in responses
        for token, scores in zip(response.outputs[0].token_ids, response.outputs[0].logprobs, strict=True)
    )
    report = dict(
        vllm=version("vllm"), tokens=tokens, sampled_logprobs_finite=finite, head="float32", batch_invariant=True
    )
    (output / "serving.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(tokens) or not finite:
        raise RuntimeError(f"Serving environment probe failed: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "distributed", "serving"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "distributed":
        distributed(args.output)
    elif args.mode == "serving":
        serving(args.model, args.output)
    else:
        module = "examples.mirroropd.research.studies.diagnostics.execution_consistency.environment_probe"
        common = ["--model", str(args.model), "--output", str(args.output)]
        for mode in ("distributed", "serving"):
            launch = [sys.executable]
            if mode == "distributed":
                launch += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module", module]
            else:
                launch += ["-m", module]
            print(f"Starting {mode}", flush=True)
            subprocess.run(launch + common + ["--mode", mode], check=True)


if __name__ == "__main__":
    main()
