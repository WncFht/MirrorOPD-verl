# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Anchor the component ablation to real FP32-head vLLM on long histories."""

import functools
import json
import os

os.environ["TIM_ENGINE_ARM"] = "bi"
os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import torch
from vllm import LLM

from .engine import score_decode, score_prefill
from .inputs import load_rows
from .metrics import compare
from .paths import KERNEL, MODEL
from .serving_probe import set_head


def main():
    if os.environ.get("TIM_HEAD_SUPPORT_ANALYZE") == "1":
        probe = torch.load(KERNEL / "ablation-aligned-support.pt", weights_only=True)
        original = torch.load(KERNEL / "ablation-aligned.pt", weights_only=True)
        engine = torch.load(KERNEL / "engine-ablation-fp32-prefill.pt", weights_only=True)
        report = dict(
            masked_repeat=compare(probe["fp32"], original["fp32"]),
            masked_vs_engine=compare(probe["fp32"], engine),
            full_vocab_vs_engine=compare(probe["raw"], engine),
        )
        rows = {row["id"]: row for row in load_rows(31)}
        decode = torch.load(KERNEL / "engine-ablation-fp32-decode.pt", weights_only=True)
        expected, measured = {}, {}
        for item in decode:
            key, start = item["id"], item["start"]
            offset = sum(rows[key]["response_mask"][:start])
            expected[f"{key}/{start}"] = probe["raw"][key][offset : offset + len(item["values"])].contiguous()
            measured[f"{key}/{start}"] = item["values"].contiguous()
        report["full_vocab_decode_vs_engine"] = compare(expected, measured)
        (KERNEL / "head-support.json").write_text(json.dumps(report, indent=2) + "\n")
        print("HEAD_SUPPORT", json.dumps(report), flush=True)
        return
    torch.set_num_threads(2)
    rows = load_rows(31)
    for row in rows:
        row["response_ids"] = row["response_ids"][:4097]
        row["response_mask"] = row["response_mask"][:4097]
    llm = LLM(
        model=str(MODEL),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=False,
        enforce_eager=True,
        attention_config={"backend": "TRITON_ATTN"},
        logprobs_mode="raw_logprobs",
        generation_config="vllm",
        seed=42,
        logits_processors=[
            "examples.mirroropd.research.studies.diagnostics.execution_consistency.forced_tokens:FixedTokenReplay"
        ],
        compilation_config={"custom_ops": ["all"]},
    )
    llm.apply_model(functools.partial(set_head, precision="fp32"))
    score_prefill(llm, rows, "ablation-fp32-prefill")
    score_decode(llm, rows, "ablation-fp32-decode", starts=(0, 128, 1024), width=32)
    reference = torch.load(KERNEL / "ablation-aligned.pt", weights_only=True)["fp32"]
    actual = torch.load(KERNEL / "engine-ablation-fp32-prefill.pt", weights_only=True)
    prefill = compare(reference, actual)
    decode = torch.load(KERNEL / "engine-ablation-fp32-decode.pt", weights_only=True)
    lookup = {row["id"]: row for row in rows}
    expected = {}
    measured = {}
    for item in decode:
        key, start = item["id"], item["start"]
        before = sum(lookup[key]["response_mask"][:start])
        expected[f"{key}/{start}"] = reference[key][before : before + len(item["values"])].contiguous()
        measured[f"{key}/{start}"] = item["values"].contiguous()
    result = dict(prefill=prefill, decode=compare(expected, measured))
    (KERNEL / "ablation-serving.json").write_text(json.dumps(result, indent=2) + "\n")
    print("LONG_SERVING", json.dumps(result), flush=True)
    if prefill["bitwise_mismatch_fraction"] or result["decode"]["bitwise_mismatch_fraction"]:
        raise ValueError("Long-history scores differ from real vLLM; inspect saved scores")


if __name__ == "__main__":
    main()
