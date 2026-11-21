# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Real vLLM replay before/after updates, testing BF16 and native FP32 heads."""

import functools
import json
import os
import time
from types import MethodType

os.environ["VLLM_BATCH_INVARIANT"] = "1"

import torch
from vllm import LLM

from .engine import score_decode, score_prefill
from .paths import KERNEL, MODEL


def fp32_apply(self, layer, hidden, bias=None):
    if bias is not None:
        raise ValueError("Only bias-free head supported")
    return torch.mm(hidden, layer.weight.T, out_dtype=torch.float32)


def set_head(model, precision):
    method = model.lm_head.quant_method
    if not hasattr(method, "_tim_original_apply"):
        method._tim_original_apply = method.apply
    method.apply = MethodType(fp32_apply, method) if precision == "fp32" else method._tim_original_apply
    return dict(precision=precision, head=type(model.lm_head).__name__)


def refit(model, folder):
    from safetensors.torch import load_file

    state = load_file(str(folder) + "/model.safetensors")
    assigned = model.load_weights(state.items())
    # Independently verify every deployed tensor after refit.
    for name, parameter in model.named_parameters():
        if "qkv_proj" in name:
            value = torch.cat([state[name.replace("qkv_proj", part)] for part in ("q_proj", "k_proj", "v_proj")])
        elif "gate_up_proj" in name:
            value = torch.cat([state[name.replace("gate_up_proj", part)] for part in ("gate_proj", "up_proj")])
        else:
            value = state[name]
        if not torch.equal(parameter.detach().cpu(), value):
            raise ValueError("Refit differs: " + name)
    return dict(assigned=len(assigned), tensor_equal=True)


def compare(actual, expected):
    actual, expected = actual.float().contiguous(), expected.float().contiguous()
    if actual.shape != expected.shape:
        raise ValueError("Score shape differs")
    return dict(
        tokens=actual.numel(),
        different=int((actual.view(torch.int32) != expected.view(torch.int32)).sum()),
        max_absolute=float((actual - expected).abs().max()),
    )


def main():
    torch.set_num_threads(2)
    data = torch.load(KERNEL / "training-input.pt", weights_only=False)
    scores = torch.load(KERNEL / "trainable-logprobs.pt", weights_only=False)
    rows = data["rows"]
    llm = LLM(
        model=str(MODEL),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=False,
        enforce_eager=True,
        attention_config={"backend": "TRITON_ATTN"},
        logprobs_mode="raw_logprobs",
        generation_config="vllm",
        seed=42,
        logits_processors=["examples.mirroropd.research.studies.execution_consistency.forced_tokens:FixedTokenReplay"],
        compilation_config={"custom_ops": ["all"]},
    )
    report = {}
    for version in ("before", "after"):
        if version == "after":
            report["refit"] = llm.apply_model(
                functools.partial(refit, folder=str(KERNEL / "checkpoint30-after-two-updates"))
            )
        for precision in ("bf16", "fp32"):
            llm.apply_model(functools.partial(set_head, precision=precision))
            label = f"trainable-{version}-{precision}"
            started = time.perf_counter()
            score_prefill(llm, rows, label + "-prefill")
            score_decode(llm, rows, label + "-decode", starts=(0,), width=128)
            prefill = torch.load(KERNEL / f"engine-{label}-prefill.pt", weights_only=False)
            decode = torch.load(KERNEL / f"engine-{label}-decode.pt", weights_only=False)
            expected = scores[version][precision]
            record = dict(
                prefill=compare(torch.cat([prefill[r["id"]] for r in rows]), expected),
                decode=compare(torch.cat([r["values"] for r in decode]), expected),
                seconds=time.perf_counter() - started,
            )
            report[label] = record
            print("REAL_VLLM", label, json.dumps(record), flush=True)
    (KERNEL / "trainable-serving.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(
        item[phase]["different"] for name, item in report.items() if name != "refit" for phase in ("prefill", "decode")
    ):
        raise ValueError("Same-weight serving replay differs from the trainable learner")


if __name__ == "__main__":
    main()
