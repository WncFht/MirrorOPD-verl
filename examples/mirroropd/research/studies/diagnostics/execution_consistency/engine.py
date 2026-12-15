# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Score exact saved histories through real vLLM prefill and forced decode."""

import json
import os
import time

os.environ["VLLM_BATCH_INVARIANT"] = "1" if os.environ.get("TIM_ENGINE_ARM", "compiled") == "bi" else "0"

import torch
from vllm import LLM, SamplingParams

from .inputs import load_rows
from .paths import KERNEL as ROOT
from .paths import MODEL, ROLLOUT


def audit_weights(model):
    from safetensors import safe_open

    expected = {}
    with safe_open(str(MODEL / "model.safetensors"), framework="pt") as saved:
        for name in saved.keys():
            expected[name] = saved.get_tensor(name)
    checks = {}
    for name, parameter in model.named_parameters():
        if "qkv_proj" in name:
            value = torch.cat([expected[name.replace("qkv_proj", part)] for part in ("q_proj", "k_proj", "v_proj")])
        elif "gate_up_proj" in name:
            value = torch.cat([expected[name.replace("gate_up_proj", part)] for part in ("gate_proj", "up_proj")])
        else:
            value = expected[name]
        actual = parameter.detach().cpu()
        if actual.shape != value.shape or actual.dtype != value.dtype or not torch.equal(actual, value):
            raise ValueError(f"vLLM loaded weight differs: {name}")
        checks[name] = True
    rope = model.model.layers[0].self_attn.rotary_emb.cos_sin_cache.detach().cpu()
    torch.save(rope, ROOT / "vllm-rope-cache.pt")
    return dict(parameters=len(checks), strict_equal=True)


def score_prefill(llm, rows, label):
    requests = [dict(prompt_token_ids=r["prompt_ids"] + r["response_ids"]) for r in rows]
    params = SamplingParams(temperature=1, top_p=1, top_k=-1, max_tokens=1, prompt_logprobs=0, ignore_eos=True)
    llm.reset_prefix_cache()
    outputs = llm.generate(requests, params, use_tqdm=False)
    scores = {}
    for row, output in zip(rows, outputs, strict=True):
        if output.prompt_token_ids != row["prompt_ids"] + row["response_ids"]:
            raise ValueError("Prompt tokens changed")
        values = []
        for position, (token, valid) in enumerate(zip(row["response_ids"], row["response_mask"], strict=True)):
            if valid:
                item = output.prompt_logprobs[len(row["prompt_ids"]) + position]
                if item is None or token not in item:
                    raise ValueError("Missing prompt logprob")
                values.append(item[token].logprob)
        scores[row["id"]] = torch.tensor(values, dtype=torch.float32)
    torch.save(scores, ROOT / f"engine-{label}.pt")
    print("PREFILL_COMPLETE", label, len(scores), flush=True)


def score_decode(llm, rows, label, starts=(0, 128, 1024, 4096), width=32):
    requests, params, identities = [], [], []
    for start in starts:
        for row in rows:
            tokens = row["response_ids"][start : start + width]
            if len(tokens) != width or not all(row["response_mask"][start : start + width]):
                continue
            requests.append(dict(prompt_token_ids=row["prompt_ids"] + row["response_ids"][:start]))
            params.append(
                SamplingParams(
                    temperature=1,
                    top_p=1,
                    top_k=-1,
                    max_tokens=width,
                    min_tokens=0,
                    ignore_eos=True,
                    logprobs=0,
                    extra_args={"tim_forced_tokens": tokens},
                )
            )
            identities.append((row["id"], start, tokens))
    llm.reset_prefix_cache()
    outputs = llm.generate(requests, params, use_tqdm=False)
    result = []
    for (key, start, tokens), output in zip(identities, outputs, strict=True):
        sample = output.outputs[0]
        if list(sample.token_ids) != tokens:
            raise ValueError("Forced replay did not preserve original token IDs")
        values = torch.tensor([item[token].logprob for item, token in zip(sample.logprobs, tokens, strict=True)])
        if (values == 0).all() or not torch.isfinite(values).all():
            raise ValueError("Raw scorer bypassed or nonfinite")
        result.append(dict(id=key, start=start, tokens=tokens, values=values))
    torch.save(result, ROOT / f"engine-{label}.pt")
    print("DECODE_COMPLETE", label, len(result), flush=True)


def main():
    torch.set_num_threads(2)
    started = time.time()
    arm = os.environ.get("TIM_ENGINE_ARM", "compiled")
    llm = LLM(
        model=str(MODEL),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=11264,
        max_num_batched_tokens=16384,
        max_num_seqs=64,
        gpu_memory_utilization=0.65,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=arm in ("eager", "bi"),
        attention_config={"backend": "TRITON_ATTN"},
        logprobs_mode="raw_logprobs",
        generation_config="vllm",
        seed=42,
        logits_processors=[
            "examples.mirroropd.research.studies.diagnostics.execution_consistency.forced_tokens:FixedTokenReplay"
        ],
        compilation_config={
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
            **({"custom_ops": ["all"]} if arm == "bi" else {}),
        },
    )
    audit = llm.apply_model(audit_weights)
    (ROOT / f"engine-{arm}-weight-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    rows = load_rows(ROLLOUT)
    if any(not all(r["response_mask"]) for r in rows):
        raise ValueError("Expected contiguous valid response tokens")
    score_prefill(llm, rows, f"{arm}-prefill")
    score_prefill(llm, rows, f"{arm}-prefill-repeat")
    score_prefill(llm, list(reversed(rows)), f"{arm}-prefill-reverse")
    # Keep all 31 surviving long histories in the decode replay.
    long_rows = [r for r in rows if len(r["response_ids"]) > 4128]
    score_decode(llm, long_rows, f"{arm}-decode")
    score_decode(llm, long_rows, f"{arm}-decode-repeat")
    score_decode(llm, long_rows[:1], f"{arm}-decode-alone")
    (ROOT / f"engine-{arm}-complete.json").write_text(
        json.dumps(dict(seconds=time.time() - started, rows=len(rows))) + "\n"
    )
    print("ENGINE_COMPLETE", arm, time.time() - started, flush=True)
