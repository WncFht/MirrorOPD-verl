# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only prototype: call installed vLLM invariant kernels from HF forward."""

import json
import os
import time
from types import MethodType

os.environ["VLLM_BATCH_INVARIANT"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3 as hf
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.batch_invariant import init_batch_invariance, rms_norm_batch_invariant
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .attention import packed_triton_attention
from .inputs import load_rows
from .paths import KERNEL as ROOT
from .paths import MODEL, ROLLOUT


def main():
    torch.set_num_threads(2)
    started = time.time()
    init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    rows = load_rows(ROLLOUT)
    ALL_ATTENTION_FUNCTIONS.register("tim_triton", packed_triton_attention)
    model.config._attn_implementation = "tim_triton"
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        rope = get_rope(
            model.config.head_dim,
            max_position=model.config.max_position_embeddings,
            rope_parameters=model.config.rope_parameters,
            dtype=torch.bfloat16,
        )
    positions = [None]

    def norm_forward(self, hidden):
        return rms_norm_batch_invariant(hidden, self.weight, self.variance_epsilon)

    def mlp_forward(self, hidden):
        merged = F.linear(hidden, self._tim_merged_weight)
        output = torch.empty((*merged.shape[:-1], merged.shape[-1] // 2), device=hidden.device, dtype=hidden.dtype)
        torch.ops._C.silu_and_mul(output, merged)
        return self.down_proj(output)

    def rope_metadata(self, hidden, position_ids):
        positions[0] = position_ids.flatten()
        return hidden, hidden

    def rotary_forward(q, k, cos, sin, unsqueeze_dim=1):
        qflat = q.transpose(1, 2).contiguous().view(-1, q.shape[1] * q.shape[-1]).clone()
        kflat = k.transpose(1, 2).contiguous().view(-1, k.shape[1] * k.shape[-1]).clone()
        ops.rotary_embedding(positions[0], qflat, kflat, model.config.head_dim, rope.cos_sin_cache, True)
        return qflat.view(q.shape[0], q.shape[2], q.shape[1], q.shape[3]).transpose(1, 2), kflat.view(
            k.shape[0], k.shape[2], k.shape[1], k.shape[3]
        ).transpose(1, 2)

    for module in model.modules():
        if isinstance(module, hf.Qwen3RMSNorm):
            module.forward = MethodType(norm_forward, module)
        if isinstance(module, hf.Qwen3MLP):
            module._tim_merged_weight = torch.cat((module.gate_proj.weight.detach(), module.up_proj.weight.detach()))
            module.forward = MethodType(mlp_forward, module)

    def patch_attention(attention):
        weight = torch.cat([p.weight.detach() for p in (attention.q_proj, attention.k_proj, attention.v_proj)])
        sizes = [p.out_features for p in (attention.q_proj, attention.k_proj, attention.v_proj)]
        saved = [None]

        def q_forward(self, hidden):
            saved[0] = F.linear(hidden, weight).split(sizes, dim=-1)
            return saved[0][0]

        def k_forward(self, hidden):
            return saved[0][1]

        def v_forward(self, hidden):
            return saved[0][2]

        attention.q_proj.forward = MethodType(q_forward, attention.q_proj)
        attention.k_proj.forward = MethodType(k_forward, attention.k_proj)
        attention.v_proj.forward = MethodType(v_forward, attention.v_proj)

    for layer in model.model.layers:
        patch_attention(layer.self_attn)
    model.model.rotary_emb.forward = MethodType(rope_metadata, model.model.rotary_emb)
    hf.apply_rotary_pos_emb = rotary_forward
    result = {}
    with torch.no_grad():
        for number, row in enumerate(rows):
            tokens = torch.tensor(row["prompt_ids"] + row["response_ids"], device="cuda")[None, :]
            hidden = model.model(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state[0]
            indices = torch.tensor(row["response_mask"], device="cuda").bool().nonzero().flatten()
            selected = hidden[indices + len(row["prompt_ids"]) - 1]
            actions = torch.tensor(row["response_ids"], device="cuda")[indices]
            chunks = []
            for start in range(0, len(selected), 256):
                logits = F.linear(selected[start : start + 256], model.lm_head.weight)
                logprob = logits.log_softmax(dim=-1, dtype=torch.float32)
                chunks.append(logprob.gather(1, actions[start : start + 256, None]).squeeze(1).cpu())
            result[row["id"]] = torch.cat(chunks)
            torch.save(result, ROOT / "bi-learner-scores.partial.pt")
            print("BI_LEARNER_SEQUENCE", number + 1, row["id"], len(actions), flush=True)
    torch.save(result, ROOT / "bi-learner-scores.pt")
    (ROOT / "bi-learner-complete.json").write_text(
        json.dumps(dict(seconds=time.time() - started, rows=len(result))) + "\n"
    )
