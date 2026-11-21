# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Use vLLM's actual norm/activation/rotary functions in the learner replica."""

import json
import os
import time
from types import MethodType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as hf
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.models.transformers.monkey_patch import apply_monkey_patch

from .attention import packed_triton_attention
from .inputs import load_rows
from .native import score
from .paths import KERNEL as ROOT
from .paths import MODEL, ROLLOUT


def main():
    torch.set_num_threads(2)
    started = time.time()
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
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    install_full_vocab_adapter(model)
    rows = load_rows(ROLLOUT)
    norm = torch.compile(RMSNorm.forward_static, fullgraph=True, dynamic=True)
    activation = torch.compile(SiluAndMul.forward_native, fullgraph=True, dynamic=True)
    rotary = torch.compile(RotaryEmbedding.forward_static, fullgraph=True, dynamic=True)

    def norm_forward(self, hidden):
        shape = hidden.shape
        return norm(hidden.reshape(-1, shape[-1]), self.variance_epsilon, shape[-1], hidden.dtype, self.weight).reshape(
            shape
        )

    def mlp_forward(self, hidden):
        merged = torch.cat((self.gate_proj(hidden), self.up_proj(hidden)), dim=-1)
        return self.down_proj(activation(merged))

    for module in model.modules():
        if isinstance(module, hf.Qwen3RMSNorm):
            module.forward = MethodType(norm_forward, module)
    original_mlp = {}
    for name, module in model.named_modules():
        if isinstance(module, hf.Qwen3MLP):
            original_mlp[name] = module.forward
            module.forward = MethodType(mlp_forward, module)
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-vllm-norm-activation", ROOT, 16384)
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        rope = get_rope(
            model.config.head_dim,
            max_position=model.config.max_position_embeddings,
            rope_parameters=model.config.rope_parameters,
            dtype=torch.bfloat16,
        )
    reference_cache = ROOT / "vllm-rope-cache.pt"
    if reference_cache.exists():
        cache = torch.load(reference_cache, weights_only=True).cuda()
        if not torch.equal(cache, rope.cos_sin_cache):
            raise ValueError("Standalone and engine RoPE tables differ")
    last_positions = [None]

    def rope_metadata(self, x, position_ids):
        last_positions[0] = position_ids.flatten()
        # HF expects a tuple, actual rotary below consumes the saved vLLM table.
        return x, x

    def rotary_forward(q, k, cos, sin, unsqueeze_dim=1):
        qflat = q.transpose(1, 2).contiguous().view(-1, q.shape[1] * q.shape[-1])
        kflat = k.transpose(1, 2).contiguous().view(-1, k.shape[1] * k.shape[-1])
        qr, kr = rotary(
            last_positions[0], qflat, kflat, model.config.head_dim, model.config.head_dim, rope.cos_sin_cache, True
        )
        return qr.view(q.shape[0], q.shape[2], q.shape[1], q.shape[3]).transpose(1, 2), kr.view(
            k.shape[0], k.shape[2], k.shape[1], k.shape[3]
        ).transpose(1, 2)

    original_rotary = hf.apply_rotary_pos_emb
    model.model.rotary_emb.forward = MethodType(rope_metadata, model.model.rotary_emb)
    hf.apply_rotary_pos_emb = rotary_forward
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-vllm-norm-activation-rotary", ROOT, 16384)
    if os.environ.get("TIM_COMPARE_ATTENTION") == "1":
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("tim_triton", packed_triton_attention)
        residual_state = [None]

        def decoder_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            position_embeddings=None,
            **kwargs,
        ):
            shape = hidden_states.shape
            if self.self_attn.layer_idx == 0:
                residual_state[0] = hidden_states
                normalized = self.input_layernorm(hidden_states)
            else:
                normalized, residual = norm(
                    hidden_states.reshape(-1, shape[-1]),
                    self.input_layernorm.variance_epsilon,
                    shape[-1],
                    hidden_states.dtype,
                    self.input_layernorm.weight,
                    residual_state[0].reshape(-1, shape[-1]),
                )
                residual_state[0] = residual.reshape(shape)
                normalized = normalized.reshape(shape)
            attention, _ = self.self_attn(
                hidden_states=normalized,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            normalized, residual = norm(
                attention.reshape(-1, shape[-1]),
                self.post_attention_layernorm.variance_epsilon,
                shape[-1],
                attention.dtype,
                self.post_attention_layernorm.weight,
                residual_state[0].reshape(-1, shape[-1]),
            )
            residual_state[0] = residual.reshape(shape)
            return self.mlp(normalized.reshape(shape))

        def final_norm(self, hidden):
            shape = hidden.shape
            normalized, _ = norm(
                hidden.reshape(-1, shape[-1]),
                self.variance_epsilon,
                shape[-1],
                hidden.dtype,
                self.weight,
                residual_state[0].reshape(-1, shape[-1]),
            )
            return normalized.reshape(shape)

        for layer in model.model.layers:
            layer.forward = MethodType(decoder_forward, layer)
        model.model.norm.forward = MethodType(final_norm, model.model.norm)
        with torch.no_grad():
            score(model, tokenizer, rows, "hf-vllm-ops-residual", ROOT, 16384)
        model.config._attn_implementation = "tim_triton"
        # One sequence per call avoids inventing a packing boundary in the adapter.
        with torch.no_grad():
            score(model, tokenizer, rows, "hf-vllm-ops-triton-attention", ROOT, 1)
    hf.apply_rotary_pos_emb = original_rotary
    (ROOT / "combined-complete.json").write_text(json.dumps(dict(seconds=time.time() - started)) + "\n")
