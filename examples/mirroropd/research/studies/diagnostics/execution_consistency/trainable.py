# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Trainable Qwen3 research adapter: installed vLLM forward, native VJPs.

BF16, TP1, causal full attention; reset position IDs delimit packed sequences.
Install on an unwrapped HF model. Production FSDP integration is a separate step.
"""

import os
from types import MethodType

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


class VisibleForward(torch.autograd.Function):
    """Differentiate the same real-valued operation, treating BF16 rounding as identity."""

    @staticmethod
    def forward(ctx, visible, native, *inputs):
        ctx.native = native
        ctx.save_for_backward(*inputs)
        ctx.required = [item.requires_grad for item in inputs]
        return visible(*inputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *upstream):
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            inputs = [
                item.detach().requires_grad_(need) for item, need in zip(ctx.saved_tensors, ctx.required, strict=True)
            ]
            output = ctx.native(*inputs)
            outputs = output if isinstance(output, tuple) else (output,)
            variables = [item for item in inputs if item.requires_grad]
            grads = torch.autograd.grad(outputs, variables, upstream, allow_unused=False)
            if os.environ.get("TIM_DEBUG_VJP") == "1" and any(not torch.isfinite(g).all() for g in grads):
                raise ValueError(
                    f"Nonfinite VJP in {ctx.native.__qualname__}; "
                    f"input_finite={[bool(torch.isfinite(x).all()) for x in inputs]}, "
                    f"upstream_finite={[bool(torch.isfinite(x).all()) for x in upstream]}"
                )
        iterator = iter(grads)
        return None, None, *(next(iterator) if need else None for need in ctx.required)


def visible_forward(visible, native, *inputs):
    return VisibleForward.apply(visible, native, *inputs)


def norm_reference(hidden, weight, epsilon):
    value = hidden.float()
    variance = value.square().sum(-1, keepdim=True) / value.shape[-1]
    return (value * torch.rsqrt(variance + epsilon) * weight.float()).to(hidden.dtype)


def norm_forward(self, hidden):
    from vllm.model_executor.layers.batch_invariant import rms_norm_batch_invariant

    eps = self.variance_epsilon
    return visible_forward(
        lambda x, w: rms_norm_batch_invariant(x, w, eps),
        lambda x, w: norm_reference(x, w, eps),
        hidden,
        self.weight.to(hidden.dtype),
    )


def silu_product(merged):
    def visible(value):
        output = torch.empty((*value.shape[:-1], value.shape[-1] // 2), device=value.device, dtype=value.dtype)
        torch.ops._C.silu_and_mul(output, value)
        return output

    def native(value):
        gate, up = value.float().chunk(2, dim=-1)
        return (F.silu(gate) * up).to(value.dtype)

    return visible_forward(visible, native, merged)


def mlp_forward(self, hidden):
    # Concatenation remains on the graph and routes gradients to the original Parameters.
    weight = torch.cat((self.gate_proj.weight, self.up_proj.weight))
    return self.down_proj(silu_product(F.linear(hidden, weight)))


def rotary(query, key, positions, cache):
    from vllm import _custom_ops as ops

    def visible(q, k):
        q, k = q.contiguous().clone(), k.contiguous().clone()
        ops.rotary_embedding(
            positions.flatten(),
            q.view(-1, q.shape[-2] * q.shape[-1]),
            k.view(-1, k.shape[-2] * k.shape[-1]),
            q.shape[-1],
            cache,
            True,
        )
        return q, k

    def native(q, k):
        cos, sin = cache[positions].float().chunk(2, dim=-1)
        cos, sin = torch.cat((cos, cos), -1).unsqueeze(-2), torch.cat((sin, sin), -1).unsqueeze(-2)

        def apply(value):
            left, right = value.float().chunk(2, dim=-1)
            rotated = torch.cat((-right, left), dim=-1)
            return (value.float() * cos + rotated * sin).to(value.dtype)

        return apply(q), apply(k)

    return visible_forward(visible, native, query, key)


def attention_value(module, query, key, value):
    from flash_attn import flash_attn_func

    from .attention import packed_triton_attention

    def visible(q, k, v):
        result, _ = packed_triton_attention(
            module, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None, module.scaling
        )
        return result

    def native(q, k, v):
        # Recompute BOTH O and LSE in the training implementation; never mix vLLM O with flash-attn LSE.
        return flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=module.scaling, causal=True)

    return visible_forward(visible, native, query, key, value)


def attention_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
    if attention_mask is not None or past_key_values is not None or hidden_states.shape[0] != 1:
        raise ValueError("Aligned research adapter requires one packed, unpadded row without KV cache")
    positions, cache = position_embeddings
    weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight))
    sizes = [part.out_features for part in (self.q_proj, self.k_proj, self.v_proj)]
    q, k, v = F.linear(hidden_states, weight).split(sizes, dim=-1)
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    q, k, v = self.q_norm(q.reshape(shape)), self.k_norm(k.reshape(shape)), v.reshape(shape)
    q, k = rotary(q, k, positions, cache)
    starts = (positions[0] == 0).nonzero().flatten().tolist()
    if not starts or starts[0] != 0:
        raise ValueError("Packed positions must start at zero")
    ends = starts[1:] + [hidden_states.shape[1]]
    pieces = [attention_value(self, q[:, a:b], k[:, a:b], v[:, a:b]) for a, b in zip(starts, ends, strict=True)]
    output = torch.cat(pieces, dim=1).reshape(*hidden_states.shape[:-1], -1)
    return self.o_proj(output), None


def rope_metadata(self, hidden, position_ids):
    return position_ids, self._tim_cache


def install(model):
    """Patch this Qwen3 instance; preserve parameter identity and state-dict names."""
    from transformers.models.qwen3 import modeling_qwen3 as hf
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope

    if getattr(model, "_tim_trainable", False):
        return
    config = model.config
    if config.model_type != "qwen3" or config.attention_bias or config.attention_dropout or config.sliding_window:
        raise ValueError("Requires dense Qwen3, no attention bias/dropout/sliding window")
    if next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError("Install on the BF16 compute model")
    with set_current_vllm_config(VllmConfig()), torch.device(next(model.parameters()).device):
        rope = get_rope(
            config.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            dtype=torch.bfloat16,
        )
    model.model.rotary_emb.register_buffer("_tim_cache", rope.cos_sin_cache, persistent=False)
    model.model.rotary_emb.forward = MethodType(rope_metadata, model.model.rotary_emb)
    for module in model.modules():
        if isinstance(module, hf.Qwen3RMSNorm):
            module.forward = MethodType(norm_forward, module)
        elif isinstance(module, hf.Qwen3MLP):
            module.forward = MethodType(mlp_forward, module)
        elif isinstance(module, hf.Qwen3Attention):
            module.forward = MethodType(attention_forward, module)
    model._tim_trainable = True
