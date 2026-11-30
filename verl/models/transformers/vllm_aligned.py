# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-local dense Qwen3 execution matching vLLM 0.28 batch invariance.

Original Parameters and FSDP boundaries are retained. Visible CUDA forwards
use inference kernels; backward recomputes the corresponding differentiable
operation, with BF16 rounding treated as identity.
"""

from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


class _InferenceForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, visible, reference, *inputs):
        ctx.reference = reference
        ctx.required = tuple(x.requires_grad for x in inputs)
        ctx.save_for_backward(*inputs)
        return visible(*inputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *upstream):
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            inputs = [x.detach().requires_grad_(need) for x, need in zip(ctx.saved_tensors, ctx.required, strict=True)]
            output = ctx.reference(*inputs)
            outputs = output if isinstance(output, tuple) else (output,)
            variables = [x for x in inputs if x.requires_grad]
            grads = iter(torch.autograd.grad(outputs, variables, upstream))
        return None, None, *(next(grads) if need else None for need in ctx.required)


def _forward(visible, reference, *inputs):
    return _InferenceForward.apply(visible, reference, *inputs)


def configure_math():
    """Set the shared BLAS contract without globally replacing teacher operators."""
    import os
    from importlib.metadata import version

    if version("vllm") != "0.28.0" or torch.cuda.get_device_capability()[0] != 9:
        raise ValueError("vllm_aligned requires vLLM 0.28.0 on Hopper GPUs")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8" or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1":
        raise ValueError("vllm_aligned requires BLAS workspace settings before CUDA process initialization")
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise ValueError("Aligned CUDA kernels require VLLM_BATCH_INVARIANT=1 before the first kernel call")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.fp32_precision = "ieee"


def validate(model_config, engine_config):
    if engine_config.forward_implementation != "vllm_aligned":
        return
    config = model_config.hf_config
    if (
        engine_config.strategy != "fsdp2"
        or engine_config.ulysses_sequence_parallel_size != 1
        or engine_config.forward_precision != "bf16"
        or engine_config.pad_to_length
        or engine_config.qat.enable
        or model_config.use_liger
        or model_config.use_fused_kernels
        or model_config.lora_rank
        or not model_config.use_remove_padding
    ):
        raise ValueError("vllm_aligned requires BF16 FSDP2/SP1 packed dense training without Liger/LoRA/QAT/padding")
    if (
        config.model_type != "qwen3"
        or config.attention_bias
        or config.attention_dropout
        or config.sliding_window
        or getattr(config, "quantization_config", None)
        or config.hidden_act != "silu"
        or config.rope_parameters["rope_type"] != "default"
    ):
        raise ValueError("vllm_aligned supports unquantized dense Qwen3 with default RoPE")
    configure_math()


@dataclass(frozen=True)
class PackedAttention:
    offsets: torch.Tensor
    lengths: torch.Tensor
    maximum: int
    spans: tuple[tuple[int, int], ...]


def packed_attention(offsets, offsets_cpu, device):
    """Construct metadata once per microbatch, also retained by AC recomputation."""
    values = offsets_cpu.tolist()
    if len(values) < 2 or values[0] != 0 or any(b <= a for a, b in zip(values[:-1], values[1:], strict=True)):
        raise ValueError("Packed offsets must start at zero and describe nonempty sequences")
    spans = tuple(zip(values[:-1], values[1:], strict=True))
    offsets = offsets.to(device=device, dtype=torch.int32)
    return PackedAttention(offsets, offsets.diff(), max(b - a for a, b in spans), spans)


def _norm(self, hidden, residual=None):
    from vllm.model_executor.layers.batch_invariant import rms_norm_batch_invariant

    epsilon = self.variance_epsilon

    def reference(x, w):
        value = x.float()
        variance = value.square().sum(-1, keepdim=True) / value.shape[-1]
        return (value * torch.rsqrt(variance + epsilon) * w.float()).to(x.dtype)

    if residual is not None:
        from vllm import _custom_ops as ops

        def visible(x, w, r):
            x, r = x.contiguous().clone(), r.contiguous().clone()
            ops.fused_add_rms_norm(x, r, w, epsilon)
            return x, r

        def combined(x, w, r):
            value = (x.float() + r.float()).to(x.dtype).float()
            variance = value.square().sum(-1, keepdim=True) / value.shape[-1]
            normed = (value * torch.rsqrt(variance + epsilon) * w.float()).to(x.dtype)
            return normed, value.to(r.dtype)

        return _forward(visible, combined, hidden, self.weight.to(hidden.dtype), residual)

    return _forward(
        lambda x, w: rms_norm_batch_invariant(x, w, epsilon), reference, hidden, self.weight.to(hidden.dtype)
    )


def _silu(merged):
    def visible(x):
        out = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        torch.ops._C.silu_and_mul(out, x)
        return out

    def reference(x):
        gate, up = x.float().chunk(2, -1)
        return (F.silu(gate) * up).to(x.dtype)

    return _forward(visible, reference, merged)


def _linear(hidden, weight):
    from vllm.model_executor.layers.batch_invariant import linear_batch_invariant

    return _forward(linear_batch_invariant, F.linear, hidden, weight.to(hidden.dtype))


def _projection(self, hidden):
    return _linear(hidden, self.weight)


def _mlp(self, hidden):
    weight = torch.cat((self.gate_proj.weight, self.up_proj.weight)).to(hidden.dtype)
    return self.down_proj(_silu(_linear(hidden, weight)))


def _rotary(query, key, positions, cache):
    from vllm import _custom_ops as ops

    def visible(q, k):
        q, k = q.contiguous().clone(), k.contiguous().clone()
        ops.rotary_embedding(
            positions.flatten(), q.view(q.shape[0], -1), k.view(k.shape[0], -1), q.shape[-1], cache, True
        )
        return q, k

    def reference(q, k):
        cos, sin = cache[positions.flatten()].float().chunk(2, -1)
        cos, sin = torch.cat((cos, cos), -1).unsqueeze(1), torch.cat((sin, sin), -1).unsqueeze(1)

        def apply(x):
            left, right = x.float().chunk(2, -1)
            return (x.float() * cos + torch.cat((-right, left), -1) * sin).to(x.dtype)

        return apply(q), apply(k)

    return _forward(visible, reference, query, key)


def _attention_kernel(q, k, v, metadata, scale):
    from flash_attn import flash_attn_varlen_func
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    def visible(q, k, v):
        # Separate page tables prevent the last partial page crossing a sequence.
        page = 16
        pages = (metadata.maximum + page - 1) // page
        shape = (len(metadata.spans), pages * page, *k.shape[1:])
        kc, vc = k.new_zeros(shape), v.new_zeros(shape)
        for index, (start, stop) in enumerate(metadata.spans):
            kc[index, : stop - start], vc[index, : stop - start] = k[start:stop], v[start:stop]
        kc, vc = kc.flatten(0, 1).view(-1, page, *k.shape[1:]), vc.flatten(0, 1).view(-1, page, *v.shape[1:])
        out = torch.empty_like(q)
        unified_attention(
            q=q.contiguous(),
            k=kc,
            v=vc,
            out=out,
            cu_seqlens_q=metadata.offsets,
            max_seqlen_q=metadata.maximum,
            seqused_k=metadata.lengths,
            max_seqlen_k=metadata.maximum,
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            block_table=torch.arange(len(metadata.spans) * pages, device=q.device, dtype=torch.int32).view(-1, pages),
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        return out

    def reference(q, k, v):
        # Recompute both O and LSE in FA; mixing inference O and FA LSE is invalid.
        return flash_attn_varlen_func(
            q,
            k,
            v,
            metadata.offsets,
            metadata.offsets,
            metadata.maximum,
            metadata.maximum,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=True,
        )

    return _forward(visible, reference, q, k, v)


def _attention(
    self, hidden_states, position_embeddings, tim_packed, attention_mask=None, past_key_values=None, **kwargs
):
    if attention_mask is not None or past_key_values is not None or hidden_states.shape[0] != 1:
        raise ValueError("vllm_aligned requires packed input without mask or KV cache")
    positions, cache = position_embeddings
    weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)).to(hidden_states.dtype)
    sizes = [part.out_features for part in (self.q_proj, self.k_proj, self.v_proj)]
    q, k, v = _linear(hidden_states[0], weight).split(sizes, -1)
    q, k, v = (x.reshape(x.shape[0], -1, self.head_dim) for x in (q, k, v))
    q, k = _rotary(self.q_norm(q), self.k_norm(k), positions, cache)
    out = _attention_kernel(q, k, v, tim_packed, self.scaling)
    return self.o_proj(out.reshape(1, hidden_states.shape[1], -1)), None


def _decoder(self, hidden_states, residual=None, position_embeddings=None, tim_packed=None, **kwargs):
    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
    hidden_states, _ = self.self_attn(hidden_states, position_embeddings=position_embeddings, tim_packed=tim_packed)
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    return self.mlp(hidden_states), residual


def rebuild_cache(model, *, device=None):
    """Recreate derived buffers after FSDP meta materialization, including to_empty."""
    if not getattr(model, "_verl_vllm_aligned", False):
        return
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = torch.device(device) if device is not None else next(model.parameters()).device
    if device.type == "meta":
        return
    model.lm_head._tim_illegal = torch.tensor(model.lm_head._tim_illegal_ids, device=device, dtype=torch.long)
    config = model.config
    # get_rope's global key omits the device. FSDP installs on CPU before CUDA
    # materialization, so a cache hit can retain CPU trig rounding. Recompute
    # on the target device; moving the rounded CPU cache cannot align vLLM.
    with set_current_vllm_config(VllmConfig()), torch.device(device):
        rope = get_rope(
            config.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            dtype=torch.bfloat16,
        )
        cache = rope._compute_cos_sin_cache().to(dtype=torch.bfloat16)
    model.model.rotary_emb._tim_cache = cache.clone()


def _backbone(
    self,
    input_ids=None,
    position_ids=None,
    inputs_embeds=None,
    attention_mask=None,
    past_key_values=None,
    use_cache=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    **kwargs,
):
    from transformers.modeling_outputs import BaseModelOutputWithPast

    if use_cache or past_key_values is not None or attention_mask is not None or cu_seqlens is None:
        raise ValueError("vllm_aligned requires explicit packed offsets, no mask/cache")
    hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    metadata = packed_attention(cu_seqlens, cu_seqlens_cpu, hidden.device)
    if hidden.shape[:2] != (1, metadata.spans[-1][1]) or position_ids.shape != hidden.shape[:2]:
        raise ValueError("Packed input, offsets and positions disagree")
    cache = self.rotary_emb._tim_cache
    if cache is None or cache.device != hidden.device:
        raise RuntimeError("Rebuild aligned RoPE cache after materializing or moving model buffers")
    embeddings = (position_ids, cache)
    residual = None
    for layer in self.layers:
        hidden, residual = layer(
            hidden, residual=residual, position_embeddings=embeddings, tim_packed=metadata, use_cache=False
        )
    hidden, _ = self.norm(hidden, residual)
    return BaseModelOutputWithPast(last_hidden_state=hidden)


def _embedding(self, ids):
    return F.embedding(ids, self.weight.to(torch.bfloat16), self.padding_idx)


def _head(self, hidden):
    from verl.utils.linear import project

    with torch.autocast(hidden.device.type, enabled=False):
        logits = project(hidden.reshape(-1, hidden.shape[-1]), self.weight.to(hidden.dtype))
    logits.index_fill_(-1, self._tim_illegal.to(logits.device), -torch.inf)
    return logits.reshape(*hidden.shape[:-1], -1)


def install(model, *, legal_ids=None):
    from transformers.models.qwen3 import modeling_qwen3 as hf

    if getattr(model, "_verl_vllm_aligned", False):
        return
    if model.config.model_type != "qwen3":
        raise ValueError("vllm_aligned requires dense Qwen3")
    model.model.rotary_emb.register_buffer("_tim_cache", None, persistent=False)
    model.model.forward = MethodType(_backbone, model.model)
    model.model.embed_tokens.forward = MethodType(_embedding, model.model.embed_tokens)
    for name, module in model.named_modules():
        if type(module) is torch.nn.Linear and name != "lm_head":
            module.forward = MethodType(_projection, module)
        elif isinstance(module, hf.Qwen3RMSNorm):
            module.forward = MethodType(_norm, module)
        elif isinstance(module, hf.Qwen3MLP):
            module.forward = MethodType(_mlp, module)
        elif isinstance(module, hf.Qwen3Attention):
            module.forward = MethodType(_attention, module)
        elif isinstance(module, hf.Qwen3DecoderLayer):
            module.forward = MethodType(_decoder, module)
    if legal_ids is None:
        legal_ids = range(model.config.vocab_size)
    illegal = sorted(set(range(model.config.vocab_size)) - set(legal_ids))
    model.lm_head._tim_illegal_ids = tuple(illegal)
    model.lm_head.register_buffer("_tim_illegal", torch.tensor(illegal, dtype=torch.long), persistent=False)
    model.lm_head.forward = MethodType(_head, model.lm_head)
    model._verl_vllm_aligned = True
    rebuild_cache(model)


def action_logprobs(logits, actions):
    """V2 behavior readout only; stable full-vocabulary KL keeps its own algebra."""
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits.contiguous().float(), actions.reshape(-1, 1)).squeeze(-1)
