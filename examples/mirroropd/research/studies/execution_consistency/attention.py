# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Call the installed vLLM paged attention kernel from a packed teacher-forced forward."""

import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def packed_triton_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    """Single real sequence; Q/K/V tensors use HF B,H,T,D format."""
    if query.shape[0] != 1 or attention_mask is not None:
        raise ValueError("This diagnostic adapter accepts exactly one unpadded sequence")
    q = query[0].transpose(0, 1).contiguous()
    k = key[0].transpose(0, 1).contiguous()
    v = value[0].transpose(0, 1).contiguous()
    length, kv_heads, dim = k.shape
    page = 16
    pages = (length + page - 1) // page
    kc = k.new_zeros(pages * page, kv_heads, dim)
    vc = torch.zeros_like(kc)
    kc[:length], vc[:length] = k, v
    kc, vc = kc.view(pages, page, kv_heads, dim), vc.view(pages, page, kv_heads, dim)
    out = torch.empty_like(q)
    unified_attention(
        q=q,
        k=kc,
        v=vc,
        out=out,
        cu_seqlens_q=torch.tensor([0, length], device=q.device, dtype=torch.int32),
        max_seqlen_q=length,
        seqused_k=torch.tensor([length], device=q.device, dtype=torch.int32),
        max_seqlen_k=length,
        softmax_scale=scaling,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.arange(pages, device=q.device, dtype=torch.int32)[None, :],
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    return out[None, :], None
