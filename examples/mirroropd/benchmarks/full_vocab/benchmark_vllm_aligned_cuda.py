# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired CUDA benchmark & bit-exactness check for vllm_aligned analytical backward and compact paging."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from verl.models.transformers import vllm_aligned as aligned


def _sync_time(fn, *, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2], torch.cuda.max_memory_allocated() / (1024**2)


def _legacy_norm(hidden, weight, residual, eps):
    from vllm.model_executor.layers.batch_invariant import rms_norm_batch_invariant

    def reference(x, w):
        value = x.float()
        variance = value.square().sum(-1, keepdim=True) / value.shape[-1]
        return (value * torch.rsqrt(variance + eps) * w.float()).to(x.dtype)

    if residual is None:
        return aligned._forward(lambda x, w: rms_norm_batch_invariant(x, w, eps), reference, hidden, weight)
    from vllm import _custom_ops as ops

    def visible(x, w, r):
        x, r = x.contiguous().clone(), r.contiguous().clone()
        ops.fused_add_rms_norm(x, r, w, eps)
        return x, r

    def combined(x, w, r):
        value = (x.float() + r.float()).to(x.dtype).float()
        variance = value.square().sum(-1, keepdim=True) / value.shape[-1]
        normed = (value * torch.rsqrt(variance + eps) * w.float()).to(x.dtype)
        return normed, value.to(r.dtype)

    return aligned._forward(visible, combined, hidden, weight, residual)


def _legacy_linear(hidden, weight):
    from vllm.model_executor.layers.batch_invariant import linear_batch_invariant

    return aligned._forward(linear_batch_invariant, F.linear, hidden, weight)


def _legacy_silu(merged):
    def visible(x):
        out = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        torch.ops._C.silu_and_mul(out, x)
        return out

    def reference(x):
        gate, up = x.float().chunk(2, -1)
        return (F.silu(gate) * up).to(x.dtype)

    return aligned._forward(visible, reference, merged)


def _legacy_attention(q, k, v, metadata, scale):
    from flash_attn import flash_attn_varlen_func
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    def visible(q, k, v):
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

    return aligned._forward(visible, reference, q, k, v)


def _native_attention(q, k, v, metadata, scale):
    from flash_attn import flash_attn_varlen_func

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


def benchmark_layer(seq_lengths: list[int], hidden_size: int, intermediate_size: int, warmup: int, repeats: int):
    device = torch.device("cuda")
    total_tokens = sum(seq_lengths)
    offsets_cpu = torch.tensor([0, *torch.tensor(seq_lengths).cumsum(0).tolist()], dtype=torch.int32)
    meta = aligned.packed_attention(offsets_cpu, offsets_cpu, device)

    gen = torch.Generator(device=device).manual_seed(123)
    x0 = torch.randn((1, total_tokens, hidden_size), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    r0 = torch.randn_like(x0) * 0.2
    w_norm = torch.ones((hidden_size,), device=device, dtype=torch.bfloat16)
    w_qkv = torch.randn((4096, hidden_size), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w_o = torch.randn((hidden_size, 2048), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w_gu = torch.randn((2 * intermediate_size, hidden_size), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w_down = torch.randn((hidden_size, intermediate_size), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    grad_out = torch.randn_like(x0)
    scale = 128**-0.5

    def run_variant(kind: str):
        x = x0.detach().clone().requires_grad_(True)
        r = r0.detach().clone().requires_grad_(True)
        wn = w_norm.detach().clone().requires_grad_(True)
        wqkv = w_qkv.detach().clone().requires_grad_(True)
        wo = w_o.detach().clone().requires_grad_(True)
        wgu = w_gu.detach().clone().requires_grad_(True)
        wd = w_down.detach().clone().requires_grad_(True)
        if kind == "legacy_aligned":
            h, res = _legacy_norm(x, wn, r, 1e-6)
            qkv = _legacy_linear(h[0], wqkv)
            q, k, v = qkv.split((2048, 1024, 1024), -1)
            q, k, v = q.view(-1, 16, 128), k.view(-1, 8, 128), v.view(-1, 8, 128)
            attn = _legacy_attention(q, k, v, meta, scale).reshape(1, total_tokens, 2048)
            h2 = _legacy_linear(attn, wo)
            h3, res2 = _legacy_norm(h2, wn, res, 1e-6)
            out = _legacy_linear(_legacy_silu(_legacy_linear(h3, wgu)), wd) + res2
        elif kind == "optimized_aligned":
            h, res = aligned._AlignedNorm.apply(x, wn, r, 1e-6)
            qkv = aligned._linear(h[0], wqkv)
            q, k, v = qkv.split((2048, 1024, 1024), -1)
            q, k, v = q.view(-1, 16, 128), k.view(-1, 8, 128), v.view(-1, 8, 128)
            attn = aligned._attention_kernel(q, k, v, meta, scale).reshape(1, total_tokens, 2048)
            h2 = aligned._linear(attn, wo)
            h3, res2 = aligned._AlignedNorm.apply(h2, wn, res, 1e-6)
            out = aligned._linear(aligned._silu(aligned._linear(h3, wgu)), wd) + res2
        elif kind == "native_fa2":
            res = (x.float() + r.float()).to(x.dtype)
            h = F.rms_norm(res, (hidden_size,), wn, 1e-6)
            qkv = F.linear(h[0], wqkv)
            q, k, v = qkv.split((2048, 1024, 1024), -1)
            q, k, v = q.view(-1, 16, 128), k.view(-1, 8, 128), v.view(-1, 8, 128)
            attn = _native_attention(q, k, v, meta, scale).reshape(1, total_tokens, 2048)
            h2 = F.linear(attn, wo)
            res2 = (h2.float() + res.float()).to(x.dtype)
            h3 = F.rms_norm(res2, (hidden_size,), wn, 1e-6)
            gate, up = F.linear(h3, wgu).chunk(2, -1)
            out = F.linear(F.silu(gate) * up, wd) + res2
        else:
            raise ValueError(kind)
        out.backward(grad_out)
        return out.detach(), x.grad.detach(), wqkv.grad.detach(), wgu.grad.detach()

    leg_out, leg_dx, leg_dqkv, leg_dgu = run_variant("legacy_aligned")
    opt_out, opt_dx, opt_dqkv, opt_dgu = run_variant("optimized_aligned")
    bit_exact = bool(torch.equal(leg_out, opt_out))
    dx_rel = (opt_dx - leg_dx).float().norm().item() / max(leg_dx.float().norm().item(), 1e-12)
    dqkv_rel = (opt_dqkv - leg_dqkv).float().norm().item() / max(leg_dqkv.float().norm().item(), 1e-12)
    dgu_rel = (opt_dgu - leg_dgu).float().norm().item() / max(leg_dgu.float().norm().item(), 1e-12)

    leg_ms, leg_mib = _sync_time(lambda: run_variant("legacy_aligned"), warmup=warmup, repeats=repeats)
    opt_ms, opt_mib = _sync_time(lambda: run_variant("optimized_aligned"), warmup=warmup, repeats=repeats)
    nat_ms, nat_mib = _sync_time(lambda: run_variant("native_fa2"), warmup=warmup, repeats=repeats)

    return dict(
        seq_lengths=seq_lengths,
        total_tokens=total_tokens,
        forward_bit_exact=bit_exact,
        dx_rel_l2=dx_rel,
        dqkv_rel_l2=dqkv_rel,
        dgu_rel_l2=dgu_rel,
        legacy_aligned_ms=round(leg_ms, 2),
        legacy_aligned_peak_mib=round(leg_mib, 1),
        optimized_aligned_ms=round(opt_ms, 2),
        optimized_aligned_peak_mib=round(opt_mib, 1),
        aligned_speedup=round(leg_ms / opt_ms, 3),
        native_fa2_ms=round(nat_ms, 2),
        native_fa2_peak_mib=round(nat_mib, 1),
        native_vs_legacy_speedup=round(leg_ms / nat_ms, 3),
        native_vs_optimized_speedup=round(opt_ms / nat_ms, 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16384, 1024, 1024, 1024, 1024, 1024, 1024, 1024])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "1")
    aligned.configure_math()
    t0 = time.monotonic()
    res = benchmark_layer(
        args.lengths, hidden_size=2048, intermediate_size=6144, warmup=args.warmup, repeats=args.repeats
    )
    res["gpu"] = torch.cuda.get_device_name(0)
    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    text = json.dumps(res, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
