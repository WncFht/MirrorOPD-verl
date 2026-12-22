# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified CUDA operator benchmarks: robust-prox, vllm-aligned, and prefix-budget."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.benchmarks._cuda import benchmark_cuda_fn, sync_time_ms

# ---------------------------------------------------------------------------
# Subcommand 1: robust-prox
# ---------------------------------------------------------------------------


def _make_robust_prox_spec(objective: str, anchored: bool) -> Any:
    from verl.workers.config.distillation_spec import DistillationLossSettings

    if objective == "rprox_renyi":
        return DistillationLossSettings(
            names=("rprox_renyi",),
            payload_kind="hidden",
            objective="rprox_renyi",
            rprox_alpha=0.5,
            rprox_lambda=1.0 if anchored else 0.0,
            rprox_power=1.0,
            rprox_eps=0.1,
        )
    if objective == "rprox_fkl":
        return DistillationLossSettings(
            names=("rprox_fkl",),
            payload_kind="hidden",
            objective="rprox_fkl",
            rprox_lambda=1.0 if anchored else 0.0,
            rprox_power=1.0,
            rprox_eps=0.1,
        )
    if objective == "full_tv":
        return DistillationLossSettings(names=("full_tv",), payload_kind="hidden", objective="full_tv")
    if objective == "full_eopd":
        return DistillationLossSettings(
            names=("full_eopd",),
            payload_kind="hidden",
            objective="full_eopd",
            rprox_lambda=1.0 if anchored else 0.0,
        )
    if objective == "reverse_kl":
        return DistillationLossSettings(
            names=("mdpo",),
            payload_kind="hidden",
            objective="mdpo",
            kappa=0.0,
            eta=1.0,
        )
    raise ValueError(f"Unsupported objective: {objective}")


def benchmark_robust_prox(
    n_tokens: int,
    vocab: int,
    d_student: int,
    d_teacher: int,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    """Run paired CUDA oracle and throughput benchmark for robust_prox Triton fusion."""
    import torch

    from verl.trainer.distillation.full_vocab import full_vocab_objective_result
    from verl.trainer.distillation.robust_prox import robust_prox_result

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    hs0 = torch.randn((n_tokens, d_student), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    ws0 = torch.randn((vocab, d_student), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    ht = torch.randn((n_tokens, d_teacher), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    wt = torch.randn((vocab, d_teacher), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    hq = (hs0 + 0.05 * torch.randn_like(hs0)).detach()
    wq = ws0.detach().clone()

    cases = [
        ("rprox_renyi", True),
        ("rprox_renyi", False),
        ("rprox_fkl", True),
        ("full_tv", False),
        ("full_eopd", True),
    ]
    rows: list[dict[str, Any]] = []

    rkl_spec = _make_robust_prox_spec("reverse_kl", False)

    def run_rkl():
        hs = hs0.detach().clone().requires_grad_(True)
        ws = ws0.detach().clone().requires_grad_(True)
        res = full_vocab_objective_result(
            hs, ws, ht, wt, spec=rkl_spec, backend="precompute_fused", token_chunk=256, vocab_chunk=8192
        )
        res.loss_sum.backward()
        return res.objective_rows.detach(), hs.grad.detach(), ws.grad.detach()

    rkl_ms, rkl_mib = sync_time_ms(run_rkl, warmup=warmup, repeats=repeats)
    rows.append(
        dict(
            objective="reverse_kl",
            anchored=False,
            baseline_backend="precompute_fused",
            baseline_ms=round(rkl_ms, 2),
            baseline_peak_mib=round(rkl_mib, 1),
        )
    )

    for obj, anchored in cases:
        spec = _make_robust_prox_spec(obj, anchored)

        def run_case(backend: str, token_chunk: int, _spec=spec, _anchored=anchored):
            hs = hs0.detach().clone().requires_grad_(True)
            ws = ws0.detach().clone().requires_grad_(True)
            res = robust_prox_result(
                hs,
                ws,
                ht,
                wt,
                spec=_spec,
                hq=hq if _anchored else None,
                wq=wq if _anchored else None,
                backend=backend,
                token_chunk=token_chunk,
                vocab_chunk=8192,
            )
            res.loss_sum.backward()
            return (
                res.objective_rows.detach(),
                res.token_diagnostics["teacher_rkl"].detach(),
                hs.grad.detach(),
                ws.grad.detach(),
            )

        ref_loss, ref_rkl, ref_dh, ref_dw = run_case("streaming", 256)
        fused_loss, fused_rkl, fused_dh, fused_dw = run_case("precompute", 256)
        fused512_loss, _, fused512_dh, fused512_dw = run_case("precompute", 512)

        loss_err = (fused_loss - ref_loss).abs().max().item()
        rkl_err = (fused_rkl - ref_rkl).abs().max().item()
        dh_rel = (fused_dh - ref_dh).float().norm().item() / max(ref_dh.float().norm().item(), 1e-12)
        dw_rel = (fused_dw - ref_dw).float().norm().item() / max(ref_dw.float().norm().item(), 1e-12)
        dh512_rel = (fused512_dh - ref_dh).float().norm().item() / max(ref_dh.float().norm().item(), 1e-12)
        dw512_rel = (fused512_dw - ref_dw).float().norm().item() / max(ref_dw.float().norm().item(), 1e-12)

        stream_ms, stream_mib = sync_time_ms(lambda: run_case("streaming", 256), warmup=warmup, repeats=repeats)
        fused_ms, fused_mib = sync_time_ms(lambda: run_case("precompute", 256), warmup=warmup, repeats=repeats)
        fused512_ms, fused512_mib = sync_time_ms(lambda: run_case("precompute", 512), warmup=warmup, repeats=repeats)

        rows.append(
            dict(
                objective=obj,
                anchored=anchored,
                streaming_ms=round(stream_ms, 2),
                streaming_peak_mib=round(stream_mib, 1),
                fused256_ms=round(fused_ms, 2),
                fused256_peak_mib=round(fused_mib, 1),
                speedup_256=round(stream_ms / fused_ms, 3),
                fused512_ms=round(fused512_ms, 2),
                fused512_peak_mib=round(fused512_mib, 1),
                speedup_512=round(stream_ms / fused512_ms, 3),
                max_loss_abs_err=loss_err,
                max_rkl_abs_err=rkl_err,
                dh_rel_l2_256=dh_rel,
                dw_rel_l2_256=dw_rel,
                dh_rel_l2_512=dh512_rel,
                dw_rel_l2_512=dw512_rel,
                loss512_abs_err=(fused512_loss - ref_loss).abs().max().item(),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Subcommand 2: vllm-aligned
# ---------------------------------------------------------------------------


def _legacy_norm(aligned: Any, hidden: Any, weight: Any, residual: Any, eps: float) -> Any:
    import torch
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


def _legacy_linear(aligned: Any, hidden: Any, weight: Any) -> Any:
    import torch.nn.functional as F
    from vllm.model_executor.layers.batch_invariant import linear_batch_invariant

    return aligned._forward(linear_batch_invariant, F.linear, hidden, weight)


def _legacy_silu(aligned: Any, merged: Any) -> Any:
    import torch
    import torch.nn.functional as F

    def visible(x):
        out = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        torch.ops._C.silu_and_mul(out, x)
        return out

    def reference(x):
        gate, up = x.float().chunk(2, -1)
        return (F.silu(gate) * up).to(x.dtype)

    return aligned._forward(visible, reference, merged)


def _legacy_attention(aligned: Any, q: Any, k: Any, v: Any, metadata: Any, scale: float) -> Any:
    import torch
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


def _native_attention(q: Any, k: Any, v: Any, metadata: Any, scale: float) -> Any:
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


def benchmark_vllm_aligned(
    seq_lengths: Sequence[int],
    hidden_size: int,
    intermediate_size: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Run paired CUDA benchmark and bit-exactness check for ``vllm_aligned`` backward and compact paging."""
    import torch
    import torch.nn.functional as F

    from verl.models.transformers import vllm_aligned as aligned

    device = torch.device("cuda")
    lengths = [int(x) for x in seq_lengths]
    total_tokens = sum(lengths)
    offsets_cpu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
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
            h, res = _legacy_norm(aligned, x, wn, r, 1e-6)
            qkv = _legacy_linear(aligned, h[0], wqkv)
            q, k, v = qkv.split((2048, 1024, 1024), -1)
            q, k, v = q.view(-1, 16, 128), k.view(-1, 8, 128), v.view(-1, 8, 128)
            attn = _legacy_attention(aligned, q, k, v, meta, scale).reshape(1, total_tokens, 2048)
            h2 = _legacy_linear(aligned, attn, wo)
            h3, res2 = _legacy_norm(aligned, h2, wn, res, 1e-6)
            out = _legacy_linear(aligned, _legacy_silu(aligned, _legacy_linear(aligned, h3, wgu)), wd) + res2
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

    leg_ms, leg_mib = sync_time_ms(lambda: run_variant("legacy_aligned"), warmup=warmup, repeats=repeats)
    opt_ms, opt_mib = sync_time_ms(lambda: run_variant("optimized_aligned"), warmup=warmup, repeats=repeats)
    nat_ms, nat_mib = sync_time_ms(lambda: run_variant("native_fa2"), warmup=warmup, repeats=repeats)

    return dict(
        seq_lengths=lengths,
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


# ---------------------------------------------------------------------------
# Subcommand 3: prefix-budget
# ---------------------------------------------------------------------------


def prefix_budget_reference(p: Any, q: Any, actions: Any) -> Any:
    """Dense FP64 reference implementation for prefix-budget paired statistics."""
    import torch

    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    pp, qq = lp.exp(), lq.exp()
    lqs = torch.where(torch.isfinite(lq), lq, 0)
    h = -(qq * lqs).sum(-1)
    e = -lqs - h[:, None]
    u = e.clamp_min(0)
    a, b = (pp * u).sum(-1), (qq * u).sum(-1)
    return torch.stack(
        (
            lq.gather(1, actions[:, None])[:, 0],
            lp.gather(1, actions[:, None])[:, 0],
            h,
            (qq * e.square()).sum(-1),
            a,
            b,
            ((pp - qq) * u).sum(-1),
            (pp * (u - a[:, None]).square()).sum(-1),
        ),
        -1,
    )


def benchmark_prefix_budget(
    *,
    vocab: int,
    rows: int,
    warmup: int = 3,
    repeats: int = 20,
    student: str | None = None,
    teacher: str | None = None,
    trace: Path | None = None,
) -> dict[str, Any]:
    """Run guarded CUDA correctness and projection/reduction cost probe for prefix budgets."""
    import torch

    from verl.trainer.distillation.full_vocab_triton import fused_rows
    from verl.trainer.distillation.prefix_budget import PrefixBudgetState
    from verl.trainer.distillation.prefix_statistics import FIELDS, PrefixStatisticsCollector, paired_statistics
    from verl.trainer.distillation.prefix_statistics_triton import paired_rows
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result
    from verl.utils.linear import project

    torch.manual_seed(42)
    results: dict[str, Any] = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cases=[])
    for kind in ("random", "identical", "near_identical", "sharp", "masked", "shifted"):
        p = torch.randn(17, 257, device="cuda")
        q = torch.randn_like(p)
        if kind == "identical":
            q = p.clone()
        if kind == "near_identical":
            q = p + torch.randn_like(p) * 1e-5
        if kind == "sharp":
            p *= 20
            q *= 20
        if kind == "masked":
            p[:, 100:] = -torch.inf
            q[:, 200:] = -torch.inf
        if kind == "shifted":
            p += 10000
            q -= 10000
        actions = torch.arange(len(p), device=p.device)
        got, expected = paired_statistics(p, q, actions), prefix_budget_reference(p, q, actions)
        torch.testing.assert_close(got.double(), expected, atol=3e-5, rtol=2e-5)
        results["cases"].append(dict(name=kind, max_absolute_error=(got.double() - expected).abs().max().item()))

    p = torch.randn(rows, vocab, device="cuda")
    q = torch.randn_like(p)
    actions = torch.arange(rows, device=p.device) % vocab
    values = paired_statistics(p, q, actions)
    whole = PrefixBudgetState(measure="probe", budget=5, device=p.device)
    got = whole.advance(values, offset=0, measure="probe")
    chunked = PrefixBudgetState(measure="probe", budget=5, device=p.device)
    pieces = [chunked.advance(values[i : i + 13], offset=i, measure="probe") for i in range(0, len(values), 13)]
    torch.testing.assert_close(got.retain, torch.cat([x.retain for x in pieces]))
    torch.testing.assert_close(got.expected_cumulative, torch.cat([x.expected_cumulative for x in pieces]))
    assert whole.retained_cost.item() <= 5
    results["chunk_equivalence"] = True

    results["timing"] = {
        "paired_tiled": benchmark_cuda_fn(lambda: paired_statistics(p, q, actions), warmup=warmup, repeats=repeats),
        "torch_dense_fp64": benchmark_cuda_fn(lambda: prefix_budget_reference(p, q, actions), warmup=warmup, repeats=3),
        "kl_only": benchmark_cuda_fn(lambda: fused_rows(p, q, torch.float32), warmup=warmup, repeats=repeats),
        "kl_and_paired": benchmark_cuda_fn(
            lambda: (fused_rows(p, q, torch.float32), paired_statistics(p, q, actions)),
            warmup=warmup,
            repeats=repeats,
        ),
    }

    _, health, rkl = paired_rows(p, q, actions, return_rkl=True)
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    torch.testing.assert_close(rkl.double(), (lp.exp() * (lp - lq)).sum(-1), rtol=2e-5, atol=2e-7)
    assert not health.any()
    results["timing"]["paired_with_fused_rkl"] = benchmark_cuda_fn(
        lambda: paired_rows(p, q, actions, return_rkl=True), warmup=warmup, repeats=repeats
    )

    def collected(sizes: tuple[int, ...]) -> None:
        collector = PrefixStatisticsCollector(actions, topk_sizes=sizes)
        collector.observe(p, q)
        collector.finish()

    results["timing"]["collector_r"] = benchmark_cuda_fn(lambda: collected(()), warmup=warmup, repeats=repeats)
    results["timing"]["collector_r_top16"] = benchmark_cuda_fn(lambda: collected((16,)), warmup=warmup, repeats=repeats)
    results["timing"]["collector_r_top8_16_32_128"] = benchmark_cuda_fn(
        lambda: collected((8, 16, 32, 128)), warmup=warmup, repeats=repeats
    )
    results["fused_rkl_reference_checked"] = True

    hs = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    ht = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    ws = torch.randn(vocab, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    wt = torch.randn(vocab, 2560, device="cuda", dtype=torch.bfloat16) * 0.02

    def head(stats: bool) -> Any:
        zp, zq = project(hs, ws), project(ht, wt)
        loss = fused_rows(zp, zq, torch.bfloat16)
        return (loss, paired_statistics(zp, zq, actions)) if stats else loss

    results["timing"].update(
        head_kl=benchmark_cuda_fn(lambda: head(False), warmup=warmup, repeats=5),
        head_kl_and_paired=benchmark_cuda_fn(lambda: head(True), warmup=warmup, repeats=5),
    )

    sh = hs[:7].detach().clone().requires_grad_()
    sw = ws[:1024].detach().clone().requires_grad_()
    th, tw = ht[:7], wt[:1024]
    baseline_loss = full_reverse_kl_result(sh, sw, th, tw, backend="precompute_fused", token_chunk=3).loss_sum
    gradients = torch.autograd.grad(baseline_loss, (sh, sw))
    collector = PrefixStatisticsCollector(torch.arange(7, device="cuda"))
    observed_loss = full_reverse_kl_result(
        sh, sw, th, tw, backend="precompute_fused", token_chunk=3, statistics=collector
    ).loss_sum
    for actual, expected in zip(torch.autograd.grad(observed_loss, (sh, sw)), gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(baseline_loss, observed_loss, rtol=0, atol=0)
    assert len(collector.finish()) == 7
    results["loss_and_gradients_bitwise_equal"] = True

    if student and teacher and trace:
        import numpy as np
        from transformers import AutoModelForCausalLM

        with np.load(trace) as trace_data:
            tokens = torch.tensor(
                np.concatenate([trace_data["prompt_token_ids"], trace_data["response_token_ids"]])[:257],
                device="cuda",
                dtype=torch.int64,
            )
        model_logits = []
        for path in (student, teacher):
            model = (
                AutoModelForCausalLM.from_pretrained(
                    path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                )
                .cuda()
                .eval()
            )
            with torch.no_grad():
                hidden = model.model(input_ids=tokens[:-1][None], use_cache=False).last_hidden_state[0]
                model_logits.append(project(hidden, model.get_output_embeddings().weight).detach())
            del model, hidden
            torch.cuda.empty_cache()
        zp, zq = model_logits
        actual = paired_statistics(zp, zq, tokens[1:])
        expected = prefix_budget_reference(zp, zq, tokens[1:])
        torch.testing.assert_close(actual.double(), expected, atol=5e-5, rtol=5e-5)
        results["real_models"] = dict(
            student=student,
            teacher=teacher,
            tokens=len(actual),
            max_error=(actual.double() - expected).abs().max().item(),
            mean=dict(zip(FIELDS, actual.mean(0).tolist(), strict=True)),
        )
    results["fields"] = FIELDS
    return results


# ---------------------------------------------------------------------------
# Unified CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_rprox = sub.add_parser("robust-prox", help="Paired CUDA oracle & throughput benchmark for robust_prox")
    p_rprox.add_argument("--tokens", type=int, default=4096)
    p_rprox.add_argument("--vocab", type=int, default=151936)
    p_rprox.add_argument("--d-student", type=int, default=2048)
    p_rprox.add_argument("--d-teacher", type=int, default=2560)
    p_rprox.add_argument("--warmup", type=int, default=2)
    p_rprox.add_argument("--repeats", type=int, default=5)
    p_rprox.add_argument("--output", type=Path, default=None)

    p_aligned = sub.add_parser("vllm-aligned", help="Paired CUDA benchmark & bit-exactness check for vllm_aligned")
    p_aligned.add_argument("--lengths", type=int, nargs="+", default=[16384, 1024, 1024, 1024, 1024, 1024, 1024, 1024])
    p_aligned.add_argument("--hidden-size", type=int, default=2048)
    p_aligned.add_argument("--intermediate-size", type=int, default=6144)
    p_aligned.add_argument("--warmup", type=int, default=2)
    p_aligned.add_argument("--repeats", type=int, default=5)
    p_aligned.add_argument("--output", type=Path, default=None)

    p_prefix = sub.add_parser("prefix-budget", help="Guarded CUDA correctness & cost probe for prefix budgets")
    p_prefix.add_argument("--output", type=Path, required=True)
    p_prefix.add_argument("--vocab", type=int, default=151936)
    p_prefix.add_argument("--rows", type=int, default=256)
    p_prefix.add_argument("--warmup", type=int, default=3)
    p_prefix.add_argument("--repeats", type=int, default=20)
    p_prefix.add_argument("--student", default=None)
    p_prefix.add_argument("--teacher", default=None)
    p_prefix.add_argument("--trace", type=Path, default=None)

    return parser


def _write_report(payload: dict[str, Any], output: Path | None) -> str:
    text = json.dumps(payload, indent=2)
    print(text, flush=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    import torch

    if args.subcommand == "robust-prox":
        t0 = time.monotonic()
        rows = benchmark_robust_prox(args.tokens, args.vocab, args.d_student, args.d_teacher, args.warmup, args.repeats)
        payload: dict[str, Any] = dict(
            gpu=torch.cuda.get_device_name(0),
            tokens=args.tokens,
            vocab=args.vocab,
            d_student=args.d_student,
            d_teacher=args.d_teacher,
            elapsed_s=round(time.monotonic() - t0, 2),
            results=rows,
        )
        _write_report(payload, args.output)
        return payload

    if args.subcommand == "vllm-aligned":
        from verl.models.transformers import vllm_aligned as aligned

        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "1")
        aligned.configure_math()
        t0 = time.monotonic()
        payload = benchmark_vllm_aligned(
            args.lengths,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        payload["gpu"] = torch.cuda.get_device_name(0)
        payload["elapsed_s"] = round(time.monotonic() - t0, 2)
        _write_report(payload, args.output)
        return payload

    if args.subcommand == "prefix-budget":
        payload = benchmark_prefix_budget(
            vocab=args.vocab,
            rows=args.rows,
            warmup=args.warmup,
            repeats=args.repeats,
            student=args.student,
            teacher=args.teacher,
            trace=args.trace,
        )
        _write_report(payload, args.output)
        return payload

    raise ValueError(f"Unsupported subcommand: {args.subcommand!r}")


if __name__ == "__main__":
    main()
