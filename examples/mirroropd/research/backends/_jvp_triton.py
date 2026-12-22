# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional CUDA Triton kernels for Qwen3 analytical JVP (`qwen3_jvp.py`).

This private module is lazily imported by `qwen3_jvp.py` ONLY on CUDA FP32
tensors. Importing it on CPU-only machines (including `CUDA_VISIBLE_DEVICES=""`)
or environments without `triton` never initializes CUDA and never raises.

Design invariants:
  - IEEE FP32 accuracy (`enable_fp_fusion=False`, FP64 reductions/epilogues)
    meeting the §4.2 tolerance contract (`<= 1e-5` vs FP64 reference).
  - Exact `K=0` vs `K>0` bit-for-bit primal `torch.equal`: every primal kernel
    takes `K` as a runtime integer (`range(0)` executes 0 iterations in the
    identical compiled binary) or is completely independent of `K`.
  - Zero hidden KV-slice clones/allocations in `tiled_causal_attention_jvp`:
    fixed tile scratch buffers are preallocated once per call, `dQ @ K^T` and
    `W @ V` execute as single `Hkv`-outer 3D `bmm`s, `Q @ dK^T` and `P @ dV`
    accumulate in-place via BLAS-compatible strided `baddbmm_`, and all
    softmax/epilogue/scatter ops run in fused 1-launch Triton kernels.
  - All pointer offsets use 64-bit integer arithmetic (`tl.int64`) to prevent
    overflow on long sequences (`S >= 16,856`) or large `K`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

try:
    import torch as _torch
    import triton as _triton
    import triton.language as _tl
    from triton.language.extra.cuda import libdevice as _libdevice

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/minimal environments without triton
    _torch = None  # type: ignore[assignment]
    _triton = None  # type: ignore[assignment]
    _tl = None  # type: ignore[assignment]
    _libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def is_triton_available() -> bool:
    """Return True if both `torch` and `triton` are importable (zero CUDA init)."""
    return _TRITON_AVAILABLE


if _TRITON_AVAILABLE:
    triton = _triton
    tl = _tl
    libdevice = _libdevice

    # -----------------------------------------------------------------------
    # 1. Backbone Elementwise JVP Kernels (`[S, K, D]` layout)
    # -----------------------------------------------------------------------

    @triton.jit
    def _rmsnorm_jvp_kernel(
        X,
        DX,
        W,
        DW,
        Y,
        DY,
        K,
        D,
        eps_f64,
        BLOCK_D: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D
        d64 = tl.cast(D, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        d_f64 = tl.cast(D, tl.float64)

        x_base = s_i * d64
        x_f32 = tl.load(X + x_base + d_off, mask=mask, other=0.0)
        w_f32 = tl.load(W + d_off, mask=mask, other=0.0)
        x64 = x_f32.to(tl.float64)
        w64 = w_f32.to(tl.float64)

        eps64 = tl.cast(eps_f64, tl.float64)
        var = tl.sum(x64 * x64, axis=0) / d_f64
        inv_rms = libdevice.rsqrt(var + eps64)
        x_norm = x64 * inv_rms
        tl.store(Y + x_base + d_off, (w64 * x_norm).to(tl.float32), mask=mask)

        inv_rms3 = inv_rms * inv_rms * inv_rms
        dx_row_base = s_i * k64_total * d64
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dx_off = dx_row_base + ki64 * d64 + d_off
            dx64 = tl.load(DX + dx_off, mask=mask, other=0.0).to(tl.float64)
            dw64 = tl.load(DW + ki64 * d64 + d_off, mask=mask, other=0.0).to(tl.float64)
            dot_mean = tl.sum(x64 * dx64, axis=0) / d_f64
            d_inv_rms = -inv_rms3 * dot_mean
            dy_val = dw64 * x_norm + w64 * (dx64 * inv_rms + x64 * d_inv_rms)
            tl.store(DY + dx_off, dy_val.to(tl.float32), mask=mask)

    @triton.jit
    def _rmsnorm_jvp_large_d_kernel(
        X,
        DX,
        W,
        DW,
        Y,
        DY,
        K,
        D,
        eps_f64,
        BLOCK_D: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        d64 = tl.cast(D, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        d_f64 = tl.cast(D, tl.float64)
        x_base = s_i * d64

        sum_x2 = tl.cast(0.0, tl.float64)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            x64 = tl.load(X + x_base + d_off, mask=mask, other=0.0).to(tl.float64)
            sum_x2 += tl.sum(x64 * x64, axis=0)

        eps64 = tl.cast(eps_f64, tl.float64)
        inv_rms = libdevice.rsqrt(sum_x2 / d_f64 + eps64)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            x64 = tl.load(X + x_base + d_off, mask=mask, other=0.0).to(tl.float64)
            w64 = tl.load(W + d_off, mask=mask, other=0.0).to(tl.float64)
            tl.store(Y + x_base + d_off, (w64 * (x64 * inv_rms)).to(tl.float32), mask=mask)

        inv_rms3 = inv_rms * inv_rms * inv_rms
        dx_row_base = s_i * k64_total * d64
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dot_sum = tl.cast(0.0, tl.float64)
            for d0 in range(0, D, BLOCK_D):
                d_off = d0 + tl.arange(0, BLOCK_D)
                mask = d_off < D
                x64 = tl.load(X + x_base + d_off, mask=mask, other=0.0).to(tl.float64)
                dx64 = tl.load(DX + dx_row_base + ki64 * d64 + d_off, mask=mask, other=0.0).to(tl.float64)
                dot_sum += tl.sum(x64 * dx64, axis=0)
            d_inv_rms = -inv_rms3 * (dot_sum / d_f64)
            for d0 in range(0, D, BLOCK_D):
                d_off = d0 + tl.arange(0, BLOCK_D)
                mask = d_off < D
                x64 = tl.load(X + x_base + d_off, mask=mask, other=0.0).to(tl.float64)
                w64 = tl.load(W + d_off, mask=mask, other=0.0).to(tl.float64)
                dx_off = dx_row_base + ki64 * d64 + d_off
                dx64 = tl.load(DX + dx_off, mask=mask, other=0.0).to(tl.float64)
                dw64 = tl.load(DW + ki64 * d64 + d_off, mask=mask, other=0.0).to(tl.float64)
                dy_val = dw64 * (x64 * inv_rms) + w64 * (dx64 * inv_rms + x64 * d_inv_rms)
                tl.store(DY + dx_off, dy_val.to(tl.float32), mask=mask)

    @triton.jit
    def _rmsnorm_rope_jvp_permute_kernel(
        X,
        DX,
        W,
        DW,
        COS,
        SIN,
        Y,
        DY,
        S,
        H,
        K,
        D,
        sx_s,
        sx_h,
        sdx_s,
        sdx_k,
        sdx_h,
        sc_s,
        ss_s,
        eps_f64,
        BLOCK_HALF: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        h_i = tl.program_id(1).to(tl.int64)
        half_d = D // 2
        i = tl.arange(0, BLOCK_HALF)
        mask = i < half_d

        s64 = tl.cast(S, tl.int64)
        h64 = tl.cast(H, tl.int64)
        d64 = tl.cast(D, tl.int64)
        half64 = tl.cast(half_d, tl.int64)
        d_f64 = tl.cast(D, tl.float64)

        x_base = s_i * sx_s + h_i * sx_h
        x_lo = tl.load(X + x_base + i, mask=mask, other=0.0).to(tl.float64)
        x_hi = tl.load(X + x_base + half64 + i, mask=mask, other=0.0).to(tl.float64)
        w_lo = tl.load(W + i, mask=mask, other=0.0).to(tl.float64)
        w_hi = tl.load(W + half64 + i, mask=mask, other=0.0).to(tl.float64)

        cos_base = s_i * sc_s
        sin_base = s_i * ss_s
        cos_lo = tl.load(COS + cos_base + i, mask=mask, other=0.0).to(tl.float64)
        cos_hi = tl.load(COS + cos_base + half64 + i, mask=mask, other=0.0).to(tl.float64)
        sin_lo = tl.load(SIN + sin_base + i, mask=mask, other=0.0).to(tl.float64)
        sin_hi = tl.load(SIN + sin_base + half64 + i, mask=mask, other=0.0).to(tl.float64)

        eps64 = tl.cast(eps_f64, tl.float64)
        var = (tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)) / d_f64
        inv_rms = libdevice.rsqrt(var + eps64)
        xn_lo = x_lo * inv_rms
        xn_hi = x_hi * inv_rms
        yn_lo = w_lo * xn_lo
        yn_hi = w_hi * xn_hi

        y_lo = yn_lo * cos_lo - yn_hi * sin_lo
        y_hi = yn_hi * cos_hi + yn_lo * sin_hi
        y_base = (h_i * s64 + s_i) * d64
        tl.store(Y + y_base + i, y_lo.to(tl.float32), mask=mask)
        tl.store(Y + y_base + half64 + i, y_hi.to(tl.float32), mask=mask)

        inv_rms3 = inv_rms * inv_rms * inv_rms
        dx_base = s_i * sdx_s + h_i * sdx_h
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dx_k_base = dx_base + ki64 * sdx_k
            dx_lo = tl.load(DX + dx_k_base + i, mask=mask, other=0.0).to(tl.float64)
            dx_hi = tl.load(DX + dx_k_base + half64 + i, mask=mask, other=0.0).to(tl.float64)
            dw_base = ki64 * d64
            dw_lo = tl.load(DW + dw_base + i, mask=mask, other=0.0).to(tl.float64)
            dw_hi = tl.load(DW + dw_base + half64 + i, mask=mask, other=0.0).to(tl.float64)

            dot_mean = (tl.sum(x_lo * dx_lo, axis=0) + tl.sum(x_hi * dx_hi, axis=0)) / d_f64
            d_inv_rms = -inv_rms3 * dot_mean
            dyn_lo = dw_lo * xn_lo + w_lo * (dx_lo * inv_rms + x_lo * d_inv_rms)
            dyn_hi = dw_hi * xn_hi + w_hi * (dx_hi * inv_rms + x_hi * d_inv_rms)

            dy_lo = dyn_lo * cos_lo - dyn_hi * sin_lo
            dy_hi = dyn_hi * cos_hi + dyn_lo * sin_hi
            dy_base = ((ki64 * h64 + h_i) * s64 + s_i) * d64
            tl.store(DY + dy_base + i, dy_lo.to(tl.float32), mask=mask)
            tl.store(DY + dy_base + half64 + i, dy_hi.to(tl.float32), mask=mask)

    @triton.jit
    def _permute_v_jvp_kernel(
        V,
        DV,
        VH,
        DVH,
        S,
        H,
        K,
        D,
        sv_s,
        sv_h,
        sdv_s,
        sdv_k,
        sdv_h,
        BLOCK_D: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        h_i = tl.program_id(1).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D

        s64 = tl.cast(S, tl.int64)
        h64 = tl.cast(H, tl.int64)
        d64 = tl.cast(D, tl.int64)

        v_val = tl.load(V + s_i * sv_s + h_i * sv_h + d_off, mask=mask, other=0.0)
        tl.store(VH + (h_i * s64 + s_i) * d64 + d_off, v_val, mask=mask)

        dv_base = s_i * sdv_s + h_i * sdv_h
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dv_val = tl.load(DV + dv_base + ki64 * sdv_k + d_off, mask=mask, other=0.0)
            tl.store(DVH + ((ki64 * h64 + h_i) * s64 + s_i) * d64 + d_off, dv_val, mask=mask)

    @triton.jit
    def _swiglu_jvp_kernel(
        GU,
        DGU,
        MID,
        DMID,
        K,
        INTER,
        BLOCK_I: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = col < INTER

        i64 = tl.cast(INTER, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        gu_base = s_i * (2 * i64)

        gt64 = tl.load(GU + gu_base + col, mask=mask, other=0.0).to(tl.float64)
        up64 = tl.load(GU + gu_base + i64 + col, mask=mask, other=0.0).to(tl.float64)

        pos = gt64 >= 0.0
        exp_val = libdevice.exp(tl.where(pos, -gt64, gt64))
        sig = tl.where(pos, 1.0 / (1.0 + exp_val), exp_val / (1.0 + exp_val))
        silu_g = gt64 * sig
        tl.store(MID + s_i * i64 + col, (silu_g * up64).to(tl.float32), mask=mask)

        a = (sig * (1.0 + gt64 * (1.0 - sig))) * up64
        dgu_row_base = s_i * k64_total * (2 * i64)
        dmid_row_base = s_i * k64_total * i64
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dgu_k_base = dgu_row_base + ki64 * (2 * i64)
            dgt64 = tl.load(DGU + dgu_k_base + col, mask=mask, other=0.0).to(tl.float64)
            dup64 = tl.load(DGU + dgu_k_base + i64 + col, mask=mask, other=0.0).to(tl.float64)
            dmid_val = (a * dgt64 + silu_g * dup64).to(tl.float32)
            tl.store(DMID + dmid_row_base + ki64 * i64 + col, dmid_val, mask=mask)

    # -----------------------------------------------------------------------
    # 2. Tiled Causal GQA Attention JVP Kernels (Zero KV Copy)
    # -----------------------------------------------------------------------

    @triton.jit
    def _pack_q_dq_tile_kernel(
        Q,
        DQ,
        Q_PACK,
        DQ_PACK,
        S,
        Hkv,
        G,
        K,
        q0,
        bq,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        m = G * bq
        h_i = row // m
        gm_i = row % m
        g_i = gm_i // bq
        b_i = gm_i % bq

        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D

        s64 = tl.cast(S, tl.int64)
        hkv64 = tl.cast(Hkv, tl.int64)
        g64 = tl.cast(G, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        m64 = tl.cast(m, tl.int64)
        d64 = tl.cast(D, tl.int64)
        h_64 = tl.cast(h_i, tl.int64)
        g_64 = tl.cast(g_i, tl.int64)
        gm_64 = tl.cast(gm_i, tl.int64)
        q_pos = tl.cast(q0 + b_i, tl.int64)

        hq_idx = h_64 * g64 + g_64
        hq_total = hkv64 * g64
        q_val = tl.load(Q + (hq_idx * s64 + q_pos) * d64 + d_off, mask=mask, other=0.0)
        tl.store(Q_PACK + (h_64 * m64 + gm_64) * d64 + d_off, q_val, mask=mask)

        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dq_src = ((ki64 * hq_total + hq_idx) * s64 + q_pos) * d64 + d_off
            dq_dst = ((h_64 * k64_total + ki64) * m64 + gm_64) * d64 + d_off
            dq_val = tl.load(DQ + dq_src, mask=mask, other=0.0)
            tl.store(DQ_PACK + dq_dst, dq_val, mask=mask)

    @triton.jit
    def _causal_scale_softmax_kernel(
        SCORES,
        q0,
        bq,
        q1,
        scale_f64,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        b_i = row % bq
        n_valid = q0 + b_i + 1
        row_base = tl.cast(row, tl.int64) * tl.cast(q1, tl.int64)

        scale32 = tl.cast(scale_f64, tl.float32)
        m_val = tl.cast(-float("inf"), tl.float32)
        l_val = tl.cast(0.0, tl.float64)
        for j0 in range(0, n_valid, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            valid = j < n_valid
            s = tl.load(SCORES + row_base + j, mask=valid, other=0.0) * scale32
            s_masked = tl.where(valid, s, -float("inf"))
            m_tile = tl.max(s_masked, axis=0)
            m_new = tl.maximum(m_val, m_tile)
            alpha = tl.where(
                m_val == -float("inf"), 0.0, tl.exp(tl.where(m_val == -float("inf"), 0.0, m_val - m_new))
            ).to(tl.float64)
            p_tile = tl.where(valid, tl.exp(tl.where(valid, s - m_new, 0.0)), 0.0)
            l_val = l_val * alpha + tl.sum(p_tile, axis=0).to(tl.float64)
            m_val = m_new

        inv_l = tl.cast(1.0 / l_val, tl.float32)
        for j0 in range(0, q1, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            in_bounds = j < q1
            valid = j < n_valid
            s = tl.load(SCORES + row_base + j, mask=valid, other=0.0) * scale32
            p = tl.where(valid, tl.exp(tl.where(valid, s - m_val, 0.0)) * inv_l, 0.0)
            tl.store(SCORES + row_base + j, p, mask=in_bounds)

    @triton.jit
    def _attn_jvp_epilogue_kernel(
        DS,
        PROBS,
        ROW_DOT,
        q0,
        bq,
        q1,
        K,
        M,
        scale_f64,
        BLOCK_N: tl.constexpr,
    ):
        # Grid = (K, Hkv * M): x-major launch schedules all K directions for the
        # same (h, m) row concurrently so `PROBS[h, m, :]` stays hot in L2 cache.
        k_i = tl.program_id(0)
        hm_i = tl.program_id(1)
        h_i = hm_i // M
        m_i = hm_i % M
        b_i = m_i % bq
        n_valid = q0 + b_i + 1

        q1_64 = tl.cast(q1, tl.int64)
        m_64 = tl.cast(M, tl.int64)
        k_64 = tl.cast(K, tl.int64)
        h_64 = tl.cast(h_i, tl.int64)
        ki_64 = tl.cast(k_i, tl.int64)
        mi_64 = tl.cast(m_i, tl.int64)

        ds_base = ((h_64 * k_64 + ki_64) * m_64 + mi_64) * q1_64
        p_base = (h_64 * m_64 + mi_64) * q1_64

        scale32 = tl.cast(scale_f64, tl.float32)
        acc = tl.cast(0.0, tl.float64)
        for j0 in range(0, q1, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            in_bounds = j < q1
            valid = j < n_valid
            p = tl.load(PROBS + p_base + j, mask=valid, other=0.0)
            ds_val = tl.load(DS + ds_base + j, mask=valid, other=0.0)
            w_f32 = tl.where(valid, p * (ds_val * scale32), 0.0)
            tl.store(DS + ds_base + j, w_f32, mask=in_bounds)
            acc += tl.sum(w_f32, axis=0).to(tl.float64)

        rd_idx = (h_64 * k_64 + ki_64) * m_64 + mi_64
        tl.store(ROW_DOT + rd_idx, acc)

    @triton.jit
    def _attn_jvp_finalize_scatter_kernel(
        O_PACK,
        DO_PACK,
        ROW_DOT,
        OUT,
        DOUT,
        S,
        Hkv,
        G,
        K,
        q0,
        bq,
        D,
        DOUT_SKH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        m = G * bq
        h_i = row // m
        gm_i = row % m
        g_i = gm_i // bq
        b_i = gm_i % bq

        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D

        s64 = tl.cast(S, tl.int64)
        hkv64 = tl.cast(Hkv, tl.int64)
        g64 = tl.cast(G, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        m64 = tl.cast(m, tl.int64)
        d64 = tl.cast(D, tl.int64)
        h_64 = tl.cast(h_i, tl.int64)
        g_64 = tl.cast(g_i, tl.int64)
        gm_64 = tl.cast(gm_i, tl.int64)
        q_pos = tl.cast(q0 + b_i, tl.int64)

        hq_total = hkv64 * g64
        hq_idx = h_64 * g64 + g_64
        o_stride_s = hq_total * d64

        o_vec = tl.load(O_PACK + (h_64 * m64 + gm_64) * d64 + d_off, mask=mask, other=0.0)
        tl.store(OUT + q_pos * o_stride_s + hq_idx * d64 + d_off, o_vec, mask=mask)

        o_f64 = o_vec.to(tl.float64)
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            hm_k_idx = (h_64 * k64_total + ki64) * m64 + gm_64
            do_f64 = tl.load(DO_PACK + hm_k_idx * d64 + d_off, mask=mask, other=0.0).to(tl.float64)
            rd_f64 = tl.load(ROW_DOT + hm_k_idx)
            res = (do_f64 - rd_f64 * o_f64).to(tl.float32)
            if DOUT_SKH:
                dst = (q_pos * k64_total + ki64) * o_stride_s + hq_idx * d64 + d_off
            else:
                dst = (ki64 * s64 + q_pos) * o_stride_s + hq_idx * d64 + d_off
            tl.store(DOUT + dst, res, mask=mask)


# ---------------------------------------------------------------------------
# Public Python Launch Wrappers
# ---------------------------------------------------------------------------


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; cannot launch `_jvp_triton` kernels")


def triton_rmsnorm_jvp(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA FP32 RMSNorm + JVP on `x [S, D]` and `dx [S, K, D]`."""
    _require_triton()
    assert _torch is not None
    if not (x.is_cuda and x.dtype == _torch.float32 and x.ndim == 2):
        raise ValueError(f"triton_rmsnorm_jvp requires 2D CUDA FP32 x, got {tuple(x.shape)} {x.dtype} {x.device}")
    seq_len, dim = int(x.shape[0]), int(x.shape[1])
    n_dirs = int(dx.shape[1]) if dx.ndim == 3 else 0
    if tuple(dx.shape) != (seq_len, n_dirs, dim):
        raise ValueError(f"Expected dx shape {(seq_len, n_dirs, dim)}, got {tuple(dx.shape)}")
    x_c = x.contiguous()
    w_c = w.contiguous()
    y = _torch.empty_like(x_c)
    if n_dirs > 0:
        assert dw is not None
        dx_c = dx.contiguous()
        dw_c = dw.contiguous()
        dy = _torch.empty_like(dx_c)
    else:
        dx_c = x_c
        dw_c = w_c
        dy = _torch.empty((seq_len, 0, dim), dtype=x_c.dtype, device=x_c.device)

    dy_ptr = dy if n_dirs > 0 else y
    if dim <= 4096:
        block_d = triton.next_power_of_2(max(1, dim))
        num_warps = 8 if block_d >= 1024 else (4 if block_d >= 256 else 2)
        _rmsnorm_jvp_kernel[(seq_len,)](
            x_c,
            dx_c,
            w_c,
            dw_c,
            y,
            dy_ptr,
            n_dirs,
            dim,
            float(eps),
            BLOCK_D=block_d,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    else:
        _rmsnorm_jvp_large_d_kernel[(seq_len,)](
            x_c,
            dx_c,
            w_c,
            dw_c,
            y,
            dy_ptr,
            n_dirs,
            dim,
            float(eps),
            BLOCK_D=1024,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return y, dy


def triton_rmsnorm_rope_jvp_permute(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA FP32 Q/K RMSNorm + RoPE + permute directly from strided QKV views.

    Args:
        x: `[S, H, D]` (arbitrary `stride(0), stride(1)`, contiguous last dim).
        dx: `[S, K, H, D]` (`K >= 0`, arbitrary `stride(0..2)`, contiguous last dim).
        w: `[D]`, `dw`: `[K, D]` (or `None` when `K == 0`).
        cos, sin: `[S, D]`.

    Returns:
        `(y [H, S, D], dy [K, H, S, D])` contiguous CUDA FP32 tensors.
    """
    _require_triton()
    assert _torch is not None
    if not (x.is_cuda and x.dtype == _torch.float32 and x.ndim == 3):
        raise ValueError(f"Expected 3D CUDA FP32 x, got {tuple(x.shape)} {x.dtype}")
    seq_len, n_heads, head_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if head_dim % 2 != 0 or head_dim > 1024:
        raise ValueError(f"triton_rmsnorm_rope_jvp_permute requires even head_dim <= 1024, got {head_dim}")
    n_dirs = int(dx.shape[1]) if dx.ndim == 4 else 0
    if tuple(dx.shape) != (seq_len, n_dirs, n_heads, head_dim):
        raise ValueError(f"Expected dx shape {(seq_len, n_dirs, n_heads, head_dim)}, got {tuple(dx.shape)}")
    if x.stride(2) != 1:
        x = x.contiguous()
    w_c = w.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()

    y = _torch.empty((n_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
    if n_dirs > 0:
        assert dw is not None
        if dx.stride(3) != 1:
            dx = dx.contiguous()
        dw_c = dw.contiguous()
        dy = _torch.empty((n_dirs, n_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        dx_ptr, dy_ptr, dw_ptr = dx, dy, dw_c
        sdx_s, sdx_k, sdx_h = int(dx.stride(0)), int(dx.stride(1)), int(dx.stride(2))
    else:
        dy = _torch.empty((0, n_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        dx_ptr, dy_ptr, dw_ptr = x, y, w_c
        sdx_s = sdx_k = sdx_h = 0

    block_half = triton.next_power_of_2(max(1, head_dim // 2))
    num_warps = 4 if block_half >= 128 else 2
    _rmsnorm_rope_jvp_permute_kernel[(seq_len, n_heads)](
        x,
        dx_ptr,
        w_c,
        dw_ptr,
        cos_c,
        sin_c,
        y,
        dy_ptr,
        seq_len,
        n_heads,
        n_dirs,
        head_dim,
        int(x.stride(0)),
        int(x.stride(1)),
        sdx_s,
        sdx_k,
        sdx_h,
        int(cos_c.stride(0)),
        int(sin_c.stride(0)),
        float(eps),
        BLOCK_HALF=block_half,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return y, dy


def triton_permute_v_jvp(v: torch.Tensor, dv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused permute from strided `v [S, Hkv, D]` & `dv [S, K, Hkv, D]` to `[Hkv, S, D]` & `[K, Hkv, S, D]`."""
    _require_triton()
    assert _torch is not None
    if not (v.is_cuda and v.dtype == _torch.float32 and v.ndim == 3):
        raise ValueError(f"Expected 3D CUDA FP32 v, got {tuple(v.shape)} {v.dtype}")
    seq_len, hkv, head_dim = int(v.shape[0]), int(v.shape[1]), int(v.shape[2])
    if head_dim > 1024:
        raise ValueError(f"triton_permute_v_jvp requires head_dim <= 1024, got {head_dim}")
    n_dirs = int(dv.shape[1]) if dv.ndim == 4 else 0
    if tuple(dv.shape) != (seq_len, n_dirs, hkv, head_dim):
        raise ValueError(f"Expected dv shape {(seq_len, n_dirs, hkv, head_dim)}, got {tuple(dv.shape)}")
    if v.stride(2) != 1:
        v = v.contiguous()
    vh = _torch.empty((hkv, seq_len, head_dim), dtype=v.dtype, device=v.device)
    if n_dirs > 0:
        if dv.stride(3) != 1:
            dv = dv.contiguous()
        dvh = _torch.empty((n_dirs, hkv, seq_len, head_dim), dtype=v.dtype, device=v.device)
        dv_ptr, dvh_ptr = dv, dvh
        sdv_s, sdv_k, sdv_h = int(dv.stride(0)), int(dv.stride(1)), int(dv.stride(2))
    else:
        dvh = _torch.empty((0, hkv, seq_len, head_dim), dtype=v.dtype, device=v.device)
        dv_ptr, dvh_ptr = v, vh
        sdv_s = sdv_k = sdv_h = 0

    block_d = triton.next_power_of_2(max(1, head_dim))
    num_warps = 4 if block_d >= 256 else 2
    _permute_v_jvp_kernel[(seq_len, hkv)](
        v,
        dv_ptr,
        vh,
        dvh_ptr,
        seq_len,
        hkv,
        n_dirs,
        head_dim,
        int(v.stride(0)),
        int(v.stride(1)),
        sdv_s,
        sdv_k,
        sdv_h,
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return vh, dvh


def triton_swiglu_jvp(gu: torch.Tensor, dgu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA FP32 SwiGLU + JVP directly on merged `gu [S, 2*I]` & `dgu [S, K, 2*I]`."""
    _require_triton()
    assert _torch is not None
    if not (gu.is_cuda and gu.dtype == _torch.float32 and gu.ndim == 2 and gu.shape[1] % 2 == 0):
        raise ValueError(f"Expected 2D CUDA FP32 gu [S, 2*I], got {tuple(gu.shape)} {gu.dtype}")
    seq_len, two_i = int(gu.shape[0]), int(gu.shape[1])
    inter = two_i // 2
    n_dirs = int(dgu.shape[1]) if dgu.ndim == 3 else 0
    if tuple(dgu.shape) != (seq_len, n_dirs, two_i):
        raise ValueError(f"Expected dgu shape {(seq_len, n_dirs, two_i)}, got {tuple(dgu.shape)}")
    gu_c = gu.contiguous()
    mid = _torch.empty((seq_len, inter), dtype=gu_c.dtype, device=gu_c.device)
    if n_dirs > 0:
        dgu_c = dgu.contiguous()
        dmid = _torch.empty((seq_len, n_dirs, inter), dtype=gu_c.dtype, device=gu_c.device)
        dgu_ptr, dmid_ptr = dgu_c, dmid
    else:
        dmid = _torch.empty((seq_len, 0, inter), dtype=gu_c.dtype, device=gu_c.device)
        dgu_ptr, dmid_ptr = gu_c, mid

    block_i = 1024
    grid = (seq_len, triton.cdiv(inter, block_i))
    _swiglu_jvp_kernel[grid](
        gu_c,
        dgu_ptr,
        mid,
        dmid_ptr,
        n_dirs,
        inter,
        BLOCK_I=block_i,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return mid, dmid


def triton_causal_scale_softmax_(
    scores: torch.Tensor,
    *,
    q0: int,
    bq: int,
    scaling: float,
) -> torch.Tensor:
    """In-place causal scale + FP64 online softmax on `scores [Hkv, G * bq, q1]`."""
    _require_triton()
    assert _torch is not None
    if not (scores.is_cuda and scores.dtype == _torch.float32 and scores.is_contiguous()):
        raise ValueError("triton_causal_scale_softmax_ requires contiguous CUDA FP32 scores")
    q1 = int(scores.shape[-1])
    n_rows = int(scores.numel() // q1)
    _causal_scale_softmax_kernel[(n_rows,)](
        scores,
        int(q0),
        int(bq),
        q1,
        float(scaling),
        BLOCK_N=1024,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return scores


def triton_attention_jvp_epilogue_(
    ds: torch.Tensor,
    probs: torch.Tensor,
    row_dot: torch.Tensor,
    *,
    q0: int,
    bq: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place fused causal `w = probs * (ds * scaling)` + FP64 row sum `row_dot`.

    Args:
        ds: `[Hkv, K, M, q1]` contiguous CUDA FP32 (`M = G * bq`); overwritten in-place with `w`.
        probs: `[Hkv, M, q1]` contiguous CUDA FP32.
        row_dot: `[Hkv, K, M]` contiguous CUDA FP64; receives row sums `sum_j w_j`.
        q0: First global query index in this tile.
        bq: Number of queries in this tile (`1 <= bq <= block_size`).
        scaling: Attention logit scale (`1 / sqrt(D)`).
    """
    _require_triton()
    assert _torch is not None
    if not (ds.is_cuda and ds.dtype == _torch.float32 and ds.is_contiguous() and ds.ndim == 4):
        raise ValueError(f"Expected contiguous 4D CUDA FP32 ds, got {tuple(ds.shape)} {ds.dtype}")
    hkv, n_dirs, m_dim, q1 = int(ds.shape[0]), int(ds.shape[1]), int(ds.shape[2]), int(ds.shape[3])
    if tuple(probs.shape) != (hkv, m_dim, q1) or not probs.is_contiguous():
        raise ValueError(f"Expected contiguous probs {(hkv, m_dim, q1)}, got {tuple(probs.shape)}")
    if tuple(row_dot.shape) != (hkv, n_dirs, m_dim) or row_dot.dtype != _torch.float64 or not row_dot.is_contiguous():
        raise ValueError(f"Expected contiguous FP64 row_dot {(hkv, n_dirs, m_dim)}, got {tuple(row_dot.shape)}")

    _attn_jvp_epilogue_kernel[(n_dirs, hkv * m_dim)](
        ds,
        probs,
        row_dot,
        int(q0),
        int(bq),
        q1,
        n_dirs,
        m_dim,
        float(scaling),
        BLOCK_N=1024,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return ds, row_dot


def _is_blas_row_major_3d(t: torch.Tensor) -> bool:
    if t.ndim != 3:
        return False
    rows, cols = int(t.shape[1]), int(t.shape[2])
    s0, s1, s2 = int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
    return s2 == 1 and s1 >= max(1, cols) and s0 >= s1 * rows


def tiled_causal_attention_jvp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    scaling: float,
    block_size: int = 256,
    dout_layout: str = "ksh",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy `Hkv`-outer 3D `bmm` + fused Triton causal GQA attention JVP.

    Supports both `K = 0` (primal-only, zero tangent scratch/compute) and `K >= 1`
    with bit-for-bit identical primal `out`.

    Args:
        q: `[Hq, S, D]` CUDA FP32 query states (post-RoPE).
        k: `[Hkv, S, D]` CUDA FP32 key states (post-RoPE).
        v: `[Hkv, S, D]` CUDA FP32 value states.
        dq: `[K, Hq, S, D]` CUDA FP32 query tangents (`K >= 0`).
        dk: `[K, Hkv, S, D]` CUDA FP32 key tangents.
        dv: `[K, Hkv, S, D]` CUDA FP32 value tangents.
        scaling: Attention logit scale (`1 / sqrt(D)`).
        block_size: Query tile size (default `256`; supports `512` cleanly).
        dout_layout: `"ksh"` returns `[K, S, Hq * D]` (public default);
            `"skh"` returns `[S, K, Hq * D]` (backbone zero-transpose path).
    """
    _require_triton()
    assert _torch is not None
    if dout_layout not in ("ksh", "skh"):
        raise ValueError(f"dout_layout must be 'ksh' or 'skh', got {dout_layout!r}")
    if not (q.is_cuda and q.dtype == _torch.float32):
        raise ValueError(f"Triton tiled_causal_attention_jvp requires CUDA FP32, got {q.device} {q.dtype}")

    hq, seq_len, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[0])
    n_dirs = int(dq.shape[0])
    if head_dim > 1024:
        raise ValueError(f"Triton tiled_causal_attention_jvp requires head_dim <= 1024, got {head_dim}")
    g = hq // hkv
    scale_f = float(scaling)

    # Ensure contiguous / BLAS-compatible layouts ONCE outside the tile loop.
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if _is_blas_row_major_3d(k) else k.contiguous()
    v_c = v if _is_blas_row_major_3d(v) else v.contiguous()
    if n_dirs > 0:
        dq_c = dq if dq.is_contiguous() else dq.contiguous()
        dk_c = dk if dk.is_contiguous() else dk.contiguous()
        dv_c = dv if dv.is_contiguous() else dv.contiguous()
    else:
        dq_c = q_c
        dk_c = k_c
        dv_c = v_c

    out = _torch.empty((seq_len, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
    if dout_layout == "skh":
        dout = _torch.empty((seq_len, n_dirs, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
    else:
        dout = _torch.empty((n_dirs, seq_len, hq * head_dim), dtype=q_c.dtype, device=q_c.device)

    # Preallocate fixed tile scratch buffers ONCE per attention call (zero loop churn).
    b_max = min(block_size, seq_len)
    m_max = g * b_max
    q_pack_buf = _torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
    scores_buf = _torch.empty((hkv * m_max * seq_len,), dtype=q_c.dtype, device=q_c.device)
    o_pack_buf = _torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)

    if n_dirs > 0:
        dq_pack_buf = _torch.empty((hkv * n_dirs * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
        ds_buf = _torch.empty((hkv * n_dirs * m_max * seq_len,), dtype=q_c.dtype, device=q_c.device)
        row_dot_buf = _torch.empty((hkv * n_dirs * m_max,), dtype=_torch.float64, device=q_c.device)
        do_pack_buf = _torch.empty((hkv * n_dirs * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
    else:
        dq_pack_buf = q_pack_buf
        ds_buf = scores_buf
        row_dot_buf = _torch.empty((1,), dtype=_torch.float64, device=q_c.device)
        do_pack_buf = o_pack_buf

    block_d = triton.next_power_of_2(max(1, head_dim))
    warps_d = 4 if block_d >= 256 else 2
    dout_skh = dout_layout == "skh"
    dout_ptr = dout if n_dirs > 0 else out

    for q0 in range(0, seq_len, block_size):
        q1 = min(seq_len, q0 + block_size)
        bq = q1 - q0
        m_dim = g * bq

        q_pack = q_pack_buf[: hkv * m_dim * head_dim].view(hkv, m_dim, head_dim)
        dq_pack_ptr = dq_pack_buf[: hkv * n_dirs * m_dim * head_dim] if n_dirs > 0 else q_pack_buf
        _pack_q_dq_tile_kernel[(hkv * m_dim,)](
            q_c,
            dq_c,
            q_pack,
            dq_pack_ptr,
            seq_len,
            hkv,
            g,
            n_dirs,
            q0,
            bq,
            head_dim,
            BLOCK_D=block_d,
            num_warps=warps_d,
            enable_fp_fusion=False,
        )

        # Zero-copy KV views: BLAS column-major k_t [Hkv, D, q1] and row-major v_pref [Hkv, q1, D].
        k_t = k_c[:, :q1, :].transpose(1, 2)
        v_pref = v_c[:, :q1, :]

        # Primal attention (100% identical instructions for K=0 and K>0).
        scores = scores_buf[: hkv * m_dim * q1].view(hkv, m_dim, q1)
        _torch.bmm(q_pack, k_t, out=scores)
        triton_causal_scale_softmax_(scores, q0=q0, bq=bq, scaling=scale_f)
        probs = scores  # in-place softmax output

        o_pack = o_pack_buf[: hkv * m_dim * head_dim].view(hkv, m_dim, head_dim)
        _torch.bmm(probs, v_pref, out=o_pack)

        if n_dirs > 0:
            dq_pack = dq_pack_buf[: hkv * n_dirs * m_dim * head_dim].view(hkv, n_dirs * m_dim, head_dim)
            ds_4d = ds_buf[: hkv * n_dirs * m_dim * q1].view(hkv, n_dirs, m_dim, q1)

            # 1) Single Hkv-outer 3D bmm for dQ @ K^T (ZERO KV copy, 4x larger M-dim).
            _torch.bmm(dq_pack, k_t, out=ds_4d.view(hkv, n_dirs * m_dim, q1))

            # 2) In-place strided baddbmm_ for Q @ dK^T (ZERO s2 buffer, ZERO KV copy).
            for d_idx in range(n_dirs):
                dk_t = dk_c[d_idx, :, :q1, :].transpose(1, 2)
                ds_4d[:, d_idx, :, :].baddbmm_(q_pack, dk_t)

            # 3) Single-pass fused Triton epilogue: causal w = probs * (ds * scale) + FP64 row_dot.
            row_dot = row_dot_buf[: hkv * n_dirs * m_dim].view(hkv, n_dirs, m_dim)
            triton_attention_jvp_epilogue_(ds_4d, probs, row_dot, q0=q0, bq=bq, scaling=scale_f)

            # 4) Single Hkv-outer 3D bmm for W @ V (ZERO V copy, 4x larger M-dim).
            do_4d = do_pack_buf[: hkv * n_dirs * m_dim * head_dim].view(hkv, n_dirs, m_dim, head_dim)
            _torch.bmm(ds_4d.view(hkv, n_dirs * m_dim, q1), v_pref, out=do_4d.view(hkv, n_dirs * m_dim, head_dim))

            # 5) In-place strided baddbmm_ for P @ dV (ZERO probs broadcast, ZERO dV copy).
            for d_idx in range(n_dirs):
                do_4d[:, d_idx, :, :].baddbmm_(probs, dv_c[d_idx, :, :q1, :])

            do_ptr: Any = do_4d
            rd_ptr: Any = row_dot
        else:
            do_ptr = o_pack
            rd_ptr = row_dot_buf

        # 6) Fused finalize (do - row_dot * o in FP64) + direct scatter into out[q0:q1] & dout[q0:q1].
        _attn_jvp_finalize_scatter_kernel[(hkv * m_dim,)](
            o_pack,
            do_ptr,
            rd_ptr,
            out,
            dout_ptr,
            seq_len,
            hkv,
            g,
            n_dirs,
            q0,
            bq,
            head_dim,
            DOUT_SKH=dout_skh,
            BLOCK_D=block_d,
            num_warps=warps_d,
            enable_fp_fusion=False,
        )

    return out, dout


__all__ = [
    "is_triton_available",
    "tiled_causal_attention_jvp",
    "triton_attention_jvp_epilogue_",
    "triton_causal_scale_softmax_",
    "triton_permute_v_jvp",
    "triton_rmsnorm_jvp",
    "triton_rmsnorm_rope_jvp_permute",
    "triton_swiglu_jvp",
]
