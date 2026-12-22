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

from examples.mirroropd.research.backends.params import is_blas_row_major_3d

if TYPE_CHECKING:
    import torch

_MAX_DS_BYTES = 512 * 1024 * 1024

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
        DY_HSKD: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        h_i = tl.program_id(1).to(tl.int64)
        half_d = D // 2
        i = tl.arange(0, BLOCK_HALF)
        mask = i < half_d

        s64 = tl.cast(S, tl.int64)
        h64 = tl.cast(H, tl.int64)
        k64_total = tl.cast(K, tl.int64)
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
            if DY_HSKD:
                dy_base = ((h_i * s64 + s_i) * k64_total + ki64) * d64
            else:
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
        DVH_HSKD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        s_i = tl.program_id(0).to(tl.int64)
        h_i = tl.program_id(1).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D

        s64 = tl.cast(S, tl.int64)
        h64 = tl.cast(H, tl.int64)
        k64_total = tl.cast(K, tl.int64)
        d64 = tl.cast(D, tl.int64)

        v_val = tl.load(V + s_i * sv_s + h_i * sv_h + d_off, mask=mask, other=0.0)
        tl.store(VH + (h_i * s64 + s_i) * d64 + d_off, v_val, mask=mask)

        dv_base = s_i * sdv_s + h_i * sdv_h
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            dv_val = tl.load(DV + dv_base + ki64 * sdv_k + d_off, mask=mask, other=0.0)
            if DVH_HSKD:
                dst = ((h_i * s64 + s_i) * k64_total + ki64) * d64 + d_off
            else:
                dst = ((ki64 * h64 + h_i) * s64 + s_i) * d64 + d_off
            tl.store(DVH + dst, dv_val, mask=mask)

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
            dq_dst = ((h_64 * m64 + gm_64) * k64_total + ki64) * d64 + d_off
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

        scale64 = tl.cast(scale_f64, tl.float64)
        m_val = tl.cast(-float("inf"), tl.float64)
        l_val = tl.cast(0.0, tl.float64)
        for j0 in range(0, n_valid, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            valid = j < n_valid
            s64 = tl.load(SCORES + row_base + j, mask=valid, other=0.0).to(tl.float64) * scale64
            s_masked = tl.where(valid, s64, -float("inf"))
            m_tile = tl.max(s_masked, axis=0)
            m_new = tl.maximum(m_val, m_tile)
            alpha = tl.where(
                m_val == -float("inf"), 0.0, libdevice.exp(tl.where(m_val == -float("inf"), 0.0, m_val - m_new))
            )
            p_tile = tl.where(valid, libdevice.exp(tl.where(valid, s64 - m_new, 0.0)), 0.0)
            l_val = l_val * alpha + tl.sum(p_tile, axis=0)
            m_val = m_new

        inv_l = 1.0 / l_val
        for j0 in range(0, q1, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            in_bounds = j < q1
            valid = j < n_valid
            s64 = tl.load(SCORES + row_base + j, mask=valid, other=0.0).to(tl.float64) * scale64
            p = tl.where(valid, libdevice.exp(tl.where(valid, s64 - m_val, 0.0)) * inv_l, 0.0).to(tl.float32)
            tl.store(SCORES + row_base + j, p, mask=in_bounds)

    @triton.jit
    def _attn_jvp_epilogue_kernel(
        DS,
        DS2,
        PROBS,
        ROW_DOT,
        q0,
        bq,
        j_offset,
        nj,
        probs_stride_row,
        K_TOTAL,
        k_start,
        K_CUR,
        M,
        stride_ds_h,
        stride_ds_k,
        stride_ds_m,
        stride_rd_h,
        stride_rd_k,
        stride_rd_m,
        scale_f64,
        HAS_DS2: tl.constexpr,
        ACCUM_ROW_DOT: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid = (Hkv * M,): reads PROBS[h, m, j0:j1] ONCE into registers for all K_CUR directions.
        hm_i = tl.program_id(0)
        h_i = hm_i // M
        m_i = hm_i % M
        b_i = m_i % bq
        n_valid = q0 + b_i + 1

        h64 = tl.cast(h_i, tl.int64)
        m64 = tl.cast(m_i, tl.int64)
        nj64 = tl.cast(nj, tl.int64)
        kt64 = tl.cast(K_TOTAL, tl.int64)
        p_base = tl.cast(hm_i, tl.int64) * tl.cast(probs_stride_row, tl.int64) + tl.cast(j_offset, tl.int64)
        ds_base = h64 * tl.cast(stride_ds_h, tl.int64) + m64 * tl.cast(stride_ds_m, tl.int64)
        ds2_base = tl.cast(hm_i, tl.int64) * nj64 * kt64

        k_off = tl.arange(0, BLOCK_K)
        k_valid = k_off < K_CUR
        k_abs = tl.cast(k_start, tl.int64) + k_off.to(tl.int64)

        scale64 = tl.cast(scale_f64, tl.float64)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float64)
        for j0 in range(0, nj, BLOCK_N):
            j = j0 + tl.arange(0, BLOCK_N)
            in_bounds = j < nj
            valid = in_bounds & ((j_offset + j) < n_valid)
            p64 = tl.load(PROBS + p_base + j, mask=valid, other=0.0).to(tl.float64)

            j64 = j.to(tl.int64)
            ds_ptrs = DS + ds_base + k_abs[:, None] * tl.cast(stride_ds_k, tl.int64) + j64[None, :]
            load_mask = k_valid[:, None] & valid[None, :]
            store_mask = k_valid[:, None] & in_bounds[None, :]
            ds64 = tl.load(ds_ptrs, mask=load_mask, other=0.0).to(tl.float64)
            if HAS_DS2:
                ds2_ptrs = DS2 + ds2_base + j64[None, :] * kt64 + k_abs[:, None]
                ds64 = ds64 + tl.load(ds2_ptrs, mask=load_mask, other=0.0).to(tl.float64)
            w_f32 = tl.where(load_mask, (p64[None, :] * (ds64 * scale64)).to(tl.float32), 0.0)
            tl.store(ds_ptrs, w_f32, mask=store_mask)
            acc += tl.sum(w_f32.to(tl.float64), axis=1)

        rd_ptrs = (
            ROW_DOT
            + h64 * tl.cast(stride_rd_h, tl.int64)
            + m64 * tl.cast(stride_rd_m, tl.int64)
            + k_abs * tl.cast(stride_rd_k, tl.int64)
        )
        if ACCUM_ROW_DOT:
            prev = tl.load(rd_ptrs, mask=k_valid, other=0.0)
            tl.store(rd_ptrs, prev + acc, mask=k_valid)
        else:
            tl.store(rd_ptrs, acc, mask=k_valid)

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
        hm_base = (h_64 * m64 + gm_64) * k64_total
        for k_i in range(K):
            ki64 = tl.cast(k_i, tl.int64)
            hm_k_idx = hm_base + ki64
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
    seq_len, dim = int(x.shape[0]), int(x.shape[1])
    n_dirs = int(dx.shape[1]) if dx.ndim == 3 else 0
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
    *,
    dy_layout: str = "khsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA FP32 Q/K RMSNorm + RoPE + permute directly from strided QKV views.

    Returns ``(y [H, S, D], dy)`` where ``dy`` is ``[K, H, S, D]`` (``'khsd'``) or
    ``[H, S, K, D]`` (``'hskd'``).
    """
    _require_triton()
    assert _torch is not None
    seq_len, n_heads, head_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n_dirs = int(dx.shape[1]) if dx.ndim == 4 else 0
    if x.stride(2) != 1:
        x = x.contiguous()
    w_c = w.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    dy_hskd = dy_layout == "hskd"

    y = _torch.empty((n_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
    dy_shape = (n_heads, seq_len, n_dirs, head_dim) if dy_hskd else (n_dirs, n_heads, seq_len, head_dim)
    if n_dirs > 0:
        assert dw is not None
        if dx.stride(3) != 1:
            dx = dx.contiguous()
        dw_c = dw.contiguous()
        dy = _torch.empty(dy_shape, dtype=x.dtype, device=x.device)
        dx_ptr, dy_ptr, dw_ptr = dx, dy, dw_c
        sdx_s, sdx_k, sdx_h = int(dx.stride(0)), int(dx.stride(1)), int(dx.stride(2))
    else:
        dy = _torch.empty(dy_shape, dtype=x.dtype, device=x.device)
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
        DY_HSKD=dy_hskd,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return y, dy


def triton_permute_v_jvp(
    v: torch.Tensor,
    dv: torch.Tensor,
    *,
    dvh_layout: str = "khsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused permute from strided ``v [S, Hkv, D]`` & ``dv [S, K, Hkv, D]`` to ``[Hkv, S, D]`` & ``dvh``."""
    _require_triton()
    assert _torch is not None
    seq_len, hkv, head_dim = int(v.shape[0]), int(v.shape[1]), int(v.shape[2])
    n_dirs = int(dv.shape[1]) if dv.ndim == 4 else 0
    if v.stride(2) != 1:
        v = v.contiguous()
    dvh_hskd = dvh_layout == "hskd"
    vh = _torch.empty((hkv, seq_len, head_dim), dtype=v.dtype, device=v.device)
    dvh_shape = (hkv, seq_len, n_dirs, head_dim) if dvh_hskd else (n_dirs, hkv, seq_len, head_dim)
    if n_dirs > 0:
        if dv.stride(3) != 1:
            dv = dv.contiguous()
        dvh = _torch.empty(dvh_shape, dtype=v.dtype, device=v.device)
        dv_ptr, dvh_ptr = dv, dvh
        sdv_s, sdv_k, sdv_h = int(dv.stride(0)), int(dv.stride(1)), int(dv.stride(2))
    else:
        dvh = _torch.empty(dvh_shape, dtype=v.dtype, device=v.device)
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
        DVH_HSKD=dvh_hskd,
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return vh, dvh


def triton_swiglu_jvp(gu: torch.Tensor, dgu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA FP32 SwiGLU + JVP directly on merged `gu [S, 2*I]` & `dgu [S, K, 2*I]`."""
    _require_triton()
    assert _torch is not None
    seq_len, two_i = int(gu.shape[0]), int(gu.shape[1])
    inter = two_i // 2
    n_dirs = int(dgu.shape[1]) if dgu.ndim == 3 else 0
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


def _launch_attn_jvp_epilogue(
    ds: torch.Tensor,
    ds2: torch.Tensor | None,
    probs: torch.Tensor,
    row_dot: torch.Tensor,
    *,
    hkv: int,
    m_dim: int,
    n_dirs: int,
    q0: int,
    bq: int,
    j_offset: int,
    nj: int,
    probs_stride_row: int,
    stride_ds_h: int,
    stride_ds_k: int,
    stride_ds_m: int,
    stride_rd_h: int,
    stride_rd_k: int,
    stride_rd_m: int,
    scaling: float,
    accum_row_dot: bool,
) -> None:
    has_ds2 = ds2 is not None
    ds2_ptr = ds2 if has_ds2 else ds
    for k_start in range(0, n_dirs, 8):
        k_cur = min(8, n_dirs - k_start)
        block_k = triton.next_power_of_2(k_cur)
        block_n = max(128, 1024 // block_k)
        _attn_jvp_epilogue_kernel[(hkv * m_dim,)](
            ds,
            ds2_ptr,
            probs,
            row_dot,
            int(q0),
            int(bq),
            int(j_offset),
            int(nj),
            int(probs_stride_row),
            int(n_dirs),
            int(k_start),
            int(k_cur),
            int(m_dim),
            int(stride_ds_h),
            int(stride_ds_k),
            int(stride_ds_m),
            int(stride_rd_h),
            int(stride_rd_k),
            int(stride_rd_m),
            float(scaling),
            HAS_DS2=has_ds2,
            ACCUM_ROW_DOT=accum_row_dot,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            num_warps=8,
            enable_fp_fusion=False,
        )


def triton_attention_jvp_epilogue_(
    ds: torch.Tensor,
    probs: torch.Tensor,
    row_dot: torch.Tensor,
    *,
    q0: int,
    bq: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place K-fused causal ``w = probs * (ds * scaling)`` + FP64 row sum ``row_dot``."""
    _require_triton()
    assert _torch is not None
    hkv, n_dirs, m_dim, q1 = int(ds.shape[0]), int(ds.shape[1]), int(ds.shape[2]), int(ds.shape[3])
    _launch_attn_jvp_epilogue(
        ds,
        None,
        probs,
        row_dot,
        hkv=hkv,
        m_dim=m_dim,
        n_dirs=n_dirs,
        q0=q0,
        bq=bq,
        j_offset=0,
        nj=q1,
        probs_stride_row=q1,
        stride_ds_h=n_dirs * m_dim * q1,
        stride_ds_k=m_dim * q1,
        stride_ds_m=q1,
        stride_rd_h=n_dirs * m_dim,
        stride_rd_k=m_dim,
        stride_rd_m=1,
        scaling=scaling,
        accum_row_dot=False,
    )
    return ds, row_dot


def _choose_kv_tile(seq_len: int, hkv: int, m_max: int, n_dirs: int, block_size: int) -> int:
    """Strictly bound ``ds1 + ds2`` scratch memory to ``<= _MAX_DS_BYTES`` across large ``K`` and ``block_size``."""
    del block_size
    if n_dirs <= 0:
        return seq_len
    bytes_per_col = 8 * hkv * m_max * n_dirs
    if bytes_per_col * seq_len <= _MAX_DS_BYTES:
        return seq_len
    raw_cols = max(1, _MAX_DS_BYTES // max(1, bytes_per_col))
    aligned = (raw_cols // 256) * 256 if raw_cols >= 256 else raw_cols
    return min(seq_len, max(1, aligned))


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
    dk_layout: str = "khsd",
    dv_layout: str = "khsd",
    max_ds_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy `Hkv`-outer 3D `bmm` + K-fused Triton causal GQA attention JVP.

    Eliminates all Python `for d_idx in range(K)` baddbmm loops by operating on
    `[Hkv, S, K, D]` `dk`/`dv` and `[Hkv, M, K, *]` tiles, sub-tiling KV to keep
    `ds` scratch bounded for large `K` (e.g. `K=6`, `block_size=512`), and keeping
    primal `out` bit-for-bit identical between `K=0` and `K>0`.
    """
    _require_triton()
    assert _torch is not None
    if dout_layout not in ("ksh", "skh"):
        raise ValueError(f"dout_layout must be 'ksh' or 'skh', got {dout_layout!r}")

    hq, seq_len, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[0])
    n_dirs = int(dq.shape[0])
    g = hq // hkv
    scale_f = float(scaling)

    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if is_blas_row_major_3d(k) else k.contiguous()
    v_c = v if is_blas_row_major_3d(v) else v.contiguous()
    if n_dirs > 0:
        dq_c = dq if dq.is_contiguous() else dq.contiguous()
        dk_hskd = (
            (dk if dk.is_contiguous() else dk.contiguous())
            if dk_layout == "hskd"
            else dk.permute(1, 2, 0, 3).contiguous()
        )
        dv_hskd = (
            (dv if dv.is_contiguous() else dv.contiguous())
            if dv_layout == "hskd"
            else dv.permute(1, 2, 0, 3).contiguous()
        )
    else:
        dq_c = q_c
        dk_hskd = k_c
        dv_hskd = v_c

    out = _torch.empty((seq_len, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
    dout_shape = (seq_len, n_dirs, hq * head_dim) if dout_layout == "skh" else (n_dirs, seq_len, hq * head_dim)
    dout = _torch.empty(dout_shape, dtype=q_c.dtype, device=q_c.device)

    b_max = min(block_size, seq_len)
    m_max = g * b_max
    q_pack_buf = _torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
    scores_buf = _torch.empty((hkv * m_max * seq_len,), dtype=q_c.dtype, device=q_c.device)
    o_pack_buf = _torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)

    if n_dirs > 0:
        if max_ds_bytes is None:
            kv_tile = _choose_kv_tile(seq_len, hkv, m_max, n_dirs, block_size)
        else:
            bytes_per_col = 8 * hkv * m_max * n_dirs
            kv_tile = (
                seq_len if bytes_per_col * seq_len <= max_ds_bytes else max(1, max_ds_bytes // max(1, bytes_per_col))
            )
        dq_pack_buf = _torch.empty((hkv * m_max * n_dirs * head_dim,), dtype=q_c.dtype, device=q_c.device)
        ds1_buf = _torch.empty((hkv * m_max * n_dirs * kv_tile,), dtype=q_c.dtype, device=q_c.device)
        ds2_buf = _torch.empty((hkv * m_max * kv_tile * n_dirs,), dtype=q_c.dtype, device=q_c.device)
        row_dot_buf = _torch.empty((hkv * m_max * n_dirs,), dtype=_torch.float64, device=q_c.device)
        do_pack_buf = _torch.empty((hkv * m_max * n_dirs * head_dim,), dtype=q_c.dtype, device=q_c.device)
    else:
        kv_tile = seq_len
        dq_pack_buf = q_pack_buf
        ds1_buf = scores_buf
        ds2_buf = scores_buf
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
        dq_pack_ptr = dq_pack_buf[: hkv * m_dim * n_dirs * head_dim] if n_dirs > 0 else q_pack_buf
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

        # Primal attention (100% identical instructions for K=0 and K>0).
        k_t = k_c[:, :q1, :].transpose(1, 2)
        v_pref = v_c[:, :q1, :]
        scores = scores_buf[: hkv * m_dim * q1].view(hkv, m_dim, q1)
        _torch.bmm(q_pack, k_t, out=scores)
        triton_causal_scale_softmax_(scores, q0=q0, bq=bq, scaling=scale_f)
        probs = scores

        o_pack = o_pack_buf[: hkv * m_dim * head_dim].view(hkv, m_dim, head_dim)
        _torch.bmm(probs, v_pref, out=o_pack)

        if n_dirs > 0:
            dq_pack = dq_pack_buf[: hkv * m_dim * n_dirs * head_dim].view(hkv, m_dim * n_dirs, head_dim)
            do_pack = do_pack_buf[: hkv * m_dim * n_dirs * head_dim].view(hkv, m_dim, n_dirs, head_dim)
            row_dot = row_dot_buf[: hkv * m_dim * n_dirs].view(hkv, m_dim, n_dirs)

            # 1) Single 3D bmm for P @ dV across ALL K directions (reads probs ONCE, initializes do_pack!).
            dv_pref = dv_hskd[:, :q1, :, :].view(hkv, q1, n_dirs * head_dim)
            _torch.bmm(probs, dv_pref, out=do_pack.view(hkv, m_dim, n_dirs * head_dim))

            # 2) KV sub-tiled dQ@K^T + Q@dK^T + K-fused epilogue + W@V accumulation into do_pack.
            do_wv_view = do_pack.view(hkv, m_dim * n_dirs, head_dim)
            for j0 in range(0, q1, kv_tile):
                j1 = min(q1, j0 + kv_tile)
                nj = j1 - j0
                ds1 = ds1_buf[: hkv * m_dim * n_dirs * nj].view(hkv, m_dim, n_dirs, nj)
                ds2 = ds2_buf[: hkv * m_dim * nj * n_dirs].view(hkv, m_dim, nj, n_dirs)

                k_j_t = k_c[:, j0:j1, :].transpose(1, 2)
                _torch.bmm(dq_pack, k_j_t, out=ds1.view(hkv, m_dim * n_dirs, nj))

                dk_j_t = dk_hskd[:, j0:j1, :, :].view(hkv, nj * n_dirs, head_dim).transpose(1, 2)
                _torch.bmm(q_pack, dk_j_t, out=ds2.view(hkv, m_dim, nj * n_dirs))

                _launch_attn_jvp_epilogue(
                    ds1,
                    ds2,
                    probs,
                    row_dot,
                    hkv=hkv,
                    m_dim=m_dim,
                    n_dirs=n_dirs,
                    q0=q0,
                    bq=bq,
                    j_offset=j0,
                    nj=nj,
                    probs_stride_row=q1,
                    stride_ds_h=m_dim * n_dirs * nj,
                    stride_ds_k=nj,
                    stride_ds_m=n_dirs * nj,
                    stride_rd_h=m_dim * n_dirs,
                    stride_rd_k=1,
                    stride_rd_m=n_dirs,
                    scaling=scale_f,
                    accum_row_dot=(j0 > 0),
                )

                v_j = v_c[:, j0:j1, :]
                do_wv_view.baddbmm_(ds1.view(hkv, m_dim * n_dirs, nj), v_j)

            do_ptr: Any = do_pack
            rd_ptr: Any = row_dot
        else:
            do_ptr = o_pack
            rd_ptr = row_dot_buf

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
