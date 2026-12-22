# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton full-vocabulary kernels for Wave 2B CUDA ``fp32_fast`` acceleration.

Lazily imported by ``examples.mirroropd.research.backends.vocab`` only when CUDA
tensors and Triton are available. All reductions, shifted exponentials
(``libdevice.exp``), pivot differences, and signed Gauss-Newton Hessian
accumulations run in FP64 registers to satisfy §4.2 numerical tolerances while
eliminating intermediate ``[C, V]`` FP64 copies and multi-pass Python tile loops.

Kernels provided:
  1. ``triton_prepare_behavior_and_entropy`` / ``fused_shifted_entropy_rows``:
     Single-pass FP64 shifted-max normalizer + shifted entropy + ``torch.bool``
     additive illegal-token masking with safe-pivot fallback and consistent
     ``replay_lp``.
  2. ``triton_fused_pair_stats_and_grads``:
     2-pass joint ``(zs, zt)`` kernel computing student/teacher normalizers,
     shifted entropies, ``replay_lp``, stable RKL + ``g_rkl``, and FP64
     ``expm1``-branched FKL + ``g_fkl`` without intermediate ``diff``/``neg_gap`` buffers.
  3. ``triton_fused_tangent_contractions`` / ``fused_shifted_pivot_xi`` /
     ``fused_shifted_pivot_mean_rel``:
     Single-pass multi-direction (3D ``[K, C, V]`` strided, ``K <= 8`` per launch)
     ``xi``, full-vocab ``mean_rel``, and zero-sum pivot mode contractions.
  4. ``triton_signed_gn_hessian`` / ``fused_rkl_gn_hessian_chunk`` /
     ``fused_fkl_gn_hessian_chunk``:
     Block-Triton FP64 signed Gauss-Newton Hessian using ``p + g_rkl`` directly
     (3D ``[K, C, V]`` strided, ``K <= 8`` single-pass) with zero ``[C, K, V]`` extra VRAM.
  5. ``fused_stable_fkl_rows``:
     Compensated ``expm1`` FKL logit gradient with FP64 zero-sum pivot
     reconstruction reusing ``normalizer_s`` when provided.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

try:
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency on minimal CPU installs
    _TRITON_AVAILABLE = False

_BLOCK_V_NORM: int = 4096
_BLOCK_V_CONTR: int = 2048
_BLOCK_V_GN: int = 1024
_BLOCK_V_FKL: int = 4096
_DIR_CHUNK: int = 8


def is_triton_available() -> bool:
    """Return True if Triton and CUDA libdevice math intrinsics imported cleanly."""
    return _TRITON_AVAILABLE


if _TRITON_AVAILABLE:
    # -----------------------------------------------------------------------
    # FP64 Cumulant Helpers (matching verl.trainer.distillation.numerics)
    # -----------------------------------------------------------------------

    @triton.jit
    def _expm1mx_f64(x):
        s = tl.minimum(tl.maximum(x, -0.125), 0.125)
        p = 1.0 / 479001600.0
        p = 1.0 / 39916800.0 + s * p
        p = 1.0 / 3628800.0 + s * p
        p = 1.0 / 362880.0 + s * p
        p = 1.0 / 40320.0 + s * p
        p = 1.0 / 5040.0 + s * p
        p = 1.0 / 720.0 + s * p
        p = 1.0 / 120.0 + s * p
        p = 1.0 / 24.0 + s * p
        p = 1.0 / 6.0 + s * p
        p = 0.5 + s * p
        safe = tl.minimum(tl.maximum(x, -80.0), 80.0)
        return tl.where(tl.abs(x) < 0.125, s * s * p, libdevice.expm1(safe) - safe)

    @triton.jit
    def _log1pmx_f64(x):
        s = tl.minimum(tl.maximum(x, -0.0625), 0.0625)
        p = -1.0 / 14.0
        for n in tl.static_range(13, 1, -1):
            sign = 1.0 if n % 2 == 1 else -1.0
            p = sign / n + s * p
        safe = tl.maximum(x, -0.5)
        return tl.where(tl.abs(x) < 0.0625, s * s * p, libdevice.log1p(safe) - safe)

    # -----------------------------------------------------------------------
    # Kernel 1: Shifted-Max FP64 Normalizer + Shifted Entropy + Bool Illegal Mask
    # -----------------------------------------------------------------------

    @triton.jit
    def _behavior_entropy_partials_kernel(
        Z,
        M_FULL,
        PIV_FULL,
        ILL,
        PART,
        stride_z_row,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        HAS_ILLEGAL: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        COMPUTE_BEH_ENTROPY: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        z = tl.load(Z + row * stride_z_row + col, mask=valid, other=-float("inf")).to(tl.float64)
        m = tl.load(M_FULL + row).to(tl.float64)
        piv = tl.load(PIV_FULL + row).to(tl.int64)

        m_fin = (m == m) & (m > -float("inf")) & (m < float("inf"))
        m_safe = tl.where(m_fin, m, 0.0)

        z_is_nan = z != z
        z_is_posinf = z == float("inf")
        z_is_bad = valid & (z_is_nan | z_is_posinf)
        z_is_fin = valid & (~z_is_nan) & (z > -float("inf")) & (~z_is_posinf)

        if HAS_ILLEGAL:
            ill_raw = tl.load(ILL + col, mask=valid, other=0)
            is_ill = valid & (ill_raw != 0)
            is_legal = valid & (~is_ill)
        else:
            is_ill = valid & False
            is_legal = valid

        shifted = tl.where(z_is_fin, z - m_safe, -1000.0)
        w = tl.where(z_is_fin, libdevice.exp(shifted), 0.0)
        is_piv = col == piv

        tail_full = tl.sum(tl.where(valid & (~is_piv), w, 0.0), axis=0)
        if HAS_ILLEGAL:
            tail_beh_raw = tl.sum(tl.where(is_legal & (~is_piv), w, 0.0), axis=0)
            mass_ill = tl.sum(tl.where(is_ill, w, 0.0), axis=0)
        else:
            tail_beh_raw = tail_full
            mass_ill = 0.0

        if COMPUTE_ENTROPY:
            ent_mask_full = z_is_fin & (~is_piv) & (w > 0.0)
            ent_num_full = tl.sum(tl.where(ent_mask_full, -w * shifted, 0.0), axis=0)
        else:
            ent_num_full = 0.0

        if COMPUTE_BEH_ENTROPY:
            if HAS_ILLEGAL:
                ent_mask_beh = z_is_fin & is_legal & (~is_piv) & (w > 0.0)
                ent_num_beh = tl.sum(tl.where(ent_mask_beh, -w * shifted, 0.0), axis=0)
            else:
                ent_num_beh = ent_num_full
        else:
            ent_num_beh = 0.0

        bad_full = tl.sum(z_is_bad.to(tl.int32), axis=0).to(tl.float64)
        if HAS_ILLEGAL:
            bad_beh = tl.sum((z_is_bad & is_legal).to(tl.int32), axis=0).to(tl.float64)
        else:
            bad_beh = bad_full

        base = (row * NUM_BLOCKS + blk) * 7
        tl.store(PART + base + 0, tail_full)
        tl.store(PART + base + 1, tail_beh_raw)
        tl.store(PART + base + 2, mass_ill)
        tl.store(PART + base + 3, ent_num_full)
        tl.store(PART + base + 4, ent_num_beh)
        tl.store(PART + base + 5, bad_full)
        tl.store(PART + base + 6, bad_beh)

    # -----------------------------------------------------------------------
    # Kernel 1B: 2-Pass Joint (zs, zt) Normalizers + Entropies + RKL/FKL + Grads
    # -----------------------------------------------------------------------

    @triton.jit
    def _pair_stats_partials_kernel(
        ZS,
        ZT,
        M_S,
        PIV_S,
        ZT_AT_PIVS,
        M_T,
        PIV_T,
        ZS_AT_PIVT,
        ILL,
        PART,
        stride_zs_row,
        stride_zt_row,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        HAS_ILLEGAL: tl.constexpr,
        COMPUTE_BEH_ENTROPY: tl.constexpr,
        NEED_RKL: tl.constexpr,
        NEED_FKL: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        zs = tl.load(ZS + row * stride_zs_row + col, mask=valid, other=-float("inf")).to(tl.float64)
        zt = tl.load(ZT + row * stride_zt_row + col, mask=valid, other=-float("inf")).to(tl.float64)

        ms = tl.load(M_S + row).to(tl.float64)
        piv_s = tl.load(PIV_S + row).to(tl.int64)
        mt = tl.load(M_T + row).to(tl.float64)
        piv_t = tl.load(PIV_T + row).to(tl.int64)

        ms_fin = (ms == ms) & (ms > -float("inf")) & (ms < float("inf"))
        mt_fin = (mt == mt) & (mt > -float("inf")) & (mt < float("inf"))
        ms_safe = tl.where(ms_fin, ms, 0.0)
        mt_safe = tl.where(mt_fin, mt, 0.0)

        zs_nan = zs != zs
        zs_posinf = zs == float("inf")
        zs_bad = valid & (zs_nan | zs_posinf)
        zs_fin = valid & (~zs_nan) & (zs > -float("inf")) & (~zs_posinf)

        zt_nan = zt != zt
        zt_posinf = zt == float("inf")
        zt_bad = valid & (zt_nan | zt_posinf)
        zt_fin = valid & (~zt_nan) & (zt > -float("inf")) & (~zt_posinf)

        if HAS_ILLEGAL:
            ill_raw = tl.load(ILL + col, mask=valid, other=0)
            is_ill = valid & (ill_raw != 0)
            is_legal = valid & (~is_ill)
        else:
            is_ill = valid & False
            is_legal = valid

        sh_s = tl.where(zs_fin, zs - ms_safe, -1000.0)
        ws = tl.where(zs_fin, libdevice.exp(sh_s), 0.0)
        is_piv_s = col == piv_s

        sh_t = tl.where(zt_fin, zt - mt_safe, -1000.0)
        wt = tl.where(zt_fin, libdevice.exp(sh_t), 0.0)
        is_piv_t = col == piv_t

        tail_s = tl.sum(tl.where(valid & (~is_piv_s), ws, 0.0), axis=0)
        if HAS_ILLEGAL:
            tail_s_beh = tl.sum(tl.where(is_legal & (~is_piv_s), ws, 0.0), axis=0)
            mass_ill = tl.sum(tl.where(is_ill, ws, 0.0), axis=0)
        else:
            tail_s_beh = tail_s
            mass_ill = 0.0

        ent_s_full = tl.sum(tl.where(zs_fin & (~is_piv_s) & (ws > 0.0), -ws * sh_s, 0.0), axis=0)
        if COMPUTE_BEH_ENTROPY:
            if HAS_ILLEGAL:
                ent_s_beh = tl.sum(tl.where(zs_fin & is_legal & (~is_piv_s) & (ws > 0.0), -ws * sh_s, 0.0), axis=0)
            else:
                ent_s_beh = ent_s_full
        else:
            ent_s_beh = 0.0

        tail_t = tl.sum(tl.where(valid & (~is_piv_t), wt, 0.0), axis=0)
        ent_t = tl.sum(tl.where(zt_fin & (~is_piv_t) & (wt > 0.0), -wt * sh_t, 0.0), axis=0)

        if NEED_RKL:
            zt_ps = tl.load(ZT_AT_PIVS + row).to(tl.float64)
            ds = tl.where(zs_fin & (~is_piv_s), (zs - ms_safe) - (zt - zt_ps), 0.0)
            ws_ds = tl.sum(ws * ds, axis=0)
        else:
            ws_ds = 0.0

        if NEED_FKL:
            zs_pt = tl.load(ZS_AT_PIVT + row).to(tl.float64)
            dt = tl.where(zt_fin & (~is_piv_t), (zt - mt_safe) - (zs - zs_pt), 0.0)
            wt_dt = tl.sum(wt * dt, axis=0)
        else:
            wt_dt = 0.0

        bad_s_full = tl.sum(zs_bad.to(tl.int32), axis=0).to(tl.float64)
        bad_s_beh = tl.sum((zs_bad & is_legal).to(tl.int32), axis=0).to(tl.float64) if HAS_ILLEGAL else bad_s_full
        bad_t = tl.sum(zt_bad.to(tl.int32), axis=0).to(tl.float64)

        base = (row * NUM_BLOCKS + blk) * 12
        tl.store(PART + base + 0, tail_s)
        tl.store(PART + base + 1, tail_s_beh)
        tl.store(PART + base + 2, mass_ill)
        tl.store(PART + base + 3, ent_s_full)
        tl.store(PART + base + 4, ent_s_beh)
        tl.store(PART + base + 5, bad_s_full)
        tl.store(PART + base + 6, bad_s_beh)
        tl.store(PART + base + 7, tail_t)
        tl.store(PART + base + 8, ent_t)
        tl.store(PART + base + 9, ws_ds)
        tl.store(PART + base + 10, wt_dt)
        tl.store(PART + base + 11, bad_t)

    @triton.jit
    def _pair_losses_grads_apply_kernel(
        ZS,
        ZT,
        M_S,
        LN_S,
        PIV_S,
        ZT_AT_PIVS,
        MU_P,
        M_T,
        LN_T,
        PIV_T,
        ZS_AT_PIVT,
        MU_Q,
        G_RKL,
        G_FKL,
        PART,
        stride_zs_row,
        stride_zt_row,
        stride_grkl_row,
        stride_gfkl_row,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        NEED_RKL: tl.constexpr,
        NEED_RKL_GRAD: tl.constexpr,
        NEED_FKL: tl.constexpr,
        NEED_FKL_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        zs = tl.load(ZS + row * stride_zs_row + col, mask=valid, other=0.0).to(tl.float64)
        zt = tl.load(ZT + row * stride_zt_row + col, mask=valid, other=0.0).to(tl.float64)

        ms = tl.load(M_S + row).to(tl.float64)
        lns = tl.load(LN_S + row).to(tl.float64)
        piv_s = tl.load(PIV_S + row).to(tl.int64)
        mt = tl.load(M_T + row).to(tl.float64)
        lnt = tl.load(LN_T + row).to(tl.float64)
        piv_t = tl.load(PIV_T + row).to(tl.int64)

        zs_fin = valid & (zs == zs) & (zs > -float("inf")) & (zs < float("inf"))
        zt_fin = valid & (zt == zt) & (zt > -float("inf")) & (zt < float("inf"))
        lp = tl.where(zs_fin, (zs - ms) - lns, -float("inf"))
        p = tl.where(zs_fin, libdevice.exp(tl.where(zs_fin, lp, -1000.0)), 0.0)
        lq = tl.where(zt_fin, (zt - mt) - lnt, -float("inf"))
        q = tl.where(zt_fin, libdevice.exp(tl.where(zt_fin, lq, -1000.0)), 0.0)

        base = (row * NUM_BLOCKS + blk) * 12

        if NEED_RKL:
            zt_ps = tl.load(ZT_AT_PIVS + row).to(tl.float64)
            mu_p = tl.load(MU_P + row).to(tl.float64)
            ds = tl.where(zs_fin & (col != piv_s), (zs - ms) - (zt - zt_ps), 0.0)
            c_p = tl.where(zs_fin, ds - mu_p, 0.0)
            gr = tl.where(zs_fin & (col != piv_s), p * c_p, 0.0)
            if NEED_RKL_GRAD:
                tl.store(G_RKL + row * stride_grkl_row + col, gr.to(tl.float32), mask=valid)
            xp = -c_p
            exp_p_arg = tl.where(zs_fin, lp + xp, -float("inf"))
            rem_p = tl.where(
                zs_fin,
                tl.where(
                    tl.abs(xp) < 0.125,
                    p * _expm1mx_f64(xp),
                    libdevice.exp(tl.minimum(exp_p_arg, 40.0)) - p * (1.0 + xp),
                ),
                0.0,
            )
            mx_p = tl.max(exp_p_arg, axis=0)
            mx_p_safe = tl.where(mx_p == -float("inf"), 0.0, mx_p)
            tl.store(PART + base + 0, tl.sum(gr, axis=0))
            tl.store(PART + base + 1, tl.sum(p, axis=0))
            tl.store(PART + base + 2, tl.sum(tl.where(zs_fin, p * xp, 0.0), axis=0))
            tl.store(PART + base + 3, tl.sum(rem_p, axis=0))
            tl.store(PART + base + 4, mx_p)
            tl.store(
                PART + base + 5,
                tl.sum(tl.where(zs_fin, libdevice.exp(tl.where(zs_fin, exp_p_arg - mx_p_safe, -1000.0)), 0.0), axis=0),
            )

        if NEED_FKL:
            zs_pt = tl.load(ZS_AT_PIVT + row).to(tl.float64)
            mu_q = tl.load(MU_Q + row).to(tl.float64)
            dt = tl.where(zt_fin & (col != piv_t), (zt - mt) - (zs - zs_pt), 0.0)
            c_q = tl.where(zt_fin, dt - mu_q, 0.0)
            xq = -c_q
            exp_q_arg = tl.where(zt_fin, lq + xq, -float("inf"))
            rem_q = tl.where(
                zt_fin,
                tl.where(
                    tl.abs(xq) < 0.125,
                    q * _expm1mx_f64(xq),
                    libdevice.exp(tl.minimum(exp_q_arg, 40.0)) - q * (1.0 + xq),
                ),
                0.0,
            )
            mx_q = tl.max(exp_q_arg, axis=0)
            mx_q_safe = tl.where(mx_q == -float("inf"), 0.0, mx_q)
            if NEED_FKL_GRAD:
                d_fkl = ((zs - ms) - (zt - mt)) - (lns - lnt)
                d_clamped = tl.minimum(tl.maximum(d_fkl, -0.5), 0.5)
                gf = tl.where(
                    valid & (col != piv_s),
                    tl.where(zs_fin & zt_fin & (tl.abs(d_fkl) < 0.5), q * libdevice.expm1(d_clamped), p - q),
                    0.0,
                )
                tl.store(G_FKL + row * stride_gfkl_row + col, gf.to(tl.float32), mask=valid)
                gf_sum = tl.sum(gf, axis=0)
            else:
                gf_sum = 0.0
            tl.store(PART + base + 6, gf_sum)
            tl.store(PART + base + 7, tl.sum(q, axis=0))
            tl.store(PART + base + 8, tl.sum(tl.where(zt_fin, q * xq, 0.0), axis=0))
            tl.store(PART + base + 9, tl.sum(rem_q, axis=0))
            tl.store(PART + base + 10, mx_q)
            tl.store(
                PART + base + 11,
                tl.sum(tl.where(zt_fin, libdevice.exp(tl.where(zt_fin, exp_q_arg - mx_q_safe, -1000.0)), 0.0), axis=0),
            )

    @triton.jit
    def _pair_losses_grads_finish_kernel(
        PART,
        PIV_S,
        G_RKL,
        G_FKL,
        VAL_RKL,
        VAL_FKL,
        stride_grkl_row,
        stride_gfkl_row,
        NUM_BLOCKS: tl.constexpr,
        NEED_RKL: tl.constexpr,
        NEED_RKL_GRAD: tl.constexpr,
        NEED_FKL: tl.constexpr,
        NEED_FKL_GRAD: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BLOCK_P).to(tl.int64)
        mask = j < NUM_BLOCKS
        ix = (row * NUM_BLOCKS + j) * 12
        piv_s = tl.load(PIV_S + row).to(tl.int64)

        if NEED_RKL:
            if NEED_RKL_GRAD:
                s_gr = tl.sum(tl.load(PART + ix + 0, mask=mask, other=0.0), axis=0)
                tl.store(G_RKL + row * stride_grkl_row + piv_s, (-s_gr).to(tl.float32))
            mass_p = tl.sum(tl.load(PART + ix + 1, mask=mask, other=0.0), axis=0)
            a_p = tl.sum(tl.load(PART + ix + 2, mask=mask, other=0.0), axis=0) / mass_p
            b_p = tl.sum(tl.load(PART + ix + 3, mask=mask, other=0.0), axis=0) / mass_p
            mx_p = tl.load(PART + ix + 4, mask=mask, other=-float("inf"))
            max_p = tl.max(mx_p, axis=0)
            tot_p = tl.sum(
                tl.where(
                    mask,
                    libdevice.exp(tl.where(mask, mx_p - max_p, -1000.0)) * tl.load(PART + ix + 5, mask=mask, other=0.0),
                    0.0,
                ),
                axis=0,
            )
            sa = tl.minimum(tl.maximum(a_p, -0.5), 0.5)
            sb = tl.minimum(tl.maximum(b_p, -0.5), 0.5)
            close_p = libdevice.log1p(sb / (1.0 + sa)) + _log1pmx_f64(sa)
            far_p = max_p + libdevice.log(tot_p) - libdevice.log(mass_p) - a_p
            val_p = tl.where((max_p < 40.0) & (tl.abs(a_p) < 0.5) & (tl.abs(b_p) < 0.5), close_p, far_p)
            tl.store(VAL_RKL + row, val_p)

        if NEED_FKL:
            if NEED_FKL_GRAD:
                s_gf = tl.sum(tl.load(PART + ix + 6, mask=mask, other=0.0), axis=0)
                tl.store(G_FKL + row * stride_gfkl_row + piv_s, (-s_gf).to(tl.float32))
            mass_q = tl.sum(tl.load(PART + ix + 7, mask=mask, other=0.0), axis=0)
            a_q = tl.sum(tl.load(PART + ix + 8, mask=mask, other=0.0), axis=0) / mass_q
            b_q = tl.sum(tl.load(PART + ix + 9, mask=mask, other=0.0), axis=0) / mass_q
            mx_q = tl.load(PART + ix + 10, mask=mask, other=-float("inf"))
            max_q = tl.max(mx_q, axis=0)
            tot_q = tl.sum(
                tl.where(
                    mask,
                    libdevice.exp(tl.where(mask, mx_q - max_q, -1000.0))
                    * tl.load(PART + ix + 11, mask=mask, other=0.0),
                    0.0,
                ),
                axis=0,
            )
            sa = tl.minimum(tl.maximum(a_q, -0.5), 0.5)
            sb = tl.minimum(tl.maximum(b_q, -0.5), 0.5)
            close_q = libdevice.log1p(sb / (1.0 + sa)) + _log1pmx_f64(sa)
            far_q = max_q + libdevice.log(tot_q) - libdevice.log(mass_q) - a_q
            val_q = tl.where((max_q < 40.0) & (tl.abs(a_q) < 0.5) & (tl.abs(b_q) < 0.5), close_q, far_q)
            tl.store(VAL_FKL + row, val_q)

    # -----------------------------------------------------------------------
    # Kernel 2: Unified 1-Pass Tangent Contractions (3D DZ [K, C, V] strided)
    # -----------------------------------------------------------------------

    @triton.jit
    def _fused_tangent_contractions_kernel(
        Z,
        ILL,
        M_BEH,
        M_FULL,
        G_RKL,
        G_FKL,
        G_TERM,
        DZ,
        DZ_PIV_BEH,
        DZ_PIV_FULL,
        PART,
        stride_z_row,
        stride_rkl_row,
        stride_fkl_row,
        stride_term_row,
        stride_dz_k,
        stride_dz_row,
        k_start,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        K_CUR: tl.constexpr,
        NEED_BEH: tl.constexpr,
        NEED_FULL: tl.constexpr,
        HAS_ILLEGAL: tl.constexpr,
        HAS_RKL: tl.constexpr,
        HAS_FKL: tl.constexpr,
        HAS_TERM: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        if NEED_BEH or NEED_FULL:
            z = tl.load(Z + row * stride_z_row + col, mask=valid, other=-float("inf")).to(tl.float64)
            z_is_fin = valid & (z == z) & (z > -float("inf")) & (z < float("inf"))
        else:
            z = tl.zeros((BLOCK_V,), dtype=tl.float64)
            z_is_fin = valid

        if HAS_ILLEGAL and NEED_BEH:
            ill_raw = tl.load(ILL + col, mask=valid, other=0)
            is_legal = valid & (ill_raw == 0)
        else:
            is_legal = valid

        if NEED_FULL:
            m_full = tl.load(M_FULL + row).to(tl.float64)
            w_full = tl.where(z_is_fin, libdevice.exp(tl.where(z_is_fin, z - m_full, -1000.0)), 0.0)
        else:
            m_full = 0.0
            w_full = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if NEED_BEH:
            m_beh = tl.load(M_BEH + row).to(tl.float64)
            if NEED_FULL:
                same_m = m_beh == m_full
                w_beh_raw = tl.where(
                    same_m,
                    w_full,
                    tl.where(z_is_fin, libdevice.exp(tl.where(z_is_fin, z - m_beh, -1000.0)), 0.0),
                )
            else:
                w_beh_raw = tl.where(z_is_fin, libdevice.exp(tl.where(z_is_fin, z - m_beh, -1000.0)), 0.0)
            w_beh = tl.where(is_legal, w_beh_raw, 0.0)
        else:
            w_beh = tl.zeros((BLOCK_V,), dtype=tl.float64)

        g_rkl = (
            tl.load(G_RKL + row * stride_rkl_row + col, mask=valid, other=0.0).to(tl.float64)
            if HAS_RKL
            else tl.zeros((BLOCK_V,), dtype=tl.float64)
        )
        g_fkl = (
            tl.load(G_FKL + row * stride_fkl_row + col, mask=valid, other=0.0).to(tl.float64)
            if HAS_FKL
            else tl.zeros((BLOCK_V,), dtype=tl.float64)
        )
        g_term = (
            tl.load(G_TERM + row * stride_term_row + col, mask=valid, other=0.0).to(tl.float64)
            if HAS_TERM
            else tl.zeros((BLOCK_V,), dtype=tl.float64)
        )

        dz_row_off = row * stride_dz_row + col
        for k in tl.static_range(0, K_CUR):
            k_abs = tl.cast(k_start + k, tl.int64)
            dz = tl.load(DZ + k_abs * stride_dz_k + dz_row_off, mask=valid, other=0.0).to(tl.float64)

            if NEED_BEH:
                piv_beh_v = tl.load(DZ_PIV_BEH + row * K_CUR + k).to(tl.float64)
                acc_beh = tl.sum(w_beh * tl.where(valid, dz - piv_beh_v, 0.0), axis=0)
            else:
                acc_beh = 0.0

            if NEED_FULL or HAS_RKL or HAS_FKL or HAS_TERM:
                piv_full_v = tl.load(DZ_PIV_FULL + row * K_CUR + k).to(tl.float64)
                dz_rel_full = tl.where(valid, dz - piv_full_v, 0.0)
            else:
                dz_rel_full = tl.zeros((BLOCK_V,), dtype=tl.float64)

            acc_full = tl.sum(w_full * dz_rel_full, axis=0) if NEED_FULL else 0.0
            acc_rkl = tl.sum(g_rkl * dz_rel_full, axis=0) if HAS_RKL else 0.0
            acc_fkl = tl.sum(g_fkl * dz_rel_full, axis=0) if HAS_FKL else 0.0
            acc_term = tl.sum(g_term * dz_rel_full, axis=0) if HAS_TERM else 0.0

            out_base = ((row * NUM_BLOCKS + blk) * K_CUR + k) * 5
            tl.store(PART + out_base + 0, acc_beh)
            tl.store(PART + out_base + 1, acc_full)
            tl.store(PART + out_base + 2, acc_rkl)
            tl.store(PART + out_base + 3, acc_fkl)
            tl.store(PART + out_base + 4, acc_term)

    # -----------------------------------------------------------------------
    # Kernel 3: Block-Triton FP64 Signed GN Hessian (3D DZ [K, C, V] strided)
    # -----------------------------------------------------------------------

    @triton.jit
    def _signed_gn_diag_block_kernel(
        Z,
        G_RKL,
        ILL,
        M_FULL,
        INV_Z_SUM,
        DZ,
        DZ_PIV,
        MEAN_REL,
        PART_RKL,
        PART_FKL,
        stride_z_row,
        stride_g_row,
        stride_dz_k,
        stride_dz_row,
        k_start,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        K_CUR: tl.constexpr,
        NUM_TRI: tl.constexpr,
        COMPUTE_RKL: tl.constexpr,
        COMPUTE_FKL: tl.constexpr,
        HAS_ILLEGAL: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        z = tl.load(Z + row * stride_z_row + col, mask=valid, other=-float("inf")).to(tl.float64)
        m_full = tl.load(M_FULL + row).to(tl.float64)
        inv_z = tl.load(INV_Z_SUM + row).to(tl.float64)
        z_is_fin = valid & (z == z) & (z > -float("inf")) & (z < float("inf"))
        p = tl.where(z_is_fin, libdevice.exp(tl.where(z_is_fin, z - m_full, -1000.0)) * inv_z, 0.0)
        if HAS_ILLEGAL:
            ill_raw = tl.load(ILL + col, mask=valid, other=0)
            p = tl.where(ill_raw == 0, p, 0.0)

        if COMPUTE_RKL:
            g = tl.load(G_RKL + row * stride_g_row + col, mask=valid, other=0.0).to(tl.float64)
            # Signed weight (p + g_rkl) can be strictly negative; never factor via sqrt!
            w_rkl = tl.where(valid, p + g, 0.0)
        else:
            w_rkl = tl.zeros((BLOCK_V,), dtype=tl.float64)

        dz_row_off = row * stride_dz_row + col
        base = (row * NUM_BLOCKS + blk) * NUM_TRI

        for i in tl.static_range(0, K_CUR):
            ki = tl.cast(k_start + i, tl.int64)
            piv_i = tl.load(DZ_PIV + row * K_CUR + i).to(tl.float64)
            mu_i = tl.load(MEAN_REL + row * K_CUR + i).to(tl.float64)
            ui = tl.where(
                valid,
                (tl.load(DZ + ki * stride_dz_k + dz_row_off, mask=valid, other=0.0).to(tl.float64) - piv_i) - mu_i,
                0.0,
            )
            wi = w_rkl * ui if COMPUTE_RKL else tl.zeros((BLOCK_V,), dtype=tl.float64)
            pi = p * ui if COMPUTE_FKL else tl.zeros((BLOCK_V,), dtype=tl.float64)
            row_tri_off = i * K_CUR - (i * (i - 1)) // 2

            for j in tl.static_range(i, K_CUR):
                if j == i:
                    uj = ui
                else:
                    kj = tl.cast(k_start + j, tl.int64)
                    piv_j = tl.load(DZ_PIV + row * K_CUR + j).to(tl.float64)
                    mu_j = tl.load(MEAN_REL + row * K_CUR + j).to(tl.float64)
                    uj = tl.where(
                        valid,
                        (tl.load(DZ + kj * stride_dz_k + dz_row_off, mask=valid, other=0.0).to(tl.float64) - piv_j)
                        - mu_j,
                        0.0,
                    )
                tri_idx = row_tri_off + (j - i)
                if COMPUTE_RKL:
                    tl.store(PART_RKL + base + tri_idx, tl.sum(wi * uj, axis=0))
                if COMPUTE_FKL:
                    tl.store(PART_FKL + base + tri_idx, tl.sum(pi * uj, axis=0))

    @triton.jit
    def _signed_gn_offdiag_block_kernel(
        Z,
        G_RKL,
        ILL,
        M_FULL,
        INV_Z_SUM,
        DZ,
        DZ_PIV_A,
        MEAN_REL_A,
        DZ_PIV_B,
        MEAN_REL_B,
        PART_RKL,
        PART_FKL,
        stride_z_row,
        stride_g_row,
        stride_dz_k,
        stride_dz_row,
        ka_start,
        kb_start,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        K_A: tl.constexpr,
        K_B: tl.constexpr,
        COMPUTE_RKL: tl.constexpr,
        COMPUTE_FKL: tl.constexpr,
        HAS_ILLEGAL: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        z = tl.load(Z + row * stride_z_row + col, mask=valid, other=-float("inf")).to(tl.float64)
        m_full = tl.load(M_FULL + row).to(tl.float64)
        inv_z = tl.load(INV_Z_SUM + row).to(tl.float64)
        z_is_fin = valid & (z == z) & (z > -float("inf")) & (z < float("inf"))
        p = tl.where(z_is_fin, libdevice.exp(tl.where(z_is_fin, z - m_full, -1000.0)) * inv_z, 0.0)
        if HAS_ILLEGAL:
            ill_raw = tl.load(ILL + col, mask=valid, other=0)
            p = tl.where(ill_raw == 0, p, 0.0)

        if COMPUTE_RKL:
            g = tl.load(G_RKL + row * stride_g_row + col, mask=valid, other=0.0).to(tl.float64)
            w_rkl = tl.where(valid, p + g, 0.0)
        else:
            w_rkl = tl.zeros((BLOCK_V,), dtype=tl.float64)

        dz_row_off = row * stride_dz_row + col
        base = (row * NUM_BLOCKS + blk) * (K_A * K_B)

        for ia in tl.static_range(0, K_A):
            ka = tl.cast(ka_start + ia, tl.int64)
            pa = tl.load(DZ_PIV_A + row * K_A + ia).to(tl.float64)
            ma = tl.load(MEAN_REL_A + row * K_A + ia).to(tl.float64)
            ua = tl.where(
                valid,
                (tl.load(DZ + ka * stride_dz_k + dz_row_off, mask=valid, other=0.0).to(tl.float64) - pa) - ma,
                0.0,
            )
            wa = w_rkl * ua if COMPUTE_RKL else tl.zeros((BLOCK_V,), dtype=tl.float64)
            pa_w = p * ua if COMPUTE_FKL else tl.zeros((BLOCK_V,), dtype=tl.float64)
            for jb in tl.static_range(0, K_B):
                kb = tl.cast(kb_start + jb, tl.int64)
                pb = tl.load(DZ_PIV_B + row * K_B + jb).to(tl.float64)
                mb = tl.load(MEAN_REL_B + row * K_B + jb).to(tl.float64)
                ub = tl.where(
                    valid,
                    (tl.load(DZ + kb * stride_dz_k + dz_row_off, mask=valid, other=0.0).to(tl.float64) - pb) - mb,
                    0.0,
                )
                if COMPUTE_RKL:
                    tl.store(PART_RKL + base + ia * K_B + jb, tl.sum(wa * ub, axis=0))
                if COMPUTE_FKL:
                    tl.store(PART_FKL + base + ia * K_B + jb, tl.sum(pa_w * ub, axis=0))

    # -----------------------------------------------------------------------
    # Kernel 4: Compensated expm1 FKL Logit Gradient + FP64 Zero-Sum Pivot
    # -----------------------------------------------------------------------

    @triton.jit
    def _fkl_grad_apply_kernel(
        Z,
        T,
        NEG_GAP,
        MP,
        NP,
        SQ,
        FKL,
        PIVOT,
        GRAD,
        PART,
        stride_z_row,
        stride_t_row,
        stride_gap_row,
        stride_grad_row,
        V: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        col = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        valid = col < V

        z = tl.load(Z + row * stride_z_row + col, mask=valid, other=0.0).to(tl.float64)
        t = tl.load(T + row * stride_t_row + col, mask=valid, other=0.0).to(tl.float64)
        neg_gap = tl.load(NEG_GAP + row * stride_gap_row + col, mask=valid, other=0.0).to(tl.float64)

        mp = tl.load(MP + row).to(tl.float64)
        np_val = tl.load(NP + row).to(tl.float64)
        mq = tl.load(SQ + row * 4 + 0).to(tl.float64)
        nq = tl.load(SQ + row * 4 + 1).to(tl.float64)
        center_q = tl.load(SQ + row * 4 + 2).to(tl.float64) + tl.load(SQ + row * 4 + 3).to(tl.float64)
        fkl_val = tl.load(FKL + row).to(tl.float64)
        piv = tl.load(PIVOT + row).to(tl.int64)

        lp = (z - mp) - np_val
        lq = (t - mq) - nq
        p = tl.where(valid, libdevice.exp(tl.where(valid, lp, -1000.0)), 0.0)
        q = tl.where(valid, libdevice.exp(tl.where(valid, lq, -1000.0)), 0.0)

        d = (-neg_gap + center_q) - fkl_val
        d_clamped = tl.minimum(tl.maximum(d, -0.5), 0.5)
        g = tl.where(tl.abs(d) < 0.5, q * libdevice.expm1(d_clamped), p - q)
        g = tl.where(valid & (col != piv), g, 0.0)

        tl.store(GRAD + row * stride_grad_row + col, g.to(tl.float32), mask=valid)
        tl.store(PART + row * NUM_BLOCKS + blk, tl.sum(g, axis=0))

    @triton.jit
    def _fkl_grad_finish_kernel(
        PART,
        PIVOT,
        GRAD,
        stride_grad_row,
        NUM_BLOCKS: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, BLOCK_P).to(tl.int64)
        s = tl.sum(tl.load(PART + row * NUM_BLOCKS + idx, mask=idx < NUM_BLOCKS, other=0.0), axis=0)
        piv = tl.load(PIVOT + row).to(tl.int64)
        tl.store(GRAD + row * stride_grad_row + piv, (-s).to(tl.float32))


# ---------------------------------------------------------------------------
# Python Host Launchers
# ---------------------------------------------------------------------------


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton vocab kernels are unavailable in this environment")


def _ensure_2d_inner_contiguous(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.ndim != 2 or t.shape[1] <= 0:
        raise ValueError(f"{name} must be 2D non-empty, got shape {tuple(t.shape)}")
    return t if t.stride(1) == 1 else t.contiguous()


def _as_3d_dz(
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    expected_shape: tuple[int, int],
    *,
    device: Any,
    dtype: Any,
) -> torch.Tensor:
    """Zero-copy view of ``dz_k`` as a 3D ``[K, C, V]`` tensor with inner stride 1."""
    if isinstance(dz_k, torch.Tensor):
        if dz_k.ndim != 3 or tuple(dz_k.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected 3D dz_k of shape [K, {expected_shape[0]}, {expected_shape[1]}], got {tuple(dz_k.shape)}"
            )
        return dz_k if dz_k.stride(2) == 1 else dz_k.contiguous()

    dz_list = list(dz_k)
    if not dz_list:
        return torch.empty((0, expected_shape[0], expected_shape[1]), dtype=dtype, device=device)

    checked = [_ensure_2d_inner_contiguous(t, f"dz_k[{i}]") for i, t in enumerate(dz_list)]
    if len(checked) == 1:
        return checked[0].unsqueeze(0)

    # Zero-copy strided view when slices come from a single 3D buffer (e.g. scoring.py dz_all).
    base = checked[0]
    base_ptr = base.untyped_storage().data_ptr()
    row_stride = int(base.stride(0))
    if all(
        t.untyped_storage().data_ptr() == base_ptr and int(t.stride(0)) == row_stride and t.dtype == base.dtype
        for t in checked
    ):
        offsets = [int(t.storage_offset()) for t in checked]
        step = offsets[1] - offsets[0]
        if step >= 0 and all(offsets[i] - offsets[i - 1] == step for i in range(2, len(offsets))):
            return torch.as_strided(base, (len(checked), expected_shape[0], expected_shape[1]), (step, row_stride, 1))
    return torch.stack(checked, dim=0)


def _run_behavior_entropy_partials(
    logits: torch.Tensor,
    m_full: torch.Tensor,
    piv_full: torch.Tensor,
    is_illegal: torch.Tensor | None,
    *,
    compute_entropy: bool,
    compute_beh_entropy: bool,
) -> torch.Tensor:
    z = _ensure_2d_inner_contiguous(logits, "logits")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    num_blocks = triton.cdiv(vocab, _BLOCK_V_NORM)
    part = torch.empty((n_rows, num_blocks, 7), dtype=torch.float64, device=z.device)
    has_illegal = is_illegal is not None
    ill_arg = is_illegal.contiguous() if has_illegal else z.new_empty(1, dtype=torch.bool)
    _behavior_entropy_partials_kernel[(n_rows, num_blocks)](
        z,
        m_full.contiguous().to(dtype=torch.float64),
        piv_full.contiguous().to(dtype=torch.int64),
        ill_arg,
        part,
        z.stride(0),
        V=vocab,
        NUM_BLOCKS=num_blocks,
        HAS_ILLEGAL=has_illegal,
        COMPUTE_ENTROPY=compute_entropy,
        COMPUTE_BEH_ENTROPY=compute_beh_entropy,
        BLOCK_V=_BLOCK_V_NORM,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return part.sum(dim=1)


def _finalize_behavior_from_reduced(
    z: torch.Tensor,
    m_full: torch.Tensor,
    piv_full: torch.Tensor,
    tail_full_raw: torch.Tensor,
    tail_beh_raw: torch.Tensor,
    mass_ill: torch.Tensor,
    ent_num_full: torch.Tensor,
    ent_num_beh: torch.Tensor,
    bad_full: torch.Tensor,
    bad_beh: torch.Tensor,
    ill_arg: torch.Tensor | None,
    act_t: torch.Tensor | None,
    *,
    compute_entropy: bool,
    compute_beh_entropy: bool,
) -> dict[str, torch.Tensor | None]:
    n_rows = int(z.shape[0])
    dev = z.device
    nan_vec = torch.full_like(tail_full_raw, float("nan"))

    tail_full = torch.where(bad_full, nan_vec, tail_full_raw)
    mass_full = torch.where(bad_full, nan_vec, 1.0 + tail_full_raw)
    log_z_full = torch.where(bad_full, nan_vec, m_full + torch.log1p(tail_full_raw))
    if compute_entropy:
        ent_full: torch.Tensor | None = torch.where(
            bad_full, nan_vec, torch.log1p(tail_full_raw) + ent_num_full / (1.0 + tail_full_raw)
        )
    else:
        ent_full = None

    if ill_arg is None:
        fallback_rows = torch.zeros(n_rows, dtype=torch.bool, device=dev)
        m_beh, piv_beh, tail_beh, mass_beh, log_z_beh = m_full, piv_full, tail_full, mass_full, log_z_full
        ent_beh = ent_full if compute_beh_entropy else None
    else:
        safe_t = torch.isfinite(m_full) & (~ill_arg[piv_full]) & (mass_ill <= 0.5 * (1.0 + tail_full_raw))
        fallback_rows = ~safe_t

        m_beh = m_full.clone()
        piv_beh = piv_full.clone()
        tail_beh = torch.where(bad_beh, nan_vec, tail_beh_raw)
        mass_beh = torch.where(bad_beh, nan_vec, 1.0 + tail_beh_raw)
        log_z_beh = torch.where(bad_beh, nan_vec, m_beh + torch.log1p(tail_beh_raw))
        ent_beh = (
            torch.where(bad_beh, nan_vec, torch.log1p(tail_beh_raw) + ent_num_beh / (1.0 + tail_beh_raw))
            if compute_beh_entropy
            else None
        )

        if bool(fallback_rows.any().item()):
            fb_idx = torch.nonzero(fallback_rows, as_tuple=False).squeeze(-1)
            z_fb = z.index_select(0, fb_idx).masked_fill(ill_arg.unsqueeze(0), float("-inf"))
            m_fb_raw, piv_fb_raw = z_fb.max(dim=-1)
            m_fb = m_fb_raw.double()
            piv_fb = piv_fb_raw.to(dtype=torch.int64)
            red_fb = _run_behavior_entropy_partials(
                z_fb,
                m_fb,
                piv_fb,
                None,
                compute_entropy=compute_beh_entropy,
                compute_beh_entropy=False,
            )
            bad_fb = (red_fb[:, 5] > 0.0) | (~torch.isfinite(m_fb))
            nan_fb = torch.full_like(m_fb, float("nan"))
            tail_fb = torch.where(bad_fb, nan_fb, red_fb[:, 0])
            mass_fb = torch.where(bad_fb, nan_fb, 1.0 + red_fb[:, 0])
            log_z_fb = torch.where(bad_fb, nan_fb, m_fb + torch.log1p(red_fb[:, 0]))
            m_beh.index_copy_(0, fb_idx, m_fb)
            piv_beh.index_copy_(0, fb_idx, piv_fb)
            tail_beh.index_copy_(0, fb_idx, tail_fb)
            mass_beh.index_copy_(0, fb_idx, mass_fb)
            log_z_beh.index_copy_(0, fb_idx, log_z_fb)
            if compute_beh_entropy and ent_beh is not None:
                ent_fb = torch.where(bad_fb, nan_fb, torch.log1p(red_fb[:, 0]) + red_fb[:, 3] / (1.0 + red_fb[:, 0]))
                ent_beh.index_copy_(0, fb_idx, ent_fb)

    if act_t is not None:
        z_act64 = z.gather(1, act_t.unsqueeze(1)).squeeze(1).double()
        replay_lp: torch.Tensor | None = (z_act64 - m_beh) - torch.log1p(tail_beh)
        if not bool(torch.isfinite(replay_lp).all().item()):
            raise FloatingPointError("Non-finite replay log-probability")
    else:
        replay_lp = None

    return {
        "z_max_full": m_full,
        "pivot_full": piv_full.unsqueeze(-1),
        "tail_full": tail_full,
        "mass_full": mass_full,
        "log_z_full": log_z_full,
        "ent_full": ent_full,
        "z_max_beh": m_beh,
        "pivot_beh": piv_beh.unsqueeze(-1),
        "tail_beh": tail_beh,
        "mass_beh": mass_beh,
        "log_z_beh": log_z_beh,
        "mass_ill": mass_ill,
        "fallback_rows": fallback_rows,
        "ent_beh": ent_beh,
        "replay_lp": replay_lp,
    }


def triton_prepare_behavior_and_entropy(
    logits: torch.Tensor,
    is_illegal: torch.Tensor | None = None,
    *,
    act_ids: torch.Tensor | None = None,
    compute_entropy: bool = True,
    compute_beh_entropy: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Single-pass FP64 shifted-max normalizer + shifted entropy + ``torch.bool`` illegal mask."""
    _require_triton()
    z = _ensure_2d_inner_contiguous(logits, "logits")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device

    if is_illegal is not None:
        if is_illegal.ndim != 1 or int(is_illegal.shape[0]) != vocab or is_illegal.dtype != torch.bool:
            raise ValueError(f"is_illegal must be 1D torch.bool of shape ({vocab},)")
        is_illegal = is_illegal.to(device=dev)
        if bool(is_illegal.all().item()):
            raise ValueError("All vocabulary tokens are marked illegal")

    act_t = None
    if act_ids is not None:
        act_t = act_ids.to(device=dev, dtype=torch.int64)
        if is_illegal is not None and n_rows > 0 and bool(is_illegal[act_t].any().item()):
            raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")

    if n_rows == 0:
        empty_f64 = torch.empty(0, dtype=torch.float64, device=dev)
        empty_piv = torch.empty((0, 1), dtype=torch.int64, device=dev)
        empty_bool = torch.empty(0, dtype=torch.bool, device=dev)
        return {
            "z_max_full": empty_f64,
            "pivot_full": empty_piv,
            "tail_full": empty_f64,
            "mass_full": empty_f64,
            "log_z_full": empty_f64,
            "ent_full": empty_f64 if compute_entropy else None,
            "z_max_beh": empty_f64,
            "pivot_beh": empty_piv,
            "tail_beh": empty_f64,
            "mass_beh": empty_f64,
            "log_z_beh": empty_f64,
            "mass_ill": empty_f64,
            "fallback_rows": empty_bool,
            "ent_beh": empty_f64 if compute_beh_entropy else None,
            "replay_lp": empty_f64 if act_t is not None else None,
        }

    ill_arg = is_illegal if (is_illegal is not None and bool(is_illegal.any().item())) else None
    z_max_raw, piv_raw = z.max(dim=-1)
    m_full = z_max_raw.double()
    piv_full = piv_raw.to(dtype=torch.int64)

    reduced = _run_behavior_entropy_partials(
        z,
        m_full,
        piv_full,
        ill_arg,
        compute_entropy=compute_entropy,
        compute_beh_entropy=compute_beh_entropy,
    )
    bad_full = (reduced[:, 5] > 0.0) | (~torch.isfinite(m_full))
    bad_beh = (reduced[:, 6] > 0.0) | (~torch.isfinite(m_full))
    return _finalize_behavior_from_reduced(
        z,
        m_full,
        piv_full,
        reduced[:, 0],
        reduced[:, 1],
        reduced[:, 2],
        reduced[:, 3],
        reduced[:, 4],
        bad_full,
        bad_beh,
        ill_arg,
        act_t,
        compute_entropy=compute_entropy,
        compute_beh_entropy=compute_beh_entropy,
    )


def triton_fused_pair_stats_and_grads(
    zs: torch.Tensor,
    zt: torch.Tensor,
    *,
    is_illegal: torch.Tensor | None = None,
    act_ids: torch.Tensor | None = None,
    need_rkl: bool = True,
    need_fkl: bool = True,
    need_rkl_grad: bool = True,
    need_fkl_grad: bool = True,
    compute_beh_entropy: bool = False,
) -> dict[str, Any]:
    """2-pass joint ``(zs, zt)`` kernel for student/teacher normalizers, entropies, RKL/FKL & grads."""
    _require_triton()
    from verl.trainer.distillation.numerics import support_correction

    z_s = _ensure_2d_inner_contiguous(zs, "zs")
    z_t_full = _ensure_2d_inner_contiguous(zt, "zt")
    n_rows, v_s = int(z_s.shape[0]), int(z_s.shape[1])
    v_t = int(z_t_full.shape[1])
    dev = z_s.device

    ill_arg = is_illegal.to(device=dev) if (is_illegal is not None and bool(is_illegal.any().item())) else None
    act_t = act_ids.to(device=dev, dtype=torch.int64) if act_ids is not None else None
    if act_t is not None and ill_arg is not None and n_rows > 0 and bool(ill_arg[act_t].any().item()):
        raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")

    if n_rows == 0:
        empty_f64 = torch.empty(0, dtype=torch.float64, device=dev)
        empty_piv = torch.empty((0, 1), dtype=torch.int64, device=dev)
        empty_bool = torch.empty(0, dtype=torch.bool, device=dev)
        empty_g = torch.empty_like(z_s, dtype=torch.float32)
        return {
            "student": {
                "z_max_full": empty_f64,
                "pivot_full": empty_piv,
                "tail_full": empty_f64,
                "mass_full": empty_f64,
                "log_z_full": empty_f64,
                "ent_full": empty_f64,
                "z_max_beh": empty_f64,
                "pivot_beh": empty_piv,
                "tail_beh": empty_f64,
                "mass_beh": empty_f64,
                "log_z_beh": empty_f64,
                "mass_ill": empty_f64,
                "fallback_rows": empty_bool,
                "ent_beh": empty_f64 if compute_beh_entropy else None,
                "replay_lp": empty_f64 if act_t is not None else None,
            },
            "teacher": {
                "z_max_full": empty_f64,
                "pivot_full": empty_piv,
                "tail_full": empty_f64,
                "mass_full": empty_f64,
                "log_z_full": empty_f64,
                "ent_full": empty_f64,
            },
            "rkl": empty_f64 if need_rkl else None,
            "g_rkl": empty_g if (need_rkl and need_rkl_grad) else None,
            "fkl": empty_f64 if need_fkl else None,
            "g_fkl": empty_g.clone() if (need_fkl and need_fkl_grad) else None,
        }

    z_t_shared = z_t_full[:, :v_s]
    ms_raw, piv_s_raw = z_s.max(dim=-1)
    mt_raw, piv_t_raw = z_t_shared.max(dim=-1)
    m_s = ms_raw.double().contiguous()
    piv_s = piv_s_raw.to(dtype=torch.int64).contiguous()
    m_t = mt_raw.double().contiguous()
    piv_t = piv_t_raw.to(dtype=torch.int64).contiguous()

    zt_at_pivs = z_t_shared.gather(1, piv_s.unsqueeze(1)).squeeze(1).double().contiguous()
    zs_at_pivt = z_s.gather(1, piv_t.unsqueeze(1)).squeeze(1).double().contiguous()

    num_blocks = triton.cdiv(v_s, _BLOCK_V_NORM)
    part1 = torch.empty((n_rows, num_blocks, 12), dtype=torch.float64, device=dev)
    ill_ptr = ill_arg.contiguous() if ill_arg is not None else z_s.new_empty(1, dtype=torch.bool)

    _pair_stats_partials_kernel[(n_rows, num_blocks)](
        z_s,
        z_t_shared,
        m_s,
        piv_s,
        zt_at_pivs,
        m_t,
        piv_t,
        zs_at_pivt,
        ill_ptr,
        part1,
        z_s.stride(0),
        z_t_shared.stride(0),
        V=v_s,
        NUM_BLOCKS=num_blocks,
        HAS_ILLEGAL=(ill_arg is not None),
        COMPUTE_BEH_ENTROPY=compute_beh_entropy,
        NEED_RKL=need_rkl,
        NEED_FKL=need_fkl,
        BLOCK_V=_BLOCK_V_NORM,
        num_warps=8,
        enable_fp_fusion=False,
    )
    red1 = part1.sum(dim=1)
    bad_s_full = (red1[:, 5] > 0.0) | (~torch.isfinite(m_s))
    bad_s_beh = (red1[:, 6] > 0.0) | (~torch.isfinite(m_s))
    student_res = _finalize_behavior_from_reduced(
        z_s,
        m_s,
        piv_s,
        red1[:, 0],
        red1[:, 1],
        red1[:, 2],
        red1[:, 3],
        red1[:, 4],
        bad_s_full,
        bad_s_beh,
        ill_arg,
        act_t,
        compute_entropy=True,
        compute_beh_entropy=compute_beh_entropy,
    )

    tail_t_sh = red1[:, 7]
    ent_num_t_sh = red1[:, 8]
    bad_t_sh = (red1[:, 11] > 0.0) | (~torch.isfinite(m_t))
    mass_t_sh = 1.0 + tail_t_sh
    ln_t_sh = torch.log1p(tail_t_sh)
    log_z_t_sh = m_t + ln_t_sh

    if v_t == v_s:
        nan_t = torch.full_like(m_t, float("nan"))
        m_t_full = m_t
        piv_t_full = piv_t
        tail_t_full = torch.where(bad_t_sh, nan_t, tail_t_sh)
        mass_t_full = torch.where(bad_t_sh, nan_t, mass_t_sh)
        log_z_t_full = torch.where(bad_t_sh, nan_t, log_z_t_sh)
        ent_t_full = torch.where(bad_t_sh, nan_t, ln_t_sh + ent_num_t_sh / mass_t_sh)
        supp_corr = None
    else:
        # Combine exact shared teacher stats with the small extra teacher tail (V_t - V_s).
        z_ex = z_t_full[:, v_s:].double()
        ex_bad = torch.isnan(z_ex).any(dim=-1) | torch.isposinf(z_ex).any(dim=-1)
        m_ex, piv_ex_rel = z_ex.max(dim=-1)
        ex_wins = m_ex > m_t
        m_t_full = torch.where(ex_wins, m_ex, m_t)
        piv_t_full = torch.where(ex_wins, piv_ex_rel + v_s, piv_t)
        sh_has_bad = red1[:, 11] > 0.0
        sh_fin = torch.isfinite(m_t)
        bad_t_full = sh_has_bad | ex_bad | (~torch.isfinite(m_t_full))
        # Re-scale shared and extra parts cleanly around m_t_full without (+inf) * 0.0 = NaN.
        m_t_safe = torch.where(sh_fin, m_t, m_t_full)
        scale_sh = torch.where(
            sh_fin,
            torch.where(ex_wins, torch.exp(m_t_safe - m_t_full), torch.ones_like(m_t)),
            torch.zeros_like(m_t),
        )
        sh_mass_scaled = torch.where(sh_fin, mass_t_sh * scale_sh, torch.zeros_like(m_t))
        sh_ent_scaled = torch.where(
            sh_fin,
            (ent_num_t_sh + mass_t_sh * (m_t_full - m_t_safe)) * scale_sh,
            torch.zeros_like(m_t),
        )
        ex_shift = z_ex - m_t_full.unsqueeze(-1)
        w_ex = ex_shift.exp()
        # Explicitly mask out the winning extra pivot so tiny extra tails preserve full 53-bit precision.
        ex_cols = torch.arange(v_t - v_s, device=dev).unsqueeze(0)
        is_ex_piv = ex_wins.unsqueeze(-1) & (ex_cols == piv_ex_rel.unsqueeze(-1))
        ex_tail = torch.where(is_ex_piv, torch.zeros_like(w_ex), w_ex).sum(dim=-1)
        ex_ent_num = torch.where((w_ex > 0.0) & torch.isfinite(ex_shift), -w_ex * ex_shift, torch.zeros_like(w_ex)).sum(
            dim=-1
        )
        tail_t_raw = torch.where(ex_wins, sh_mass_scaled + ex_tail, tail_t_sh + ex_tail)
        nan_t = torch.full_like(m_t_full, float("nan"))
        tail_t_full = torch.where(bad_t_full, nan_t, tail_t_raw)
        mass_t_full = torch.where(bad_t_full, nan_t, 1.0 + tail_t_raw)
        log_z_t_full = torch.where(bad_t_full, nan_t, m_t_full + torch.log1p(tail_t_raw))
        ent_t_full = torch.where(
            bad_t_full, nan_t, torch.log1p(tail_t_raw) + (sh_ent_scaled + ex_ent_num) / (1.0 + tail_t_raw)
        )
        supp_corr = support_correction(z_t_full.double(), v_s)

    teacher_res = {
        "z_max_full": m_t_full,
        "pivot_full": piv_t_full.unsqueeze(-1),
        "tail_full": tail_t_full,
        "mass_full": mass_t_full,
        "log_z_full": log_z_t_full,
        "ent_full": ent_t_full,
    }

    rkl_val = None
    g_rkl = None
    fkl_val = None
    g_fkl = None
    if need_rkl or need_fkl:
        mass_s = 1.0 + red1[:, 0]
        ln_s = torch.log1p(red1[:, 0]).contiguous()
        mu_p = (red1[:, 9] / mass_s).contiguous()
        mu_q = (red1[:, 10] / mass_t_sh).contiguous()
        do_rkl_g = bool(need_rkl and need_rkl_grad)
        do_fkl_g = bool(need_fkl and need_fkl_grad)
        g_rkl = torch.empty_like(z_s, dtype=torch.float32) if do_rkl_g else None
        g_fkl = torch.empty_like(z_s, dtype=torch.float32) if do_fkl_g else None
        rkl_val = torch.empty(n_rows, dtype=torch.float64, device=dev) if need_rkl else None
        fkl_val = torch.empty(n_rows, dtype=torch.float64, device=dev) if need_fkl else None
        part2 = torch.empty((n_rows, num_blocks, 12), dtype=torch.float64, device=dev)

        grkl_ptr = g_rkl if do_rkl_g else z_s
        gfkl_ptr = g_fkl if do_fkl_g else z_s
        vrkl_ptr = rkl_val if need_rkl else m_s
        vfkl_ptr = fkl_val if need_fkl else m_t

        _pair_losses_grads_apply_kernel[(n_rows, num_blocks)](
            z_s,
            z_t_shared,
            m_s,
            ln_s,
            piv_s,
            zt_at_pivs,
            mu_p,
            m_t,
            ln_t_sh.contiguous(),
            piv_t,
            zs_at_pivt,
            mu_q,
            grkl_ptr,
            gfkl_ptr,
            part2,
            z_s.stride(0),
            z_t_shared.stride(0),
            grkl_ptr.stride(0),
            gfkl_ptr.stride(0),
            V=v_s,
            NUM_BLOCKS=num_blocks,
            NEED_RKL=need_rkl,
            NEED_RKL_GRAD=do_rkl_g,
            NEED_FKL=need_fkl,
            NEED_FKL_GRAD=do_fkl_g,
            BLOCK_V=_BLOCK_V_NORM,
            num_warps=8,
            enable_fp_fusion=False,
        )
        _pair_losses_grads_finish_kernel[(n_rows,)](
            part2,
            piv_s,
            grkl_ptr,
            gfkl_ptr,
            vrkl_ptr,
            vfkl_ptr,
            grkl_ptr.stride(0),
            gfkl_ptr.stride(0),
            NUM_BLOCKS=num_blocks,
            NEED_RKL=need_rkl,
            NEED_RKL_GRAD=do_rkl_g,
            NEED_FKL=need_fkl,
            NEED_FKL_GRAD=do_fkl_g,
            BLOCK_P=max(16, triton.next_power_of_2(num_blocks)),
            enable_fp_fusion=False,
        )
        if need_rkl and rkl_val is not None and supp_corr is not None:
            rkl_val = rkl_val + supp_corr

    return {
        "student": student_res,
        "teacher": teacher_res,
        "rkl": rkl_val,
        "g_rkl": g_rkl,
        "fkl": fkl_val,
        "g_fkl": g_fkl,
    }


def fused_shifted_entropy_rows(
    logits: torch.Tensor,
    *,
    is_illegal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass FP64 shifted row entropy for FP32 or FP64 CUDA logits."""
    _require_triton()
    has_illegal = is_illegal is not None
    res = triton_prepare_behavior_and_entropy(
        logits,
        is_illegal=is_illegal,
        act_ids=None,
        compute_entropy=not has_illegal,
        compute_beh_entropy=has_illegal,
    )
    out = res["ent_beh"] if has_illegal else res["ent_full"]
    assert out is not None
    return out


# ---------------------------------------------------------------------------
# Kernel 2 Host Launchers: Unified 1-Pass Tangent Contractions
# ---------------------------------------------------------------------------


def triton_fused_tangent_contractions(
    zs: torch.Tensor,
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    *,
    m_beh: torch.Tensor | None = None,
    piv_beh: torch.Tensor | None = None,
    mass_beh: torch.Tensor | None = None,
    is_illegal: torch.Tensor | None = None,
    act_ids: torch.Tensor | None = None,
    m_full: torch.Tensor | None = None,
    piv_full: torch.Tensor | None = None,
    mass_full: torch.Tensor | None = None,
    g_rkl: torch.Tensor | None = None,
    g_fkl: torch.Tensor | None = None,
    g_term: torch.Tensor | None = None,
    need_full_mean_rel: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Unified single-pass FP64 tangent contractions over up to 8 directions per launch."""
    _require_triton()
    z = _ensure_2d_inner_contiguous(zs, "zs")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device
    dz_3d = _as_3d_dz(dz_k, (n_rows, vocab), device=dev, dtype=z.dtype)
    k_total = int(dz_3d.shape[0])

    need_beh = m_beh is not None and piv_beh is not None and mass_beh is not None
    need_full = need_full_mean_rel
    has_rkl = g_rkl is not None
    has_fkl = g_fkl is not None
    has_term = g_term is not None

    if need_full and (m_full is None or piv_full is None or mass_full is None):
        raise ValueError("need_full_mean_rel=True requires m_full, piv_full, and mass_full")
    if (has_rkl or has_fkl or has_term) and piv_full is None:
        piv_full = piv_beh if piv_beh is not None else z.argmax(dim=-1, keepdim=True).to(dtype=torch.int64)

    act_t = None
    if act_ids is not None:
        if not need_beh:
            raise ValueError("act_ids requires behavior normalizer statistics (m_beh, piv_beh, mass_beh)")
        act_t = act_ids.to(device=dev, dtype=torch.int64)
        if is_illegal is not None and n_rows > 0 and bool(is_illegal[act_t].any().item()):
            raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")

    if n_rows == 0 or k_total == 0:
        empty = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev)
        return {
            "mean_rel_beh": empty if need_beh else None,
            "xi": empty if act_t is not None else None,
            "mean_rel_full": empty if need_full else None,
            "dir_rkl": empty if has_rkl else None,
            "dir_fkl": empty if has_fkl else None,
            "dir_term": empty if has_term else None,
            "dz_piv_beh": empty if need_beh else None,
            "dz_piv_full": empty if (need_full or has_rkl or has_fkl or has_term) else None,
        }

    piv_beh_2d = None if piv_beh is None else piv_beh.reshape(n_rows, 1).to(device=dev, dtype=torch.int64)
    piv_full_2d = None if piv_full is None else piv_full.reshape(n_rows, 1).to(device=dev, dtype=torch.int64)
    m_beh_c = (
        m_beh.to(device=dev, dtype=torch.float64).contiguous()
        if m_beh is not None
        else z.new_empty(1, dtype=torch.float64)
    )
    m_full_c = (
        m_full.to(device=dev, dtype=torch.float64).contiguous()
        if m_full is not None
        else z.new_empty(1, dtype=torch.float64)
    )
    mass_beh_c = None if mass_beh is None else mass_beh.to(device=dev, dtype=torch.float64)
    mass_full_c = None if mass_full is None else mass_full.to(device=dev, dtype=torch.float64)

    has_illegal = is_illegal is not None and bool(is_illegal.any().item())
    ill_arg = is_illegal.to(device=dev).contiguous() if has_illegal else z.new_empty(1, dtype=torch.bool)
    rkl_arg = _ensure_2d_inner_contiguous(g_rkl, "g_rkl") if has_rkl else z
    fkl_arg = _ensure_2d_inner_contiguous(g_fkl, "g_fkl") if has_fkl else z
    term_arg = _ensure_2d_inner_contiguous(g_term, "g_term") if has_term else z

    num_blocks = triton.cdiv(vocab, _BLOCK_V_CONTR)
    out_mean_beh = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if need_beh else None
    out_xi = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if act_t is not None else None
    out_mean_full = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if need_full else None
    out_rkl = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if has_rkl else None
    out_fkl = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if has_fkl else None
    out_term = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if has_term else None
    out_piv_beh = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if need_beh else None
    need_piv_full = need_full or has_rkl or has_fkl or has_term
    out_piv_full = torch.empty((n_rows, k_total), dtype=torch.float64, device=dev) if need_piv_full else None

    for k0 in range(0, k_total, _DIR_CHUNK):
        k1 = min(k_total, k0 + _DIR_CHUNK)
        k_cur = k1 - k0

        if need_beh:
            assert piv_beh_2d is not None and out_piv_beh is not None
            idx_beh = piv_beh_2d.unsqueeze(0).expand(k_cur, n_rows, 1)
            dz_piv_beh_grp = dz_3d[k0:k1].gather(2, idx_beh).squeeze(2).transpose(0, 1).double().contiguous()
            out_piv_beh[:, k0:k1] = dz_piv_beh_grp
        else:
            dz_piv_beh_grp = z.new_empty(1, dtype=torch.float64)

        if need_piv_full:
            assert piv_full_2d is not None and out_piv_full is not None
            idx_full = piv_full_2d.unsqueeze(0).expand(k_cur, n_rows, 1)
            dz_piv_full_grp = dz_3d[k0:k1].gather(2, idx_full).squeeze(2).transpose(0, 1).double().contiguous()
            out_piv_full[:, k0:k1] = dz_piv_full_grp
        else:
            dz_piv_full_grp = z.new_empty(1, dtype=torch.float64)

        part = torch.empty((n_rows, num_blocks, k_cur, 5), dtype=torch.float64, device=dev)
        _fused_tangent_contractions_kernel[(n_rows, num_blocks)](
            z,
            ill_arg,
            m_beh_c,
            m_full_c,
            rkl_arg,
            fkl_arg,
            term_arg,
            dz_3d,
            dz_piv_beh_grp,
            dz_piv_full_grp,
            part,
            z.stride(0),
            rkl_arg.stride(0),
            fkl_arg.stride(0),
            term_arg.stride(0),
            dz_3d.stride(0),
            dz_3d.stride(1),
            k0,
            V=vocab,
            NUM_BLOCKS=num_blocks,
            K_CUR=k_cur,
            NEED_BEH=need_beh,
            NEED_FULL=need_full,
            HAS_ILLEGAL=has_illegal,
            HAS_RKL=has_rkl,
            HAS_FKL=has_fkl,
            HAS_TERM=has_term,
            BLOCK_V=_BLOCK_V_CONTR,
            num_warps=8,
            enable_fp_fusion=False,
        )
        red = part.sum(dim=1)
        if need_beh and out_mean_beh is not None and mass_beh_c is not None:
            mr_beh = red[:, :, 0] / mass_beh_c.unsqueeze(-1)
            out_mean_beh[:, k0:k1] = mr_beh
            if act_t is not None and out_xi is not None:
                idx_act = act_t.view(1, n_rows, 1).expand(k_cur, n_rows, 1)
                dz_act_grp = dz_3d[k0:k1].gather(2, idx_act).squeeze(2).transpose(0, 1).double()
                out_xi[:, k0:k1] = (dz_act_grp - dz_piv_beh_grp) - mr_beh
        if need_full and out_mean_full is not None and mass_full_c is not None:
            out_mean_full[:, k0:k1] = red[:, :, 1] / mass_full_c.unsqueeze(-1)
        if has_rkl and out_rkl is not None:
            out_rkl[:, k0:k1] = red[:, :, 2]
        if has_fkl and out_fkl is not None:
            out_fkl[:, k0:k1] = red[:, :, 3]
        if has_term and out_term is not None:
            out_term[:, k0:k1] = red[:, :, 4]

    return {
        "mean_rel_beh": out_mean_beh,
        "xi": out_xi,
        "mean_rel_full": out_mean_full,
        "dir_rkl": out_rkl,
        "dir_fkl": out_fkl,
        "dir_term": out_term,
        "dz_piv_beh": out_piv_beh,
        "dz_piv_full": out_piv_full,
    }


def fused_shifted_pivot_mean_rel(
    logits: torch.Tensor,
    dz_k: torch.Tensor,
    normalizer: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton ``(dz_piv64 [C, 1], mean_rel [C]) = E_p[dz - dz_piv]``."""
    _require_triton()
    res = triton_fused_tangent_contractions(
        logits,
        [dz_k],
        m_beh=normalizer.z_max,
        piv_beh=normalizer.pivot,
        mass_beh=normalizer.z_sum,
        is_illegal=normalizer.is_illegal,
    )
    dz_piv = res["dz_piv_beh"]
    mean_rel = res["mean_rel_beh"]
    assert dz_piv is not None and mean_rel is not None
    return dz_piv, mean_rel.squeeze(-1)


def fused_shifted_pivot_xi(
    dz_k: torch.Tensor,
    normalizer: Any,
    act_ids: torch.Tensor,
    *,
    logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Triton shift-invariant behavior score ``xi [C]`` in FP64."""
    _require_triton()
    z = logits if logits is not None else getattr(normalizer, "logits", None)
    if z is None:
        raise ValueError("fused_shifted_pivot_xi requires logits attached to normalizer or passed explicitly")
    res = triton_fused_tangent_contractions(
        z,
        [dz_k],
        m_beh=normalizer.z_max,
        piv_beh=normalizer.pivot,
        mass_beh=normalizer.z_sum,
        is_illegal=normalizer.is_illegal,
        act_ids=act_ids,
    )
    xi = res["xi"]
    assert xi is not None
    return xi.squeeze(-1)


# ---------------------------------------------------------------------------
# Kernel 3 Host Launchers: Block-Triton FP64 Signed GN Hessian
# ---------------------------------------------------------------------------


def _unpack_diag_tri(tri: torch.Tensor, out: torch.Tensor, k0: int, k_cur: int) -> None:
    idx = 0
    for a in range(k_cur):
        for b in range(a, k_cur):
            vals = tri[:, idx]
            out[:, k0 + a, k0 + b] = vals
            if a != b:
                out[:, k0 + b, k0 + a] = vals
            idx += 1


def triton_signed_gn_hessian(
    zs: torch.Tensor,
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    normalizer_s: Any,
    *,
    g_rkl: torch.Tensor | None = None,
    mode: str = "rkl",
    mean_rel: torch.Tensor | None = None,
    dz_piv: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-Triton FP64 signed RKL (``p + g_rkl``) and/or FKL (``p``) GN Hessian."""
    _require_triton()
    if mode not in ("rkl", "fkl", "both"):
        raise ValueError(f"mode must be 'rkl', 'fkl', or 'both', got {mode!r}")
    compute_rkl = mode in ("rkl", "both")
    compute_fkl = mode in ("fkl", "both")

    z = _ensure_2d_inner_contiguous(zs, "zs")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device
    dz_3d = _as_3d_dz(dz_k, (n_rows, vocab), device=dev, dtype=z.dtype)
    k_total = int(dz_3d.shape[0])

    if compute_rkl:
        if g_rkl is None:
            raise ValueError(f"mode={mode!r} requires g_rkl")
        g_arg = _ensure_2d_inner_contiguous(g_rkl, "g_rkl")
    else:
        g_arg = z

    if n_rows == 0 or k_total == 0:
        empty = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev)
        return (empty, empty.clone()) if mode == "both" else empty

    is_illegal = normalizer_s.is_illegal
    has_illegal = is_illegal is not None and bool(is_illegal.any().item())
    ill_arg = is_illegal.to(device=dev).contiguous() if has_illegal else z.new_empty(1, dtype=torch.bool)
    m_full = normalizer_s.z_max.to(device=dev, dtype=torch.float64).contiguous()
    inv_z_sum = (1.0 / normalizer_s.z_sum.to(device=dev, dtype=torch.float64)).contiguous()
    piv_2d = normalizer_s.pivot.reshape(n_rows, 1).to(device=dev, dtype=torch.int64)

    if mean_rel is None:
        if has_illegal:
            c_res = triton_fused_tangent_contractions(
                z,
                dz_3d,
                m_beh=normalizer_s.z_max,
                piv_beh=piv_2d,
                mass_beh=normalizer_s.z_sum,
                is_illegal=is_illegal,
            )
            mean_rel_c = c_res["mean_rel_beh"]
            dz_piv_c = c_res["dz_piv_beh"]
        else:
            c_res = triton_fused_tangent_contractions(
                z,
                dz_3d,
                m_full=normalizer_s.z_max,
                piv_full=piv_2d,
                mass_full=normalizer_s.z_sum,
                need_full_mean_rel=True,
            )
            mean_rel_c = c_res["mean_rel_full"]
            dz_piv_c = c_res["dz_piv_full"]
        assert mean_rel_c is not None and dz_piv_c is not None
    else:
        mean_rel_c = mean_rel.to(device=dev, dtype=torch.float64)
        if dz_piv is None:
            idx_piv = piv_2d.unsqueeze(0).expand(k_total, n_rows, 1)
            dz_piv_c = dz_3d.gather(2, idx_piv).squeeze(2).transpose(0, 1).double()
        else:
            dz_piv_c = dz_piv.to(device=dev, dtype=torch.float64)

    num_blocks = triton.cdiv(vocab, _BLOCK_V_GN)
    out_rkl = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev) if compute_rkl else None
    out_fkl = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev) if compute_fkl else None
    dummy_part = z.new_empty(1, dtype=torch.float64)

    # Diagonal blocks (chunk size 8 => K <= 8 runs in ONE pass reading zs & g_rkl ONCE!).
    for k0 in range(0, k_total, _DIR_CHUNK):
        k1 = min(k_total, k0 + _DIR_CHUNK)
        k_cur = k1 - k0
        num_tri = k_cur * (k_cur + 1) // 2
        piv_grp = dz_piv_c[:, k0:k1].contiguous()
        mu_grp = mean_rel_c[:, k0:k1].contiguous()
        part_rkl = (
            torch.empty((n_rows, num_blocks, num_tri), dtype=torch.float64, device=dev) if compute_rkl else dummy_part
        )
        part_fkl = (
            torch.empty((n_rows, num_blocks, num_tri), dtype=torch.float64, device=dev) if compute_fkl else dummy_part
        )
        _signed_gn_diag_block_kernel[(n_rows, num_blocks)](
            z,
            g_arg,
            ill_arg,
            m_full,
            inv_z_sum,
            dz_3d,
            piv_grp,
            mu_grp,
            part_rkl,
            part_fkl,
            z.stride(0),
            g_arg.stride(0),
            dz_3d.stride(0),
            dz_3d.stride(1),
            k0,
            V=vocab,
            NUM_BLOCKS=num_blocks,
            K_CUR=k_cur,
            NUM_TRI=num_tri,
            COMPUTE_RKL=compute_rkl,
            COMPUTE_FKL=compute_fkl,
            HAS_ILLEGAL=has_illegal,
            BLOCK_V=_BLOCK_V_GN,
            num_warps=8,
            enable_fp_fusion=False,
        )
        if compute_rkl and out_rkl is not None:
            _unpack_diag_tri(part_rkl.sum(dim=1), out_rkl, k0, k_cur)
        if compute_fkl and out_fkl is not None:
            _unpack_diag_tri(part_fkl.sum(dim=1), out_fkl, k0, k_cur)

    # Off-diagonal direction blocks (only triggered when K > 8):
    for a0 in range(0, k_total, _DIR_CHUNK):
        a1 = min(k_total, a0 + _DIR_CHUNK)
        k_a = a1 - a0
        piv_a = dz_piv_c[:, a0:a1].contiguous()
        mu_a = mean_rel_c[:, a0:a1].contiguous()
        for b0 in range(a1, k_total, _DIR_CHUNK):
            b1 = min(k_total, b0 + _DIR_CHUNK)
            k_b = b1 - b0
            piv_b = dz_piv_c[:, b0:b1].contiguous()
            mu_b = mean_rel_c[:, b0:b1].contiguous()
            part_rkl = (
                torch.empty((n_rows, num_blocks, k_a, k_b), dtype=torch.float64, device=dev)
                if compute_rkl
                else dummy_part
            )
            part_fkl = (
                torch.empty((n_rows, num_blocks, k_a, k_b), dtype=torch.float64, device=dev)
                if compute_fkl
                else dummy_part
            )
            _signed_gn_offdiag_block_kernel[(n_rows, num_blocks)](
                z,
                g_arg,
                ill_arg,
                m_full,
                inv_z_sum,
                dz_3d,
                piv_a,
                mu_a,
                piv_b,
                mu_b,
                part_rkl,
                part_fkl,
                z.stride(0),
                g_arg.stride(0),
                dz_3d.stride(0),
                dz_3d.stride(1),
                a0,
                b0,
                V=vocab,
                NUM_BLOCKS=num_blocks,
                K_A=k_a,
                K_B=k_b,
                COMPUTE_RKL=compute_rkl,
                COMPUTE_FKL=compute_fkl,
                HAS_ILLEGAL=has_illegal,
                BLOCK_V=_BLOCK_V_GN,
                num_warps=8,
                enable_fp_fusion=False,
            )
            if compute_rkl and out_rkl is not None:
                blk_rkl = part_rkl.sum(dim=1)
                out_rkl[:, a0:a1, b0:b1] = blk_rkl
                out_rkl[:, b0:b1, a0:a1] = blk_rkl.transpose(1, 2)
            if compute_fkl and out_fkl is not None:
                blk_fkl = part_fkl.sum(dim=1)
                out_fkl[:, a0:a1, b0:b1] = blk_fkl
                out_fkl[:, b0:b1, a0:a1] = blk_fkl.transpose(1, 2)

    if mode == "both":
        assert out_rkl is not None and out_fkl is not None
        return out_rkl, out_fkl
    return out_rkl if mode == "rkl" else out_fkl  # type: ignore[return-value]


def fused_rkl_gn_hessian_chunk(
    zs: torch.Tensor,
    g_rkl: torch.Tensor,
    dz_list: torch.Tensor | Sequence[torch.Tensor],
    normalizer_s: Any,
    *,
    mean_rel: torch.Tensor | None = None,
    dz_piv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Wrapper returning signed FP64 RKL GN Hessian ``[C, K, K]``."""
    out = triton_signed_gn_hessian(zs, dz_list, normalizer_s, g_rkl=g_rkl, mode="rkl", mean_rel=mean_rel, dz_piv=dz_piv)
    assert isinstance(out, torch.Tensor)
    return out


def fused_fkl_gn_hessian_chunk(
    zs: torch.Tensor,
    dz_list: torch.Tensor | Sequence[torch.Tensor],
    normalizer_s: Any,
    *,
    mean_rel: torch.Tensor | None = None,
    dz_piv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Wrapper returning FP64 FKL Fisher/GN Hessian ``[C, K, K]``."""
    out = triton_signed_gn_hessian(zs, dz_list, normalizer_s, g_rkl=None, mode="fkl", mean_rel=mean_rel, dz_piv=dz_piv)
    assert isinstance(out, torch.Tensor)
    return out


# ---------------------------------------------------------------------------
# Kernel 4 Host Launcher: Compensated expm1 FKL + FP64 Zero-Sum Pivot Grad
# ---------------------------------------------------------------------------


def fused_stable_fkl_rows(
    zs: torch.Tensor,
    zt: torch.Tensor,
    *,
    need_grad: bool = False,
    normalizer_s: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused CUDA ``fp32_fast`` forward KL ``KL(q(.|V_s) || p)`` and optional ``expm1`` gradient."""
    _require_triton()
    from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

    n_rows, v_s = int(zs.shape[0]), int(zs.shape[1])
    if n_rows == 0:
        empty_v = torch.empty(0, dtype=torch.float64, device=zs.device)
        return empty_v, (torch.empty_like(zs) if need_grad else None)

    zs_c = zs.contiguous()
    zt_c = zt[:, :v_s].contiguous()
    neg_gap = difference(zt_c, zs_c)
    fkl_f32, _, sq = weighted_rows(zt_c, neg_gap, torch.float32, gradient=False)
    fkl64 = fkl_f32.double()

    if not need_grad:
        return fkl64, None

    norm_ill = None if normalizer_s is None else getattr(normalizer_s, "is_illegal", None)
    can_reuse_norm = normalizer_s is not None and (norm_ill is None or not bool(norm_ill.any().item()))
    if can_reuse_norm:
        mp = normalizer_s.z_max.to(device=zs.device, dtype=torch.float64).contiguous()
        tail_s = getattr(normalizer_s, "tail", None)
        if tail_s is not None:
            np_val = torch.log1p(tail_s.to(device=zs.device, dtype=torch.float64)).contiguous()
        else:
            np_val = (normalizer_s.log_z - normalizer_s.z_max).to(device=zs.device, dtype=torch.float64).contiguous()
        piv_s = normalizer_s.pivot.reshape(n_rows).to(device=zs.device, dtype=torch.int64).contiguous()
    else:
        norm_s = triton_prepare_behavior_and_entropy(
            zs_c, is_illegal=None, act_ids=None, compute_entropy=False, compute_beh_entropy=False
        )
        mp = norm_s["z_max_full"]
        tail_s = norm_s["tail_full"]
        piv_s_2d = norm_s["pivot_full"]
        assert mp is not None and tail_s is not None and piv_s_2d is not None
        np_val = torch.log1p(tail_s).contiguous()
        piv_s = piv_s_2d.reshape(n_rows).contiguous()

    num_blocks = triton.cdiv(v_s, _BLOCK_V_FKL)
    grad = torch.empty_like(zs_c, dtype=torch.float32)
    part = torch.empty((n_rows, num_blocks), dtype=torch.float64, device=zs.device)

    _fkl_grad_apply_kernel[(n_rows, num_blocks)](
        zs_c,
        zt_c,
        neg_gap,
        mp,
        np_val,
        sq.contiguous(),
        fkl64.contiguous(),
        piv_s,
        grad,
        part,
        zs_c.stride(0),
        zt_c.stride(0),
        neg_gap.stride(0),
        grad.stride(0),
        V=v_s,
        NUM_BLOCKS=num_blocks,
        BLOCK_V=_BLOCK_V_FKL,
        num_warps=8,
        enable_fp_fusion=False,
    )
    _fkl_grad_finish_kernel[(n_rows,)](
        part,
        piv_s,
        grad,
        grad.stride(0),
        NUM_BLOCKS=num_blocks,
        BLOCK_P=max(16, triton.next_power_of_2(num_blocks)),
        enable_fp_fusion=False,
    )
    return fkl64, grad


__all__ = [
    "fused_fkl_gn_hessian_chunk",
    "fused_rkl_gn_hessian_chunk",
    "fused_shifted_entropy_rows",
    "fused_shifted_pivot_mean_rel",
    "fused_shifted_pivot_xi",
    "fused_stable_fkl_rows",
    "is_triton_available",
    "triton_fused_pair_stats_and_grads",
    "triton_fused_tangent_contractions",
    "triton_prepare_behavior_and_entropy",
    "triton_signed_gn_hessian",
]
