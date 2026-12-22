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
  2. ``triton_fused_tangent_contractions`` / ``fused_shifted_pivot_xi`` /
     ``fused_shifted_pivot_mean_rel``:
     Single-pass multi-direction (`K <= 4` per launch) ``xi``, full-vocab
     ``mean_rel`` (for division-free disagreement adjoint), and zero-sum pivot
     mode contractions (``g_rkl``, ``g_fkl``, ``g_term``).
  3. ``triton_signed_gn_hessian`` / ``fused_rkl_gn_hessian_chunk`` /
     ``fused_fkl_gn_hessian_chunk``:
     Block-Triton FP64 signed Gauss-Newton Hessian using ``p + g_rkl`` directly
     (never ``sqrt`` Gram factorization) with zero ``[C, K, V]`` extra VRAM.
  4. ``fused_stable_fkl_rows``:
     Compensated ``expm1`` FKL logit gradient with FP64 zero-sum pivot
     reconstruction, skipping redundant RKL and diagnostic passes.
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


def is_triton_available() -> bool:
    """Return True if Triton and CUDA libdevice math intrinsics imported cleanly."""
    return _TRITON_AVAILABLE


if _TRITON_AVAILABLE:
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
    # Kernel 2: Unified 1-Pass Tangent Contractions (xi + dlosses + mean_rel_full)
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
        DZ0,
        DZ1,
        DZ2,
        DZ3,
        DZ_PIV_BEH,
        DZ_PIV_FULL,
        PART,
        stride_z_row,
        stride_rkl_row,
        stride_fkl_row,
        stride_term_row,
        stride_dz0_row,
        stride_dz1_row,
        stride_dz2_row,
        stride_dz3_row,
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

        if HAS_RKL:
            g_rkl = tl.load(G_RKL + row * stride_rkl_row + col, mask=valid, other=0.0).to(tl.float64)
        else:
            g_rkl = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if HAS_FKL:
            g_fkl = tl.load(G_FKL + row * stride_fkl_row + col, mask=valid, other=0.0).to(tl.float64)
        else:
            g_fkl = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if HAS_TERM:
            g_term = tl.load(G_TERM + row * stride_term_row + col, mask=valid, other=0.0).to(tl.float64)
        else:
            g_term = tl.zeros((BLOCK_V,), dtype=tl.float64)

        for k in tl.static_range(0, K_CUR):
            if k == 0:
                dz = tl.load(DZ0 + row * stride_dz0_row + col, mask=valid, other=0.0).to(tl.float64)
            elif k == 1:
                dz = tl.load(DZ1 + row * stride_dz1_row + col, mask=valid, other=0.0).to(tl.float64)
            elif k == 2:
                dz = tl.load(DZ2 + row * stride_dz2_row + col, mask=valid, other=0.0).to(tl.float64)
            else:
                dz = tl.load(DZ3 + row * stride_dz3_row + col, mask=valid, other=0.0).to(tl.float64)

            if NEED_BEH:
                piv_beh_v = tl.load(DZ_PIV_BEH + row * K_CUR + k).to(tl.float64)
                dz_rel_beh = tl.where(valid, dz - piv_beh_v, 0.0)
                acc_beh = tl.sum(w_beh * dz_rel_beh, axis=0)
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
    # Kernel 3: Block-Triton FP64 Signed GN Hessian (p + g_rkl and/or p)
    # -----------------------------------------------------------------------

    @triton.jit
    def _signed_gn_diag_block_kernel(
        Z,
        G_RKL,
        ILL,
        M_FULL,
        INV_Z_SUM,
        DZ0,
        DZ1,
        DZ2,
        DZ3,
        DZ_PIV,
        MEAN_REL,
        PART_RKL,
        PART_FKL,
        stride_z_row,
        stride_g_row,
        stride_dz0_row,
        stride_dz1_row,
        stride_dz2_row,
        stride_dz3_row,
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

        # Two separate FP64 subtractions preserve shift invariance under +1e4 dz shifts.
        piv0 = tl.load(DZ_PIV + row * K_CUR + 0).to(tl.float64)
        mu0 = tl.load(MEAN_REL + row * K_CUR + 0).to(tl.float64)
        u0 = tl.where(
            valid, (tl.load(DZ0 + row * stride_dz0_row + col, mask=valid, other=0.0).to(tl.float64) - piv0) - mu0, 0.0
        )

        if K_CUR > 1:
            piv1 = tl.load(DZ_PIV + row * K_CUR + 1).to(tl.float64)
            mu1 = tl.load(MEAN_REL + row * K_CUR + 1).to(tl.float64)
            u1 = tl.where(
                valid,
                (tl.load(DZ1 + row * stride_dz1_row + col, mask=valid, other=0.0).to(tl.float64) - piv1) - mu1,
                0.0,
            )
        else:
            u1 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if K_CUR > 2:
            piv2 = tl.load(DZ_PIV + row * K_CUR + 2).to(tl.float64)
            mu2 = tl.load(MEAN_REL + row * K_CUR + 2).to(tl.float64)
            u2 = tl.where(
                valid,
                (tl.load(DZ2 + row * stride_dz2_row + col, mask=valid, other=0.0).to(tl.float64) - piv2) - mu2,
                0.0,
            )
        else:
            u2 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if K_CUR > 3:
            piv3 = tl.load(DZ_PIV + row * K_CUR + 3).to(tl.float64)
            mu3 = tl.load(MEAN_REL + row * K_CUR + 3).to(tl.float64)
            u3 = tl.where(
                valid,
                (tl.load(DZ3 + row * stride_dz3_row + col, mask=valid, other=0.0).to(tl.float64) - piv3) - mu3,
                0.0,
            )
        else:
            u3 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        base = (row * NUM_BLOCKS + blk) * NUM_TRI
        if COMPUTE_RKL:
            w0 = w_rkl * u0
            tl.store(PART_RKL + base + 0, tl.sum(w0 * u0, axis=0))
            if K_CUR > 1:
                tl.store(PART_RKL + base + 1, tl.sum(w0 * u1, axis=0))
            if K_CUR > 2:
                tl.store(PART_RKL + base + 2, tl.sum(w0 * u2, axis=0))
            if K_CUR > 3:
                tl.store(PART_RKL + base + 3, tl.sum(w0 * u3, axis=0))
            if K_CUR > 1:
                w1 = w_rkl * u1
                tl.store(PART_RKL + base + K_CUR, tl.sum(w1 * u1, axis=0))
                if K_CUR > 2:
                    tl.store(PART_RKL + base + K_CUR + 1, tl.sum(w1 * u2, axis=0))
                if K_CUR > 3:
                    tl.store(PART_RKL + base + K_CUR + 2, tl.sum(w1 * u3, axis=0))
            if K_CUR > 2:
                w2 = w_rkl * u2
                off2 = 2 * K_CUR - 1
                tl.store(PART_RKL + base + off2, tl.sum(w2 * u2, axis=0))
                if K_CUR > 3:
                    tl.store(PART_RKL + base + off2 + 1, tl.sum(w2 * u3, axis=0))
            if K_CUR > 3:
                tl.store(PART_RKL + base + 9, tl.sum((w_rkl * u3) * u3, axis=0))

        if COMPUTE_FKL:
            p0 = p * u0
            tl.store(PART_FKL + base + 0, tl.sum(p0 * u0, axis=0))
            if K_CUR > 1:
                tl.store(PART_FKL + base + 1, tl.sum(p0 * u1, axis=0))
            if K_CUR > 2:
                tl.store(PART_FKL + base + 2, tl.sum(p0 * u2, axis=0))
            if K_CUR > 3:
                tl.store(PART_FKL + base + 3, tl.sum(p0 * u3, axis=0))
            if K_CUR > 1:
                p1 = p * u1
                tl.store(PART_FKL + base + K_CUR, tl.sum(p1 * u1, axis=0))
                if K_CUR > 2:
                    tl.store(PART_FKL + base + K_CUR + 1, tl.sum(p1 * u2, axis=0))
                if K_CUR > 3:
                    tl.store(PART_FKL + base + K_CUR + 2, tl.sum(p1 * u3, axis=0))
            if K_CUR > 2:
                p2 = p * u2
                off2 = 2 * K_CUR - 1
                tl.store(PART_FKL + base + off2, tl.sum(p2 * u2, axis=0))
                if K_CUR > 3:
                    tl.store(PART_FKL + base + off2 + 1, tl.sum(p2 * u3, axis=0))
            if K_CUR > 3:
                tl.store(PART_FKL + base + 9, tl.sum((p * u3) * u3, axis=0))

    @triton.jit
    def _signed_gn_offdiag_block_kernel(
        Z,
        G_RKL,
        ILL,
        M_FULL,
        INV_Z_SUM,
        DZA0,
        DZA1,
        DZA2,
        DZA3,
        DZB0,
        DZB1,
        DZB2,
        DZB3,
        DZ_PIV_A,
        MEAN_REL_A,
        DZ_PIV_B,
        MEAN_REL_B,
        PART_RKL,
        PART_FKL,
        stride_z_row,
        stride_g_row,
        stride_dza0,
        stride_dza1,
        stride_dza2,
        stride_dza3,
        stride_dzb0,
        stride_dzb1,
        stride_dzb2,
        stride_dzb3,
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

        pa0 = tl.load(DZ_PIV_A + row * K_A + 0).to(tl.float64)
        ma0 = tl.load(MEAN_REL_A + row * K_A + 0).to(tl.float64)
        ua0 = tl.where(
            valid, (tl.load(DZA0 + row * stride_dza0 + col, mask=valid, other=0.0).to(tl.float64) - pa0) - ma0, 0.0
        )

        if K_A > 1:
            pa1 = tl.load(DZ_PIV_A + row * K_A + 1).to(tl.float64)
            ma1 = tl.load(MEAN_REL_A + row * K_A + 1).to(tl.float64)
            ua1 = tl.where(
                valid,
                (tl.load(DZA1 + row * stride_dza1 + col, mask=valid, other=0.0).to(tl.float64) - pa1) - ma1,
                0.0,
            )
        else:
            ua1 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if K_A > 2:
            pa2 = tl.load(DZ_PIV_A + row * K_A + 2).to(tl.float64)
            ma2 = tl.load(MEAN_REL_A + row * K_A + 2).to(tl.float64)
            ua2 = tl.where(
                valid,
                (tl.load(DZA2 + row * stride_dza2 + col, mask=valid, other=0.0).to(tl.float64) - pa2) - ma2,
                0.0,
            )
        else:
            ua2 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        if K_A > 3:
            pa3 = tl.load(DZ_PIV_A + row * K_A + 3).to(tl.float64)
            ma3 = tl.load(MEAN_REL_A + row * K_A + 3).to(tl.float64)
            ua3 = tl.where(
                valid,
                (tl.load(DZA3 + row * stride_dza3 + col, mask=valid, other=0.0).to(tl.float64) - pa3) - ma3,
                0.0,
            )
        else:
            ua3 = tl.zeros((BLOCK_V,), dtype=tl.float64)

        base = (row * NUM_BLOCKS + blk) * (K_A * K_B)
        for jb in tl.static_range(0, K_B):
            pb = tl.load(DZ_PIV_B + row * K_B + jb).to(tl.float64)
            mb = tl.load(MEAN_REL_B + row * K_B + jb).to(tl.float64)
            if jb == 0:
                dzb = tl.load(DZB0 + row * stride_dzb0 + col, mask=valid, other=0.0).to(tl.float64)
            elif jb == 1:
                dzb = tl.load(DZB1 + row * stride_dzb1 + col, mask=valid, other=0.0).to(tl.float64)
            elif jb == 2:
                dzb = tl.load(DZB2 + row * stride_dzb2 + col, mask=valid, other=0.0).to(tl.float64)
            else:
                dzb = tl.load(DZB3 + row * stride_dzb3 + col, mask=valid, other=0.0).to(tl.float64)
            ub = tl.where(valid, (dzb - pb) - mb, 0.0)

            if COMPUTE_RKL:
                wb = w_rkl * ub
                tl.store(PART_RKL + base + 0 * K_B + jb, tl.sum(wb * ua0, axis=0))
                if K_A > 1:
                    tl.store(PART_RKL + base + 1 * K_B + jb, tl.sum(wb * ua1, axis=0))
                if K_A > 2:
                    tl.store(PART_RKL + base + 2 * K_B + jb, tl.sum(wb * ua2, axis=0))
                if K_A > 3:
                    tl.store(PART_RKL + base + 3 * K_B + jb, tl.sum(wb * ua3, axis=0))

            if COMPUTE_FKL:
                pb_w = p * ub
                tl.store(PART_FKL + base + 0 * K_B + jb, tl.sum(pb_w * ua0, axis=0))
                if K_A > 1:
                    tl.store(PART_FKL + base + 1 * K_B + jb, tl.sum(pb_w * ua1, axis=0))
                if K_A > 2:
                    tl.store(PART_FKL + base + 2 * K_B + jb, tl.sum(pb_w * ua2, axis=0))
                if K_A > 3:
                    tl.store(PART_FKL + base + 3 * K_B + jb, tl.sum(pb_w * ua3, axis=0))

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

        # neg_gap = (t - t_piv_t) - (z - z_piv_t), center_q = E_q[neg_gap] = KL(q||p) + C
        # => log(p_j / q_j) = (-neg_gap_j + center_q) - KL(q||p)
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
    m_c = m_full.contiguous().to(dtype=torch.float64)
    piv_c = piv_full.contiguous().to(dtype=torch.int64)
    _behavior_entropy_partials_kernel[(n_rows, num_blocks)](
        z,
        m_c,
        piv_c,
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


def triton_prepare_behavior_and_entropy(
    logits: torch.Tensor,
    is_illegal: torch.Tensor | None = None,
    *,
    act_ids: torch.Tensor | None = None,
    compute_entropy: bool = True,
    compute_beh_entropy: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Single-pass FP64 shifted-max normalizer + shifted entropy + ``torch.bool`` illegal mask.

    Computes ``libdevice.exp(z.to(tl.float64) - m.to(tl.float64))`` in FP64 registers
    over a 2D ``(C, cdiv(V, 4096))`` grid. Safe rows satisfy the boolean predicate
    ``safe_t = isfinite(m_full) & (~is_illegal[piv_full]) & (mass_ill <= 0.5 * mass_full)``
    (never bitwise ``~`` on ``uint8``); rare ``~safe_t`` fallback rows slice and
    recompute masked ``(m_beh, piv_beh)`` cleanly. ``replay_lp`` is produced from the
    exact same ``(m_beh, tail_beh)`` denominator as ``xi``.
    """
    _require_triton()
    z = _ensure_2d_inner_contiguous(logits, "logits")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device

    if is_illegal is not None:
        if is_illegal.ndim != 1 or int(is_illegal.shape[0]) != vocab or is_illegal.dtype != torch.bool:
            raise ValueError(
                f"is_illegal must be 1D torch.bool of shape ({vocab},), "
                f"got {tuple(is_illegal.shape)}/{is_illegal.dtype}"
            )
        is_illegal = is_illegal.to(device=dev)
        if bool(is_illegal.all().item()):
            raise ValueError("All vocabulary tokens are marked illegal")

    if act_ids is not None:
        if act_ids.ndim != 1 or int(act_ids.numel()) != n_rows:
            raise ValueError(f"act_ids must be 1D of length {n_rows}, got {tuple(act_ids.shape)}")
        if act_ids.dtype == torch.bool or act_ids.is_floating_point() or act_ids.is_complex():
            raise ValueError(f"act_ids must have integer dtype, got {act_ids.dtype}")
        act_t = act_ids.to(device=dev, dtype=torch.int64)
        if n_rows > 0 and (int(act_t.min().item()) < 0 or int(act_t.max().item()) >= vocab):
            raise ValueError(f"act_ids out of range [0, {vocab})")
        if is_illegal is not None and n_rows > 0 and bool(is_illegal[act_t].any().item()):
            raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")
    else:
        act_t = None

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

    has_illegal = is_illegal is not None and bool(is_illegal.any().item())
    ill_arg = is_illegal if has_illegal else None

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
    tail_full = reduced[:, 0]
    tail_beh_raw = reduced[:, 1]
    mass_ill = reduced[:, 2]
    ent_num_full = reduced[:, 3]
    ent_num_beh = reduced[:, 4]
    bad_full = (reduced[:, 5] > 0.0) | (~torch.isfinite(m_full))
    bad_beh = (reduced[:, 6] > 0.0) | (~torch.isfinite(m_full))

    mass_full = 1.0 + tail_full
    log_z_full = m_full + torch.log1p(tail_full)
    if compute_entropy:
        ent_full: torch.Tensor | None = torch.log1p(tail_full) + ent_num_full / mass_full
        ent_full = torch.where(bad_full, torch.full_like(ent_full, float("nan")), ent_full)
    else:
        ent_full = None

    if not has_illegal:
        fallback_rows = torch.zeros(n_rows, dtype=torch.bool, device=dev)
        m_beh = m_full
        piv_beh = piv_full
        tail_beh = tail_full
        mass_beh = mass_full
        log_z_beh = log_z_full
        ent_beh = ent_full if compute_beh_entropy else None
    else:
        assert ill_arg is not None
        # Boolean negation only (never bitwise ~ on uint8!).
        safe_t = torch.isfinite(m_full) & (~ill_arg[piv_full]) & (mass_ill <= 0.5 * mass_full)
        fallback_rows = ~safe_t

        m_beh = m_full.clone()
        piv_beh = piv_full.clone()
        tail_beh = tail_beh_raw.clone()
        mass_beh = 1.0 + tail_beh
        log_z_beh = m_beh + torch.log1p(tail_beh)
        if compute_beh_entropy:
            ent_beh = torch.log1p(tail_beh) + ent_num_beh / mass_beh
            ent_beh = torch.where(bad_beh, torch.full_like(ent_beh, float("nan")), ent_beh)
        else:
            ent_beh = None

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
            tail_fb = red_fb[:, 0]
            mass_fb = 1.0 + tail_fb
            log_z_fb = m_fb + torch.log1p(tail_fb)
            m_beh.index_copy_(0, fb_idx, m_fb)
            piv_beh.index_copy_(0, fb_idx, piv_fb)
            tail_beh.index_copy_(0, fb_idx, tail_fb)
            mass_beh.index_copy_(0, fb_idx, mass_fb)
            log_z_beh.index_copy_(0, fb_idx, log_z_fb)
            if compute_beh_entropy and ent_beh is not None:
                bad_fb = (red_fb[:, 5] > 0.0) | (~torch.isfinite(m_fb))
                ent_fb = torch.log1p(tail_fb) + red_fb[:, 3] / mass_fb
                ent_fb = torch.where(bad_fb, torch.full_like(ent_fb, float("nan")), ent_fb)
                ent_beh.index_copy_(0, fb_idx, ent_fb)

    if act_t is not None:
        z_act64 = z.gather(1, act_t.unsqueeze(1)).squeeze(1).double()
        # Shift-invariant replay log-prob from exact same (m_beh, tail_beh) as xi denominator:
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


def _normalize_dz_sequence(
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    expected_shape: tuple[int, int],
) -> list[torch.Tensor]:
    if isinstance(dz_k, torch.Tensor):
        if dz_k.ndim != 3 or tuple(dz_k.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected 3D dz_k of shape [K, {expected_shape[0]}, {expected_shape[1]}], got {tuple(dz_k.shape)}"
            )
        return [_ensure_2d_inner_contiguous(dz_k[i], f"dz_k[{i}]") for i in range(int(dz_k.shape[0]))]
    out: list[torch.Tensor] = []
    for idx, t in enumerate(dz_k):
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"dz_k[{idx}] shape {tuple(t.shape)} != expected {expected_shape}")
        out.append(_ensure_2d_inner_contiguous(t, f"dz_k[{idx}]"))
    return out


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
    """Unified single-pass FP64 tangent contractions over up to 4 directions per launch.

    Reads ``zs``, ``is_illegal``, ``g_rkl``, ``g_fkl``, ``g_term``, and each ``dz_k``
    once per 4-direction group, promoting ``dz_k``, ``dz_piv``, and ``dz_act`` to FP64
    prior to subtraction for ``<= 1e-15`` shift invariance.
    """
    _require_triton()
    z = _ensure_2d_inner_contiguous(zs, "zs")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device
    dz_list = _normalize_dz_sequence(dz_k, (n_rows, vocab))
    k_total = len(dz_list)

    need_beh = m_beh is not None and piv_beh is not None and mass_beh is not None
    need_full = need_full_mean_rel
    has_rkl = g_rkl is not None
    has_fkl = g_fkl is not None
    has_term = g_term is not None

    if need_full and (m_full is None or piv_full is None or mass_full is None):
        raise ValueError("need_full_mean_rel=True requires m_full, piv_full, and mass_full")
    if (has_rkl or has_fkl or has_term) and piv_full is None:
        if piv_beh is not None:
            piv_full = piv_beh
        else:
            piv_full = z.argmax(dim=-1, keepdim=True).to(dtype=torch.int64)

    if act_ids is not None:
        if not need_beh:
            raise ValueError("act_ids requires behavior normalizer statistics (m_beh, piv_beh, mass_beh)")
        act_t = act_ids.to(device=dev, dtype=torch.int64)
        if is_illegal is not None and n_rows > 0 and bool(is_illegal[act_t].any().item()):
            raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")
    else:
        act_t = None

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

    for k0 in range(0, k_total, 4):
        k1 = min(k_total, k0 + 4)
        k_cur = k1 - k0
        grp = dz_list[k0:k1]
        dz0 = grp[0]
        dz1 = grp[1] if k_cur > 1 else dz0
        dz2 = grp[2] if k_cur > 2 else dz0
        dz3 = grp[3] if k_cur > 3 else dz0

        if need_beh:
            assert piv_beh_2d is not None and out_piv_beh is not None
            dz_piv_beh_grp = torch.cat([t.gather(1, piv_beh_2d).double() for t in grp], dim=1).contiguous()
            out_piv_beh[:, k0:k1] = dz_piv_beh_grp
        else:
            dz_piv_beh_grp = z.new_empty(1, dtype=torch.float64)

        if need_piv_full:
            assert piv_full_2d is not None and out_piv_full is not None
            dz_piv_full_grp = torch.cat([t.gather(1, piv_full_2d).double() for t in grp], dim=1).contiguous()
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
            dz0,
            dz1,
            dz2,
            dz3,
            dz_piv_beh_grp,
            dz_piv_full_grp,
            part,
            z.stride(0),
            rkl_arg.stride(0),
            fkl_arg.stride(0),
            term_arg.stride(0),
            dz0.stride(0),
            dz1.stride(0),
            dz2.stride(0),
            dz3.stride(0),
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
        red = part.sum(dim=1)  # [C, k_cur, 5] FP64
        if need_beh and out_mean_beh is not None and mass_beh_c is not None:
            mr_beh = red[:, :, 0] / mass_beh_c.unsqueeze(-1)
            out_mean_beh[:, k0:k1] = mr_beh
            if act_t is not None and out_xi is not None:
                act_2d = act_t.unsqueeze(1)
                dz_act_grp = torch.cat([t.gather(1, act_2d).double() for t in grp], dim=1)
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


def _unpack_diag_tri(
    tri: torch.Tensor,
    out: torch.Tensor,
    k0: int,
    k_cur: int,
) -> None:
    """Scatter upper-triangular `[C, num_tri]` block into symmetric `[C, K, K]`."""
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
    """Block-Triton FP64 signed RKL (``p + g_rkl``) and/or FKL (``p``) GN Hessian.

    Accumulates upper-triangular quadratic forms directly in FP64 registers without
    materializing ``[C, K, V]`` buffers or using invalid ``sqrt`` Gram factorizations.

    Args:
        zs: Student logits ``[C, V]``.
        dz_k: Tangent logits ``[K, C, V]`` or sequence of ``K`` ``[C, V]`` tensors.
        normalizer_s: Student ``ShiftedNormalizer`` providing ``z_max``, ``pivot``, ``z_sum``.
        g_rkl: RKL logit gradient ``[C, V]`` (required when ``mode`` is ``'rkl'`` or ``'both'``).
        mode: ``'rkl'``, ``'fkl'``, or ``'both'``.
        mean_rel: Optional precomputed ``[C, K]`` FP64 ``E_p[dz - dz_piv]``.
        dz_piv: Optional precomputed ``[C, K]`` FP64 ``dz[:, piv]``.
    """
    _require_triton()
    if mode not in ("rkl", "fkl", "both"):
        raise ValueError(f"mode must be 'rkl', 'fkl', or 'both', got {mode!r}")
    compute_rkl = mode in ("rkl", "both")
    compute_fkl = mode in ("fkl", "both")

    z = _ensure_2d_inner_contiguous(zs, "zs")
    n_rows, vocab = int(z.shape[0]), int(z.shape[1])
    dev = z.device
    dz_list = _normalize_dz_sequence(dz_k, (n_rows, vocab))
    k_total = len(dz_list)

    if compute_rkl:
        if g_rkl is None:
            raise ValueError(f"mode={mode!r} requires g_rkl")
        if tuple(g_rkl.shape) != (n_rows, vocab):
            raise ValueError(f"g_rkl shape {tuple(g_rkl.shape)} != zs shape {(n_rows, vocab)}")
        g_arg = _ensure_2d_inner_contiguous(g_rkl, "g_rkl")
    else:
        g_arg = z

    if n_rows == 0 or k_total == 0:
        empty = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev)
        if mode == "both":
            return empty, empty.clone()
        return empty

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
                dz_list,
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
                dz_list,
                m_full=normalizer_s.z_max,
                piv_full=piv_2d,
                mass_full=normalizer_s.z_sum,
                need_full_mean_rel=True,
            )
            mean_rel_c = c_res["mean_rel_full"]
            dz_piv_c = c_res["dz_piv_full"]
        assert mean_rel_c is not None and dz_piv_c is not None
    else:
        if tuple(mean_rel.shape) != (n_rows, k_total):
            raise ValueError(f"mean_rel shape {tuple(mean_rel.shape)} != {(n_rows, k_total)}")
        mean_rel_c = mean_rel.to(device=dev, dtype=torch.float64)
        if dz_piv is None:
            dz_piv_c = torch.cat([t.gather(1, piv_2d).double() for t in dz_list], dim=1)
        else:
            if tuple(dz_piv.shape) != (n_rows, k_total):
                raise ValueError(f"dz_piv shape {tuple(dz_piv.shape)} != {(n_rows, k_total)}")
            dz_piv_c = dz_piv.to(device=dev, dtype=torch.float64)

    num_blocks = triton.cdiv(vocab, _BLOCK_V_GN)
    out_rkl = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev) if compute_rkl else None
    out_fkl = torch.empty((n_rows, k_total, k_total), dtype=torch.float64, device=dev) if compute_fkl else None
    dummy_part = z.new_empty(1, dtype=torch.float64)

    # Diagonal 4x4 (or smaller) direction blocks:
    for k0 in range(0, k_total, 4):
        k1 = min(k_total, k0 + 4)
        k_cur = k1 - k0
        num_tri = k_cur * (k_cur + 1) // 2
        grp = dz_list[k0:k1]
        dz0 = grp[0]
        dz1 = grp[1] if k_cur > 1 else dz0
        dz2 = grp[2] if k_cur > 2 else dz0
        dz3 = grp[3] if k_cur > 3 else dz0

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
            dz0,
            dz1,
            dz2,
            dz3,
            piv_grp,
            mu_grp,
            part_rkl,
            part_fkl,
            z.stride(0),
            g_arg.stride(0),
            dz0.stride(0),
            dz1.stride(0),
            dz2.stride(0),
            dz3.stride(0),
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

    # Off-diagonal direction blocks when K > 4:
    for a0 in range(0, k_total, 4):
        a1 = min(k_total, a0 + 4)
        k_a = a1 - a0
        grp_a = dz_list[a0:a1]
        dza0 = grp_a[0]
        dza1 = grp_a[1] if k_a > 1 else dza0
        dza2 = grp_a[2] if k_a > 2 else dza0
        dza3 = grp_a[3] if k_a > 3 else dza0
        piv_a = dz_piv_c[:, a0:a1].contiguous()
        mu_a = mean_rel_c[:, a0:a1].contiguous()

        for b0 in range(a1, k_total, 4):
            b1 = min(k_total, b0 + 4)
            k_b = b1 - b0
            grp_b = dz_list[b0:b1]
            dzb0 = grp_b[0]
            dzb1 = grp_b[1] if k_b > 1 else dzb0
            dzb2 = grp_b[2] if k_b > 2 else dzb0
            dzb3 = grp_b[3] if k_b > 3 else dzb0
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
                dza0,
                dza1,
                dza2,
                dza3,
                dzb0,
                dzb1,
                dzb2,
                dzb3,
                piv_a,
                mu_a,
                piv_b,
                mu_b,
                part_rkl,
                part_fkl,
                z.stride(0),
                g_arg.stride(0),
                dza0.stride(0),
                dza1.stride(0),
                dza2.stride(0),
                dza3.stride(0),
                dzb0.stride(0),
                dzb1.stride(0),
                dzb2.stride(0),
                dzb3.stride(0),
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
    if mode == "rkl":
        assert out_rkl is not None
        return out_rkl
    assert out_fkl is not None
    return out_fkl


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
    out = triton_signed_gn_hessian(
        zs,
        dz_list,
        normalizer_s,
        g_rkl=g_rkl,
        mode="rkl",
        mean_rel=mean_rel,
        dz_piv=dz_piv,
    )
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
    out = triton_signed_gn_hessian(
        zs,
        dz_list,
        normalizer_s,
        g_rkl=None,
        mode="fkl",
        mean_rel=mean_rel,
        dz_piv=dz_piv,
    )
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
    """Fused CUDA ``fp32_fast`` forward KL ``KL(q(.|V_s) || p)`` and optional ``expm1`` gradient.

    Reuses ``verl.trainer.distillation.full_vocab_triton`` for stable FKL row values
    and computes the ``expm1``-compensated zero-sum pivot gradient directly in FP64
    registers without running redundant RKL/JS/TV diagnostic passes.
    """
    _require_triton()
    from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

    if zs.ndim != 2 or zt.ndim != 2 or zs.shape[0] != zt.shape[0]:
        raise ValueError(f"Expected aligned 2D logits, got zs={tuple(zs.shape)}, zt={tuple(zt.shape)}")
    n_rows, v_s = int(zs.shape[0]), int(zs.shape[1])
    v_t = int(zt.shape[1])
    if v_s <= 0 or v_t < v_s:
        raise ValueError(f"Teacher vocab ({v_t}) must cover non-empty student vocab ({v_s})")

    if n_rows == 0:
        empty_v = torch.empty(0, dtype=torch.float64, device=zs.device)
        empty_g = torch.empty_like(zs) if need_grad else None
        return empty_v, empty_g

    zs_c = zs.contiguous()
    zt_c = zt[:, :v_s].contiguous()
    neg_gap = difference(zt_c, zs_c)
    fkl_f32, _, sq = weighted_rows(zt_c, neg_gap, torch.float32, gradient=False)
    fkl64 = fkl_f32.double()

    if not need_grad:
        return fkl64, None

    if normalizer_s is not None and getattr(normalizer_s, "is_illegal", None) is None:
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
    "triton_fused_tangent_contractions",
    "triton_prepare_behavior_and_entropy",
    "triton_signed_gn_hessian",
]
