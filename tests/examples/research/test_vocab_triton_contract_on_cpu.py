# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, hygiene, AOT sm90 compile, and numerical equivalence tests for Wave 2B vocab Triton backend."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import _vocab_triton, vocab

REPO_ROOT = mirroropd_paths.REPO_ROOT
VOCAB_PATH = REPO_ROOT / "examples/mirroropd/research/backends/vocab.py"
VOCAB_TRITON_PATH = REPO_ROOT / "examples/mirroropd/research/backends/_vocab_triton.py"


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import, syntax, license, hygiene, and Triton availability
# ---------------------------------------------------------------------------


def test_vocab_pure_stdlib_import_under_python_S() -> None:
    script = (
        "import importlib, sys; "
        "importlib.import_module('examples.mirroropd.research.backends.vocab'); "
        "forbidden = [m for m in ('torch', 'numpy', 'triton') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden top-level imports: {forbidden}'; "
        "print('STDLIB OK')"
    )
    for exe in (sys.executable, "python3"):
        res = subprocess.run(
            [exe, "-S", "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"{exe} -S failed: {res.stderr}"
        assert res.stdout.strip() == "STDLIB OK"


def test_vocab_triton_source_hygiene_syntax_and_availability() -> None:
    forbidden_tokens = (
        ".parents[",
        "sys.path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
        "gpu_guard",
        "151643",
        "151645",
    )
    for path in (VOCAB_PATH, VOCAB_TRITON_PATH, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright 2026 MirrorOPD-verl contributors\n# SPDX-License-Identifier: Apache-2.0\n")
        ast.parse(text, filename=str(path))
        if path in (VOCAB_PATH, VOCAB_TRITON_PATH):
            for tok in forbidden_tokens:
                assert tok not in text, f"Forbidden token {tok!r} found in {path.name}"

    assert isinstance(_vocab_triton.is_triton_available(), bool)
    vocab.reset_triton_backend_cache()
    assert vocab.has_triton_vocab_kernels() == _vocab_triton.is_triton_available()


def test_vocab_triton_sm90_aot_compile_all_kernels() -> None:
    if not _vocab_triton.is_triton_available():
        pytest.skip("Triton not installed in this environment")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    target = GPUTarget("cuda", 90, 32)

    # Kernel 1: FP32 and FP64 with and without illegal mask (must emit FP64 __nv_exp, never ex2.approx!)
    for z_ty in ("*fp32", "*fp64"):
        for has_ill in (False, True):
            res = triton_compile(
                ASTSource(
                    fn=_vocab_triton._behavior_entropy_partials_kernel,
                    signature={
                        "Z": z_ty,
                        "M_FULL": "*fp64",
                        "PIV_FULL": "*i64",
                        "ILL": "*i1",
                        "PART": "*fp64",
                        "stride_z_row": "i64",
                    },
                    constexprs={
                        "V": 151936,
                        "NUM_BLOCKS": 38,
                        "HAS_ILLEGAL": has_ill,
                        "COMPUTE_ENTROPY": True,
                        "COMPUTE_BEH_ENTROPY": has_ill,
                        "BLOCK_V": 4096,
                    },
                ),
                target=target,
            )
            ptx = res.asm["ptx"]
            assert ".f64" in ptx and "__nv_exp" in ptx and "ex2.approx" not in ptx

    # Kernel 2: 1-pass tangent contractions (K_CUR=1 and K_CUR=4)
    for k_cur in (1, 4):
        res = triton_compile(
            ASTSource(
                fn=_vocab_triton._fused_tangent_contractions_kernel,
                signature={
                    "Z": "*fp32",
                    "ILL": "*i1",
                    "M_BEH": "*fp64",
                    "M_FULL": "*fp64",
                    "G_RKL": "*fp32",
                    "G_FKL": "*fp32",
                    "G_TERM": "*fp32",
                    "DZ0": "*fp32",
                    "DZ1": "*fp32",
                    "DZ2": "*fp32",
                    "DZ3": "*fp32",
                    "DZ_PIV_BEH": "*fp64",
                    "DZ_PIV_FULL": "*fp64",
                    "PART": "*fp64",
                    "stride_z_row": "i64",
                    "stride_rkl_row": "i64",
                    "stride_fkl_row": "i64",
                    "stride_term_row": "i64",
                    "stride_dz0_row": "i64",
                    "stride_dz1_row": "i64",
                    "stride_dz2_row": "i64",
                    "stride_dz3_row": "i64",
                },
                constexprs={
                    "V": 151936,
                    "NUM_BLOCKS": 75,
                    "K_CUR": k_cur,
                    "NEED_BEH": True,
                    "NEED_FULL": True,
                    "HAS_ILLEGAL": True,
                    "HAS_RKL": True,
                    "HAS_FKL": True,
                    "HAS_TERM": True,
                    "BLOCK_V": 2048,
                },
            ),
            target=target,
        )
        assert "__nv_exp" in res.asm["ptx"]

    # Kernel 3: diagonal (K_CUR=4) and off-diagonal (4x2) signed GN Hessian
    res_gn_diag = triton_compile(
        ASTSource(
            fn=_vocab_triton._signed_gn_diag_block_kernel,
            signature={
                "Z": "*fp32",
                "G_RKL": "*fp32",
                "ILL": "*i1",
                "M_FULL": "*fp64",
                "INV_Z_SUM": "*fp64",
                "DZ0": "*fp32",
                "DZ1": "*fp32",
                "DZ2": "*fp32",
                "DZ3": "*fp32",
                "DZ_PIV": "*fp64",
                "MEAN_REL": "*fp64",
                "PART_RKL": "*fp64",
                "PART_FKL": "*fp64",
                "stride_z_row": "i64",
                "stride_g_row": "i64",
                "stride_dz0_row": "i64",
                "stride_dz1_row": "i64",
                "stride_dz2_row": "i64",
                "stride_dz3_row": "i64",
            },
            constexprs={
                "V": 151936,
                "NUM_BLOCKS": 149,
                "K_CUR": 4,
                "NUM_TRI": 10,
                "COMPUTE_RKL": True,
                "COMPUTE_FKL": True,
                "HAS_ILLEGAL": False,
                "BLOCK_V": 1024,
            },
        ),
        target=target,
    )
    assert "__nv_exp" in res_gn_diag.asm["ptx"]

    res_gn_off = triton_compile(
        ASTSource(
            fn=_vocab_triton._signed_gn_offdiag_block_kernel,
            signature={
                "Z": "*fp32",
                "G_RKL": "*fp32",
                "ILL": "*i1",
                "M_FULL": "*fp64",
                "INV_Z_SUM": "*fp64",
                "DZA0": "*fp32",
                "DZA1": "*fp32",
                "DZA2": "*fp32",
                "DZA3": "*fp32",
                "DZB0": "*fp32",
                "DZB1": "*fp32",
                "DZB2": "*fp32",
                "DZB3": "*fp32",
                "DZ_PIV_A": "*fp64",
                "MEAN_REL_A": "*fp64",
                "DZ_PIV_B": "*fp64",
                "MEAN_REL_B": "*fp64",
                "PART_RKL": "*fp64",
                "PART_FKL": "*fp64",
                "stride_z_row": "i64",
                "stride_g_row": "i64",
                "stride_dza0": "i64",
                "stride_dza1": "i64",
                "stride_dza2": "i64",
                "stride_dza3": "i64",
                "stride_dzb0": "i64",
                "stride_dzb1": "i64",
                "stride_dzb2": "i64",
                "stride_dzb3": "i64",
            },
            constexprs={
                "V": 151936,
                "NUM_BLOCKS": 149,
                "K_A": 4,
                "K_B": 2,
                "COMPUTE_RKL": True,
                "COMPUTE_FKL": True,
                "HAS_ILLEGAL": True,
                "BLOCK_V": 1024,
            },
        ),
        target=target,
    )
    assert "__nv_exp" in res_gn_off.asm["ptx"]

    # Kernel 4: compensated expm1 FKL gradient apply + finish
    res_fkl1 = triton_compile(
        ASTSource(
            fn=_vocab_triton._fkl_grad_apply_kernel,
            signature={
                "Z": "*fp32",
                "T": "*fp32",
                "NEG_GAP": "*fp32",
                "MP": "*fp64",
                "NP": "*fp64",
                "SQ": "*fp32",
                "FKL": "*fp64",
                "PIVOT": "*i64",
                "GRAD": "*fp32",
                "PART": "*fp64",
                "stride_z_row": "i64",
                "stride_t_row": "i64",
                "stride_gap_row": "i64",
                "stride_grad_row": "i64",
            },
            constexprs={"V": 151936, "NUM_BLOCKS": 38, "BLOCK_V": 4096},
        ),
        target=target,
    )
    res_fkl2 = triton_compile(
        ASTSource(
            fn=_vocab_triton._fkl_grad_finish_kernel,
            signature={"PART": "*fp64", "PIVOT": "*i64", "GRAD": "*fp32", "stride_grad_row": "i64"},
            constexprs={"NUM_BLOCKS": 38, "BLOCK_P": 64},
        ),
        target=target,
    )
    assert "__nv_expm1" in res_fkl1.asm["ptx"] and len(res_fkl2.asm["ptx"]) > 100


# ---------------------------------------------------------------------------
# 2. Shift invariance (dz = const <= 1e-15, zs + 1e4 <= 1e-12)
# ---------------------------------------------------------------------------


def test_shift_invariance_xi_entropy_and_fused_pass() -> None:
    torch.manual_seed(17)
    c_len, v_s, v_t = 8, 96, 104
    zs64 = torch.randn(c_len, v_s, dtype=torch.float64) * 2.5
    zt64 = torch.randn(c_len, v_t, dtype=torch.float64) * 2.5
    mask = vocab.build_illegal_mask(v_s, [0, 1, 13, 95])
    act = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long)
    stop_ids = (10, 11)

    # Shifted entropy under +1e4 shift (<= 1e-12)
    ent_base = vocab.shifted_entropy_rows(zs64, tile_vocab=19)
    ent_shift = vocab.shifted_entropy_rows(zs64 + 1e4, tile_vocab=19)
    assert float(torch.max(torch.abs(ent_shift - ent_base)).item()) <= 1e-12

    ent_beh_base = vocab.shifted_entropy_rows(zs64, is_illegal=mask, tile_vocab=19)
    ent_beh_shift = vocab.shifted_entropy_rows(zs64 + 1e4, is_illegal=mask, tile_vocab=19)
    assert float(torch.max(torch.abs(ent_beh_shift - ent_beh_base)).item()) <= 1e-12

    # prepare_behavior_and_entropy shift invariance under +1e4
    be_base = vocab.prepare_behavior_and_entropy(
        zs64, mask, act_ids=act, precision="fp64_ref", compute_beh_entropy=True
    )
    be_shift = vocab.prepare_behavior_and_entropy(
        zs64 + 1e4, mask, act_ids=act, precision="fp64_ref", compute_beh_entropy=True
    )
    assert float(torch.max(torch.abs(be_shift.ent_full - be_base.ent_full)).item()) <= 1e-12
    assert be_base.ent_beh is not None and be_shift.ent_beh is not None
    assert float(torch.max(torch.abs(be_shift.ent_beh - be_base.ent_beh)).item()) <= 1e-12
    assert be_base.replay_lp is not None and be_shift.replay_lp is not None
    assert float(torch.max(torch.abs(be_shift.replay_lp - be_base.replay_lp)).item()) <= 1e-12

    # dz = const (+1e4 and -1e4) shift invariance (<= 1e-15) across xi & all directional outputs
    _, g_rkl = vocab.stable_rkl_rows(zs64, zt64, precision="fp64_ref", need_grad=True)
    _, g_fkl = vocab.stable_fkl_rows(zs64, zt64, precision="fp64_ref", need_grad=True)
    _, g_term = vocab.stable_term_rkl_rows(zs64, zt64, stop_ids, precision="fp64_ref", need_grad=True)
    dz_const = [
        torch.full((c_len, v_s), 1e4, dtype=torch.float32),
        torch.full((c_len, v_s), -1e4, dtype=torch.float32),
    ]
    norm_beh32 = vocab.prepare_behavior_normalizer(zs64.float(), mask, act_ids=act, use_fp64_weights=False)
    for k in range(2):
        xi_k, cr_k = vocab.compute_shifted_pivot_xi(dz_const[k], norm_beh32, act, audit_c_res=True)
        assert float(xi_k.abs().max().item()) <= 1e-15
        assert cr_k is not None and float(cr_k.max().item()) <= 1e-15

    fused_const = vocab.fused_vocab_directional_pass(
        zs64,
        [d.double() for d in dz_const],
        zt=zt64,
        act_ids=act,
        normalizer_beh=be_base.behavior_normalizer,
        normalizer_full=be_base.full_normalizer,
        g_rkl=g_rkl,
        g_fkl=g_fkl,
        g_term=g_term,
        stop_ids=stop_ids,
        compute_disagreement=True,
        compute_rkl_gn=True,
        compute_fkl_gn=True,
        precision="fp64_ref",
        audit_c_res=True,
    )
    assert fused_const.xi is not None and float(fused_const.xi.abs().max().item()) <= 1e-15
    assert fused_const.c_res is not None and float(fused_const.c_res.max().item()) <= 1e-15
    assert fused_const.dir_rkl is not None and float(fused_const.dir_rkl.abs().max().item()) <= 1e-15
    assert fused_const.dir_fkl is not None and float(fused_const.dir_fkl.abs().max().item()) <= 1e-15
    assert fused_const.dir_term is not None and float(fused_const.dir_term.abs().max().item()) <= 1e-15
    assert fused_const.dir_disagreement is not None and float(fused_const.dir_disagreement.abs().max().item()) <= 1e-15
    assert fused_const.rkl_gn is not None and float(fused_const.rkl_gn.abs().max().item()) <= 1e-15
    assert fused_const.fkl_gn is not None and float(fused_const.fkl_gn.abs().max().item()) <= 1e-15


# ---------------------------------------------------------------------------
# 3. Illegal mask edge cases + lazy ShiftedNormalizer contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern,raw_ids",
    [
        ("prefix", [0, 1, 2, 3]),
        ("holes", [2, 9, 17, 25]),
        ("empty", []),
        ("duplicates", [4, 11, 4, 11, 29, 29]),
    ],
)
def test_illegal_mask_patterns_fallbacks_underflow_and_act_rejection(pattern: str, raw_ids: list[int]) -> None:
    torch.manual_seed(2026)
    v = 36
    mask = vocab.build_illegal_mask(v, raw_ids)
    assert mask.dtype == torch.bool and mask.shape == (v,)

    legal_ids = torch.nonzero(~mask, as_tuple=False).squeeze(-1)
    ill_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    leg_a, leg_b = int(legal_ids[0].item()), int(legal_ids[1].item())

    # 5 rows covering: safe normal, piv_full in I with FP32-underflowing +500 illegal logit,
    # mass_ill > 0.5*mass_full with legal pivot, illegal +inf column, and random row
    logits = torch.randn(5, v, dtype=torch.float32)
    logits[0, leg_a] = 15.0
    if ill_ids.numel() > 0:
        ill_0 = int(ill_ids[0].item())
        # Row 1: piv_full in illegal with extreme +500 -> legal weights would underflow to 0 without fallback!
        logits[1, :] = 0.0
        logits[1, leg_a] = 1.0
        logits[1, leg_b] = 2.0
        logits[1, ill_0] = 500.0
        # Row 2: legal pivot, illegal mass > 50%
        logits[2, :] = -25.0
        logits[2, leg_a] = 1.0
        logits[2, ill_ids] = 0.99
        # Row 3: illegal column is +inf while legal columns are finite
        logits[3, :] = -1.0
        logits[3, leg_b] = 0.5
        logits[3, ill_0] = float("inf")

    act = torch.tensor([leg_a, leg_b, leg_a, leg_b, leg_a], dtype=torch.long)
    bundle = vocab.prepare_behavior_and_entropy(
        logits, mask, act_ids=act, precision="fp32_fast", compute_beh_entropy=True
    )
    beh = bundle.behavior_normalizer

    if ill_ids.numel() > 0:
        assert beh.fallback_rows is not None
        assert bool(beh.fallback_rows[1].item()), f"Expected fallback on piv_full in illegal ({pattern})"
        assert bool(beh.fallback_rows[3].item()), f"Expected fallback on illegal +inf ({pattern})"
    if ill_ids.numel() >= 2:
        assert beh.fallback_rows is not None
        assert bool(beh.fallback_rows[2].item()), f"Expected fallback on mass_ill > 0.5*mass_full ({pattern})"

    # Exact match against dense -inf masked reference (<= 1e-14 on FP64 weights)
    z_masked = logits.double().masked_fill(mask.unsqueeze(0), float("-inf"))
    ref_norm = vocab.prepare_shifted_normalizer(z_masked, use_fp64_weights=True)
    bundle64 = vocab.prepare_behavior_and_entropy(
        logits.double(), mask, act_ids=act, precision="fp64_ref", compute_beh_entropy=True
    )
    assert float(torch.max(torch.abs(bundle64.behavior_normalizer.log_z - ref_norm.log_z)).item()) <= 1e-14
    assert bundle64.replay_lp is not None
    rlp_ref = vocab.replay_log_probs(z_masked, ref_norm, act)
    assert float(torch.max(torch.abs(bundle64.replay_lp - rlp_ref)).item()) <= 1e-14
    assert bundle.replay_lp is not None and bool(torch.isfinite(bundle.replay_lp).all().item())

    # Reject act in illegal everywhere
    if ill_ids.numel() > 0:
        bad_act = act.clone()
        bad_act[0] = int(ill_ids[0].item())
        with pytest.raises(ValueError, match="illegal"):
            vocab.prepare_behavior_and_entropy(logits, mask, act_ids=bad_act)
        with pytest.raises(ValueError, match="illegal"):
            vocab.fused_vocab_directional_pass(logits, [torch.randn_like(logits)], act_ids=bad_act, normalizer_beh=beh)

    # Reject uint8 mask explicitly (never bitwise ~ on uint8!)
    with pytest.raises(ValueError, match="torch.bool"):
        vocab.prepare_behavior_and_entropy(logits, torch.zeros(v, dtype=torch.uint8))


def test_shifted_normalizer_lazy_w_shift_materialization() -> None:
    torch.manual_seed(31)
    zs = torch.randn(4, 24, dtype=torch.float32)
    mask = vocab.build_illegal_mask(24, [0, 23])
    ref = vocab.prepare_behavior_normalizer(zs, mask, use_fp64_weights=False)

    lazy_norm = vocab.ShiftedNormalizer(
        w_shift=None,
        z_sum=ref.z_sum,
        z_max=ref.z_max,
        pivot=ref.pivot,
        log_z=ref.log_z,
        is_illegal=mask,
        fallback_rows=ref.fallback_rows,
        logits=zs,
        tail=ref.tail,
        use_fp64_weights=False,
    )
    assert lazy_norm.shape == (4, 24)
    assert lazy_norm._w_shift is None

    # replay_log_probs and direct_conditional_stop_disagreement MUST NOT materialize _w_shift!
    act = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    rlp = vocab.replay_log_probs(zs, lazy_norm, act)
    assert lazy_norm._w_shift is None
    assert float(torch.max(torch.abs(rlp - vocab.replay_log_probs(zs, ref, act))).item()) <= 1e-14

    zt = torch.randn(4, 24, dtype=torch.float32)
    d_stop, p_s, _, _ = vocab.direct_conditional_stop_disagreement(zs, zt, (5, 6), normalizer_s=lazy_norm)
    assert lazy_norm._w_shift is None
    assert bool(torch.isfinite(d_stop).all().item()) and bool((p_s >= 0.0).all().item())

    # Accessing .w_shift materializes lazily and matches exact reference
    w_mat = lazy_norm.w_shift
    assert lazy_norm._w_shift is w_mat
    assert float(torch.max(torch.abs(w_mat - ref.w_shift)).item()) <= 1e-6


# ---------------------------------------------------------------------------
# 4. Signed GN Hessian with negative (p + g_rkl) & near-zero off-diagonals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dirs", [0, 1, 2, 4, 6])
def test_signed_gn_hessian_negative_weights_and_near_zero_offdiagonals(k_dirs: int) -> None:
    # Row 0: strictly negative p + g_rkl weights AND strictly negative u^T H u
    # Row 1: uniform p = q = 1/6 with orthogonal centered directions -> exact 0 off-diagonals!
    p_neg = torch.tensor([0.8, 0.1, 0.1, 1e-6, 1e-6, 1e-6], dtype=torch.float64)
    q_neg = torch.tensor([0.001, 0.4993, 0.4993, 0.0001, 0.0001, 0.0002], dtype=torch.float64)
    p_unif = torch.full((6,), 1.0 / 6.0, dtype=torch.float64)
    torch.manual_seed(909)
    zs = torch.vstack([p_neg.log(), p_unif.log(), torch.randn(2, 6, dtype=torch.float64)])
    zt = torch.vstack([q_neg.log(), p_unif.log(), torch.randn(2, 6, dtype=torch.float64)])

    _, g_rkl = vocab.stable_rkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    assert g_rkl is not None
    p0 = F.softmax(zs[0], dim=-1)
    assert float((p0 + g_rkl[0]).min().item()) < -0.3

    # Build directions with orthogonal pair on row 1 (exact zero off-diagonal!)
    base_dirs = [
        torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0, 0.0], dtype=torch.float64),
    ]
    dz_list = []
    for idx in range(k_dirs):
        t = torch.randn(4, 6, dtype=torch.float64)
        if idx < 2:
            t[0] = base_dirs[idx]
            t[1] = base_dirs[idx]
        dz_list.append(t)

    h_rkl = vocab.rkl_gn_hessian_chunk(zs, zt, dz_list, precision="fp64_ref", tile_vocab=2)
    h_fkl = vocab.fkl_gn_hessian_chunk(zs, dz_list, precision="fp64_ref", tile_vocab=2)
    assert h_rkl.shape == (4, k_dirs, k_dirs)
    assert h_fkl.shape == (4, k_dirs, k_dirs)

    if k_dirs >= 1:
        assert float(h_rkl[0, 0, 0].item()) < -0.5
    if k_dirs >= 2:
        assert abs(float(h_rkl[1, 0, 1].item())) <= 1e-14
        assert abs(float(h_fkl[1, 0, 1].item())) <= 1e-14

    if k_dirs > 0:
        for row_idx in range(4):
            zt_row = zt[row_idx]

            def _rkl_scalar(z_row: torch.Tensor, target: torch.Tensor = zt_row) -> torch.Tensor:
                lp = F.log_softmax(z_row, dim=-1)
                lq = F.log_softmax(target, dim=-1)
                return (lp.exp() * (lp - lq)).sum()

            def _fkl_scalar(z_row: torch.Tensor, target: torch.Tensor = zt_row) -> torch.Tensor:
                lp = F.log_softmax(z_row, dim=-1)
                lq = F.log_softmax(target, dim=-1)
                return (lq.exp() * (lq - lp)).sum()

            h_dense_rkl = torch.autograd.functional.hessian(_rkl_scalar, zs[row_idx])
            h_dense_fkl = torch.autograd.functional.hessian(_fkl_scalar, zs[row_idx])
            u_mat = torch.stack([d[row_idx] for d in dz_list], dim=0)
            ref_rkl = u_mat @ h_dense_rkl @ u_mat.T
            ref_fkl = u_mat @ h_dense_fkl @ u_mat.T
            assert float(torch.max(torch.abs(h_rkl[row_idx] - ref_rkl)).item()) <= 1e-12
            assert float(torch.max(torch.abs(h_fkl[row_idx] - ref_fkl)).item()) <= 1e-12


# ---------------------------------------------------------------------------
# 5. Division-free disagreement adjoint across all degenerate regimes
# ---------------------------------------------------------------------------


def test_disagreement_adjoint_all_degenerate_regimes() -> None:
    stop_ids = (4, 5)
    zs = torch.tensor(
        [
            [0.4, -0.2, 1.1, -0.8, 0.7, -0.3],
            [1000.0, 999.0, 998.0, 997.0, -1000.0, -1000.5],  # P_S == 0
            [0.3, -0.4, 0.8, 0.1, 1.5, -0.5],  # alpha == beta
            [0.2, -0.1, 0.4, 0.0, 0.0, 0.0],  # alpha == beta + 1e-8
            [0.2, -0.1, 0.4, 0.0, 0.0, 0.0],  # D_stop == 0 (1e-165 gap)
        ],
        dtype=torch.float64,
    )
    zt = torch.tensor(
        [
            [-0.1, 0.8, 0.3, -0.4, -0.2, 1.0],
            [1000.0, 999.0, 998.0, 997.0, -1000.0, -999.0],
            [-0.7, 0.6, -0.2, 0.4, 2.5, 0.5],
            [-0.5, 0.3, 0.1, -0.2, 0.0, 1e-8],
            [-0.5, 0.3, 0.1, -0.2, 0.0, 1e-165],
        ],
        dtype=torch.float64,
    )
    torch.manual_seed(404)
    dz = torch.randn(3, 5, 6, dtype=torch.float64)

    deriv = vocab.disagreement_directional_derivative(zs, zt, dz, stop_ids)
    assert bool(torch.isfinite(deriv).all().item())
    assert float(deriv[:, 1].abs().max().item()) == 0.0
    assert float(deriv[:, 2].abs().max().item()) == 0.0

    eps = 1e-6
    for k in range(3):
        dp, _, _, _ = vocab.direct_conditional_stop_disagreement(zs + eps * dz[k], zt, stop_ids)
        dm, _, _, _ = vocab.direct_conditional_stop_disagreement(zs - eps * dz[k], zt, stop_ids)
        fd = (dp - dm) / (2.0 * eps)
        assert float(torch.max(torch.abs(deriv[k] - fd)).item()) <= 1e-10


# ---------------------------------------------------------------------------
# 6. fused_vocab_directional_pass CPU fallback vs individual primitives (<= 1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dirs", [0, 4, 6])
def test_fused_vocab_directional_pass_matches_individual_primitives(k_dirs: int) -> None:
    torch.manual_seed(777 + k_dirs)
    c_len, v_s, v_t = 6, 48, 54
    zs = torch.randn(c_len, v_s, dtype=torch.float64) * 1.8
    zt = torch.randn(c_len, v_t, dtype=torch.float64) * 1.8
    mask = vocab.build_illegal_mask(v_s, [0, 1, 20, 47])
    # Trigger both fallback regimes inside the batch!
    zs[1, 20] = 400.0
    zs[2, :] = -20.0
    zs[2, 5] = 1.0
    zs[2, mask] = 0.99

    act = torch.tensor([2, 3, 5, 7, 11, 13], dtype=torch.long)
    stop_ids = (14, 15)
    dz_3d = torch.randn(k_dirs, c_len, v_s, dtype=torch.float64)
    dz_list = [dz_3d[k] for k in range(k_dirs)]

    _, g_rkl = vocab.stable_rkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    _, g_fkl = vocab.stable_fkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    _, g_term = vocab.stable_term_rkl_rows(zs, zt, stop_ids, precision="fp64_ref", need_grad=True)
    assert g_rkl is not None and g_fkl is not None and g_term is not None

    norm_full = vocab.prepare_shifted_normalizer(zs, use_fp64_weights=True)
    norm_beh = vocab.prepare_behavior_normalizer(
        zs, mask, act_ids=act, use_fp64_weights=True, full_normalizer=norm_full
    )

    fused_list = vocab.fused_vocab_directional_pass(
        zs,
        dz_list,
        zt=zt,
        act_ids=act,
        normalizer_beh=norm_beh,
        normalizer_full=norm_full,
        g_rkl=g_rkl,
        g_fkl=g_fkl,
        g_term=g_term,
        stop_ids=stop_ids,
        compute_disagreement=True,
        compute_rkl_gn=True,
        compute_fkl_gn=True,
        precision="fp64_ref",
        audit_c_res=True,
        tile_vocab=13,
    )
    fused_3d = vocab.fused_vocab_directional_pass(
        zs,
        dz_3d,
        zt=zt,
        act_ids=act,
        is_illegal=mask,
        g_rkl=g_rkl,
        g_fkl=g_fkl,
        g_term=g_term,
        stop_ids=stop_ids,
        compute_disagreement=True,
        compute_rkl_gn=True,
        compute_fkl_gn=True,
        precision="fp64_ref",
        audit_c_res=False,
        tile_vocab=13,
    )

    assert fused_list.xi is not None and fused_list.xi.shape == (c_len, k_dirs)
    assert fused_list.c_res is not None and fused_list.c_res.shape == (c_len, k_dirs)
    assert fused_3d.c_res is None
    assert fused_list.dir_rkl is not None and fused_list.dir_rkl.shape == (c_len, k_dirs)
    assert fused_list.dir_fkl is not None and fused_list.dir_fkl.shape == (c_len, k_dirs)
    assert fused_list.dir_term is not None and fused_list.dir_term.shape == (c_len, k_dirs)
    assert fused_list.dir_disagreement is not None and fused_list.dir_disagreement.shape == (c_len, k_dirs)
    assert fused_list.rkl_gn is not None and fused_list.rkl_gn.shape == (c_len, k_dirs, k_dirs)
    assert fused_list.fkl_gn is not None and fused_list.fkl_gn.shape == (c_len, k_dirs, k_dirs)

    if k_dirs == 0:
        return

    assert fused_3d.xi is not None
    assert float(torch.max(torch.abs(fused_list.xi - fused_3d.xi)).item()) <= 1e-14

    # Compare every single output against individual primitives to <= 1e-13!
    for k in range(k_dirs):
        xi_ref, cr_ref = vocab.compute_shifted_pivot_xi(dz_list[k], norm_beh, act, audit_c_res=True)
        assert cr_ref is not None
        assert float(torch.max(torch.abs(fused_list.xi[:, k] - xi_ref)).item()) <= 1e-13
        assert float(torch.max(torch.abs(fused_list.c_res[:, k] - cr_ref)).item()) <= 1e-13

        d_rkl_ref = (g_rkl * dz_list[k]).sum(dim=-1)
        d_fkl_ref = (g_fkl * dz_list[k]).sum(dim=-1)
        d_term_ref = (g_term * dz_list[k]).sum(dim=-1)
        assert float(torch.max(torch.abs(fused_list.dir_rkl[:, k] - d_rkl_ref)).item()) <= 1e-13
        assert float(torch.max(torch.abs(fused_list.dir_fkl[:, k] - d_fkl_ref)).item()) <= 1e-13
        assert float(torch.max(torch.abs(fused_list.dir_term[:, k] - d_term_ref)).item()) <= 1e-13

    dis_ref = vocab.disagreement_directional_derivative(zs, zt, dz_3d, stop_ids, normalizer_s=norm_full).transpose(0, 1)
    assert float(torch.max(torch.abs(fused_list.dir_disagreement - dis_ref)).item()) <= 1e-13

    h_rkl_ref = vocab.rkl_gn_hessian_chunk(
        zs, zt, dz_list, normalizer_s=norm_full, rkl_grad=g_rkl, precision="fp64_ref", reduce="none"
    )
    h_fkl_ref = vocab.fkl_gn_hessian_chunk(zs, dz_list, normalizer_s=norm_full, precision="fp64_ref", reduce="none")
    assert float(torch.max(torch.abs(fused_list.rkl_gn - h_rkl_ref)).item()) <= 1e-13
    assert float(torch.max(torch.abs(fused_list.fkl_gn - h_fkl_ref)).item()) <= 1e-13


# ---------------------------------------------------------------------------
# 7. fp64_ref strict protection (NEVER routed through FP32 shortcuts)
# ---------------------------------------------------------------------------


def test_fp64_ref_never_calls_fp32_triton_shortcuts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _SentinelTriton:
        @staticmethod
        def is_triton_available() -> bool:
            return True

        def __getattr__(self, name: str):
            def _boom(*args, **kwargs):
                calls.append(name)
                raise AssertionError(f"Unexpected Triton shortcut call in fp64_ref/CPU mode: {name}")

            return _boom

    monkeypatch.setattr(vocab, "_TRITON_BACKEND", _SentinelTriton())
    try:
        zs = torch.randn(3, 16, dtype=torch.float64)
        zt = torch.randn(3, 20, dtype=torch.float64)
        dz = [torch.randn(3, 16, dtype=torch.float64) for _ in range(2)]
        mask = vocab.build_illegal_mask(16, [0, 15])
        act = torch.tensor([1, 2, 3], dtype=torch.long)

        vocab.stable_fkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
        vocab.prepare_behavior_and_entropy(zs, mask, act_ids=act, precision="fp64_ref", compute_beh_entropy=True)
        vocab.shifted_entropy_rows(zs, is_illegal=mask)
        vocab.rkl_gn_hessian_chunk(zs, zt, dz, precision="fp64_ref")
        vocab.fkl_gn_hessian_chunk(zs, dz, precision="fp64_ref")
        vocab.fused_vocab_directional_pass(
            zs,
            dz,
            zt=zt,
            act_ids=act,
            is_illegal=mask,
            stop_ids=(4, 5),
            compute_disagreement=True,
            compute_rkl_gn=True,
            compute_fkl_gn=True,
            precision="fp64_ref",
        )
        assert calls == []
    finally:
        vocab.reset_triton_backend_cache()


# ---------------------------------------------------------------------------
# 8. Isolated TRITON_INTERPRET=1 end-to-end kernel logic verification on CPU
# ---------------------------------------------------------------------------


def test_triton_kernels_end_to_end_via_interpreter_subprocess() -> None:
    if not _vocab_triton.is_triton_available():
        pytest.skip("Triton not installed in this environment")

    script = r"""
import math, types, numpy as np, torch
import triton.language as tl
from triton.runtime.interpreter import TensorHandle
import examples.mirroropd.research.backends.vocab as vocab
import examples.mirroropd.research.backends._vocab_triton as vt
import verl.trainer.distillation.full_vocab_triton as fvt

def _wrap_unary(np_fn):
    def _fn(x):
        arr = np_fn(x.handle.data)
        return tl.tensor(TensorHandle(arr, x.type.scalar), x.type)
    return _fn

shim = types.SimpleNamespace(
    exp=_wrap_unary(np.exp),
    expm1=_wrap_unary(np.expm1),
    log=_wrap_unary(np.log),
    log1p=_wrap_unary(np.log1p),
)
vt.libdevice = shim
fvt.libdevice = shim

torch.manual_seed(2026)
C, V = 5, 4200  # crosses BLOCK_V=4096 boundary!
z = torch.randn(C, V, dtype=torch.float32) * 2.0
mask = vocab.build_illegal_mask(V, [0, 1, 7, 4095, 4096, V - 1])
z[1, 7] = 500.0
z[2, :] = -20.0; z[2, 2] = 1.0; z[2, mask] = 0.99
act = torch.tensor([2, 3, 2, 10, 4097], dtype=torch.int64)

res = vt.triton_prepare_behavior_and_entropy(z, mask, act_ids=act, compute_entropy=True, compute_beh_entropy=True)
norm_full_ref = vocab.prepare_shifted_normalizer(z.double(), use_fp64_weights=True)
norm_beh_ref = vocab.prepare_behavior_normalizer(z.double(), mask, act_ids=act, use_fp64_weights=True)
assert torch.equal(res["fallback_rows"], norm_beh_ref.fallback_rows)
assert float((res["log_z_beh"] - norm_beh_ref.log_z).abs().max()) <= 1e-13
assert float((res["ent_full"] - vocab.shifted_entropy_rows(z.double())).abs().max()) <= 1e-13
assert float((res["ent_beh"] - vocab.shifted_entropy_rows(z.double(), is_illegal=mask)).abs().max()) <= 1e-13
assert float((res["replay_lp"] - vocab.replay_log_probs(z.double(), norm_beh_ref, act)).abs().max()) <= 1e-13

# Kernel 2: 5 directions (4+1 split) + constant shift
zt = torch.randn(C, V + 4, dtype=torch.float32)
_, g_rkl = vocab.stable_rkl_rows(z.double(), zt.double(), precision="fp64_ref", need_grad=True)
_, g_fkl = vocab.stable_fkl_rows(z.double(), zt.double(), precision="fp64_ref", need_grad=True)
_, g_term = vocab.stable_term_rkl_rows(z.double(), zt.double(), (4, 5), precision="fp64_ref", need_grad=True)
dz_list = [torch.randn(C, V, dtype=torch.float32) for _ in range(5)]
c_out = vt.triton_fused_tangent_contractions(
    z, dz_list,
    m_beh=res["z_max_beh"], piv_beh=res["pivot_beh"], mass_beh=res["mass_beh"],
    is_illegal=mask, act_ids=act,
    m_full=res["z_max_full"], piv_full=res["pivot_full"], mass_full=res["mass_full"],
    g_rkl=g_rkl.float(), g_fkl=g_fkl.float(), g_term=g_term.float(),
    need_full_mean_rel=True,
)
for k in range(5):
    xi_r, _ = vocab.compute_shifted_pivot_xi(dz_list[k].double(), norm_beh_ref, act)
    _, mr_r = vocab.shifted_pivot_mean_rel(dz_list[k].double(), norm_full_ref)
    assert float((c_out["xi"][:, k] - xi_r).abs().max()) <= 1e-13
    assert float((c_out["mean_rel_full"][:, k] - mr_r).abs().max()) <= 1e-13

c_const = vt.triton_fused_tangent_contractions(
    z, [torch.full((C, V), 1e4, dtype=torch.float32)],
    m_beh=res["z_max_beh"], piv_beh=res["pivot_beh"], mass_beh=res["mass_beh"],
    is_illegal=mask, act_ids=act,
    m_full=res["z_max_full"], piv_full=res["pivot_full"], mass_full=res["mass_full"],
    g_rkl=g_rkl.float(), g_fkl=g_fkl.float(), g_term=g_term.float(),
    need_full_mean_rel=True,
)
assert float(c_const["xi"].abs().max()) <= 1e-15
assert float(c_const["dir_rkl"].abs().max()) <= 1e-15

# Kernel 3: negative curvature signed GN Hessian (K=5 -> diag + offdiag)
p_neg = torch.tensor([0.8, 0.1, 0.1, 1e-6, 1e-6], dtype=torch.float64)
q_neg = torch.tensor([0.001, 0.4994, 0.4994, 0.0001, 0.0001], dtype=torch.float64)
z_n = torch.vstack([p_neg.log(), torch.randn(2, 5, dtype=torch.float64)]).float()
zt_n = torch.vstack([q_neg.log(), torch.randn(2, 5, dtype=torch.float64)]).float()
_, g_n = vocab.stable_rkl_rows(z_n.double(), zt_n.double(), precision="fp64_ref", need_grad=True)
norm_n = vocab.prepare_shifted_normalizer(z_n.double(), use_fp64_weights=True)
dz_n = [torch.randn(3, 5, dtype=torch.float32) for _ in range(5)]
dz_n[0][0] = torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0], dtype=torch.float32)
h_rkl_t, h_fkl_t = vt.triton_signed_gn_hessian(z_n, dz_n, norm_n, g_rkl=g_n.double(), mode="both")
dz_n64 = [d.double() for d in dz_n]
h_rkl_r = vocab.rkl_gn_hessian_chunk(
    z_n.double(), zt_n.double(), dz_n64, normalizer_s=norm_n, rkl_grad=g_n.double(), precision="fp64_ref"
)
h_fkl_r = vocab.fkl_gn_hessian_chunk(z_n.double(), dz_n64, normalizer_s=norm_n, precision="fp64_ref")
assert float(h_rkl_t[0, 0, 0]) < -0.5
assert float((h_rkl_t - h_rkl_r).abs().max()) <= 1e-13
assert float((h_fkl_t - h_fkl_r).abs().max()) <= 1e-13

# Kernel 4: compensated expm1 FKL + zero-sum pivot + wider teacher
z4 = torch.randn(4, 128, dtype=torch.float32)
zt4 = torch.randn(4, 134, dtype=torch.float32)
zt4[0, :128] = z4[0] + 1e-5
fkl_t, gfkl_t = vt.fused_stable_fkl_rows(z4, zt4, need_grad=True)
fkl_r, gfkl_r = vocab.stable_fkl_rows(z4.double(), zt4.double(), precision="fp64_ref", need_grad=True)
assert float((fkl_t - fkl_r).abs().max()) <= 1e-5
assert float((gfkl_t.double() - gfkl_r).abs().max()) <= 1e-5
assert float(gfkl_t.double().sum(dim=-1).abs().max()) <= 1e-5
print("INTERPRETER OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Interpreter test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "INTERPRETER OK" in res.stdout
