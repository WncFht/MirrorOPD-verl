# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU numerical, contract, SM90 AOT compilation, and Triton interpreter suite for vocab & Qwen3 JVP backends."""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import _jvp_triton, _vocab_triton, params, qwen3_jvp, vocab
from tests.examples._helpers import (
    clone_params,
    make_tiny_qwen3,
    make_unit_dirs,
    patch_fp64_rmsnorm,
    set_params,
)
from verl.trainer.distillation.numerics import kl_values as verl_kl_values

REPO_ROOT = mirroropd_paths.REPO_ROOT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_sig(spec: str) -> dict[str, str]:
    """Parse a compact whitespace-delimited ``arg:type`` string into a Triton ASTSource signature."""
    return dict(item.split(":") for item in spec.split())


class _DispatchRecorder(TorchDispatchMode):
    """Records ``aten`` clone/copy/bmm/baddbmm dispatches inside tiled attention JVP."""

    def __init__(self) -> None:
        super().__init__()
        self.clones: list[tuple[tuple[int, ...], ...]] = []
        self.copies: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.bmms: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.baddbmms: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if "aten.clone" in name:
            self.clones.append(tuple(tuple(a.shape) for a in args if isinstance(a, torch.Tensor)))
        elif "aten.copy_" in name:
            self.copies.append((tuple(args[0].shape), tuple(args[1].shape)))
        elif "aten.bmm" in name:
            self.bmms.append((tuple(args[0].shape), tuple(args[1].shape)))
        elif "aten.baddbmm" in name:
            self.baddbmms.append((tuple(args[0].shape), tuple(args[1].shape), tuple(args[2].shape)))
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. Triton Availability Parity & Unified SM90 AOT Kernel Compilation Table
# ---------------------------------------------------------------------------


def test_triton_backend_availability_parity() -> None:
    assert isinstance(_vocab_triton.is_triton_available(), bool)
    vocab.reset_triton_backend_cache()
    assert vocab.has_triton_vocab_kernels() == _vocab_triton.is_triton_available()

    assert isinstance(_jvp_triton.is_triton_available(), bool)
    qwen3_jvp.reset_triton_backend_cache()
    assert qwen3_jvp.has_triton_jvp_kernels() == _jvp_triton.is_triton_available()


_OPT_W8 = {"num_warps": 8, "enable_fp_fusion": False}
_OPT_W2 = {"num_warps": 2, "enable_fp_fusion": False}
_F64_EXP = (".f64", "__nv_exp")
_NO_EX2 = ("ex2.approx",)


def _aot(
    spec_id: str,
    backend: str,
    fn: str,
    sig: str,
    consts: dict,
    *,
    opts: dict | None = None,
    req: tuple[str, ...] = (),
    forbid: tuple[str, ...] = (),
) -> tuple[str, str, str, str, dict, dict | None, tuple[str, ...], tuple[str, ...]]:
    return (spec_id, backend, fn, sig, consts, opts, req, forbid)


_SIG_BEH_ENTROPY = "M_FULL:*fp64 PIV_FULL:*i64 ILL:*i1 PART:*fp64 stride_z_row:i64"
_SIG_TANGENT = (
    "Z:*fp32 ILL:*i1 M_BEH:*fp64 M_FULL:*fp64 G_RKL:*fp32 G_FKL:*fp32 G_TERM:*fp32 DZ:*fp32 "
    "DZ_PIV_BEH:*fp64 DZ_PIV_FULL:*fp64 PART:*fp64 stride_z_row:i64 stride_rkl_row:i64 "
    "stride_fkl_row:i64 stride_term_row:i64 stride_dz_k:i64 stride_dz_row:i64 k_start:i32"
)
_SIG_GN_DIAG = (
    "Z:*fp32 G_RKL:*fp32 ILL:*i1 M_FULL:*fp64 INV_Z_SUM:*fp64 DZ:*fp32 DZ_PIV:*fp64 MEAN_REL:*fp64 "
    "PART_RKL:*fp64 PART_FKL:*fp64 stride_z_row:i64 stride_g_row:i64 stride_dz_k:i64 stride_dz_row:i64 k_start:i32"
)
_SIG_RMS_JVP = "X:*fp32 DX:*fp32 W:*fp32 DW:*fp32 Y:*fp32 DY:*fp32 K:i32 D:i32 eps_f64:fp32"
_SIG_RMS_ROPE = (
    "X:*fp32 DX:*fp32 W:*fp32 DW:*fp32 COS:*fp32 SIN:*fp32 Y:*fp32 DY:*fp32 S:i32 H:i32 K:i32 D:i32 "
    "sx_s:i32 sx_h:i32 sdx_s:i32 sdx_k:i32 sdx_h:i32 sc_s:i32 ss_s:i32 eps_f64:fp32"
)
_SIG_PERM_V = (
    "V:*fp32 DV:*fp32 VH:*fp32 DVH:*fp32 S:i32 H:i32 K:i32 D:i32 sv_s:i32 sv_h:i32 sdv_s:i32 sdv_k:i32 sdv_h:i32"
)
_SIG_EPILOGUE = (
    "DS:*fp32 DS2:*fp32 PROBS:*fp32 ROW_DOT:*fp64 q0:i32 bq:i32 j_offset:i32 nj:i32 probs_stride_row:i32 "
    "K_TOTAL:i32 k_start:i32 K_CUR:i32 M:i32 stride_ds_h:i32 stride_ds_k:i32 stride_ds_m:i32 "
    "stride_rd_h:i32 stride_rd_k:i32 stride_rd_m:i32 scale_f64:fp32"
)
_SIG_FINALIZE = (
    "O_PACK:*fp32 DO_PACK:*fp32 ROW_DOT:*fp64 OUT:*fp32 DOUT:*fp32 S:i32 Hkv:i32 G:i32 K:i32 q0:i32 bq:i32 D:i32"
)

_SM90_AOT_KERNEL_SPECS = (
    # --- _vocab_triton kernels ---
    *(
        _aot(
            f"vocab_beh_entropy_{z_ty[1:]}_{'ill' if ill else 'clean'}",
            "vocab",
            "_behavior_entropy_partials_kernel",
            f"Z:{z_ty} {_SIG_BEH_ENTROPY}",
            dict(V=151936, NUM_BLOCKS=38, HAS_ILLEGAL=ill, COMPUTE_ENTROPY=True, COMPUTE_BEH_ENTROPY=ill, BLOCK_V=4096),
            req=_F64_EXP,
            forbid=_NO_EX2,
        )
        for z_ty in ("*fp32", "*fp64")
        for ill in (False, True)
    ),
    _aot(
        "vocab_pair_stats_partials",
        "vocab",
        "_pair_stats_partials_kernel",
        "ZS:*fp32 ZT:*fp32 M_S:*fp64 PIV_S:*i64 ZT_AT_PIVS:*fp64 M_T:*fp64 PIV_T:*i64 ZS_AT_PIVT:*fp64 "
        "ILL:*i1 PART:*fp64 stride_zs_row:i64 stride_zt_row:i64",
        dict(
            V=151936,
            NUM_BLOCKS=38,
            HAS_ILLEGAL=True,
            COMPUTE_BEH_ENTROPY=True,
            NEED_RKL=True,
            NEED_FKL=True,
            BLOCK_V=4096,
        ),
        opts=_OPT_W8,
        req=_F64_EXP,
        forbid=_NO_EX2,
    ),
    _aot(
        "vocab_pair_losses_grads_apply",
        "vocab",
        "_pair_losses_grads_apply_kernel",
        "ZS:*fp32 ZT:*fp32 M_S:*fp64 LN_S:*fp64 PIV_S:*i64 ZT_AT_PIVS:*fp64 MU_P:*fp64 M_T:*fp64 LN_T:*fp64 "
        "PIV_T:*i64 ZS_AT_PIVT:*fp64 MU_Q:*fp64 G_RKL:*fp32 G_FKL:*fp32 PART:*fp64 "
        "stride_zs_row:i64 stride_zt_row:i64 stride_grkl_row:i64 stride_gfkl_row:i64",
        dict(
            V=151936, NUM_BLOCKS=38, NEED_RKL=True, NEED_RKL_GRAD=True, NEED_FKL=True, NEED_FKL_GRAD=True, BLOCK_V=4096
        ),
        opts=_OPT_W8,
        req=(*_F64_EXP, "__nv_expm1"),
        forbid=_NO_EX2,
    ),
    _aot(
        "vocab_pair_losses_grads_finish",
        "vocab",
        "_pair_losses_grads_finish_kernel",
        "PART:*fp64 PIV_S:*i64 G_RKL:*fp32 G_FKL:*fp32 VAL_RKL:*fp64 VAL_FKL:*fp64 "
        "stride_grkl_row:i64 stride_gfkl_row:i64",
        dict(NUM_BLOCKS=38, NEED_RKL=True, NEED_RKL_GRAD=True, NEED_FKL=True, NEED_FKL_GRAD=True, BLOCK_P=64),
        opts={"enable_fp_fusion": False},
        req=_F64_EXP,
        forbid=_NO_EX2,
    ),
    *(
        _aot(
            f"vocab_fused_tangent_k{k_cur}",
            "vocab",
            "_fused_tangent_contractions_kernel",
            _SIG_TANGENT,
            dict(
                V=151936,
                NUM_BLOCKS=75,
                K_CUR=k_cur,
                NEED_BEH=True,
                NEED_FULL=True,
                HAS_ILLEGAL=True,
                HAS_RKL=True,
                HAS_FKL=True,
                HAS_TERM=True,
                BLOCK_V=2048,
            ),
            opts=_OPT_W8,
            req=("__nv_exp",),
        )
        for k_cur in (1, 4, 8)
    ),
    *(
        _aot(
            f"vocab_signed_gn_diag_k{k_cur}",
            "vocab",
            "_signed_gn_diag_block_kernel",
            _SIG_GN_DIAG,
            dict(
                V=151936,
                NUM_BLOCKS=149,
                K_CUR=k_cur,
                NUM_TRI=num_tri,
                COMPUTE_RKL=True,
                COMPUTE_FKL=True,
                HAS_ILLEGAL=False,
                BLOCK_V=1024,
            ),
            opts=_OPT_W8,
            req=("__nv_exp",),
        )
        for k_cur, num_tri in ((4, 10), (6, 21))
    ),
    _aot(
        "vocab_signed_gn_offdiag_4x2",
        "vocab",
        "_signed_gn_offdiag_block_kernel",
        "Z:*fp32 G_RKL:*fp32 ILL:*i1 M_FULL:*fp64 INV_Z_SUM:*fp64 DZ:*fp32 DZ_PIV_A:*fp64 MEAN_REL_A:*fp64 "
        "DZ_PIV_B:*fp64 MEAN_REL_B:*fp64 PART_RKL:*fp64 PART_FKL:*fp64 stride_z_row:i64 stride_g_row:i64 "
        "stride_dz_k:i64 stride_dz_row:i64 ka_start:i32 kb_start:i32",
        dict(
            V=151936, NUM_BLOCKS=149, K_A=4, K_B=2, COMPUTE_RKL=True, COMPUTE_FKL=True, HAS_ILLEGAL=True, BLOCK_V=1024
        ),
        opts=_OPT_W8,
        req=("__nv_exp",),
    ),
    _aot(
        "vocab_fkl_grad_apply",
        "vocab",
        "_fkl_grad_apply_kernel",
        "Z:*fp32 T:*fp32 NEG_GAP:*fp32 MP:*fp64 NP:*fp64 SQ:*fp32 FKL:*fp64 PIVOT:*i64 GRAD:*fp32 PART:*fp64 "
        "stride_z_row:i64 stride_t_row:i64 stride_gap_row:i64 stride_grad_row:i64",
        dict(V=151936, NUM_BLOCKS=38, BLOCK_V=4096),
        req=("__nv_expm1",),
    ),
    _aot(
        "vocab_fkl_grad_finish",
        "vocab",
        "_fkl_grad_finish_kernel",
        "PART:*fp64 PIVOT:*i64 GRAD:*fp32 stride_grad_row:i64",
        dict(NUM_BLOCKS=38, BLOCK_P=64),
    ),
    # --- _jvp_triton kernels ---
    _aot("jvp_rmsnorm", "jvp", "_rmsnorm_jvp_kernel", _SIG_RMS_JVP, dict(BLOCK_D=2048), opts=_OPT_W8),
    _aot("jvp_rmsnorm_large_d", "jvp", "_rmsnorm_jvp_large_d_kernel", _SIG_RMS_JVP, dict(BLOCK_D=1024), opts=_OPT_W8),
    *(
        _aot(
            f"jvp_rmsnorm_rope_{'hskd' if h else 'khsd'}",
            "jvp",
            "_rmsnorm_rope_jvp_permute_kernel",
            _SIG_RMS_ROPE,
            dict(DY_HSKD=h, BLOCK_HALF=64),
            opts=_OPT_W2,
        )
        for h in (False, True)
    ),
    *(
        _aot(
            f"jvp_permute_v_{'hskd' if h else 'khsd'}",
            "jvp",
            "_permute_v_jvp_kernel",
            _SIG_PERM_V,
            dict(DVH_HSKD=h, BLOCK_D=128),
            opts=_OPT_W2,
        )
        for h in (False, True)
    ),
    _aot(
        "jvp_swiglu",
        "jvp",
        "_swiglu_jvp_kernel",
        "GU:*fp32 DGU:*fp32 MID:*fp32 DMID:*fp32 K:i32 INTER:i32",
        dict(BLOCK_I=1024),
        opts=_OPT_W8,
    ),
    _aot(
        "jvp_pack_q_dq_tile",
        "jvp",
        "_pack_q_dq_tile_kernel",
        "Q:*fp32 DQ:*fp32 Q_PACK:*fp32 DQ_PACK:*fp32 S:i32 Hkv:i32 G:i32 K:i32 q0:i32 bq:i32 D:i32",
        dict(BLOCK_D=128),
        opts=_OPT_W2,
    ),
    _aot(
        "jvp_causal_scale_softmax",
        "jvp",
        "_causal_scale_softmax_kernel",
        "SCORES:*fp32 q0:i32 bq:i32 q1:i32 scale_f64:fp32",
        dict(BLOCK_N=1024),
        opts=_OPT_W8,
        req=("__nv_exp",),
        forbid=_NO_EX2,
    ),
    _aot(
        "jvp_attn_epilogue_k1",
        "jvp",
        "_attn_jvp_epilogue_kernel",
        _SIG_EPILOGUE,
        dict(HAS_DS2=False, ACCUM_ROW_DOT=False, BLOCK_K=1, BLOCK_N=1024),
        opts=_OPT_W8,
    ),
    _aot(
        "jvp_attn_epilogue_k8_ds2",
        "jvp",
        "_attn_jvp_epilogue_kernel",
        _SIG_EPILOGUE,
        dict(HAS_DS2=True, ACCUM_ROW_DOT=True, BLOCK_K=8, BLOCK_N=128),
        opts=_OPT_W8,
    ),
    *(
        _aot(
            f"jvp_attn_finalize_{'skh' if s else 'ksh'}",
            "jvp",
            "_attn_jvp_finalize_scatter_kernel",
            _SIG_FINALIZE,
            dict(DOUT_SKH=s, BLOCK_D=128),
            opts=_OPT_W2,
        )
        for s in (True, False)
    ),
)


@pytest.mark.parametrize(
    (
        "spec_id",
        "backend_key",
        "kernel_name",
        "sig_str",
        "constexprs",
        "options",
        "required_tokens",
        "forbidden_tokens",
    ),
    _SM90_AOT_KERNEL_SPECS,
    ids=[s[0] for s in _SM90_AOT_KERNEL_SPECS],
)
def test_triton_kernel_sm90_aot_compile_zero_spills(
    spec_id: str,
    backend_key: str,
    kernel_name: str,
    sig_str: str,
    constexprs: dict,
    options: dict | None,
    required_tokens: tuple[str, ...],
    forbidden_tokens: tuple[str, ...],
) -> None:
    if not (_vocab_triton.is_triton_available() and _jvp_triton.is_triton_available()):
        pytest.skip("Triton not installed in this environment")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    mod = _vocab_triton if backend_key == "vocab" else _jvp_triton
    fn = getattr(mod, kernel_name)
    target = GPUTarget("cuda", 90, 32)
    compile_kwargs = {"target": target}
    if options is not None:
        compile_kwargs["options"] = options

    compiled = triton_compile(ASTSource(fn=fn, signature=_parse_sig(sig_str), constexprs=constexprs), **compile_kwargs)
    ptx = compiled.asm["ptx"]
    assert len(ptx) > 100, f"Empty PTX for {spec_id}"
    spill_stores = ptx.count("st.local")
    spill_loads = ptx.count("ld.local")
    assert spill_stores == 0 and spill_loads == 0 and ".local" not in ptx, (
        f"Unexpected register spills in {spec_id}: spill_stores={spill_stores}, spill_loads={spill_loads}"
    )
    for tok in required_tokens:
        assert tok in ptx, f"Expected PTX token {tok!r} missing in {spec_id}"
    for tok in forbidden_tokens:
        assert tok not in ptx, f"Forbidden PTX token {tok!r} found in {spec_id}"


# ---------------------------------------------------------------------------
# 2. Vocab Boundary Validation & Wider Teacher Support
# ---------------------------------------------------------------------------


def test_validate_trajectory_tensors_vectorized_and_wider_teacher() -> None:
    v_s, v_t, h_t = 64, 72, 16
    t_head = torch.randn(v_t, h_t, dtype=torch.float32)
    t_hidden = torch.randn(10, h_t, dtype=torch.float32)

    # Accepts Python list, ndarray, and torch.Tensor (including 16k-length response)
    p_t, r_t = vocab.validate_trajectory_tensors([1, 2, 3], list(range(10)), t_hidden, t_head, v_s)
    assert p_t.dtype == torch.int64 and r_t.dtype == torch.int64
    assert torch.equal(p_t, torch.tensor([1, 2, 3], dtype=torch.int64))

    long_resp = np.arange(16384, dtype=np.int64) % v_s
    t_hidden_long = torch.zeros(16384, h_t, dtype=torch.float32)
    _, r_long = vocab.validate_trajectory_tensors(torch.tensor([0, 5]), long_resp, t_hidden_long, t_head, v_s)
    assert int(r_long.numel()) == 16384

    # Rejects wider teacher when allow_wider_teacher=False, and always rejects V_t < V_s
    with pytest.raises(ValueError, match="allow_wider_teacher"):
        vocab.validate_trajectory_tensors([1], list(range(10)), t_hidden, t_head, v_s, allow_wider_teacher=False)
    with pytest.raises(ValueError, match="Teacher vocab"):
        vocab.validate_trajectory_tensors([1], list(range(10)), t_hidden, torch.randn(32, h_t), v_s)

    # Rejects bool, float, out-of-range, non-finite hidden, and illegal tokens
    for bad_resp in (
        [0, 1, True, 3, 4, 5, 6, 7, 8, 9],
        [0.0] * 10,
        torch.ones(10, dtype=torch.bool),
        np.ones(10, dtype=np.bool_),
        [-1] + [0] * 9,
        [v_s] + [0] * 9,
    ):
        with pytest.raises(ValueError):
            vocab.validate_trajectory_tensors([1, 2], bad_resp, t_hidden, t_head, v_s)

    bad_hidden = t_hidden.clone()
    bad_hidden[3, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        vocab.validate_trajectory_tensors([1, 2], list(range(10)), bad_hidden, t_head, v_s)

    ill_mask = vocab.build_illegal_mask(v_s, [5, 63])
    with pytest.raises(ValueError, match="illegal"):
        vocab.validate_trajectory_tensors([1, 2], list(range(10)), t_hidden, t_head, v_s, illegal_mask=ill_mask)


def test_native_teacher_extra_mass_and_rkl_gradient_exact() -> None:
    p = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    q = torch.tensor([[0.3, 0.2, 0.5]], dtype=torch.float64)
    got = vocab.distribution_distances(p.log(), q.log(), precision="fp64_ref")
    assert got["rkl"].item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=1e-7)
    assert got["fkl"].item() == pytest.approx(0.0, abs=1e-14)
    assert got["tv"].item() == pytest.approx(0.5)
    assert got["extra_teacher_mass"].item() == pytest.approx(0.5, abs=1e-14)
    padded = torch.cat((p, torch.zeros(1, 1, dtype=p.dtype)), dim=-1)
    mixture = 0.5 * (padded + q)
    expected_js = 0.5 * ((p * (p / mixture[:, :2]).log()).sum() + (q * (q / mixture).log()).sum())
    torch.testing.assert_close(got["js"].sum(), expected_js)

    sp = torch.tensor([[0.2, -0.4, 0.8]], dtype=torch.float64)
    tq = torch.tensor([[0.6, -0.2, 0.3, 1.2]], dtype=torch.float64)
    val, gradient = vocab.stable_rkl_rows(sp, tq, precision="fp64_ref", need_grad=True)
    p_s = sp.softmax(-1)
    gap = sp.log_softmax(-1) - tq.log_softmax(-1)[:, :3]
    expected_val = (p_s * gap).sum(-1)
    expected_grad = p_s * (gap - (p_s * gap).sum(-1, keepdim=True))
    torch.testing.assert_close(val, expected_val, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(gradient, expected_grad, atol=1e-14, rtol=1e-14)


def test_wider_teacher_support_correction_and_distances() -> None:
    torch.manual_seed(123)
    zs = torch.randn(6, 12, dtype=torch.float64)
    zt = torch.randn(6, 16, dtype=torch.float64)
    stop_ids = (10, 11)

    rkl, g_rkl = vocab.stable_rkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    fkl, g_fkl = vocab.stable_fkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    term_rkl, g_term = vocab.stable_term_rkl_rows(zs, zt, stop_ids, precision="fp64_ref", need_grad=True)
    d_stop, p_s, alpha_s, alpha_t = vocab.direct_conditional_stop_disagreement(zs, zt, stop_ids)

    # Exact chain rule holds even with wider teacher vocabulary (V_t > V_s)!
    assert float(torch.max(torch.abs((term_rkl + d_stop) - rkl)).item()) < 1e-13
    assert g_rkl is not None and g_fkl is not None and g_term is not None
    assert float(g_rkl.sum(dim=-1).abs().max().item()) < 1e-13
    assert float(g_fkl.sum(dim=-1).abs().max().item()) < 1e-13
    assert float(g_term.sum(dim=-1).abs().max().item()) < 1e-13
    assert float((alpha_s.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14
    assert float((alpha_t.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14
    assert bool((p_s > 0.0).all().item())

    # Compare distribution_distances against dense FP64 ground truth
    dists = vocab.distribution_distances(zs, zt, precision="fp64_ref")
    lp = F.log_softmax(zs, dim=-1)
    lq = F.log_softmax(zt, dim=-1)
    p = lp.exp()
    q = lq.exp()
    rkl_ref = (p * (lp - lq[:, :12])).sum(dim=-1)
    lqc = F.log_softmax(zt[:, :12], dim=-1)
    fkl_ref = (lqc.exp() * (lqc - lp)).sum(dim=-1)
    m_shared = 0.5 * (p + q[:, :12])
    m_extra = 0.5 * q[:, 12:]
    js_ref = 0.5 * (
        (p * (lp - m_shared.log())).sum(dim=-1)
        + (q[:, :12] * (lq[:, :12] - m_shared.log())).sum(dim=-1)
        + (q[:, 12:] * (lq[:, 12:] - m_extra.log())).sum(dim=-1)
    )
    tv_ref = 0.5 * ((p - q[:, :12]).abs().sum(dim=-1) + q[:, 12:].sum(dim=-1))

    assert float(torch.max(torch.abs(dists["rkl"] - rkl_ref)).item()) < 1e-13
    assert float(torch.max(torch.abs(dists["fkl"] - fkl_ref)).item()) < 1e-13
    assert float(torch.max(torch.abs(dists["js"] - js_ref)).item()) < 1e-13
    assert float(torch.max(torch.abs(dists["tv"] - tv_ref)).item()) < 1e-13
    assert float(torch.max(torch.abs(dists["extra_teacher_mass"] - q[:, 12:].sum(dim=-1))).item()) < 1e-14
    assert float(torch.max(torch.abs(dists["rkl"] - rkl)).item()) < 1e-14
    assert float(torch.max(torch.abs(dists["fkl"] - fkl)).item()) < 1e-14


# ---------------------------------------------------------------------------
# 3. Shifted Entropy, Shift Invariance, Masked Policy KL & Behavior Normalizer
# ---------------------------------------------------------------------------


def test_shifted_entropy_and_fused_directional_shift_invariance() -> None:
    torch.manual_seed(42)
    z = torch.randn(8, 256, dtype=torch.float64) * 3.0
    z[0] = 0.0
    z[1] = -30.0
    z[1, 7] = 30.0

    lp_ref = F.log_softmax(z, dim=-1)
    p_ref = lp_ref.exp()
    ent_ref = -(torch.where(p_ref > 0, p_ref * lp_ref, torch.zeros_like(p_ref))).sum(dim=-1)

    ent_unshifted = vocab.shifted_entropy_rows(z, tile_vocab=37)
    ent_shifted = vocab.shifted_entropy_rows(z + 1e4, tile_vocab=37)
    assert float(torch.max(torch.abs(ent_unshifted - ent_ref)).item()) <= 1e-13
    assert float(torch.max(torch.abs(ent_shifted - ent_ref)).item()) <= 1e-12

    # FP32 exact-offset +1e4 shift invariance
    z32_base = torch.tensor(
        [[0.0, 1.0, 2.0, -1.0, -3.0], [0.0, 0.0, 0.0, 0.0, 0.0], [20.0, 0.0, -10.0, -20.0, -30.0]],
        dtype=torch.float32,
    )
    assert (
        float(
            torch.max(
                torch.abs(vocab.shifted_entropy_rows(z32_base + 1e4) - vocab.shifted_entropy_rows(z32_base))
            ).item()
        )
        <= 1e-12
    )

    # Masked -inf entries must NOT yield NaN, while true NaN / +inf / all -inf MUST yield NaN
    z_edge = torch.tensor(
        [
            [0.0, 0.0, float("-inf"), float("-inf")],
            [0.0, float("nan"), 1.0, 2.0],
            [0.0, float("inf"), 1.0, 2.0],
            [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        ],
        dtype=torch.float64,
    )
    ent_edge = vocab.shifted_entropy_rows(z_edge)
    assert abs(float(ent_edge[0].item()) - math.log(2.0)) < 1e-14
    assert torch.isnan(ent_edge[1:]).all()

    # Masked behavior entropy, prepare_behavior_and_entropy, and fused_vocab_directional_pass shift invariance
    torch.manual_seed(17)
    c_len, v_s, v_t = 8, 96, 104
    zs64 = torch.randn(c_len, v_s, dtype=torch.float64) * 2.5
    zt64 = torch.randn(c_len, v_t, dtype=torch.float64) * 2.5
    mask = vocab.build_illegal_mask(v_s, [0, 1, 13, 95])
    act = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long)
    stop_ids = (10, 11)

    ent_beh_base = vocab.shifted_entropy_rows(zs64, is_illegal=mask, tile_vocab=19)
    ent_beh_shift = vocab.shifted_entropy_rows(zs64 + 1e4, is_illegal=mask, tile_vocab=19)
    assert float(torch.max(torch.abs(ent_beh_shift - ent_beh_base)).item()) <= 1e-12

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


def test_masked_policy_kl_rows_eliminates_negative_kl_bug() -> None:
    s = torch.tensor([[0.0, 0.0, 50.0]], dtype=torch.float64)
    t = torch.tensor([[0.0, 1e-9, 50.0]], dtype=torch.float64)

    out = vocab.masked_policy_kl_rows(s, t, illegal_ids=[2], precision="fp64_ref")
    rkl_val = float(out["rkl"].item())
    fkl_val = float(out["fkl"].item())
    assert rkl_val > 0.0, f"Expected strictly positive masked RKL, got {rkl_val}"
    assert fkl_val > 0.0, f"Expected strictly positive masked FKL, got {fkl_val}"
    assert abs(rkl_val - 1.25e-19) < 1e-20
    assert abs(fkl_val - 1.25e-19) < 1e-20

    # Duplicate illegal IDs and internal hole give identical positive result
    out_dup = vocab.masked_policy_kl_rows(s, t, illegal_ids=[2, 2], precision="fp64_ref")
    assert float(torch.max(torch.abs(out_dup["rkl"] - out["rkl"])).item()) == 0.0

    s_hole = torch.tensor([[0.0, 50.0, 0.0]], dtype=torch.float64)
    t_hole = torch.tensor([[0.0, 50.0, 1e-9]], dtype=torch.float64)
    out_hole = vocab.masked_policy_kl_rows(s_hole, t_hole, illegal_ids=[1], precision="fp64_ref")
    assert abs(float(out_hole["rkl"].item()) - 1.25e-19) < 1e-20

    # Rejects all-illegal mask
    with pytest.raises(ValueError, match="No legal tokens"):
        vocab.masked_policy_kl_rows(s, t, illegal_ids=[0, 1, 2])


@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize(
    "pattern,raw_ids",
    [
        ("prefix", [0, 1, 2, 1]),
        ("suffix", [29, 30, 31, 30]),
        ("holes", [3, 7, 15, 7, 22]),
        ("empty", []),
    ],
)
def test_illegal_mask_behavior_normalizer_fallbacks_and_underflow(
    use_fp64: bool, pattern: str, raw_ids: list[int]
) -> None:
    v = 36
    dtype = torch.float64 if use_fp64 else torch.float32
    precision = "fp64_ref" if use_fp64 else "fp32_fast"
    torch.manual_seed(77)

    mask = vocab.build_illegal_mask(v, raw_ids)
    assert mask.dtype == torch.bool and mask.shape == (v,)

    legal_indices = torch.nonzero(~mask, as_tuple=False).squeeze(-1)
    ill_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    legal_a, legal_b = int(legal_indices[0].item()), int(legal_indices[1].item())

    # 5 rows covering: safe normal, piv_full in I with +500 illegal logit (underflow guard),
    # legal piv_full with mass_ill > 0.5*mass_full, illegal +inf column, and random row.
    logits = torch.randn(5, v, dtype=dtype)
    logits[0, legal_a] = 20.0
    if ill_indices.numel() > 0:
        ill_0 = int(ill_indices[0].item())
        logits[1, :] = 0.0
        logits[1, legal_a] = 1.0
        logits[1, legal_b] = 2.0
        logits[1, ill_0] = 500.0
        logits[2, :] = -20.0
        logits[2, legal_a] = 1.0
        logits[2, ill_indices] = 0.99
        logits[3, :] = -1.0
        logits[3, legal_b] = 0.5
        logits[3, ill_0] = float("inf")

    act_ids = torch.tensor([legal_a, legal_b, legal_a, legal_b, legal_a], dtype=torch.long)
    norm = vocab.prepare_behavior_normalizer(logits, mask, act_ids=act_ids, use_fp64_weights=use_fp64)
    bundle = vocab.prepare_behavior_and_entropy(
        logits, mask, act_ids=act_ids, precision=precision, compute_beh_entropy=True
    )
    assert norm.fallback_rows is not None and bundle.behavior_normalizer.fallback_rows is not None
    if ill_indices.numel() > 0:
        assert bool(norm.fallback_rows[1].item()), f"Expected fallback on piv_full in I ({pattern})"
        assert bool(norm.fallback_rows[3].item()), f"Expected fallback on illegal +inf ({pattern})"
        assert bool(bundle.behavior_normalizer.fallback_rows[1].item())
        assert bool(bundle.behavior_normalizer.fallback_rows[3].item())
    if ill_indices.numel() >= 2:
        assert bool(norm.fallback_rows[2].item()), f"Expected fallback on mass_ill > 0.5*mass_full ({pattern})"
        assert bool(bundle.behavior_normalizer.fallback_rows[2].item())

    # Exact equivalence vs dense -inf masked reference (<= 1e-14!)
    z_clone = logits.clone()
    if ill_indices.numel() > 0:
        z_clone[:, mask] = float("-inf")
    ref_norm = vocab.prepare_shifted_normalizer(z_clone, use_fp64_weights=use_fp64)
    assert float(torch.max(torch.abs(norm.log_z - ref_norm.log_z)).item()) <= 1e-14
    assert float(torch.max(torch.abs(norm.z_sum - ref_norm.z_sum)).item()) <= 1e-14
    assert float(torch.max(torch.abs(bundle.behavior_normalizer.log_z - ref_norm.log_z)).item()) <= 1e-14

    dz = torch.randn(5, v, dtype=dtype)
    xi_got, c_none = vocab.compute_shifted_pivot_xi(dz, norm, act_ids, audit_c_res=False)
    assert c_none is None
    xi_ref, c_ref = vocab.compute_shifted_pivot_xi(dz, ref_norm, act_ids, audit_c_res=True)
    assert c_ref is not None and float(c_ref.max().item()) <= 1e-14
    assert float(torch.max(torch.abs(xi_got - xi_ref)).item()) <= 1e-14

    rlp = vocab.replay_log_probs(logits, norm, act_ids)
    rlp_ref = logits.gather(1, act_ids.unsqueeze(1)).squeeze(1).double() - ref_norm.log_z
    assert float(torch.max(torch.abs(rlp - rlp_ref)).item()) <= 1e-14
    assert bundle.replay_lp is not None and bool(torch.isfinite(bundle.replay_lp).all().item())
    assert float(torch.max(torch.abs(bundle.replay_lp - rlp_ref)).item()) <= 1e-14

    # Shift-invariant xi under dz = +1e4 (<= 1e-15!)
    dz_const = torch.full((5, v), 1e4, dtype=dtype)
    xi_const, c_const = vocab.compute_shifted_pivot_xi(dz_const, norm, act_ids, audit_c_res=True)
    assert float(xi_const.abs().max().item()) <= 1e-15
    assert c_const is not None and float(c_const.max().item()) <= 1e-15

    # Explicit ValueError when act in I
    if ill_indices.numel() > 0:
        bad_act = act_ids.clone()
        bad_act[0] = int(ill_indices[0].item())
        with pytest.raises(ValueError, match="illegal"):
            vocab.prepare_behavior_normalizer(logits, mask, act_ids=bad_act, use_fp64_weights=use_fp64)
        with pytest.raises(ValueError, match="illegal"):
            vocab.prepare_behavior_and_entropy(logits, mask, act_ids=bad_act)
        with pytest.raises(ValueError, match="illegal"):
            vocab.compute_shifted_pivot_xi(dz, norm, bad_act)
        with pytest.raises(ValueError, match="illegal"):
            vocab.replay_log_probs(logits, norm, bad_act)
        with pytest.raises(ValueError, match="illegal"):
            vocab.fused_vocab_directional_pass(logits, [dz], act_ids=bad_act, normalizer_beh=norm)

    # Rejects uint8 mask explicitly (never allows bitwise ~ on uint8!)
    with pytest.raises(ValueError, match="torch.bool"):
        vocab.prepare_behavior_normalizer(torch.randn(2, v, dtype=dtype), torch.zeros(v, dtype=torch.uint8))
    with pytest.raises(ValueError, match="torch.bool"):
        vocab.prepare_behavior_and_entropy(torch.randn(2, v, dtype=dtype), torch.zeros(v, dtype=torch.uint8))


def test_shifted_pivot_xi_exact_zero_expectation_counterexample() -> None:
    """Uniform 2-action policy with dz=(1, -2^-24) in FP32 must preserve exact zero expectation."""
    z_2 = torch.zeros(1, 2, dtype=torch.float32)
    dz_2 = torch.tensor([[1.0, -(2.0**-24)]], dtype=torch.float32)
    norm = vocab.prepare_shifted_normalizer(z_2, use_fp64_weights=False)
    xi_0, cr_0 = vocab.compute_shifted_pivot_xi(dz_2, norm, [0], audit_c_res=True)
    xi_1, cr_1 = vocab.compute_shifted_pivot_xi(dz_2, norm, [1], audit_c_res=True)
    assert abs(0.5 * float(xi_0.item()) + 0.5 * float(xi_1.item())) <= 1e-15
    assert cr_0 is not None and float(cr_0.item()) <= 1e-15
    assert cr_1 is not None and float(cr_1.item()) <= 1e-15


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
# 4. Division-Free Disagreement Adjoint, Signed GN Hessian & Chunked Backward
# ---------------------------------------------------------------------------


def test_disagreement_directional_derivative_vs_fp64_central_fd_all_regimes() -> None:
    stop_ids = (4, 5)
    # 5 rows covering: normal, P_S==0, alpha==beta, alpha==beta+1e-8, and D_stop==0 via 1e-165 gap
    zs = torch.tensor(
        [
            [0.5, -0.3, 1.2, -0.7, 0.8, -0.2],
            [1000.0, 999.0, 998.0, 997.0, -1000.0, -1000.5],
            [0.3, -0.4, 0.8, 0.1, 1.5, -0.5],
            [0.2, -0.1, 0.4, 0.0, 0.0, 0.0],
            [0.2, -0.1, 0.4, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    zt = torch.tensor(
        [
            [-0.2, 0.9, 0.4, -0.5, -0.3, 1.1],
            [1000.0, 999.0, 998.0, 997.0, -1000.0, -999.0],
            [-0.7, 0.6, -0.2, 0.4, 2.5, 0.5],  # shifted by +1.0 -> exact alpha == beta!
            [-0.5, 0.3, 0.1, -0.2, 0.0, 1e-8],
            [-0.5, 0.3, 0.1, -0.2, 0.0, 1e-165],
        ],
        dtype=torch.float64,
    )
    torch.manual_seed(303)
    dz = torch.randn(3, 5, 6, dtype=torch.float64)

    norm_s = vocab.prepare_shifted_normalizer(zs, use_fp64_weights=True)
    norm_t = vocab.prepare_shifted_normalizer(zt, use_fp64_weights=True)
    d_stop, p_s, _, _ = vocab.direct_conditional_stop_disagreement(
        zs, zt, stop_ids, normalizer_s=norm_s, normalizer_t=norm_t
    )
    assert float(p_s[1].item()) == 0.0 and float(d_stop[1].item()) == 0.0
    assert float(d_stop[2].item()) == 0.0
    assert float(d_stop[3].item()) > 0.0
    assert float(d_stop[4].item()) == 0.0

    got_3d = vocab.disagreement_directional_derivative(zs, zt, dz, stop_ids, normalizer_s=norm_s, normalizer_t=norm_t)
    got_3d_fresh = vocab.disagreement_directional_derivative(zs, zt, dz, stop_ids)
    got_2d_0 = vocab.disagreement_directional_derivative(
        zs, zt, dz[0], stop_ids, normalizer_s=norm_s, normalizer_t=norm_t
    )
    assert float(torch.max(torch.abs(got_3d - got_3d_fresh)).item()) <= 1e-14
    assert torch.equal(got_3d[0], got_2d_0)
    assert bool(torch.isfinite(got_3d).all().item())

    # Exact central FD check (<= 1e-10 across ALL 5 rows!)
    eps = 1e-6
    for k in range(3):
        dp, _, _, _ = vocab.direct_conditional_stop_disagreement(zs + eps * dz[k], zt, stop_ids)
        dm, _, _, _ = vocab.direct_conditional_stop_disagreement(zs - eps * dz[k], zt, stop_ids)
        fd = (dp - dm) / (2.0 * eps)
        err = torch.abs(got_3d[k] - fd)
        assert float(err.max().item()) <= 1e-10, f"FD mismatch on dir {k}: got={got_3d[k]}, fd={fd}, err={err}"

    # Exact zero on P_S == 0 and alpha == beta
    assert float(got_3d[:, 1].abs().max().item()) == 0.0
    assert float(got_3d[:, 2].abs().max().item()) == 0.0

    # Exact shift invariance under dz = +1e4 in high-stop-logit FP32 regime
    zs_hi = torch.tensor([[0.0, 30.0, 30.0]], dtype=torch.float32)
    zt_hi = torch.tensor([[0.0, 30.0, 20.0]], dtype=torch.float32)
    dz_const = torch.full((1, 3), 1e4, dtype=torch.float32)
    deriv_const = vocab.disagreement_directional_derivative(zs_hi, zt_hi, dz_const, stop_ids=(1, 2))
    assert float(deriv_const.abs().max().item()) <= 1e-15


@pytest.mark.parametrize("k_dirs", [0, 1, 2, 4, 6])
def test_signed_gn_hessian_negative_curvature_zero_offdiag_and_shift_invariance(k_dirs: int) -> None:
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
    assert float((p0 + g_rkl[0]).min().item()) < -0.3, "Test must exercise strictly negative p + g_rkl weights"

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

    if k_dirs == 4:
        dz_3d = torch.stack(dz_list, dim=0)
        h_rkl_sum = vocab.rkl_gn_hessian_chunk(zs, zt, dz_3d, precision="fp64_ref", reduce="sum", tile_vocab=2)
        assert float(torch.max(torch.abs(h_rkl.sum(dim=0) - h_rkl_sum)).item()) <= 1e-14
        h_rkl_shifted = vocab.rkl_gn_hessian_chunk(zs + 1e4, zt + 1e4, dz_3d + 1e4, precision="fp64_ref")
        assert float(torch.max(torch.abs(h_rkl_shifted - h_rkl)).item()) <= 1e-10


@pytest.mark.parametrize("tie", [True, False])
def test_chunked_rkl_backward_matches_autograd_fp64_reference(tie: bool) -> None:
    model_ref = make_tiny_qwen3(seed=41 if tie else 43, tie=tie, dtype=torch.float64)
    model_chk = make_tiny_qwen3(seed=41 if tie else 43, tie=tie, dtype=torch.float64)
    set_params(model_chk, clone_params(model_ref))

    torch.manual_seed(88)
    ids = torch.tensor([[2, 9, 17, 5, 31, 44, 12, 6, 20, 3]], dtype=torch.long)
    # Wider teacher vocab V_t = 70 > V_s = 64
    t_hidden = torch.randn(ids.shape[1], 24, dtype=torch.float64)
    t_head = torch.randn(70, 24, dtype=torch.float64)
    row_weights = torch.rand(ids.shape[1], dtype=torch.float64) + 0.1
    denom = float(ids.shape[1])

    model_ref.zero_grad(set_to_none=True)
    h_ref = model_ref.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    zs_ref = F.linear(h_ref, model_ref.get_output_embeddings().weight)
    zt_ref = F.linear(t_hidden, t_head)
    loss_ref_t = (verl_kl_values(zs_ref, zt_ref) * row_weights).sum() / denom
    loss_ref_t.backward()

    model_chk.zero_grad(set_to_none=True)
    h_chk = model_chk.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    loss_chk = vocab.chunked_rkl_backward(
        model_chk,
        h_chk,
        t_hidden,
        t_head,
        chunk_size=3,
        precision="fp64_ref",
        denominator=denom,
        row_weights=row_weights,
    )

    assert abs(loss_chk - float(loss_ref_t.item())) <= 1e-12
    for (n_r, p_r), (n_c, p_c) in zip(model_ref.named_parameters(), model_chk.named_parameters(), strict=True):
        assert n_r == n_c
        assert p_r.grad is not None and p_c.grad is not None
        assert float(torch.max(torch.abs(p_r.grad - p_c.grad)).item()) <= 1e-11, f"Grad mismatch on {n_r} (tie={tie})"


def test_chunked_rkl_backward_standalone_head_and_modes() -> None:
    torch.manual_seed(91)
    n_tok, h_dim, v_s = 9, 16, 20
    s_head_0 = torch.randn(v_s, h_dim, dtype=torch.float64)
    hidden_0 = torch.randn(n_tok, h_dim, dtype=torch.float64)
    t_hidden = torch.randn(n_tok, h_dim, dtype=torch.float64)
    t_head = torch.randn(v_s, h_dim, dtype=torch.float64)
    stop_ids = (18, 19)

    for mode in ("rkl", "fkl", "term_rkl"):
        s_head_r = s_head_0.clone().requires_grad_(True)
        hid_r = hidden_0.clone().requires_grad_(True)
        zs_r = F.linear(hid_r, s_head_r)
        zt_r = F.linear(t_hidden, t_head)
        if mode == "rkl":
            loss_r = verl_kl_values(zs_r, zt_r).sum()
        elif mode == "fkl":
            lq_r = F.log_softmax(zt_r, dim=-1)
            lp_r = F.log_softmax(zs_r, dim=-1)
            loss_r = (lq_r.exp() * (lq_r - lp_r)).sum()
        else:
            from verl.trainer.distillation.termination import TerminationActionMap

            act = TerminationActionMap.create(v_s, stop_ids, torch.device("cpu"))
            sc, _ = act.coarsen(zs_r, compensated=False)
            tc, _ = act.coarsen(zt_r, compensated=False)
            loss_r = verl_kl_values(sc, tc).sum()
        loss_r.backward()

        s_head_c = s_head_0.clone().requires_grad_(True)
        hid_c = hidden_0.clone().requires_grad_(True)
        loss_c = vocab.chunked_rkl_backward(
            s_head_c,
            hid_c,
            t_hidden,
            t_head,
            chunk_size=4,
            precision="fp64_ref",
            mode=mode,
            stop_ids=stop_ids if mode == "term_rkl" else None,
        )
        assert abs(loss_c - float(loss_r.item())) <= 1e-12
        assert s_head_c.grad is not None and s_head_r.grad is not None
        assert hid_c.grad is not None and hid_r.grad is not None
        assert float(torch.max(torch.abs(s_head_c.grad - s_head_r.grad)).item()) <= 1e-11
        assert float(torch.max(torch.abs(hid_c.grad - hid_r.grad)).item()) <= 1e-11


# ---------------------------------------------------------------------------
# 5. Fused Vocab Directional Pass, fp64_ref Guard & Algebraic Term RKL Bundle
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

    for k in range(k_dirs):
        xi_ref, cr_ref = vocab.compute_shifted_pivot_xi(dz_list[k], norm_beh, act, audit_c_res=True)
        assert cr_ref is not None
        assert float(torch.max(torch.abs(fused_list.xi[:, k] - xi_ref)).item()) <= 1e-13
        assert float(torch.max(torch.abs(fused_list.c_res[:, k] - cr_ref)).item()) <= 1e-13

        assert float(torch.max(torch.abs(fused_list.dir_rkl[:, k] - (g_rkl * dz_list[k]).sum(dim=-1))).item()) <= 1e-13
        assert float(torch.max(torch.abs(fused_list.dir_fkl[:, k] - (g_fkl * dz_list[k]).sum(dim=-1))).item()) <= 1e-13
        assert (
            float(torch.max(torch.abs(fused_list.dir_term[:, k] - (g_term * dz_list[k]).sum(dim=-1))).item()) <= 1e-13
        )

    dis_ref = vocab.disagreement_directional_derivative(zs, zt, dz_3d, stop_ids, normalizer_s=norm_full).transpose(0, 1)
    assert float(torch.max(torch.abs(fused_list.dir_disagreement - dis_ref)).item()) <= 1e-13

    h_rkl_ref = vocab.rkl_gn_hessian_chunk(
        zs, zt, dz_list, normalizer_s=norm_full, rkl_grad=g_rkl, precision="fp64_ref", reduce="none"
    )
    h_fkl_ref = vocab.fkl_gn_hessian_chunk(zs, dz_list, normalizer_s=norm_full, precision="fp64_ref", reduce="none")
    assert float(torch.max(torch.abs(fused_list.rkl_gn - h_rkl_ref)).item()) <= 1e-13
    assert float(torch.max(torch.abs(fused_list.fkl_gn - h_fkl_ref)).item()) <= 1e-13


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


def test_algebraic_term_rkl_pair_bundle_and_adjoint_projections() -> None:
    torch.manual_seed(919)
    c_len, h_dim, v_s, v_t, k_dirs = 7, 16, 40, 44, 5
    h_s = torch.randn(c_len, h_dim, dtype=torch.float64)
    w_s = torch.randn(v_s, h_dim, dtype=torch.float64)
    zs = h_s @ w_s.T
    zt = torch.randn(c_len, v_t, dtype=torch.float64)
    stop_ids = (38, 39)
    # Row 0: make non-stop distributions identical so D_stop dominates RKL (exercises cancellation fallback!)
    zt[0, :38] = zs[0, :38]
    zt[0, 38] = zs[0, 38] + 3.0
    zt[0, 39] = zs[0, 39] - 3.0
    zt[0, 40:] = -100.0
    mask = vocab.build_illegal_mask(v_s, [0, 1])
    act = torch.tensor([2, 3, 4, 5, 6, 7, 8], dtype=torch.long)

    # 1. prepare_pair_losses_and_normalizers matches standalone primitives
    pair = vocab.prepare_pair_losses_and_normalizers(
        zs, zt, is_illegal=mask, act_ids=act, stop_ids=stop_ids, precision="fp64_ref", compute_beh_entropy=True
    )
    rkl_ref, g_rkl_ref = vocab.stable_rkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    fkl_ref, g_fkl_ref = vocab.stable_fkl_rows(
        zs, zt, precision="fp64_ref", need_grad=True, normalizer_s=pair.student.full_normalizer
    )
    assert pair.rkl is not None and pair.fkl is not None and pair.g_rkl is not None and pair.g_fkl is not None
    assert float((pair.rkl - rkl_ref).abs().max()) <= 1e-13
    assert float((pair.fkl - fkl_ref).abs().max()) <= 1e-13
    assert float((pair.g_rkl - g_rkl_ref).abs().max()) <= 1e-13
    assert float((pair.g_fkl - g_fkl_ref).abs().max()) <= 1e-13

    # 2. Algebraic term_rkl + cancellation-safe fallback + lazy stop_eos_grad_weights
    term_ref, g_term_ref = vocab.stable_term_rkl_rows(zs, zt, stop_ids, precision="fp64_ref", need_grad=True)
    d_stop, p_s, _, _ = vocab.direct_conditional_stop_disagreement(
        zs, zt, stop_ids, normalizer_s=pair.student.full_normalizer, normalizer_t=pair.teacher_normalizer
    )
    term_alg, g_term_stop = vocab.algebraic_term_rkl_from_rkl(
        zs,
        zt,
        stop_ids,
        pair.rkl,
        d_stop,
        normalizer_s=pair.student.full_normalizer,
        normalizer_t=pair.teacher_normalizer,
        precision="fp64_ref",
    )
    assert float((term_alg - term_ref).abs().max()) <= 1e-13
    assert float((g_term_stop - g_term_ref[:, list(stop_ids)]).abs().max()) <= 1e-12

    # +1e4 shift invariance and illegal stop token zeroing in algebraic_term_rkl_from_rkl
    zs_sh = zs + 1e4
    zt_sh = zt + 1e4
    ns_sh = vocab.prepare_shifted_normalizer(zs_sh, use_fp64_weights=True)
    nt_sh = vocab.prepare_shifted_normalizer(zt_sh, use_fp64_weights=True)
    term_sh, g_stop_sh = vocab.algebraic_term_rkl_from_rkl(
        zs_sh, zt_sh, stop_ids, pair.rkl, d_stop, normalizer_s=ns_sh, normalizer_t=nt_sh, precision="fp64_ref"
    )
    assert float((term_sh - term_alg).abs().max()) <= 1e-12
    assert float((g_stop_sh - g_term_stop).abs().max()) <= 1e-12

    ill_stop_mask = vocab.build_illegal_mask(v_s, [38])
    ns_ill = vocab.prepare_behavior_normalizer(zs, ill_stop_mask, use_fp64_weights=True)
    _, g_stop_ill = vocab.algebraic_term_rkl_from_rkl(
        zs,
        zt,
        stop_ids,
        pair.rkl,
        d_stop,
        normalizer_s=ns_ill,
        normalizer_t=pair.teacher_normalizer,
        precision="fp64_ref",
    )
    assert bool(torch.isfinite(g_stop_ill).all().item())
    assert float(g_stop_ill[:, 0].abs().max()) == 0.0

    lazy_s = vocab.ShiftedNormalizer(
        w_shift=None,
        z_sum=pair.student.full_normalizer.z_sum,
        z_max=pair.student.full_normalizer.z_max,
        pivot=pair.student.full_normalizer.pivot,
        log_z=pair.student.full_normalizer.log_z,
        logits=zs,
        tail=pair.student.full_normalizer.tail,
        use_fp64_weights=True,
    )
    g_dis_stop = vocab.stop_eos_grad_weights(zs, zt, stop_ids, normalizer_s=lazy_s, d_stop=d_stop)
    assert lazy_s._w_shift is None, "stop_eos_grad_weights must not materialize _w_shift!"
    assert float(((pair.g_rkl[:, list(stop_ids)] - g_dis_stop) - g_term_ref[:, list(stop_ids)]).abs().max()) <= 1e-12
    g_dis_full = pair.g_rkl - g_term_ref

    # 3. fused_vocab_directional_pass(..., compute_term_rkl_algebraic=True) without g_term
    dhs_ksh = torch.randn(k_dirs, c_len, h_dim, dtype=torch.float64)
    dw_k = [torch.randn(v_s, h_dim, dtype=torch.float64) for _ in range(k_dirs)]
    dz_3d = torch.stack([dhs_ksh[k] @ w_s.T + h_s @ dw_k[k].T for k in range(k_dirs)], dim=0)

    fused_alg = vocab.fused_vocab_directional_pass(
        zs,
        dz_3d,
        zt=zt,
        act_ids=act,
        normalizer_beh=pair.student.behavior_normalizer,
        normalizer_full=pair.student.full_normalizer,
        g_rkl=pair.g_rkl,
        g_fkl=pair.g_fkl,
        stop_ids=stop_ids,
        compute_disagreement=True,
        compute_term_rkl_algebraic=True,
        precision="fp64_ref",
    )
    fused_exact = vocab.fused_vocab_directional_pass(
        zs,
        dz_3d,
        zt=zt,
        act_ids=act,
        normalizer_beh=pair.student.behavior_normalizer,
        normalizer_full=pair.student.full_normalizer,
        g_rkl=pair.g_rkl,
        g_fkl=pair.g_fkl,
        g_term=g_term_ref,
        stop_ids=stop_ids,
        compute_disagreement=True,
        precision="fp64_ref",
    )
    assert fused_alg.dir_term is not None and fused_exact.dir_term is not None
    assert float((fused_alg.dir_term - fused_exact.dir_term).abs().max()) <= 1e-12

    # 4. Exact compute_gn=False adjoint_directional_projections (V-chunked, zero [K, C, V] dz!)
    grad_map = {"rkl": pair.g_rkl, "fkl": pair.g_fkl, "term": g_term_ref, "dis": g_dis_full}
    adj_sum = vocab.adjoint_directional_projections(
        h_s, dhs_ksh, w_s, dw_k, grad_map, reduce="sum", dhs_skh=False, vocab_chunk=7
    )
    adj_none = vocab.adjoint_directional_projections(
        h_s, dhs_ksh.transpose(0, 1).contiguous(), w_s, dw_k, grad_map, reduce="none", dhs_skh=True, vocab_chunk=7
    )
    with pytest.raises(ValueError, match="head_tangents"):
        vocab.adjoint_directional_projections(h_s, dhs_ksh, w_s, dw_k[:-1], grad_map)
    assert (
        fused_exact.dir_rkl is not None and fused_exact.dir_fkl is not None and fused_exact.dir_disagreement is not None
    )
    assert float((adj_none["rkl"] - fused_exact.dir_rkl).abs().max()) <= 1e-12
    assert float((adj_none["fkl"] - fused_exact.dir_fkl).abs().max()) <= 1e-12
    assert float((adj_none["term"] - fused_exact.dir_term).abs().max()) <= 1e-12
    assert float((adj_none["dis"] - fused_exact.dir_disagreement).abs().max()) <= 1e-12
    assert float((adj_sum["rkl"] - fused_exact.dir_rkl.sum(dim=0)).abs().max()) <= 1e-12
    assert float((adj_sum["fkl"] - fused_exact.dir_fkl.sum(dim=0)).abs().max()) <= 1e-12
    assert float((adj_sum["term"] - fused_exact.dir_term.sum(dim=0)).abs().max()) <= 1e-12
    assert float((adj_sum["dis"] - fused_exact.dir_disagreement.sum(dim=0)).abs().max()) <= 1e-12


# ---------------------------------------------------------------------------
# 6. Qwen3 Analytical JVP, PreparedDirections, Zero-KV-Clone & Primal Cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("attention_bias", [False, True])
def test_prepared_directions_packed_layout_zero_duplicates_and_tied_head_alias(tie: bool, attention_bias: bool) -> None:
    model = make_tiny_qwen3(
        seed=31,
        tie=tie,
        dtype=torch.float32,
        intermediate_size=48,
        attention_bias=attention_bias,
        max_position_embeddings=256,
    )
    dirs = make_unit_dirs(model, 4, seed=41, dtype=torch.float32)
    prep = qwen3_jvp.prepare_directions(model, dirs)

    assert len(prep.names) == 4
    assert len(prep.packed_layers) == len(model.model.layers)
    assert prep.dw_final_norm is not None
    assert tuple(prep.dw_final_norm.shape) == (4, 32)

    for k_idx in range(4):
        if tie:
            assert prep.head_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["model.embed_tokens.weight"].data_ptr()
        else:
            assert prep.head_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["lm_head.weight"].data_ptr()
        assert prep.embed_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["model.embed_tokens.weight"].data_ptr()

    for li, pl in enumerate(prep.packed_layers):
        prefix = f"model.layers.{li}"
        assert tuple(pl.dw_qkv.shape) == (4, 64, 32)
        assert tuple(pl.dw_o.shape) == (4, 32, 32)
        assert tuple(pl.dw_gate_up.shape) == (4, 96, 32)
        assert tuple(pl.dw_down.shape) == (4, 32, 48)
        assert (pl.db_qkv is not None) == attention_bias
        assert (pl.db_o is not None) == attention_bias

        for k_idx, dn in enumerate(prep.names):
            t_map = prep.tensors[k_idx]
            raw = dirs[dn]
            assert torch.equal(pl.dw_qkv[k_idx, :32, :], raw[f"{prefix}.self_attn.q_proj.weight"])
            assert torch.equal(pl.dw_qkv[k_idx, 32:48, :], raw[f"{prefix}.self_attn.k_proj.weight"])
            assert torch.equal(pl.dw_qkv[k_idx, 48:, :], raw[f"{prefix}.self_attn.v_proj.weight"])
            assert torch.equal(pl.dw_o[k_idx], raw[f"{prefix}.self_attn.o_proj.weight"])
            assert torch.equal(pl.dw_gate_up[k_idx, :48, :], raw[f"{prefix}.mlp.gate_proj.weight"])
            assert torch.equal(pl.dw_gate_up[k_idx, 48:, :], raw[f"{prefix}.mlp.up_proj.weight"])
            assert torch.equal(pl.dw_down[k_idx], raw[f"{prefix}.mlp.down_proj.weight"])

            qkv_storage = pl.dw_qkv.untyped_storage().data_ptr()
            for proj in ("q_proj", "k_proj", "v_proj"):
                view_t = t_map[f"{prefix}.self_attn.{proj}.weight"]
                assert view_t.is_contiguous()
                assert view_t.untyped_storage().data_ptr() == qkv_storage
            assert t_map[f"{prefix}.self_attn.o_proj.weight"].untyped_storage().data_ptr() == (
                pl.dw_o.untyped_storage().data_ptr()
            )
            gu_storage = pl.dw_gate_up.untyped_storage().data_ptr()
            for proj in ("gate_proj", "up_proj"):
                view_t = t_map[f"{prefix}.mlp.{proj}.weight"]
                assert view_t.is_contiguous()
                assert view_t.untyped_storage().data_ptr() == gu_storage
            assert t_map[f"{prefix}.mlp.down_proj.weight"].untyped_storage().data_ptr() == (
                pl.dw_down.untyped_storage().data_ptr()
            )


def test_prepare_directions_strict_tied_alias_precast_and_single_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    m32 = make_tiny_qwen3(seed=29, tie=True, dtype=torch.float32)
    dirs32 = make_unit_dirs(m32, 2, seed=31, dtype=torch.float32)

    # 1. Obvious conflicting tied alias rejected
    bad_dir = dict(dirs32["d0"])
    bad_dir["lm_head.weight"] = -bad_dir["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        qwen3_jvp.prepare_directions(m32, {"bad": bad_dir})

    # 2. Subtle FP64-only conflict (1e-12 difference) MUST be caught BEFORE casting to model's FP32!
    subtle_dir = {k: v.double() for k, v in dirs32["d0"].items()}
    subtle_out = subtle_dir["model.embed_tokens.weight"].clone()
    subtle_out[0, 0] += 1e-12
    subtle_dir["lm_head.weight"] = subtle_out
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        qwen3_jvp.prepare_directions(m32, {"subtle": subtle_dir})

    # 3. Matching tied alias accepted, and single-hash contract enforced
    consistent_dir = dict(dirs32["d0"])
    consistent_dir["lm_head.weight"] = consistent_dir["model.embed_tokens.weight"].clone()

    call_count = {"n": 0}
    orig_hash = qwen3_jvp.hash_direction_dict

    def _counting_hash(state):
        call_count["n"] += 1
        return orig_hash(state)

    monkeypatch.setattr(qwen3_jvp, "hash_direction_dict", _counting_hash)
    prep = qwen3_jvp.prepare_directions(m32, {"d0": consistent_dir, "d1": dirs32["d1"]})
    assert call_count["n"] == 2
    assert prep.head_tangents[0].data_ptr() == prep.tensors[0]["model.embed_tokens.weight"].data_ptr()

    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    for _ in range(3):
        qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, prep, block_size=3)
    assert call_count["n"] == 2

    prep_pre = qwen3_jvp.prepare_directions(m32, dirs32, precomputed_hashes=prep.hashes)
    assert call_count["n"] == 2
    assert prep_pre.hashes == prep.hashes


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("block_size", [4, 8, 256])
def test_qwen3_jvp_k0_vs_k4_primal_equality_raw_seq_and_validate_opt_out(tie: bool, block_size: int) -> None:
    ids = torch.tensor([[3, 7, 12, 1, 25, 4, 19, 8, 33, 2, 15, 6, 40, 9, 11, 22, 5, 18, 29]], dtype=torch.long)

    for dtype in (torch.float64, torch.float32):
        model = make_tiny_qwen3(seed=17 if tie else 23, tie=tie, dtype=dtype, intermediate_size=48)
        dirs = make_unit_dirs(model, 4, seed=53, dtype=dtype)
        prep = qwen3_jvp.prepare_directions(model, dirs)
        prep_empty = qwen3_jvp.prepare_directions(model, {}, allow_empty=True)

        h_k4, dh_k4 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=block_size)
        h_k0_none, dh_k0_none = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, None, block_size=block_size)
        h_k0_list, dh_k0_list = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, [], block_size=block_size)
        h_k0_prep, dh_k0_prep = qwen3_jvp.forward_qwen3_hidden_and_tangents(
            model, ids, prep_empty, block_size=block_size
        )

        assert dh_k4.shape == (4, ids.shape[1], 32)
        assert dh_k0_none.shape == (0, ids.shape[1], 32)
        assert dh_k0_list.shape == (0, ids.shape[1], 32)
        assert dh_k0_prep.shape == (0, ids.shape[1], 32)
        assert torch.equal(h_k0_none, h_k4)
        assert torch.equal(h_k0_list, h_k4)
        assert torch.equal(h_k0_prep, h_k4)

        # Raw sequence of dicts and validate_model=False match PreparedDirections bit-for-bit
        raw_seq = [dirs[dn] for dn in prep.names]
        h_raw, dh_raw = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, raw_seq, block_size=block_size)
        h_fast, dh_fast = qwen3_jvp.forward_qwen3_hidden_and_tangents(
            model, ids, prep, block_size=block_size, validate_model=False
        )
        assert torch.equal(h_raw, h_k4) and torch.equal(dh_raw, dh_k4)
        assert torch.equal(h_fast, h_k4) and torch.equal(dh_fast, dh_k4)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("attention_bias", [False, True])
def test_qwen3_jvp_analytical_matches_central_fd_and_vjp_duality(tie: bool, attention_bias: bool) -> None:
    ids = torch.tensor([[5, 11, 2, 19, 31, 4, 27, 8, 13, 6, 42, 17, 9, 24, 1, 22, 5]], dtype=torch.long)

    # --- FP64 (<= 1e-10 vs 4th-order FD, <= 1e-13 vs VJP duality) ---
    m64 = make_tiny_qwen3(
        seed=71 if tie else 73,
        tie=tie,
        dtype=torch.float64,
        intermediate_size=48,
        attention_bias=attention_bias,
    )
    base64 = clone_params(m64)
    dirs64 = make_unit_dirs(m64, 4, seed=83, dtype=torch.float64)
    prep64 = qwen3_jvp.prepare_directions(m64, dirs64)
    h64, dh64 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m64, ids, prep64, block_size=5)

    with torch.no_grad():
        h64_hf = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h64 - h64_hf)).item()) <= 1e-13

    eps = 1e-4
    for k_idx, dn in enumerate(prep64.names):

        def _eval64(step: float, dn_key: str = dn) -> torch.Tensor:
            set_params(m64, {n: base64[n] + step * dirs64[dn_key][n] for n in base64})
            with torch.no_grad():
                return m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]

        fd = (-_eval64(2.0 * eps) + 8.0 * _eval64(eps) - 8.0 * _eval64(-eps) + _eval64(-2.0 * eps)) / (12.0 * eps)
        err64 = float(torch.max(torch.abs(dh64[k_idx] - fd)).item())
        assert err64 <= 1e-10, f"FP64 JVP vs FD mismatch (tie={tie}, bias={attention_bias}, {dn}): {err64}"
    set_params(m64, base64)

    hs64 = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    torch.manual_seed(111)
    probe64 = torch.randn_like(hs64)
    grads64 = torch.autograd.grad((hs64 * probe64).sum(), [p for _, p in m64.named_parameters()], allow_unused=True)
    pnames64 = [n for n, _ in m64.named_parameters()]
    for k_idx, dn in enumerate(prep64.names):
        ag_dot = sum(
            float((g * dirs64[dn][n]).sum().item()) for g, n in zip(grads64, pnames64, strict=True) if g is not None
        )
        jvp_dot = float((dh64[k_idx] * probe64).sum().item())
        assert abs(jvp_dot - ag_dot) <= 1e-13

    # --- FP32 (vs FP64 central FD at exact FP32 weights + unmodified HF FP32 autograd VJP duality) ---
    m32 = make_tiny_qwen3(
        seed=79 if tie else 89,
        tie=tie,
        dtype=torch.float32,
        intermediate_size=48,
        attention_bias=attention_bias,
    )
    dirs32 = make_unit_dirs(m32, 4, seed=97, dtype=torch.float32)
    prep32 = qwen3_jvp.prepare_directions(m32, dirs32)
    h32, dh32 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, prep32, block_size=5)

    m32_64 = copy.deepcopy(m32).double()
    patch_fp64_rmsnorm(m32_64)
    base32_64 = clone_params(m32_64)
    with torch.no_grad():
        h32_ref = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h32.double() - h32_ref)).item()) <= 1e-5

    eps32 = 1e-6
    fp32_tol = 1e-5 if attention_bias else 1e-6
    for k_idx, dn in enumerate(prep32.names):
        set_params(m32_64, {n: base32_64[n] + eps32 * dirs32[dn][n].double() for n in base32_64})
        with torch.no_grad():
            hp = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        set_params(m32_64, {n: base32_64[n] - eps32 * dirs32[dn][n].double() for n in base32_64})
        with torch.no_grad():
            hm = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        fd32 = (hp - hm) / (2.0 * eps32)
        err32 = float(torch.max(torch.abs(dh32[k_idx].double() - fd32)).item())
        assert err32 <= fp32_tol, f"FP32 JVP vs FD mismatch (tie={tie}, bias={attention_bias}, {dn}): {err32}"

    hs32_ag = m32.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h32 - hs32_ag.detach())).item()) <= 1e-5
    torch.manual_seed(99)
    probe32 = torch.randn_like(hs32_ag)
    grads32 = torch.autograd.grad((hs32_ag * probe32).sum(), [p for _, p in m32.named_parameters()], allow_unused=True)
    pnames32 = [n for n, _ in m32.named_parameters()]
    for k_idx, dn in enumerate(prep32.names):
        ag32_dot = sum(
            float((g * dirs32[dn][n]).sum().item()) for g, n in zip(grads32, pnames32, strict=True) if g is not None
        )
        jvp32_dot = float((dh32[k_idx] * probe32).sum().item())
        assert abs(jvp32_dot - ag32_dot) / max(1.0, abs(ag32_dot)) <= 1e-5


def test_seq_len_one_edge_case_and_attention_profiler_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_tiny_qwen3(seed=131, tie=True, dtype=torch.float64, intermediate_size=48)
    dirs = make_unit_dirs(model, 2, seed=137, dtype=torch.float64)
    prep = qwen3_jvp.prepare_directions(model, dirs)
    ids = torch.tensor([[17]], dtype=torch.long)

    calls = {"n": 0, "layouts": []}
    orig_attn = qwen3_jvp.tiled_causal_attention_jvp

    def _spy_attn(*args, **kwargs):
        calls["n"] += 1
        calls["layouts"].append(kwargs.get("dout_layout"))
        return orig_attn(*args, **kwargs)

    monkeypatch.setattr(qwen3_jvp, "tiled_causal_attention_jvp", _spy_attn)
    h1, dh1 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=8)
    h1_k0, dh1_k0 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, None, block_size=8)

    assert calls["n"] == 2 * len(model.model.layers)
    assert all(layout == "skh" for layout in calls["layouts"])
    assert h1.shape == (1, 32) and dh1.shape == (2, 1, 32) and dh1_k0.shape == (0, 1, 32)
    assert torch.equal(h1_k0, h1)


@pytest.mark.parametrize("seq_len,block_size", [(64, 16), (37, 12)])
@pytest.mark.parametrize("dout_layout", ["ksh", "skh"])
def test_tiled_causal_attention_jvp_zero_kv_clone_and_hkv_outer_bmm(
    seq_len: int, block_size: int, dout_layout: str
) -> None:
    torch.manual_seed(211)
    hq, hkv, head_dim, k_dirs = 8, 4, 16, 4
    g = hq // hkv
    scaling = 1.0 / math.sqrt(head_dim)

    q = torch.randn(hq, seq_len, head_dim, dtype=torch.float32)
    k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)
    v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float32)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)

    with _DispatchRecorder() as rec:
        out, dout = qwen3_jvp.tiled_causal_attention_jvp(
            q, k, v, dq, dk, dv, scaling=scaling, block_size=block_size, dout_layout=dout_layout
        )

    assert rec.clones == [], f"Unexpected aten.clone calls in tiled_causal_attention_jvp: {rec.clones}"

    max_tile_elems = k_dirs * hq * block_size * head_dim
    for dst_shape, src_shape in rec.copies:
        n_elems = math.prod(dst_shape)
        assert n_elems <= max_tile_elems, f"Unexpected large copy_: dst={dst_shape}, src={src_shape}"
        assert src_shape != (hkv, seq_len, head_dim), f"KV slice copied: {src_shape}"

    n_tiles = math.ceil(seq_len / block_size)
    assert len(rec.bmms) == 4 * n_tiles, f"Expected {4 * n_tiles} bmms, got {len(rec.bmms)}"
    merged_m = k_dirs * g * block_size
    assert rec.bmms[2][0] == (hkv, merged_m, head_dim)
    assert rec.bmms[3][0] == (hkv, merged_m, block_size)
    assert len(rec.baddbmms) == 2 * k_dirs * n_tiles

    other_layout = "ksh" if dout_layout == "skh" else "skh"
    out_other, dout_other = qwen3_jvp.tiled_causal_attention_jvp(
        q, k, v, dq, dk, dv, scaling=scaling, block_size=block_size, dout_layout=other_layout
    )
    assert torch.equal(out, out_other)
    if dout_layout == "skh":
        assert torch.equal(dout, dout_other.transpose(0, 1))
    else:
        assert torch.equal(dout.transpose(0, 1), dout_other)

    out_k0, dout_k0 = qwen3_jvp.tiled_causal_attention_jvp(
        q,
        k,
        v,
        torch.empty((0, hq, seq_len, head_dim), dtype=q.dtype),
        torch.empty((0, hkv, seq_len, head_dim), dtype=q.dtype),
        torch.empty((0, hkv, seq_len, head_dim), dtype=q.dtype),
        scaling=scaling,
        block_size=block_size,
        dout_layout=dout_layout,
    )
    assert torch.equal(out_k0, out)
    expected_k0_shape = (seq_len, 0, hq * head_dim) if dout_layout == "skh" else (0, seq_len, hq * head_dim)
    assert tuple(dout_k0.shape) == expected_k0_shape


def test_tiled_causal_attention_jvp_fp64_matches_dense_reference_and_fd() -> None:
    torch.manual_seed(307)
    hq, hkv, seq_len, head_dim, k_dirs = 6, 2, 19, 8, 4
    scaling = 1.0 / math.sqrt(head_dim)

    q = torch.randn(hq, seq_len, head_dim, dtype=torch.float64)
    k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float64)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)

    out, dout = qwen3_jvp.tiled_causal_attention_jvp(q, k, v, dq, dk, dv, scaling=scaling, block_size=5)

    def _dense_gqa(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        g = hq // hkv
        k_exp = k_in.repeat_interleave(g, dim=0)
        v_exp = v_in.repeat_interleave(g, dim=0)
        scores = torch.bmm(q_in, k_exp.transpose(1, 2)) * scaling
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        return torch.bmm(probs, v_exp).transpose(0, 1).contiguous().view(seq_len, hq * head_dim)

    out_ref = _dense_gqa(q, k, v)
    assert float(torch.max(torch.abs(out - out_ref)).item()) <= 1e-13

    eps = 1e-4
    for d_idx in range(k_dirs):

        def _eval(step: float, idx: int = d_idx) -> torch.Tensor:
            return _dense_gqa(q + step * dq[idx], k + step * dk[idx], v + step * dv[idx])

        fd = (-_eval(2.0 * eps) + 8.0 * _eval(eps) - 8.0 * _eval(-eps) + _eval(-2.0 * eps)) / (12.0 * eps)
        assert float(torch.max(torch.abs(dout[d_idx] - fd)).item()) <= 1e-10


def test_qwen3_jvp_return_skh_and_primal_cache_invalidation() -> None:
    model = make_tiny_qwen3(seed=313, tie=True, dtype=torch.float32, intermediate_size=48)
    dirs = make_unit_dirs(model, 3, seed=317, dtype=torch.float32)
    prep = qwen3_jvp.prepare_directions(model, dirs)
    ids = torch.tensor([[3, 8, 12, 1, 19, 7, 25]], dtype=torch.long)

    h_ksh, dh_ksh = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=4)
    h_skh, dh_skh = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=4, return_skh=True)
    assert torch.equal(h_ksh, h_skh)
    assert dh_skh.shape == (ids.shape[1], 3, 32)
    assert torch.equal(dh_skh, dh_ksh.transpose(0, 1))

    # Opt-in primal weight cache matches bit-for-bit and invalidates on inplace weight mutation.
    cached = qwen3_jvp.cache_primal_weights(model)
    assert len(cached) == len(model.model.layers)
    h_cached, dh_cached = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=4)
    assert torch.equal(h_cached, h_ksh) and torch.equal(dh_cached, dh_ksh)

    base = params.snapshot_weights_cpu(model)
    delta = {k: torch.full_like(v, 0.05) for k, v in base.items()}
    params.apply_linear_weights_inplace(model, base, delta, scale=1.0)
    assert getattr(model, "_mirroropd_primal_cache", None) is None
    h_mut, _ = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=4)
    with torch.no_grad():
        h_mut_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h_mut - h_mut_ref)).item()) <= 1e-5
    assert float(torch.max(torch.abs(h_mut - h_ksh)).item()) > 1e-3

    # Cache invalidates automatically on load_state_dict, direct in-place .add_(), bias mutation, and explicit clear!
    m_bias = make_tiny_qwen3(seed=331, tie=True, dtype=torch.float32, intermediate_size=48, attention_bias=True)
    qwen3_jvp.cache_primal_weights(m_bias)
    assert qwen3_jvp._get_cached_primal_weights(m_bias) is not None
    sd_mod = {k: v + 0.02 for k, v in m_bias.state_dict().items()}
    m_bias.load_state_dict(sd_mod)
    assert getattr(m_bias, "_mirroropd_primal_cache", None) is None

    qwen3_jvp.cache_primal_weights(m_bias)
    with torch.no_grad():
        m_bias.model.layers[0].self_attn.q_proj.bias.add_(0.25)
    assert qwen3_jvp._get_cached_primal_weights(m_bias) is None
    h_b, _ = qwen3_jvp.forward_qwen3_hidden_and_tangents(m_bias, ids, None, block_size=4)
    with torch.no_grad():
        h_b_ref = m_bias.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h_b - h_b_ref)).item()) <= 1e-5

    qwen3_jvp.cache_primal_weights(m_bias)
    qwen3_jvp.invalidate_primal_cache(m_bias)
    assert getattr(m_bias, "_mirroropd_primal_cache", None) is None

    # _choose_kv_tile strictly enforces <= _MAX_DS_BYTES even for large K and block_size!
    kv_t = _jvp_triton._choose_kv_tile(seq_len=16384, hkv=8, m_max=4096, n_dirs=16, block_size=512)
    assert 8 * 8 * 4096 * 16 * kv_t <= _jvp_triton._MAX_DS_BYTES


# ---------------------------------------------------------------------------
# 7. Isolated TRITON_INTERPRET=1 End-to-End Subprocess Verification on CPU
# ---------------------------------------------------------------------------


def test_vocab_triton_kernels_end_to_end_via_interpreter_subprocess() -> None:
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

# Kernel 4: compensated expm1 FKL + zero-sum pivot + wider teacher + normalizer_s reuse
z4 = torch.randn(4, 128, dtype=torch.float32)
zt4 = torch.randn(4, 134, dtype=torch.float32)
zt4[0, :128] = z4[0] + 1e-5
norm_z4 = vocab.prepare_shifted_normalizer(z4, use_fp64_weights=False)
fkl_t, gfkl_t = vt.fused_stable_fkl_rows(z4, zt4, need_grad=True, normalizer_s=norm_z4)
fkl_r, gfkl_r = vocab.stable_fkl_rows(z4.double(), zt4.double(), precision="fp64_ref", need_grad=True)
assert float((fkl_t - fkl_r).abs().max()) <= 1e-5
assert float((gfkl_t.double() - gfkl_r).abs().max()) <= 1e-5
assert float(gfkl_t.double().sum(dim=-1).abs().max()) <= 1e-5

# All -inf row with compute_entropy=False MUST return NaN for tail/mass/log_z
z_inf = torch.tensor([[float("-inf")] * 16, [0.0, 1.0] + [-2.0] * 14], dtype=torch.float32)
res_inf = vt.triton_prepare_behavior_and_entropy(z_inf, None, compute_entropy=False)
assert math.isnan(float(res_inf["mass_full"][0].item()))
assert math.isnan(float(res_inf["tail_full"][0].item()))
assert math.isnan(float(res_inf["log_z_full"][0].item()))
assert math.isfinite(float(res_inf["mass_full"][1].item()))

# Kernel 1B: 2-pass joint (zs, zt) stats + RKL/FKL + grads (crosses 3 blocks, near-equal, +1e4 shift, wider teacher)
orig_bn = vt._BLOCK_V_NORM
vt._BLOCK_V_NORM = 64
try:
    Vp = 130
    zp = torch.randn(C, Vp, dtype=torch.float32) * 2.0
    mask_p = vocab.build_illegal_mask(Vp, [0, 1, 7, 63, 64, Vp - 1])
    zp[1, 7] = 500.0
    zp[2, :] = -20.0; zp[2, 2] = 1.0; zp[2, mask_p] = 0.99
    act_p = torch.tensor([2, 3, 2, 10, 100], dtype=torch.int64)
    zt_p = torch.randn(C, Vp + 6, dtype=torch.float32) * 2.0
    zt_p[0, :Vp] = zp[0] + 1e-5
    zt_p[3, :Vp] = zp[3] + 1e4
    zp[3] = zp[3] + 1e4
    pair = vt.triton_fused_pair_stats_and_grads(
        zp, zt_p, is_illegal=mask_p, act_ids=act_p, need_rkl=True, need_fkl=True,
        need_rkl_grad=True, need_fkl_grad=True, compute_beh_entropy=True,
    )
finally:
    vt._BLOCK_V_NORM = orig_bn
rkl_p_ref, grkl_p_ref = vocab.stable_rkl_rows(zp.double(), zt_p.double(), precision="fp64_ref", need_grad=True)
fkl_p_ref, gfkl_p_ref = vocab.stable_fkl_rows(zp.double(), zt_p.double(), precision="fp64_ref", need_grad=True)
ent_t_ref = vocab.shifted_entropy_rows(zt_p.double())
assert float((pair["rkl"] - rkl_p_ref).abs().max()) <= 1e-5
assert float((pair["fkl"] - fkl_p_ref).abs().max()) <= 1e-5
assert float((pair["g_rkl"].double() - grkl_p_ref).abs().max()) <= 1e-5
assert float((pair["g_fkl"].double() - gfkl_p_ref).abs().max()) <= 1e-5
assert float((pair["teacher"]["ent_full"] - ent_t_ref).abs().max()) <= 1e-12
assert float(pair["g_rkl"].double().sum(dim=-1).abs().max()) <= 1e-5
assert float(pair["g_fkl"].double().sum(dim=-1).abs().max()) <= 1e-5

# Wider-teacher edge cases: ex_wins=True with tiny extra tail AND all -inf shared segment (no (+inf)*0 = NaN!)
orig_bn2 = vt._BLOCK_V_NORM
vt._BLOCK_V_NORM = 64
try:
    zs_ex = torch.randn(2, 16, dtype=torch.float32)
    zt_ex = torch.full((2, 20), -5.0, dtype=torch.float32)
    zt_ex[0, 16] = 20.0
    zt_ex[0, 17] = 5.0
    zt_ex[1, :16] = float("-inf")
    zt_ex[1, 16:] = torch.tensor([1.0, 2.0, 0.5, -1.0], dtype=torch.float32)
    pair_ex = vt.triton_fused_pair_stats_and_grads(
        zs_ex, zt_ex, need_rkl=False, need_fkl=False, need_rkl_grad=False, need_fkl_grad=False
    )
finally:
    vt._BLOCK_V_NORM = orig_bn2
t_ref_ex = vocab.prepare_shifted_normalizer(zt_ex.double(), use_fp64_weights=True)
t_ent_ex = vocab.shifted_entropy_rows(zt_ex.double())
assert bool(torch.isfinite(pair_ex["teacher"]["ent_full"]).all().item())
assert float((pair_ex["teacher"]["tail_full"] - t_ref_ex.tail).abs().max()) <= 1e-13
assert float((pair_ex["teacher"]["log_z_full"] - t_ref_ex.log_z).abs().max()) <= 1e-13
assert float((pair_ex["teacher"]["ent_full"] - t_ent_ex).abs().max()) <= 1e-13

# K=10 signed GN Hessian exercises 8+2 diag + offdiag split!
dz_10 = torch.randn(10, 3, 5, dtype=torch.float32)
dz_10[0, 0] = torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0], dtype=torch.float32)
hr10, hf10 = vt.triton_signed_gn_hessian(z_n, dz_10, norm_n, g_rkl=g_n.double(), mode="both")
hr10_ref = vocab.rkl_gn_hessian_chunk(
    z_n.double(), zt_n.double(), dz_10.double(), normalizer_s=norm_n, rkl_grad=g_n.double(), precision="fp64_ref"
)
hf10_ref = vocab.fkl_gn_hessian_chunk(z_n.double(), dz_10.double(), normalizer_s=norm_n, precision="fp64_ref")
assert float((hr10 - hr10_ref).abs().max()) <= 1e-13
assert float((hf10 - hf10_ref).abs().max()) <= 1e-13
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
        timeout=90,
    )
    assert res.returncode == 0, f"Interpreter test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "INTERPRETER OK" in res.stdout


def test_jvp_triton_kernels_end_to_end_via_interpreter_subprocess() -> None:
    if not _jvp_triton.is_triton_available():
        pytest.skip("triton not installed")

    script = r"""
import math, types, numpy as np, torch
import triton.language as tl
from triton.runtime.interpreter import TensorHandle
from examples.mirroropd.research.backends import _jvp_triton as jt, qwen3_jvp

def _wrap_unary(np_fn):
    def _fn(x):
        arr = np_fn(x.handle.data)
        return tl.tensor(TensorHandle(arr, x.type.scalar), x.type)
    return _fn

jt.libdevice = types.SimpleNamespace(
    exp=_wrap_unary(np.exp),
    rsqrt=_wrap_unary(lambda a: 1.0 / np.sqrt(a)),
)

torch.manual_seed(401)
hq, hkv, seq_len, head_dim = 4, 2, 17, 8
scaling = 1.0 / math.sqrt(head_dim)
q = torch.randn(hq, seq_len, head_dim, dtype=torch.float32)
k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)
v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)

# Verify K=0, K=4, K=6 with hskd layout, forced KV sub-tiling (max_ds_bytes=2048), and skh/ksh outputs.
out_k0, dout_k0 = jt.tiled_causal_attention_jvp(
    q, k, v,
    torch.empty((0, hq, seq_len, head_dim)),
    torch.empty((0, hkv, seq_len, head_dim)),
    torch.empty((0, hkv, seq_len, head_dim)),
    scaling=scaling, block_size=5, dout_layout="skh",
)
assert dout_k0.shape == (seq_len, 0, hq * head_dim)

for k_dirs in (4, 6):
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float32)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)
    dk_hskd = dk.permute(1, 2, 0, 3).contiguous()
    dv_hskd = dv.permute(1, 2, 0, 3).contiguous()

    out_ref, dout_ref = qwen3_jvp.tiled_causal_attention_jvp(
        q.double(), k.double(), v.double(),
        dq.double(), dk.double(), dv.double(),
        scaling=scaling, block_size=5, dout_layout="ksh",
    )
    out_t, dout_t_skh = jt.tiled_causal_attention_jvp(
        q, k, v, dq, dk_hskd, dv_hskd,
        scaling=scaling, block_size=5, dout_layout="skh",
        dk_layout="hskd", dv_layout="hskd", max_ds_bytes=2048,
    )
    out_t2, dout_t_ksh = jt.tiled_causal_attention_jvp(
        q, k, v, dq, dk, dv,
        scaling=scaling, block_size=5, dout_layout="ksh",
    )
    assert torch.equal(out_t, out_k0), "K=0 vs K>0 primal must be bit-for-bit equal!"
    assert torch.equal(out_t, out_t2)
    assert float((out_t.double() - out_ref).abs().max()) <= 1e-5
    assert float((dout_t_skh.transpose(0, 1).double() - dout_ref).abs().max()) <= 1e-5
    assert float((dout_t_ksh.double() - dout_ref).abs().max()) <= 1e-5

# Verify RMSNorm + RoPE + permute (hskd vs khsd) and permute V (hskd vs khsd).
x = torch.randn(seq_len, hkv, head_dim, dtype=torch.float32)
dx = torch.randn(seq_len, 6, hkv, head_dim, dtype=torch.float32)
w = torch.randn(head_dim, dtype=torch.float32)
dw = torch.randn(6, head_dim, dtype=torch.float32)
cos = torch.randn(seq_len, head_dim, dtype=torch.float32)
sin = torch.randn(seq_len, head_dim, dtype=torch.float32)
y1, dy_khsd = jt.triton_rmsnorm_rope_jvp_permute(x, dx, w, dw, cos, sin, 1e-6, dy_layout="khsd")
y2, dy_hskd = jt.triton_rmsnorm_rope_jvp_permute(x, dx, w, dw, cos, sin, 1e-6, dy_layout="hskd")
assert torch.equal(y1, y2)
assert torch.equal(dy_hskd, dy_khsd.permute(1, 2, 0, 3))

vh1, dvh_khsd = jt.triton_permute_v_jvp(x, dx, dvh_layout="khsd")
vh2, dvh_hskd = jt.triton_permute_v_jvp(x, dx, dvh_layout="hskd")
assert torch.equal(vh1, vh2)
assert torch.equal(dvh_hskd, dvh_khsd.permute(1, 2, 0, 3))
print("JVP INTERPRETER OK")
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
        timeout=90,
    )
    assert res.returncode == 0, f"JVP interpreter test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "JVP INTERPRETER OK" in res.stdout
