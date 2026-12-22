# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU golden numerical & hygiene suite for Wave 2A `vocab.py` and `qwen3_jvp.py`."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import qwen3_jvp, vocab
from verl.trainer.distillation.numerics import kl_values as verl_kl_values

REPO_ROOT = mirroropd_paths.REPO_ROOT
BACKEND_FILES = (
    REPO_ROOT / "examples/mirroropd/research/backends/vocab.py",
    REPO_ROOT / "examples/mirroropd/research/backends/qwen3_jvp.py",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_qwen3(*, seed: int = 7, tie: bool = True, dtype: torch.dtype = torch.float64) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=tie,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype)
    if dtype == torch.float64:
        _patch_fp64_rmsnorm(model)
    model.eval()
    return model


def _patch_fp64_rmsnorm(model: torch.nn.Module) -> None:
    """Keep HF Qwen3RMSNorm in true FP64 instead of downcasting to FP32 during FD reference checks."""

    def _fp64_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    for mod in model.modules():
        if type(mod).__name__ == "Qwen3RMSNorm":
            mod.forward = MethodType(_fp64_rmsnorm_forward, mod)


def _make_unit_dirs(
    model: torch.nn.Module, k: int, *, seed: int = 101, dtype: torch.dtype = torch.float64
) -> dict[str, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out: dict[str, dict[str, torch.Tensor]] = {}
    for idx in range(k):
        raw = {n: torch.randn(p.shape, generator=gen, dtype=dtype) for n, p in model.named_parameters()}
        nrm = math.sqrt(sum(float((v * v).sum().item()) for v in raw.values()))
        out[f"d{idx}"] = {n: v / nrm for n, v in raw.items()}
    return out


def _clone_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _set_params(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))


# ---------------------------------------------------------------------------
# 1. Pure stdlib import (`python -S`) and static hygiene checks
# ---------------------------------------------------------------------------


def test_backends_import_under_python_S_without_third_party_modules() -> None:
    script = (
        "import importlib, sys; "
        "importlib.import_module('examples.mirroropd.research.backends.vocab'); "
        "importlib.import_module('examples.mirroropd.research.backends.qwen3_jvp'); "
        "forbidden = [m for m in ('torch', 'numpy', 'triton') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden top-level imports: {forbidden}'; "
        "print('stdlib import OK')"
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
        assert res.stdout.strip() == "stdlib import OK"


def test_backend_source_hygiene_and_zero_hardcoded_study_constants() -> None:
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
    for path in BACKEND_FILES + (Path(__file__),):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright 2026 MirrorOPD-verl contributors\n# SPDX-License-Identifier: Apache-2.0\n")
        if path in BACKEND_FILES:
            for tok in forbidden_tokens:
                assert tok not in text, f"Forbidden token {tok!r} found in {path.name}"


# ---------------------------------------------------------------------------
# 2. Vectorized boundary validation & wider teacher support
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
# 3. Bug Fix #1: Shifted entropy under +1e4 logit shift (<= 1e-12)
# ---------------------------------------------------------------------------


def test_shifted_entropy_rows_invariant_under_1e4_shift_and_nan_safe() -> None:
    torch.manual_seed(42)
    z = torch.randn(8, 256, dtype=torch.float64) * 3.0
    # Add an extreme peaked row and a uniform row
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

    # FP32 logits with exact +1e4 base values (integer offsets representable in FP32 without rounding):
    z32_base = torch.tensor(
        [[0.0, 1.0, 2.0, -1.0, -3.0], [0.0, 0.0, 0.0, 0.0, 0.0], [20.0, 0.0, -10.0, -20.0, -30.0]],
        dtype=torch.float32,
    )
    ent32_unshifted = vocab.shifted_entropy_rows(z32_base)
    ent32_shifted = vocab.shifted_entropy_rows(z32_base + 1e4)
    assert float(torch.max(torch.abs(ent32_shifted - ent32_unshifted)).item()) <= 1e-12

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


# ---------------------------------------------------------------------------
# 4. Bug Fix #2: Masked policy KL strictly positive (+1.25e-19, NOT -5.55e-17)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. Bug Fix Astra P1-9: Boolean illegal mask, fallback pivot & shift-invariant xi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fp64", [False, True])
def test_illegal_mask_behavior_normalizer_fallbacks_and_shift_invariant_xi(use_fp64: bool) -> None:
    v = 32
    dtype = torch.float64 if use_fp64 else torch.float32
    torch.manual_seed(77)

    # 1. Boolean mask sanitization (empty, duplicate, prefix, suffix, internal holes)
    m_empty = vocab.build_illegal_mask(v, [])
    assert m_empty.dtype == torch.bool and m_empty.shape == (v,) and not bool(m_empty.any().item())

    for pattern_name, raw_ids in (
        ("prefix", [0, 1, 2, 1]),
        ("suffix", [29, 30, 31, 30]),
        ("holes", [3, 7, 15, 7, 22]),
        ("empty", []),
    ):
        mask = vocab.build_illegal_mask(v, raw_ids)
        assert mask.dtype == torch.bool and mask.shape == (v,)

        # Build rows covering:
        #   row 0: normal safe row (legal argmax dominates)
        #   row 1: piv_full in I with huge +500 illegal logit (would underflow without fallback!)
        #   row 2: mass_ill > 0.5 * mass_full even when piv_full is legal
        #   row 3: random row
        logits = torch.randn(4, v, dtype=dtype)
        legal_indices = torch.nonzero(~mask, as_tuple=False).squeeze(-1)
        ill_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        legal_a = int(legal_indices[0].item())
        legal_b = int(legal_indices[1].item())

        logits[0, legal_a] = 20.0
        if ill_indices.numel() > 0:
            ill_0 = int(ill_indices[0].item())
            # Row 1: piv_full in I with extreme +500 illegal logit
            logits[1, :] = 0.0
            logits[1, legal_a] = 1.0
            logits[1, legal_b] = 2.0
            logits[1, ill_0] = 500.0
            # Row 2: legal piv_full = legal_a, but illegal tokens carry > 50% mass
            logits[2, :] = -20.0
            logits[2, legal_a] = 1.0
            logits[2, ill_indices] = 0.99
            if ill_indices.numel() == 1:
                logits[2, ill_0] = 1.0  # tie -> make sure we still test safely

        act_ids = torch.tensor([legal_a, legal_b, legal_a, legal_b], dtype=torch.long)
        norm = vocab.prepare_behavior_normalizer(logits, mask, act_ids=act_ids, use_fp64_weights=use_fp64)
        assert norm.fallback_rows is not None
        if ill_indices.numel() > 0:
            assert bool(norm.fallback_rows[1].item()), f"Expected fallback on piv_full in I ({pattern_name})"
        if ill_indices.numel() >= 2:
            assert bool(norm.fallback_rows[2].item()), (
                f"Expected fallback on mass_ill > 0.5 * mass_full ({pattern_name})"
            )

        # Exact equivalence vs dense masked clone reference (<= 1e-14!)
        z_clone = logits.clone()
        if ill_indices.numel() > 0:
            z_clone[:, mask] = float("-inf")
        ref_norm = vocab.prepare_shifted_normalizer(z_clone, use_fp64_weights=use_fp64)
        assert float(torch.max(torch.abs(norm.log_z - ref_norm.log_z)).item()) <= 1e-14
        assert float(torch.max(torch.abs(norm.z_sum - ref_norm.z_sum)).item()) <= 1e-14

        dz = torch.randn(4, v, dtype=dtype)
        xi_got, c_none = vocab.compute_shifted_pivot_xi(dz, norm, act_ids, audit_c_res=False)
        assert c_none is None
        xi_ref, c_ref = vocab.compute_shifted_pivot_xi(dz, ref_norm, act_ids, audit_c_res=True)
        assert c_ref is not None and float(c_ref.max().item()) <= 1e-14
        assert float(torch.max(torch.abs(xi_got - xi_ref)).item()) <= 1e-14

        # Replay log probs match ref_norm bit-for-bit/<=1e-14
        rlp = vocab.replay_log_probs(logits, norm, act_ids)
        rlp_ref = logits.gather(1, act_ids.unsqueeze(1)).squeeze(1).double() - ref_norm.log_z
        assert float(torch.max(torch.abs(rlp - rlp_ref)).item()) <= 1e-14

        # Shift-invariant xi under dz = +1e4 (<= 1e-15!)
        dz_const = torch.full((4, v), 1e4, dtype=dtype)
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
                vocab.compute_shifted_pivot_xi(dz, norm, bad_act)
            with pytest.raises(ValueError, match="illegal"):
                vocab.replay_log_probs(logits, norm, bad_act)

    # Rejects uint8 mask explicitly (never allows bitwise ~ on uint8!)
    with pytest.raises(ValueError, match="torch.bool"):
        vocab.prepare_behavior_normalizer(torch.randn(2, v, dtype=dtype), torch.zeros(v, dtype=torch.uint8))


def test_astra_p1a_exact_zero_expectation_xi() -> None:
    """Astra P1-A counterexample: uniform 2-action policy with dz=(1, -2^-24) in FP32."""
    z_2 = torch.zeros(1, 2, dtype=torch.float32)
    dz_2 = torch.tensor([[1.0, -(2.0**-24)]], dtype=torch.float32)
    norm = vocab.prepare_shifted_normalizer(z_2, use_fp64_weights=False)
    xi_0, cr_0 = vocab.compute_shifted_pivot_xi(dz_2, norm, [0], audit_c_res=True)
    xi_1, cr_1 = vocab.compute_shifted_pivot_xi(dz_2, norm, [1], audit_c_res=True)
    assert abs(0.5 * float(xi_0.item()) + 0.5 * float(xi_1.item())) <= 1e-15
    assert cr_0 is not None and float(cr_0.item()) <= 1e-15
    assert cr_1 is not None and float(cr_1.item()) <= 1e-15


# ---------------------------------------------------------------------------
# 6. Bug Fix Astra P0-4: Division-free disagreement directional derivative
# ---------------------------------------------------------------------------


def test_disagreement_directional_derivative_vs_fp64_central_fd_all_regimes() -> None:
    stop_ids = (4, 5)
    # 5 rows covering all adversarial regimes:
    #   0: normal row with moderate P_S and alpha != beta
    #   1: P_S == 0 (stop logits -1000 vs non-stop +1000)
    #   2: alpha == beta (exact equality -> D_stop == 0)
    #   3: alpha == beta + 1e-8 (tiny conditional divergence)
    #   4: D_stop == 0 via tiny 1e-165 gap where cond_kl underflows to 0.0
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
    dz = torch.randn(2, 5, 6, dtype=torch.float64)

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
    got_2d_0 = vocab.disagreement_directional_derivative(
        zs, zt, dz[0], stop_ids, normalizer_s=norm_s, normalizer_t=norm_t
    )
    assert torch.equal(got_3d[0], got_2d_0)
    assert bool(torch.isfinite(got_3d).all().item())

    # Exact central FD check (<= 1e-10 across ALL 5 rows!)
    eps = 1e-6
    for k in range(2):
        dp, _, _, _ = vocab.direct_conditional_stop_disagreement(zs + eps * dz[k], zt, stop_ids)
        dm, _, _, _ = vocab.direct_conditional_stop_disagreement(zs - eps * dz[k], zt, stop_ids)
        fd = (dp - dm) / (2.0 * eps)
        err = torch.abs(got_3d[k] - fd)
        assert float(err.max().item()) <= 1e-10, f"FD mismatch on dir {k}: got={got_3d[k]}, fd={fd}, err={err}"

    # Exact zero on P_S == 0 and alpha == beta
    assert float(got_3d[:, 1].abs().max().item()) == 0.0
    assert float(got_3d[:, 2].abs().max().item()) == 0.0

    # Exact shift invariance under dz = +1e4 (including Astra P1-B regime)
    zs_p1b = torch.tensor([[0.0, 30.0, 30.0]], dtype=torch.float32)
    zt_p1b = torch.tensor([[0.0, 30.0, 20.0]], dtype=torch.float32)
    dz_const = torch.full((1, 3), 1e4, dtype=torch.float32)
    deriv_const = vocab.disagreement_directional_derivative(zs_p1b, zt_p1b, dz_const, stop_ids=(1, 2))
    assert float(deriv_const.abs().max().item()) <= 1e-15


# ---------------------------------------------------------------------------
# 7. Signed FP64 GN Hessian (including negative curvature p + g_rkl < 0!)
# ---------------------------------------------------------------------------


def test_rkl_and_fkl_gn_hessian_chunk_vs_exact_fp64_dense_hessian_with_negative_curvature() -> None:
    # Row 0 specifically constructs negative curvature: p ~ [0.8, 0.1, 0.1], q ~ [0.001, 0.4995, 0.4995]
    # Along u = [0, 1, -1], u^T H_rkl u < 0 AND p + g_rkl < 0 on tokens 1 and 2!
    p_neg = torch.tensor([0.8, 0.1, 0.1, 1e-6, 1e-6], dtype=torch.float64)
    q_neg = torch.tensor([0.001, 0.4994, 0.4994, 0.0001, 0.0001], dtype=torch.float64)
    torch.manual_seed(505)
    zs = torch.vstack([p_neg.log(), torch.randn(3, 5, dtype=torch.float64)])
    zt = torch.vstack([q_neg.log(), torch.randn(3, 5, dtype=torch.float64)])

    _, g_rkl = vocab.stable_rkl_rows(zs, zt, precision="fp64_ref", need_grad=True)
    assert g_rkl is not None
    p0 = F.softmax(zs[0], dim=-1)
    signed_w0 = p0 + g_rkl[0]
    assert float(signed_w0.min().item()) < -0.3, "Test must exercise strictly negative p + g_rkl weights"

    u0 = torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0], dtype=torch.float64).unsqueeze(0).expand(4, 5).clone()
    u1 = torch.randn(4, 5, dtype=torch.float64)
    u2 = torch.randn(4, 5, dtype=torch.float64)
    dz = torch.stack([u0, u1, u2], dim=0)

    # Tiled (tile_vocab=2) matches untiled and exact PyTorch autograd.functional.hessian to <= 1e-12!
    h_rkl = vocab.rkl_gn_hessian_chunk(zs, zt, dz, precision="fp64_ref", tile_vocab=2)
    h_rkl_sum = vocab.rkl_gn_hessian_chunk(zs, zt, dz, precision="fp64_ref", reduce="sum", tile_vocab=2)
    h_fkl = vocab.fkl_gn_hessian_chunk(zs, dz, precision="fp64_ref", tile_vocab=2)

    assert float(h_rkl[0, 0, 0].item()) < -0.5, (
        f"Expected strictly negative quadratic form, got {h_rkl[0, 0, 0].item()}"
    )
    assert float(torch.max(torch.abs(h_rkl.sum(dim=0) - h_rkl_sum)).item()) <= 1e-14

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
        u_mat = dz[:, row_idx, :]  # [K, V]
        ref_rkl = u_mat @ h_dense_rkl @ u_mat.T
        ref_fkl = u_mat @ h_dense_fkl @ u_mat.T

        assert float(torch.max(torch.abs(h_rkl[row_idx] - ref_rkl)).item()) <= 1e-12
        assert float(torch.max(torch.abs(h_fkl[row_idx] - ref_fkl)).item()) <= 1e-12

    # Shift-invariant under +1e4 logit shift AND dz = const
    h_rkl_shifted = vocab.rkl_gn_hessian_chunk(zs + 1e4, zt + 1e4, dz + 1e4, precision="fp64_ref")
    assert float(torch.max(torch.abs(h_rkl_shifted - h_rkl)).item()) <= 1e-10


# ---------------------------------------------------------------------------
# 8. Chunked RKL backward vs PyTorch autograd FP64 reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
def test_chunked_rkl_backward_matches_autograd_fp64_reference(tie: bool) -> None:
    model_ref = _make_tiny_qwen3(seed=41 if tie else 43, tie=tie, dtype=torch.float64)
    model_chk = _make_tiny_qwen3(seed=41 if tie else 43, tie=tie, dtype=torch.float64)
    _set_params(model_chk, _clone_params(model_ref))

    torch.manual_seed(88)
    ids = torch.tensor([[2, 9, 17, 5, 31, 44, 12, 6, 20, 3]], dtype=torch.long)
    # Wider teacher vocab V_t = 70 > V_s = 64
    t_hidden = torch.randn(ids.shape[1], 24, dtype=torch.float64)
    t_head = torch.randn(70, 24, dtype=torch.float64)
    row_weights = torch.rand(ids.shape[1], dtype=torch.float64) + 0.1
    denom = float(ids.shape[1])

    # Reference dense PyTorch autograd
    model_ref.zero_grad(set_to_none=True)
    h_ref = model_ref.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    zs_ref = F.linear(h_ref, model_ref.get_output_embeddings().weight)
    zt_ref = F.linear(t_hidden, t_head)
    loss_ref_t = (verl_kl_values(zs_ref, zt_ref) * row_weights).sum() / denom
    loss_ref_t.backward()

    # Chunked backward via vocab.chunked_rkl_backward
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
# 9. Pure analytical Qwen3 JVP vs central FD (FP64 <= 1e-10, FP32 <= 1e-6),
#    K=0 primal bit-exactness, and strict tied-alias rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
def test_qwen3_jvp_fp64_and_fp32_vs_central_fd_and_k0_equal(tie: bool) -> None:
    ids = torch.tensor([[3, 7, 12, 1, 25, 4, 19, 8, 33, 2, 15, 6, 40, 9, 11, 22, 5]], dtype=torch.long)

    # --- FP64 exact JVP vs central finite differences (<= 1e-10) ---
    m64 = _make_tiny_qwen3(seed=11 if tie else 13, tie=tie, dtype=torch.float64)
    base64 = _clone_params(m64)
    dirs64 = _make_unit_dirs(m64, 3, seed=21, dtype=torch.float64)
    prep64 = qwen3_jvp.prepare_directions(m64, dirs64)

    # Tied mode MUST NOT duplicate d_head storage
    if tie:
        for k_idx in range(len(prep64.names)):
            emb_ptr = prep64.tensors[k_idx]["model.embed_tokens.weight"].data_ptr()
            assert prep64.head_tangents[k_idx].data_ptr() == emb_ptr
    else:
        for k_idx in range(len(prep64.names)):
            assert prep64.head_tangents[k_idx].data_ptr() == prep64.tensors[k_idx]["lm_head.weight"].data_ptr()

    # Non-divisible block_size=5 on seq_len=17 exercises partial final tile
    h64, dh64 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m64, ids, prep64, block_size=5)
    with torch.no_grad():
        h64_hf = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h64 - h64_hf)).item()) <= 1e-12

    eps = 1e-4
    for k_idx, dn in enumerate(prep64.names):

        def _eval_m64(step: float, dn_key: str = dn) -> torch.Tensor:
            _set_params(m64, {n: base64[n] + step * dirs64[dn_key][n] for n in base64})
            with torch.no_grad():
                return m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]

        # 4th-order central finite difference avoids O(eps^2) truncation floor (< 1e-11 vs <= 1e-10 contract)
        fd = (-_eval_m64(2.0 * eps) + 8.0 * _eval_m64(eps) - 8.0 * _eval_m64(-eps) + _eval_m64(-2.0 * eps)) / (
            12.0 * eps
        )
        err = float(torch.max(torch.abs(dh64[k_idx] - fd)).item())
        assert err <= 1e-10, f"FP64 JVP vs central FD mismatch (tie={tie}, {dn}): {err}"
    _set_params(m64, base64)

    # Exact FP64 autograd VJP duality check (<= 1e-13)
    hs64_ag = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    torch.manual_seed(97)
    probe64_w = torch.randn_like(hs64_ag)
    grads64 = torch.autograd.grad(
        (hs64_ag * probe64_w).sum(), [p for _, p in m64.named_parameters()], allow_unused=True
    )
    pnames64 = [n for n, _ in m64.named_parameters()]
    for k_idx, dn in enumerate(prep64.names):
        ag64_dot = sum(
            float((g * dirs64[dn][n]).sum().item()) for g, n in zip(grads64, pnames64, strict=True) if g is not None
        )
        jvp64_dot = float((dh64[k_idx] * probe64_w).sum().item())
        assert abs(jvp64_dot - ag64_dot) <= 1e-13

    # K=0 fast path vs K>0 primal MUST be bit-for-bit torch.equal!
    h64_k0_none, dh64_k0_none = qwen3_jvp.forward_qwen3_hidden_and_tangents(m64, ids, None, block_size=5)
    prep64_empty = qwen3_jvp.prepare_directions(m64, {}, allow_empty=True)
    h64_k0_prep, dh64_k0_prep = qwen3_jvp.forward_qwen3_hidden_and_tangents(m64, ids, prep64_empty, block_size=5)
    assert dh64_k0_none.shape == (0, 17, 32)
    assert dh64_k0_prep.shape == (0, 17, 32)
    assert torch.equal(h64_k0_none, h64)
    assert torch.equal(h64_k0_prep, h64)

    # Opt-out validate_model=False produces bit-identical output
    h64_fast, dh64_fast = qwen3_jvp.forward_qwen3_hidden_and_tangents(
        m64, ids, prep64, block_size=5, validate_model=False
    )
    assert torch.equal(h64_fast, h64) and torch.equal(dh64_fast, dh64)

    # --- FP32 exact JVP vs FP64 central FD at exact FP32 weights (<= 1e-6) + autograd VJP duality ---
    m32 = _make_tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float32)
    dirs32 = _make_unit_dirs(m32, 3, seed=27, dtype=torch.float32)
    prep32 = qwen3_jvp.prepare_directions(m32, dirs32)
    h32, dh32 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, prep32, block_size=5)

    # K=0 vs K>0 primal bit-for-bit torch.equal in FP32 too!
    h32_k0, dh32_k0 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, [], block_size=5)
    assert dh32_k0.shape == (0, 17, 32)
    assert torch.equal(h32_k0, h32)

    # Promote the exact FP32 weights/directions to FP64 to compute noise-free central FD ground truth
    m32_as_64 = _make_tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float64)
    base32_in_64 = {n: p.detach().double().clone() for n, p in m32.named_parameters()}
    _set_params(m32_as_64, base32_in_64)
    eps32 = 1e-6
    for k_idx, dn in enumerate(prep32.names):
        _set_params(m32_as_64, {n: base32_in_64[n] + eps32 * dirs32[dn][n].double() for n in base32_in_64})
        with torch.no_grad():
            hp = m32_as_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        _set_params(m32_as_64, {n: base32_in_64[n] - eps32 * dirs32[dn][n].double() for n in base32_in_64})
        with torch.no_grad():
            hm = m32_as_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        fd_at_f32 = (hp - hm) / (2.0 * eps32)
        err32 = float(torch.max(torch.abs(dh32[k_idx].double() - fd_at_f32)).item())
        assert err32 <= 1e-6, f"FP32 JVP vs central FD mismatch (tie={tie}, {dn}): {err32}"

    # Also verify FP32 JVP matches unmodified HF FP32 autograd VJP duality
    hs_ag = m32.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h32 - hs_ag.detach())).item()) <= 1e-5
    torch.manual_seed(99)
    probe_w = torch.randn_like(hs_ag)
    grads = torch.autograd.grad((hs_ag * probe_w).sum(), [p for _, p in m32.named_parameters()], allow_unused=True)
    pnames = [n for n, _ in m32.named_parameters()]
    for k_idx, dn in enumerate(prep32.names):
        ag_dot = sum(
            float((g * dirs32[dn][n]).sum().item()) for g, n in zip(grads, pnames, strict=True) if g is not None
        )
        jvp_dot = float((dh32[k_idx] * probe_w).sum().item())
        assert abs(jvp_dot - ag_dot) / max(1.0, abs(ag_dot)) <= 1e-5


def test_prepare_directions_strict_tied_alias_precast_and_single_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    m32 = _make_tiny_qwen3(seed=29, tie=True, dtype=torch.float32)
    dirs32 = _make_unit_dirs(m32, 2, seed=31, dtype=torch.float32)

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

    # Running forward_qwen3_hidden_and_tangents repeatedly triggers ZERO extra hashes
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    for _ in range(3):
        qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, prep, block_size=3)
    assert call_count["n"] == 2

    # Precomputed hashes bypass recomputation cleanly
    prep_pre = qwen3_jvp.prepare_directions(m32, dirs32, precomputed_hashes=prep.hashes)
    assert call_count["n"] == 2
    assert prep_pre.hashes == prep.hashes


def test_tiled_causal_attention_jvp_standalone_vs_dense_fd() -> None:
    torch.manual_seed(606)
    hq, hkv, seq_len, head_dim, k_dirs = 4, 2, 13, 8, 2
    scaling = 1.0 / math.sqrt(head_dim)

    q = torch.randn(hq, seq_len, head_dim, dtype=torch.float64)
    k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float64)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)

    out, dout = qwen3_jvp.tiled_causal_attention_jvp(q, k, v, dq, dk, dv, scaling=scaling, block_size=4)

    def _dense_causal_gqa(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        g = hq // hkv
        k_exp = k_in.repeat_interleave(g, dim=0)
        v_exp = v_in.repeat_interleave(g, dim=0)
        scores = torch.bmm(q_in, k_exp.transpose(1, 2)) * scaling
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        return torch.bmm(probs, v_exp).transpose(0, 1).contiguous().view(seq_len, hq * head_dim)

    out_ref = _dense_causal_gqa(q, k, v)
    assert float(torch.max(torch.abs(out - out_ref)).item()) <= 1e-13

    eps = 1e-4
    for d_idx in range(k_dirs):

        def _eval_attn(step: float, idx: int = d_idx) -> torch.Tensor:
            return _dense_causal_gqa(q + step * dq[idx], k + step * dk[idx], v + step * dv[idx])

        fd = (-_eval_attn(2.0 * eps) + 8.0 * _eval_attn(eps) - 8.0 * _eval_attn(-eps) + _eval_attn(-2.0 * eps)) / (
            12.0 * eps
        )
        assert float(torch.max(torch.abs(dout[d_idx] - fd)).item()) <= 1e-10
