# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Adversarial machine-precision CPU regression suite for v3.1 native operator modules.

Covers ALL 20 Astra Round 2 regression requirements across:
  - native_jvp.py
  - native_estimators.py
  - native_cross_eval.py
  - native_response.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd.research.studies.offline_fkl import native_jvp as njvp_mod
from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import derive_question_seed
from examples.mirroropd.research.studies.offline_fkl.native_cross_eval import (
    compute_proposition7_cross_table,
    score_bank_forward_only,
)
from examples.mirroropd.research.studies.offline_fkl.native_estimators import (
    build_per_param_matched_direction,
    causal_weights_from_xi,
    compute_behavior_replay_and_mismatch_diagnostics,
    compute_hessian_symmetry_report,
    compute_nested_horizon_bundle,
    compute_operator_entry_joint_bootstrap,
    compute_single_bank_gamma_matrix_from_rows,
    make_shared_bootstrap_indices,
    summarize_boot,
    truncate_trajectory_horizon,
)
from examples.mirroropd.research.studies.offline_fkl.native_jvp import (
    TrajectoryDirectionalRows,
    forward_qwen3_hidden_and_tangents,
    prepare_directions,
    score_trajectory_jvp,
)
from examples.mirroropd.research.studies.offline_fkl.native_response import (
    calibrate_matched_step_size,
    compute_full_bank_gradient,
    compute_signed_cross_energy,
    evaluate_finite_step_response_certificate,
    evaluate_native_response_residual,
    load_weights_to_module_inplace,
    run_frozen_bank_micro_updates,
    state_norm_metric,
)
from examples.mirroropd.research.studies.offline_fkl.native_v3_runner import (
    _is_valid_artifact,
    export_frozen_adam_diag_from_fsdp,
    import_v2_job22_banks,
)
from examples.mirroropd.research.studies.offline_fkl.vocab_eval import (
    compute_shifted_pivot_xi,
    direct_conditional_stop_disagreement,
    prepare_behavior_normalizer,
    prepare_shifted_normalizer,
    shifted_pivot_mean_rel,
    stable_fkl_rows,
    stable_rkl_rows,
    stable_term_rkl_rows,
)
from verl.trainer.distillation.numerics import kl_rows as verl_kl_rows
from verl.trainer.distillation.rows import termination_equivalent_kl_rows
from verl.trainer.distillation.termination import TerminationActionMap


def _make_tiny_qwen3(*, seed: int = 7, tie: bool = True, dtype: torch.dtype = torch.float64) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=48,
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

        def _fp64_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

        for mod in model.modules():
            if type(mod).__name__ == "Qwen3RMSNorm":
                mod.forward = MethodType(_fp64_rmsnorm_forward, mod)
    model.eval()
    return model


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
# 1. Analytical Qwen3 JVP, Grouped-BMM GQA, Tied Alias, Stability & Duality
# ---------------------------------------------------------------------------


def test_qwen3_grouped_bmm_jvp_matches_fp64_fd_and_fp32_autograd() -> None:
    model = _make_tiny_qwen3(seed=11, tie=True, dtype=torch.float64)
    base = _clone_params(model)
    dirs = _make_unit_dirs(model, 3, seed=21, dtype=torch.float64)
    ids = torch.tensor([[3, 7, 12, 1, 25, 4, 19, 8, 33, 2, 15, 6, 40, 9, 11, 22, 5]], dtype=torch.long)

    # Non-divisible attn_block_size=5 on seq_len=17 exercises partial final block
    h_jvp, dh_jvp = forward_qwen3_hidden_and_tangents(model, ids, list(dirs.values()), attn_block_size=5)
    with torch.no_grad():
        h_hf = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert torch.max(torch.abs(h_jvp - h_hf)).item() < 1e-12

    eps = 1e-6
    for k_idx, dn in enumerate(dirs):
        _set_params(model, {n: base[n] + eps * dirs[dn][n] for n in base})
        with torch.no_grad():
            hp = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        _set_params(model, {n: base[n] - eps * dirs[dn][n] for n in base})
        with torch.no_grad():
            hm = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        assert torch.max(torch.abs(dh_jvp[k_idx] - (hp - hm) / (2.0 * eps))).item() < 1e-8
    _set_params(model, base)

    # Unmodified FP32 production Qwen3 matches HF autograd
    m32 = _make_tiny_qwen3(seed=13, tie=True, dtype=torch.float32)
    d32 = _make_unit_dirs(m32, 3, seed=27, dtype=torch.float32)
    h32, dh32 = forward_qwen3_hidden_and_tangents(m32, ids, list(d32.values()), attn_block_size=5)
    hs_ag = m32.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert torch.max(torch.abs(h32 - hs_ag.detach())).item() < 1e-5
    torch.manual_seed(99)
    w = torch.randn_like(hs_ag)
    grads = torch.autograd.grad((hs_ag * w).sum(), [p for _, p in m32.named_parameters()])
    pnames = [n for n, _ in m32.named_parameters()]
    for k_idx, dn in enumerate(d32):
        ag_dot = sum(float((g * d32[dn][n]).sum().item()) for g, n in zip(grads, pnames, strict=True))
        jvp_dot = float((dh32[k_idx] * w).sum().item())
        assert abs(jvp_dot - ag_dot) / max(1.0, abs(ag_dot)) < 1e-5


@pytest.mark.parametrize("tie", [True, False])
def test_score_trajectory_jvp_all_objectives_gn_and_vjp_duality(tie: bool) -> None:
    model = _make_tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float64)
    base = _clone_params(model)
    dirs = _make_unit_dirs(model, 3, seed=31, dtype=torch.float64)

    prompt = [3, 9, 14, 2, 18]
    resp = [6, 11, 21, 5, 30, 12, 44]
    illegal = [45, 46, 47]
    stop_ids = (43, 44)
    traj = {"q": "q0", "prompt_ids": prompt, "response_ids": resp, "finish_reason": "stop", "stop_reason": 44}

    torch.manual_seed(55)
    t_hidden = torch.randn(len(resp), 32, dtype=torch.float64)
    t_head = torch.randn(48, 32, dtype=torch.float64)

    row = score_trajectory_jvp(
        model,
        traj,
        t_hidden,
        t_head,
        dirs,
        illegal_token_ids=illegal,
        modes=("rkl", "fkl", "term_rkl", "disagreement"),
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=3,
        attn_block_size=4,
        compute_gn_hessian=True,
        gn_horizons=(3, 7),
    )

    assert np.max(row.centering_residual_max) < 1e-13
    assert row.logit_pullback_by_horizon is not None
    assert set(row.logit_pullback_by_horizon.keys()) == {"3", "7"}
    assert np.allclose(row.logit_pullback_by_horizon["7"]["rkl"], row.logit_pullback_hessian["rkl"], atol=1e-13)
    # Chain rule R = R_term + D_stop checked independently!
    assert np.max(np.abs((row.losses["term_rkl"] + row.losses["disagreement"]) - row.losses["rkl"])) < 1e-12

    seq = torch.tensor([prompt + resp], dtype=torch.long)
    with torch.no_grad():
        hs_ref = model.model(input_ids=seq, use_cache=False).last_hidden_state[
            0, len(prompt) - 1 : len(prompt) + len(resp) - 1
        ]
    actions = TerminationActionMap.create(48, stop_ids, torch.device("cpu"))
    verl_coarse, _, verl_raw = termination_equivalent_kl_rows(
        hs_ref, model.get_output_embeddings().weight, t_hidden, t_head, actions=actions, fused=False
    )
    assert np.max(np.abs(row.losses["term_rkl"] - verl_coarse.detach().numpy())) < 1e-12
    assert np.max(np.abs(row.losses["rkl"] - verl_raw.detach().numpy())) < 1e-12

    # JVP vs VJP duality on unequal-length multi-trajectory bank across all 3 objectives!
    traj2 = {"q": "q1", "prompt_ids": [1, 4], "response_ids": [8, 13, 43], "finish_reason": "stop", "stop_reason": 43}
    t_hidden2 = torch.randn(3, 32, dtype=torch.float64)
    row2 = score_trajectory_jvp(
        model,
        traj2,
        t_hidden2,
        t_head,
        dirs,
        illegal_token_ids=illegal,
        modes=("rkl", "fkl", "term_rkl", "disagreement"),
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=2,
        attn_block_size=4,
    )
    tot_tok = len(resp) + 3
    for mode in ("rkl", "fkl", "term_rkl"):
        g_vjp, loss_vjp = compute_full_bank_gradient(
            model, [traj, traj2], [t_hidden, t_hidden2], t_head, mode=mode, stop_token_ids=stop_ids, chunk_size=2
        )
        loss_jvp = float((row.losses[mode].sum() + row2.losses[mode].sum()) / tot_tok)
        assert abs(loss_vjp - loss_jvp) < 1e-12
        for k_idx, dn in enumerate(dirs):
            jvp_dot = float(
                (row.directional_losses[mode][:, k_idx].sum() + row2.directional_losses[mode][:, k_idx].sum()) / tot_tok
            )
            vjp_dot = sum(float((g_vjp[n].double() * dirs[dn][n]).sum().item()) for n in g_vjp)
            assert abs(jvp_dot - vjp_dot) < 1e-6, f"JVP/VJP mismatch ({tie}/{mode}/{dn}): {jvp_dot} vs {vjp_dot}"
    _set_params(model, base)


def test_tied_alias_conflict_teacher_shape_and_invalid_sizes_rejected() -> None:
    model = _make_tiny_qwen3(seed=21, tie=True, dtype=torch.float32)
    dirs = _make_unit_dirs(model, 1, seed=22, dtype=torch.float32)
    traj = {"q": "q0", "prompt_ids": [1, 2], "response_ids": [3, 4, 5, 44], "finish_reason": "stop", "stop_reason": 44}
    ht_good = torch.randn(4, 32, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)

    # 1. Conflicting tied alias MUST raise ValueError
    bad_dir = dict(dirs["d0"])
    bad_dir["lm_head.weight"] = -bad_dir["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        score_trajectory_jvp(model, traj, ht_good, t_head, {"bad": bad_dir}, stop_token_ids=(43, 44))

    # 2. Teacher shape mismatch (1-row broadcast & 5-row extra) MUST raise across ALL 3 scoring paths!
    for ht_bad in (torch.randn(1, 32), torch.randn(5, 32), torch.randn(4, 16)):
        with pytest.raises(ValueError):
            score_trajectory_jvp(model, traj, ht_bad, t_head, dirs, stop_token_ids=(43, 44))
        with pytest.raises(ValueError):
            score_bank_forward_only(model, [traj], [ht_bad], t_head, stop_token_ids=(43, 44))
        with pytest.raises(ValueError):
            compute_full_bank_gradient(model, [traj], [ht_bad], t_head, mode="rkl", stop_token_ids=(43, 44))

    # 3. Invalid chunk_size / attn_block_size MUST raise!
    for bad_sz in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            score_trajectory_jvp(model, traj, ht_good, t_head, dirs, chunk_size=bad_sz, stop_token_ids=(43, 44))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_full_bank_gradient(model, [traj], [ht_good], t_head, chunk_size=bad_sz, stop_token_ids=(43, 44))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            score_bank_forward_only(model, [traj], [ht_good], t_head, chunk_size=bad_sz, stop_token_ids=(43, 44))  # type: ignore[arg-type]

    # 4. Illegal sampled action MUST raise!
    with pytest.raises(ValueError, match="Non-finite replay_lp"):
        score_trajectory_jvp(model, traj, ht_good, t_head, dirs, illegal_token_ids=[44], stop_token_ids=(43, 44))


def test_stable_near_equal_kl_and_tiny_stop_mass_disagreement() -> None:
    # 1. Near-equal logits: direct p*(log p - log q) gives negative, verl_kl_rows gives exact positive +1.25e-19!
    s = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    t = torch.tensor([[0.0, 1e-9]], dtype=torch.float64)
    kl_val, _ = verl_kl_rows(s, t)
    assert float(kl_val.item()) > 0.0
    assert abs(float(kl_val.item()) - 1.25e-19) < 1e-20

    # 2. Tiny stopping mass: direct two-action conditional D_stop is strictly positive and exact!
    s_big = torch.tensor([[10.0, 0.0, -20.0, -20.0]], dtype=torch.float64)
    t_big = torch.tensor([[10.0, 0.0, -20.0, -20.1]], dtype=torch.float64)
    d_stop, _, p_s, _ = direct_conditional_stop_disagreement(s_big, t_big, torch.tensor([2, 3]))
    # Analytical: P_S ~ 2*exp(-30), cond KL([0.5, 0.5] || softmax([0, -0.1])) ~ 0.00124895
    expected_cond = float(
        verl_kl_rows(torch.tensor([[0.0, 0.0]], dtype=torch.float64), torch.tensor([[0.0, -0.1]], dtype=torch.float64))[
            0
        ].item()
    )
    assert float(d_stop.item()) > 0.0
    assert abs(float(d_stop.item()) - float(p_s.item()) * expected_cond) < 1e-28

    # 3. Near-equal FKL via unified vocab_eval.stable_fkl_rows is strictly positive (never -2.98e-8!)
    s_f = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    t_f = torch.tensor([[0.0, 1e-6]], dtype=torch.float32)
    fkl_val, fkl_g = stable_fkl_rows(s_f, t_f, need_gradient=True, use_fast_triton=False)
    assert float(fkl_val.item()) > 0.0
    assert abs(float(fkl_val.item()) - 1.25e-13) < 1e-14
    assert fkl_g is not None and torch.isfinite(fkl_g).all()

    # 4. Constant tangent dz=1 on full 151,936 vocab with illegal masking gives EXACT xi == 0 in BOTH fp64 & fp32_fast!
    torch.manual_seed(77)
    z_full = torch.randn(4, 151936, dtype=torch.float32)
    illegal_full = torch.tensor([151930, 151931, 151932, 151933, 151934, 151935], dtype=torch.long)
    act_full = torch.tensor([0, 42, 1024, 9999], dtype=torch.long)
    dz_const = torch.ones(4, 151936, dtype=torch.float32)
    for use_fp64 in (True, False):
        w_b, z_b, piv, rlp, vf = prepare_behavior_normalizer(z_full, act_full, illegal_full, use_fp64_weights=use_fp64)
        assert bool(vf.item()) and torch.isfinite(rlp).all()
        dz_in = dz_const.double() if use_fp64 else dz_const
        xi_c, cr_c = compute_shifted_pivot_xi(dz_in, act_full, w_b, z_b, piv)
        assert float(xi_c.abs().max().item()) < 1e-13
        assert float(cr_c.max().item()) < 1e-13

    # 5. Astra Round 4 P1-A counterexample: enumerate ALL actions on uniform 2-action policy with dz=(1, -2^-24)!
    z_2 = torch.zeros(1, 2, dtype=torch.float32)
    dz_2 = torch.tensor([[1.0, -(2.0**-24)]], dtype=torch.float32)
    w_2, zsum_2, piv_2, _, _ = prepare_behavior_normalizer(z_2, torch.tensor([0]), None, use_fp64_weights=False)
    xi_a0, cr_a0 = compute_shifted_pivot_xi(dz_2, torch.tensor([0]), w_2, zsum_2, piv_2)
    xi_a1, cr_a1 = compute_shifted_pivot_xi(dz_2, torch.tensor([1]), w_2, zsum_2, piv_2)
    # Actual returned E_pi[xi] MUST be zero to machine precision (previously 2.98e-8 while cr==0!)
    assert abs(0.5 * float(xi_a0.item()) + 0.5 * float(xi_a1.item())) < 1e-15
    assert float(cr_a0.item()) < 1e-15 and float(cr_a1.item()) < 1e-15

    # 6. Astra Round 4 P1-B counterexample: 3-vocab constant shift z_s=(0,30,30), z_t=(0,30,20), dz=(1,1,1)!
    zs_3 = torch.tensor([[0.0, 30.0, 30.0]], dtype=torch.float32)
    zt_3 = torch.tensor([[0.0, 30.0, 20.0]], dtype=torch.float32)
    dz_3 = torch.ones(1, 3, dtype=torch.float32)
    stop_3 = torch.tensor([1, 2], dtype=torch.long)
    act_map_3 = TerminationActionMap.create(3, (1, 2), torch.device("cpu"))
    w_f3, zsum_f3, piv_f3, lzs_3, _ = prepare_shifted_normalizer(zs_3, None, use_fp64_weights=False)
    _, _, _, lzt_3, _ = prepare_shifted_normalizer(zt_3, None, use_fp64_weights=False)
    _, g_rkl_3 = stable_rkl_rows(zs_3, zt_3, need_gradient=True, use_fast_triton=False)
    _, g_term_3 = stable_term_rkl_rows(zs_3, zt_3, act_map_3, need_gradient=True, use_fast_triton=False)
    _, sw_3, _, _ = direct_conditional_stop_disagreement(zs_3, zt_3, stop_3, log_z_s=lzs_3, log_z_t=lzt_3)
    dz_piv3, mean_rel3 = shifted_pivot_mean_rel(dz_3, w_f3, zsum_f3, piv_f3)
    dz_stop_c3 = (dz_3.index_select(1, stop_3).double() - dz_piv3) - mean_rel3.unsqueeze(-1)
    assert g_rkl_3 is not None and g_term_3 is not None
    assert abs(float((g_rkl_3 * dz_3.double()).sum().item())) < 1e-13
    assert abs(float((g_term_3 * dz_3.double()).sum().item())) < 1e-13
    assert abs(float((sw_3 * dz_stop_c3).sum().item())) < 1e-13


def test_prepared_directions_hash_once_and_k0_primal_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_qwen3(seed=29, tie=True, dtype=torch.float32)
    dirs = _make_unit_dirs(model, 2, seed=33, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)
    trajs = [
        {
            "q": f"q{i}",
            "prompt_ids": [1, 2, 3],
            "response_ids": [4, 5, 6, 44],
            "finish_reason": "stop",
            "stop_reason": 44,
        }
        for i in range(3)
    ]
    hts = [torch.randn(4, 32, dtype=torch.float32) for _ in range(3)]

    call_count = {"n": 0}
    orig_hash = njvp_mod.hash_direction_dict

    def _counting_hash(d):
        call_count["n"] += 1
        return orig_hash(d)

    monkeypatch.setattr(njvp_mod, "hash_direction_dict", _counting_hash)
    prepared = prepare_directions(model, dirs)
    assert call_count["n"] == len(dirs)
    for tr, ht in zip(trajs, hts, strict=True):
        score_trajectory_jvp(model, tr, ht, t_head, prepared, stop_token_ids=(43, 44))
    # ZERO extra hashing calls during trajectory scoring (prevents 38.46 TiB regression!)
    assert call_count["n"] == len(dirs)

    # K=0 primal-only JVP backbone matches K=2 primal hidden states bit-for-bit!
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 44]], dtype=torch.long)
    h_k2, _ = forward_qwen3_hidden_and_tangents(model, ids, list(dirs.values()), attn_block_size=4)
    h_k0, dh_k0 = forward_qwen3_hidden_and_tangents(model, ids, [], attn_block_size=4)
    assert dh_k0.shape == (0, 7, 32)
    assert torch.equal(h_k0, h_k2)


# ---------------------------------------------------------------------------
# 2. Martingale, Horizon-Weighted Mismatch, Bootstrap & Direction Registry
# ---------------------------------------------------------------------------


def test_exact_stopped_tree_horizon_weighted_mismatch_and_explicit_cap() -> None:
    """Enumerate an exact depth-3 stopped tree verifying BOTH E[D1-D2]==0 and E[D1-D2-M_T]==0!"""
    T = 3
    theta = np.array([0.2, -0.3, 0.1], dtype=np.float64)
    v_dir = np.array([0.5, -0.8, 0.3], dtype=np.float64)
    b_shift = np.array([-0.15, 0.25, -0.10], dtype=np.float64)

    def _sm(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z))
        return e / e.sum()

    def _enum(th_gen: np.ndarray, th_rep: np.ndarray):
        out = []

        def rec(pref, prob, xis, dlps):
            if len(pref) == T:
                out.append((pref, prob, np.array(xis), np.array(dlps)))
                return
            bias = np.array([0.1 * len(pref), -0.2 * sum(pref), 0.15 * (len(pref) + 1)], dtype=np.float64)
            pb, pp = _sm(th_gen + bias), _sm(th_rep + bias)
            mv = float(np.dot(pp, v_dir))
            for a in range(3):
                pn = prob * pb[a]
                xa = v_dir[a] - mv
                dl = math.log(pp[a]) - math.log(pb[a])
                if a == 0:
                    out.append((pref + (a,), pn, np.array(xis + [xa]), np.array(dlps + [dl])))
                else:
                    rec(pref + (a,), pn, xis + [xa], dlps + [dl])

        rec((), 1.0, [], [])
        return out

    # Mismatched policy b != p: E_b[D1 - D2] == E_b[M_T] != 0 and E_b[D1 - D2 - M_T] == 0 identically!
    paths = _enum(theta + b_shift, theta)
    E_d1_minus_d2 = E_MT = E_rem = 0.0
    for pref, prob, xi_a, dlp_a in paths:
        L = len(pref)
        _, _, d1, s_l = causal_weights_from_xi(xi_a)
        d2 = float(L - T) * s_l
        w = float(T) - np.arange(1, L + 1, dtype=np.float64)
        mt = float(np.sum(w * (-np.expm1(dlp_a)) * xi_a))
        rem = float(np.sum(w * np.exp(dlp_a) * xi_a))
        E_d1_minus_d2 += prob * (d1 - d2)
        E_MT += prob * mt
        E_rem += prob * rem
    assert abs(E_d1_minus_d2) > 1e-3
    assert abs(E_d1_minus_d2 - E_MT) < 1e-13
    assert abs(E_rem) < 1e-13

    # Explicit generation_max_new_tokens MUST be used even when no trajectory hits cap!
    short_rows = [
        TrajectoryDirectionalRows(
            q=f"q{i}",
            prompt_len=2,
            response_len=2,
            finish_reason="stop",
            stop_reason=44,
            dir_names=("u",),
            dir_hashes={"u": "abc"},
            response_ids=np.array([1, 44]),
            behavior_lp=np.array([-1.0, -1.0]),
            replay_lp=np.array([-1.0, -1.0]),
            xi=np.array([[1.0], [2.0]]),
            centering_residual_per_token=np.zeros((2, 1)),
            losses={"rkl": np.array([0.1, 0.1])},
            directional_losses={"rkl": np.array([[0.1], [0.1]])},
            eos_head_directional={"rkl": {"e45": np.zeros((2, 1)), "e43": np.zeros((2, 1))}},
            student_entropy=np.ones(2),
            teacher_entropy=np.ones(2),
            term_mass_student=np.zeros(2),
            term_mass_teacher=np.zeros(2),
        )
        for i in range(4)
    ]
    diag = compute_behavior_replay_and_mismatch_diagnostics(
        short_rows, ("u",), generation_max_new_tokens=16384, horizon=None, n_boot=50, seed=1
    )
    # D2 = (2 - 16384) * 3 = -49146 -> D2/L = -24573 (NOT 0!)
    assert abs(diag["by_direction"]["u"]["D2_over_L"]["estimate"] - (-24573.0)) < 1e-9

    # Nested EOS / rep / cap boundary rules at exact equality L == H
    r_eos = short_rows[0]
    assert truncate_trajectory_horizon(r_eos, 2) == (2, "stop")
    r_rep = TrajectoryDirectionalRows(
        **{**r_eos.__dict__, "finish_reason": "repetition", "stop_reason": "repetition_detected"}
    )
    assert truncate_trajectory_horizon(r_rep, 2) == (2, "length")  # L < H required for rep!
    assert truncate_trajectory_horizon(r_rep, 3) == (2, "repetition")


def test_bruteforce_gamma_matrix_loo_duplicate_rejection_and_fail_closed_boot() -> None:
    # 1. Fail-closed bootstrap: NaN samples NEVER produce se=0.0!
    bad_boot = summarize_boot(1.0, np.array([np.nan, np.nan]))
    assert bad_boot["se"] is None and bad_boot["ci95_low"] is None and bad_boot["status"] != "resolved"
    one_q = summarize_boot(1.0, np.array([1.0, 1.0, 1.0]), n_questions=1)
    assert one_q["se"] is None and one_q["status"] == "insufficient_clusters"

    # 2. Extreme ratio overflow flagged cleanly (no silent clipping!)
    rng = np.random.default_rng(17)
    rows0, rows1 = [], []
    for i in range(6):
        L = 5 + i
        for rep_id, lst in ((0, rows0), (1, rows1)):
            lst.append(
                TrajectoryDirectionalRows(
                    q=f"q{i}",
                    prompt_len=2,
                    response_len=L,
                    finish_reason="stop",
                    stop_reason=44,
                    dir_names=("u", "v"),
                    dir_hashes={"u": "h1", "v": "h2"},
                    response_ids=np.arange(L, dtype=np.int64),
                    behavior_lp=-np.ones(L),
                    replay_lp=-np.ones(L) + (800.0 if (i == 0 and rep_id == 0) else 0.01),
                    xi=rng.normal(0.0, 0.2, size=(L, 2)),
                    centering_residual_per_token=np.zeros((L, 2)),
                    losses={"rkl": np.full(L, 0.3)},
                    directional_losses={"rkl": rng.normal(0.0, 0.1, size=(L, 2))},
                    eos_head_directional={"rkl": {"e45": np.zeros((L, 2)), "e43": np.zeros((L, 2))}},
                    student_entropy=np.ones(L),
                    teacher_entropy=np.ones(L),
                    term_mass_student=np.zeros(L),
                    term_mass_teacher=np.zeros(L),
                    bank_id=f"bank_rep{rep_id}",
                    replicate_id=rep_id,
                    generation_max_new_tokens=64,
                )
            )
    ov_diag = compute_behavior_replay_and_mismatch_diagnostics(
        rows0, ("u", "v"), generation_max_new_tokens=64, n_boot=30
    )
    assert ov_diag["behavior_replay"]["importance_ratio_overflow"] is True
    assert ov_diag["by_direction"]["u"]["mismatch_status"] == "invalid_importance_ratio_overflow"

    # 3. Duplicate replicate MUST be rejected!
    with pytest.raises(ValueError, match="distinct independent replicates"):
        compute_single_bank_gamma_matrix_from_rows(rows0, rows0, ("u", "v"), modes=("rkl",), n_boot=30)

    # 4. NaN behavior_lp MUST be rejected!
    nan_row = TrajectoryDirectionalRows(
        **{**rows1[0].__dict__, "behavior_lp": np.array([np.nan] * rows1[0].response_len)}
    )
    with pytest.raises(ValueError, match="behavior_lp"):
        compute_behavior_replay_and_mismatch_diagnostics(
            [nan_row, *rows1[1:]], ("u", "v"), generation_max_new_tokens=64, n_boot=30
        )

    # 5. Brute-force verification of [K,K] Gamma orientation & LOO influence!
    sb = compute_single_bank_gamma_matrix_from_rows(rows0, rows1, ("u", "v"), modes=("rkl",), n_boot=50, seed=3)
    got_uv = sb["by_mode"]["rkl"]["u"]["v"]["u_gamma_v_tok"]["estimate"]
    got_loo_delta = sb["by_mode"]["rkl"]["u"]["v"]["loo_delta_if_dropped"]
    got_loo_q = sb["by_mode"]["rkl"]["u"]["v"]["loo_most_influential_q"]

    def _brute(drop_idx: int | None) -> float:
        idxs = [k for k in range(len(rows0)) if k != drop_idx]
        L0, L1, A0, A1, C0, C1, D0, D1 = [], [], [], [], [], [], [], []
        for k in idxs:
            for r, LL, AA, CC, DD in ((rows0[k], L0, A0, C0, D0), (rows1[k], L1, A1, C1, D1)):
                P_v, _, d_v, _ = causal_weights_from_xi(r.xi[:, 1])  # col v = index 1
                a_u = r.directional_losses["rkl"][:, 0]  # row u = index 0
                LL.append(float(r.response_len))
                AA.append(float(a_u.sum()))
                CC.append(float(np.dot(P_v, a_u)))
                DD.append(float(d_v))
        l0, l1, c0, c1, a0, a1, d0, d1 = map(np.mean, (L0, L1, C0, C1, A0, A1, D0, D1))
        return float(0.5 * ((c0 * l1 - a0 * d1) + (c1 * l0 - a1 * d0)) / (l0 * l1))

    full_b = _brute(None)
    assert abs(got_uv - full_b) < 1e-14
    loo_diffs = [_brute(k) - full_b for k in range(len(rows0))]
    best_k = int(np.argmax(np.abs(loo_diffs)))
    assert got_loo_q == f"q{best_k}"
    assert abs(got_loo_delta - loo_diffs[best_k]) < 1e-14

    # 6. Unified operator accounting (distinct l0_center vs pooled length_center!) & nested horizon bundle
    idx = make_shared_bootstrap_indices(6, n_boot=50, seed=9)
    op = compute_operator_entry_joint_bootstrap(
        gp_h=np.full(6, 1.2),
        lp_h=np.full(6, 10.0),
        gm_h=np.full(6, 0.8),
        lm_h=np.full(6, 10.0),
        gp_g=np.full(6, 0.9),
        lp_g=np.full(6, 12.0),
        gm_g=np.full(6, 1.1),
        lm_g=np.full(6, 8.0),
        gp_j=np.full(6, 1.1),
        lp_j=np.full(6, 10.0),
        gm_j=np.full(6, 0.9),
        lm_j=np.full(6, 10.0),
        delta=0.1,
        boot_idx=idx,
        is_diagonal=True,
        h_logit_pullback_q=np.full(6, 1.0),
        l0_center=np.full(6, 10.0),
        length_center=np.full(6, 20.0),
    )
    assert abs(op["H_native"]["estimate"] - 0.2) < 1e-14
    assert abs(op["H_logit_pullback"]["estimate"] - 0.1) < 1e-14  # uses l0_center=10.0
    assert abs(op["FD_L_over_L"]["estimate"] - 1.0) < 1e-14  # (12-8)/(0.2*20) == 1.0 (uses pooled length_center=20.0!)
    assert abs(op["Gamma_FD"]["estimate"] - (-0.3125)) < 1e-14
    assert abs(op["r_v"]["estimate"] - 1.5625) < 1e-14

    nb = compute_nested_horizon_bundle(
        rows0, rows1, ("u", "v"), generation_max_new_tokens=64, modes=("rkl",), horizons=(4, 8), n_boot=30
    )
    assert set(nb.keys()) == {"4", "8"}


def test_degenerate_per_param_direction_and_hessian_skew() -> None:
    ref = {"scalar": torch.tensor([0.6]), "vector": torch.tensor([0.8, 0.0])}
    # Strict policy MUST reject non-zero scalar block when orthogonalize_to_reference=True
    with pytest.raises(ValueError, match="1-element block"):
        build_per_param_matched_direction(ref, orthogonalize_to_reference=True, scalar_block_policy="reject")
    # Relaxed policy preserves exact norms on BOTH blocks and reports post-transform metadata honestly!
    u, meta = build_per_param_matched_direction(
        ref, seed=5, orthogonalize_to_reference=True, scalar_block_policy="relax_scalar_orth"
    )
    assert meta["relaxed_scalar_blocks"] == ["scalar"]
    assert meta["max_block_norm_rel_err"] < 1e-6
    assert abs(float(torch.linalg.vector_norm(u["vector"]).item()) - 0.8) < 1e-6
    assert abs(float(torch.linalg.vector_norm(u["scalar"]).item()) - 0.6) < 1e-6
    with pytest.raises(ValueError, match="zero-norm"):
        build_per_param_matched_direction({"z": torch.zeros(3)})
    with pytest.raises(FloatingPointError):
        compute_hessian_symmetry_report(np.array([[1.0, np.nan], [0.0, 1.0]]), ["u", "v"])


# ---------------------------------------------------------------------------
# 3. Proposition 7 Provenance, NaN Fail-Closed & Known Unequal Fixed/Route
# ---------------------------------------------------------------------------


def test_proposition7_known_fixed_route_nan_rejection_and_stationary_provenance() -> None:
    budgets = [20.0, 40.0, 80.0, 160.0, 320.0]
    # Analytically known log-losses: l_ij = -0.3 * log(t_j) - 0.7 * log(t_i) + 10.0
    # => alpha_fixed == 0.3, alpha_route == 0.7, alpha_on == 1.0 EVERYWHERE!
    cells = {}
    prov = {}
    for i, ti in enumerate(budgets):
        for j, tj in enumerate(budgets):
            loss_val = math.exp(10.0 - 0.7 * math.log(ti) - 0.3 * math.log(tj))
            cells[(i, j)] = [
                {
                    "q": f"q{q}",
                    "r_len": 100 + q,
                    "rkl_sum": loss_val * (100 + q),
                    "fkl_policy_matched_sum": loss_val * (100 + q),
                }
                for q in range(6)
            ]
            prov[(i, j)] = {"bank_id": f"b{i}", "teacher_id": f"t{i}", "scorer_id": f"s{j}"}

    res = compute_proposition7_cross_table(
        budgets, cells, mode="rkl", reduction="tok", cell_provenance=prov, n_boot=50, seed=1
    )
    assert res["max_algebraic_closure_err"] < 1e-14
    for w in res["windows"].values():
        assert abs(w["alpha_fixed"]["estimate"] - 0.3) < 1e-12
        assert abs(w["alpha_route"]["estimate"] - 0.7) < 1e-12
        assert abs(w["alpha_on"]["estimate"] - 1.0) < 1e-12

    # NaN in off-diagonal MUST raise FloatingPointError!
    cells_nan = dict(cells)
    cells_nan[(0, 1)] = [{"q": f"q{q}", "r_len": 100 + q, "rkl_sum": float("nan")} for q in range(6)]
    with pytest.raises(FloatingPointError):
        compute_proposition7_cross_table(budgets, cells_nan, mode="rkl", reduction="tok", n_boot=50)

    # Stationary identity check rejects distinct bank_ids across rows and passes when identical!
    with pytest.raises(ValueError, match="Stationary bank_id mismatch"):
        compute_proposition7_cross_table(
            budgets,
            cells,
            mode="rkl",
            reduction="tok",
            cell_provenance=prov,
            require_stationary_bank_identity=True,
            n_boot=50,
        )
    stat_cells = {(i, j): cells[(0, j)] for i in range(5) for j in range(5)}
    stat_prov = {
        (i, j): {"bank_id": "b0", "teacher_id": "t0", "scorer_id": f"s{j}"} for i in range(5) for j in range(5)
    }
    res_st = compute_proposition7_cross_table(
        budgets,
        stat_cells,
        mode="rkl",
        reduction="tok",
        cell_provenance=stat_prov,
        require_stationary_bank_identity=True,
        n_boot=50,
    )
    assert all(abs(w["alpha_route"]["estimate"]) < 1e-14 for w in res_st["windows"].values())

    # Stationary check MUST reject mismatched cell data even if bank_id strings are falsely identical!
    bad_stat_cells = dict(stat_cells)
    bad_stat_cells[(1, 0)] = [{"q": f"q{q}", "r_len": 100 + q, "rkl_sum": 999.0} for q in range(6)]
    with pytest.raises(ValueError, match="Stationary invariant violated"):
        compute_proposition7_cross_table(
            budgets,
            bad_stat_cells,
            mode="rkl",
            reduction="tok",
            cell_provenance=stat_prov,
            require_stationary_bank_identity=True,
            n_boot=50,
        )

    # Path-law semantics: ONLY non-stationary diagonal rkl_policy_matched+path_cum+student or fkl_policy_matched+path_cum+teacher is true path KL!  # noqa: E501
    p_stud = compute_proposition7_cross_table(
        budgets,
        cells,
        mode="fkl_policy_matched",
        reduction="path_cum",
        cell_provenance=prov,
        generator_role="student",
        n_boot=30,
    )
    assert p_stud["path_law_semantics"]["diagonal"] == "cumulative_conditional_fkl_policy_matched_on_student_visitation"
    p_teach = compute_proposition7_cross_table(
        budgets,
        cells,
        mode="fkl_policy_matched",
        reduction="path_cum",
        cell_provenance=prov,
        generator_role="teacher",
        n_boot=30,
    )
    assert p_teach["path_law_semantics"]["diagonal"] == "teacher_to_student_policy_matched_path_fkl"
    # Stationary student bank MUST NOT claim policy-matched path RKL!
    stat_rkl = {
        (i, j): [{**r, "rkl_policy_matched_sum": r["rkl_sum"]} for r in stat_cells[(i, j)]]
        for i in range(5)
        for j in range(5)
    }
    p_stat_rkl = compute_proposition7_cross_table(
        budgets,
        stat_rkl,
        mode="rkl_policy_matched",
        reduction="path_cum",
        cell_provenance=stat_prov,
        require_stationary_bank_identity=True,
        generator_role="student",
        n_boot=30,
    )
    assert (
        p_stat_rkl["path_law_semantics"]["diagonal"]
        == "cumulative_conditional_rkl_policy_matched_on_student_visitation"
    )


# ---------------------------------------------------------------------------
# 4. Theorem 6 / Corollary 6.1 Non-Commuting DH != HD Exact Analytical Test
# ---------------------------------------------------------------------------


def test_theorem6_noncommuting_DH_exact_certificate_and_fail_closed_nan() -> None:
    """Astra's exact 2D non-commuting linear field F(x, y) = g0 + H y + Gamma x with D H != H D!"""
    H = np.array([[2.0, 0.4], [0.4, 1.0]], dtype=np.float64)
    Gamma = np.array([[-1.0, 0.3], [0.8, -0.2]], dtype=np.float64)
    D = np.diag([3.0, 0.5])
    assert not np.allclose(D @ H, H @ D)

    K_true = -np.linalg.solve(H, Gamma)
    v = np.array([1.0, 0.0], dtype=np.float64)
    eta = 0.1
    K_steps = 4
    P_D = np.eye(2) - eta * (D @ H)
    P_DK = np.linalg.matrix_power(P_D, K_steps)

    # Exact closed-form Corollary 6.1 responses:
    W_exact = (np.eye(2) - P_DK) @ (K_true @ v)
    C_v_exact = P_DK @ v
    M_exact = W_exact + C_v_exact
    z_true = K_true @ v
    C_z_true = P_DK @ z_true

    # Scalar r_v = -(v^T Gamma v) / (v^T H v) = +0.5 -> z_scalar = [0.5, 0.0], whereas z_true has huge transverse component!  # noqa: E501
    r_v = float(-(v @ Gamma @ v) / (v @ H @ v))
    z_scalar = r_v * v
    C_z_scalar = P_DK @ z_scalar

    def _d(arr: np.ndarray) -> dict[str, torch.Tensor]:
        return {"w": torch.tensor(arr, dtype=torch.float64)}

    d_diag = {"w": torch.tensor([3.0, 0.5], dtype=torch.float64)}

    # 1. Exact K_0 v MUST have ~0 finite-step residual E_K(z_true) = z_true - W_K - C_K(z_true) == 0!
    cert_true = evaluate_finite_step_response_certificate(
        z_candidate=_d(z_true),
        w_k_source=_d(W_exact),
        c_k_of_z=_d(C_z_true),
        v_dir=_d(v),
        r_v_scalar=r_v,
        c_k_of_v=_d(C_v_exact),
        m_k_combined=_d(M_exact),
        d_diag=d_diag,
    )
    assert cert_true["finite_step_residual_euclid"] < 1e-13
    assert cert_true["finite_step_residual_Dinv"] < 1e-13
    assert cert_true["additivity_error_euclid"] < 1e-13
    # Meanwhile scalar prediction MUST fail with large transverse gap!
    assert cert_true["scalar_finite_step_gap_euclid"] > 0.1

    cert_scalar = evaluate_finite_step_response_certificate(
        z_candidate=_d(z_scalar),
        w_k_source=_d(W_exact),
        c_k_of_z=_d(C_z_scalar),
        v_dir=_d(v),
        r_v_scalar=r_v,
        c_k_of_v=_d(C_v_exact),
        d_diag=d_diag,
    )
    assert cert_scalar["finite_step_residual_euclid"] > 0.1

    # 1b. Honest unavailable c_k_of_z=None NEVER fakes 0.0 residual!
    cert_unavail = evaluate_finite_step_response_certificate(
        z_candidate=_d(W_exact),
        w_k_source=_d(W_exact),
        c_k_of_z=None,
        v_dir=_d(v),
        r_v_scalar=r_v,
        c_k_of_v=_d(C_v_exact),
        m_k_combined=_d(M_exact),
        d_diag=d_diag,
    )
    assert cert_unavail["finite_step_status"] == "unavailable_requires_C_K_of_z"
    assert "finite_step_residual_euclid" not in cert_unavail
    assert "finite_step_residual_Dinv" not in cert_unavail
    assert cert_unavail["scalar_finite_step_gap_euclid"] > 0.1

    # 2. Fail-closed NaN residual MUST raise FloatingPointError (NEVER return 0.0!)
    with pytest.raises(FloatingPointError):
        state_norm_metric({"w": torch.tensor([float("nan"), 0.0])})
    with pytest.raises(ValueError, match="strictly positive"):
        calibrate_matched_step_size(_d(v), 1e-3, d_diag={"w": torch.tensor([1.0, -0.5])})


def test_theorem6_model_restoration_on_success_and_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_qwen3(seed=37, tie=True, dtype=torch.float32)
    theta0 = _clone_params(model)
    v_dir = _make_unit_dirs(model, 1, seed=43, dtype=torch.float32)["d0"]
    traj = {
        "q": "q0",
        "prompt_ids": [2, 5, 8],
        "response_ids": [10, 14, 19, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht = torch.randn(4, 32, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)

    g0, _ = compute_full_bank_gradient(model, [traj], [ht], t_head, mode="rkl")
    eta = calibrate_matched_step_size(g0, target_step_norm=1e-3)

    # 1. Raw update returns displacements only and ALWAYS restores incoming model weights!
    disps, _ = run_frozen_bank_micro_updates(model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta)
    assert state_norm_metric(disps[2]) > 1e-4
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n]), f"Model parameter {n} was not restored!"

    # 2. Centered update on B0 stays stationary at theta0 to ~1e-6!
    disps_c, _ = run_frozen_bank_micro_updates(
        model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, center_grad_g0=g0
    )
    assert state_norm_metric(disps_c[2]) < 1e-6

    # 2b. Mid-loop exception AFTER weight mutation STILL restores original model weights!
    from examples.mirroropd.research.studies.offline_fkl import native_response as nresp_mod

    orig_grad = nresp_mod.compute_full_bank_gradient
    calls = {"n": 0}

    def _boom_on_step2(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected_mid_loop_failure")
        return orig_grad(*args, **kwargs)

    monkeypatch.setattr(nresp_mod, "compute_full_bank_gradient", _boom_on_step2)
    with pytest.raises(RuntimeError, match="injected_mid_loop_failure"):
        run_frozen_bank_micro_updates(model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta)
    monkeypatch.setattr(nresp_mod, "compute_full_bank_gradient", orig_grad)
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n]), f"Model parameter {n} not restored after mid-loop exception!"

    # 3. Residual evaluator rejects NaN gamma0_v and restores weights on exception!
    nan_g = {n: torch.full_like(v, float("nan")) for n, v in v_dir.items()}
    with pytest.raises(FloatingPointError):
        evaluate_native_response_residual(
            model, theta0, {n: torch.zeros_like(v) for n, v in v_dir.items()}, nan_g, [traj], [ht], t_head
        )
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n])

    # 4. Signed cross-energy on two independent draws preserves negative signs when anti-correlated!
    ce = compute_signed_cross_energy({"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([-0.5, 0.2])})
    assert ce["cross_energy_euclid"] < 0.0
    load_weights_to_module_inplace(model, theta0)


# ---------------------------------------------------------------------------
# 5. Runner v3.2 Integrity: Artifact Resume, Job-22 Importer & FSDP2 Adam Export
# ---------------------------------------------------------------------------


def test_is_valid_artifact_rejects_stale_id_missing_or_corrupted_child(tmp_path: Path) -> None:
    pt = tmp_path / "rows.pt"
    pt.write_bytes(b"original_payload")
    sha = hashlib.sha256(b"original_payload").hexdigest()
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"artifact_id": "id_v1", "rows_file": {"path": str(pt), "sha256": sha}}))

    assert _is_valid_artifact(meta, "id_v1", ("rows_file",)) is not None
    # Changed precision / artifact_id MUST invalidate!
    assert _is_valid_artifact(meta, "id_v2_tf32", ("rows_file",)) is None
    # Corrupted child bytes MUST invalidate!
    pt.write_bytes(b"corrupted_payload")
    assert _is_valid_artifact(meta, "id_v1", ("rows_file",)) is None
    # Missing child file MUST invalidate!
    pt.unlink()
    assert _is_valid_artifact(meta, "id_v1", ("rows_file",)) is None


def test_import_v2_job22_banks_rejects_duplicate_replicates_and_tampering(tmp_path: Path) -> None:
    roll_dir = tmp_path / "rollouts"
    roll_dir.mkdir(parents=True)
    prompts = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5]}]
    p_sha = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
    body = {
        "checkpoints": {"ck0": {"path": "/tmp/ck0"}},
        "max_new_tokens": 16,
        "seed": 42,
        "question_ids": ["q0", "q1"],
        "prompts_sha256": p_sha,
        "radii": [0.15],
        "perturb_directions": ["u0"],
    }
    m_sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({**body, "manifest_sha256": m_sha}))

    def _write_bank(slot: str, rep_idx: int, pdir: str | None, ds: float, tok_shift: int) -> Path:
        bkey = f"ck0__{slot}"
        recs = []
        for idx, p in enumerate(prompts):
            rids = [6 + tok_shift + idx, 7, 44]
            rec = {
                "q": p["q"],
                "prompt_ids": p["prompt"],
                "response_ids": rids,
                "finish_reason": "stop",
                "stop_reason": 44,
                "rep_idx": rep_idx,
                "seed": derive_question_seed(42, p["q"], rep_idx=rep_idx),
            }
            if pdir is None:
                rec["response_logprobs"] = [-0.5, -0.4, -0.3]
            recs.append(rec)
        bp = roll_dir / f"{bkey}.json.gz"
        bp.write_bytes(
            gzip.compress(
                json.dumps(
                    {
                        "manifest_sha256": m_sha,
                        "rollout_stats": {"job_id": bkey, "rep_idx": rep_idx, "perturb_dir": pdir, "delta_signed": ds},
                        "records": recs,
                    }
                ).encode()
            )
        )
        return bp

    p_r0 = _write_bank("center_rep0", 0, None, 0.0, 0)
    p_r1 = _write_bank("center_rep1", 1, None, 0.0, 2)
    _write_bank("u0__plus_r01500", 0, "u0", +0.15, 3)
    _write_bank("u0__minus_r01500", 0, "u0", -0.15, 4)

    _, imported = import_v2_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))
    assert imported["ck0"]["center_rep0"].bank_id != imported["ck0"]["center_rep1"].bank_id
    assert imported["ck0"]["center_rep0"].bank_id.startswith("v2:")

    # Substituting center_rep0 bytes into center_rep1 MUST raise!
    p_r1.write_bytes(p_r0.read_bytes())
    with pytest.raises(RuntimeError):
        import_v2_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))


def test_export_frozen_adam_diag_named_permutation_and_amsgrad_rejection(tmp_path: Path) -> None:
    actor = tmp_path / "actor"
    actor.mkdir(parents=True)
    # Two same-shaped tensors w_a and w_b, stored in REVERSED order in optimizer param_groups!
    wa, wb = torch.ones(4, dtype=torch.float32), torch.full((4,), 2.0, dtype=torch.float32)
    va, vb = torch.full((4,), 4.0, dtype=torch.float32), torch.full((4,), 9.0, dtype=torch.float32)
    torch.save({"_fsdp_wrapped_module.w_a": wa, "_fsdp_wrapped_module.w_b": wb}, actor / "model_world_size_1_rank_0.pt")
    torch.save(
        {
            "param_groups": [
                {
                    "params": ["_fsdp_wrapped_module.w_b", "_fsdp_wrapped_module.w_a"],
                    "lr": 1e-5,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "amsgrad": False,
                }
            ],
            "state": {
                "_fsdp_wrapped_module.w_b": {"step": torch.tensor(10), "exp_avg_sq": vb},
                "_fsdp_wrapped_module.w_a": {"step": torch.tensor(10), "exp_avg_sq": va},
            },
        },
        actor / "optim_world_size_1_rank_0.pt",
    )
    d_diag, meta = export_frozen_adam_diag_from_fsdp(tmp_path)
    assert meta["mapping_mode"] == "explicit_string_param_ids"
    # Verify exact named mapping (w_a gets va=4.0, w_b gets vb=9.0 — NOT silently swapped!)
    exp_a = 1.0 / (math.sqrt(4.0 / (1.0 - 0.999**10)) + 1e-8)
    exp_b = 1.0 / (math.sqrt(9.0 / (1.0 - 0.999**10)) + 1e-8)
    assert abs(float(d_diag["w_a"][0].item()) - exp_a) < 1e-6
    assert abs(float(d_diag["w_b"][0].item()) - exp_b) < 1e-6

    # Astra Round 4 P0 counterexample: numeric IDs [1, 0] with parallel param_names=["w_b", "w_a"]!
    torch.save(
        {
            "param_groups": [
                {
                    "params": [1, 0],
                    "param_names": ["_fsdp_wrapped_module.w_b", "_fsdp_wrapped_module.w_a"],
                    "lr": 1e-5,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "amsgrad": False,
                }
            ],
            "state": {
                1: {"step": torch.tensor(10), "exp_avg_sq": vb},
                0: {"step": torch.tensor(10), "exp_avg_sq": va},
            },
        },
        actor / "optim_world_size_1_rank_0.pt",
    )
    d_diag2, meta2 = export_frozen_adam_diag_from_fsdp(tmp_path)
    assert meta2["mapping_mode"] == "explicit_param_names_field"
    assert abs(float(d_diag2["w_a"][0].item()) - exp_a) < 1e-6
    assert abs(float(d_diag2["w_b"][0].item()) - exp_b) < 1e-6

    # AMSGrad MUST be rejected!
    osd = torch.load(actor / "optim_world_size_1_rank_0.pt", weights_only=False)
    osd["param_groups"][0]["amsgrad"] = True
    torch.save(osd, actor / "optim_world_size_1_rank_0.pt")
    with pytest.raises(ValueError, match="AMSGrad"):
        export_frozen_adam_diag_from_fsdp(tmp_path)


def test_run_pool_fail_fast_handles_partial_spawn_failure() -> None:
    from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import run_pool_fail_fast

    class _FakeProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.name = f"p{idx}"
            self.pid: int | None = None
            self.alive = False
            self.exitcode: int | None = None
            self.terminated = False

        def start(self) -> None:
            if self.idx == 1:
                raise OSError("spawn_failed_on_second_worker")
            self.pid = 1000 + self.idx
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            self.terminated = True
            self.alive = False

        def kill(self) -> None:
            self.alive = False

        def join(self, timeout: float | None = None) -> None:
            if self.pid is None:
                raise AssertionError("cannot join an unstarted process!")

    created: list[_FakeProc] = []

    class _FakeCtx:
        def Process(self, target=None, args=()):
            p = _FakeProc(len(created))
            created.append(p)
            return p

    with pytest.raises(OSError, match="spawn_failed_on_second_worker"):
        run_pool_fail_fast(_FakeCtx(), lambda *a: None, [(0,), (1,)], ["0", "1"])
    assert created[0].terminated is True
    assert created[1].pid is None
