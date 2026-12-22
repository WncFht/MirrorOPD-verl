# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Theorem 6 & Corollary 6.1 centered/raw finite-step vector response & residual engine (v3.2).

Refactored atop single-source `vocab_eval.py`:
  - Uses `stable_rkl_rows / stable_fkl_rows / stable_term_rkl_rows` (fixes FKL ignoring `fp32_fast`
    and removes all duplicated vocabulary loss logic!).
  - Defaults `keep_state_on_device=False` (CPU FP64 master displacements -> ZERO 78.8 GiB centered-Adam
    OOM!), explicitly frees `g_j` after each update, and returns displacements-only to halve disk usage!
  - Fail-closed metric algebra (`state_norm_metric`, `validate_spd_diag`), CUDA long-sequence OOM guard,
    guaranteed student weight restoration in `finally:`, and honest Corollary 6.1 finite-step certificate.

Zero CUDA is initialized on import.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from examples.mirroropd.research.studies.offline_fkl.vocab_eval import (
    DEFAULT_STOP_TOKEN_IDS,
    project_pair_logits,
    stable_fkl_rows,
    stable_rkl_rows,
    stable_term_rkl_rows,
    validate_positive_int,
    validate_teacher_and_trajectory,
)
from verl.trainer.distillation.termination import TerminationActionMap

# ---------------------------------------------------------------------------
# Fail-Closed Metric Algebra (Euclidean, D, and D^{-1} in FP64)
# ---------------------------------------------------------------------------


def validate_spd_diag(d_diag: Mapping[str, torch.Tensor], expected_keys: Mapping[str, torch.Tensor]) -> None:
    if set(d_diag.keys()) != set(expected_keys.keys()):
        raise KeyError("Preconditioner d_diag key set mismatch")
    for k in sorted(expected_keys.keys()):
        t = d_diag[k]
        if tuple(t.shape) != tuple(expected_keys[k].shape):
            raise ValueError(f"Preconditioner shape mismatch on {k}")
        t64 = t.detach().cpu().double()
        if not torch.isfinite(t64).all() or float(t64.min().item()) <= 0.0:
            raise ValueError(f"SPD preconditioner d_diag must be strictly positive and finite on {k}")


def _validate_pair(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> list[str]:
    if not a or set(a.keys()) != set(b.keys()):
        raise KeyError("Empty or mismatched state_dict keys")
    keys = sorted(a.keys())
    for k in keys:
        if tuple(a[k].shape) != tuple(b[k].shape):
            raise ValueError(f"Shape mismatch on {k}")
    return keys


def state_dot_metric(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    metric_diag: Mapping[str, torch.Tensor] | None = None,
) -> float:
    keys = _validate_pair(a, b)
    if metric_diag is not None:
        validate_spd_diag(metric_diag, a)
    acc = 0.0
    for k in keys:
        ta, tb = a[k].detach().cpu().double(), b[k].detach().cpu().double()
        if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
            raise FloatingPointError(f"Non-finite entries in state_dot_metric on {k}")
        prod = ta * tb
        if metric_diag is not None:
            prod = prod * metric_diag[k].detach().cpu().double()
        val_k = float(prod.sum().item())
        if not math.isfinite(val_k):
            raise FloatingPointError(f"Non-finite dot product on {k}")
        acc += val_k
    return acc


def state_norm_metric(a: Mapping[str, torch.Tensor], metric_diag: Mapping[str, torch.Tensor] | None = None) -> float:
    val = state_dot_metric(a, a, metric_diag=metric_diag)
    if not math.isfinite(val):
        raise FloatingPointError(f"Non-finite squared norm: {val}")
    if val < 0.0:
        raise ArithmeticError(f"Negative squared norm under SPD metric: {val}")
    return math.sqrt(val)


def state_linear_comb(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    alpha: float = 1.0,
    beta: float = 1.0,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    if not (math.isfinite(float(alpha)) and math.isfinite(float(beta))):
        raise ValueError(f"Non-finite coefficients alpha={alpha}, beta={beta}")
    keys = _validate_pair(a, b)
    af, bf = float(alpha), float(beta)
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        ta, tb = a[k].detach().cpu().double(), b[k].detach().cpu().double()
        if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
            raise FloatingPointError(f"Non-finite input in state_linear_comb on {k}")
        res = (af * ta + bf * tb).to(out_dtype)
        if not torch.isfinite(res).all():
            raise FloatingPointError(f"Non-finite output in state_linear_comb on {k}")
        out[k] = res
    return out


def state_central_diff(
    y_plus: Mapping[str, torch.Tensor],
    y_minus: Mapping[str, torch.Tensor],
    eps: float,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    if not (isinstance(eps, int | float) and math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError(f"eps must be finite positive, got {eps!r}")
    s = 1.0 / (2.0 * float(eps))
    return state_linear_comb(y_plus, y_minus, alpha=s, beta=-s, out_dtype=out_dtype)


def summarize_vector_response(
    z: Mapping[str, torch.Tensor],
    v: Mapping[str, torch.Tensor],
    *,
    d_diag: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    v_n2 = state_dot_metric(v, v)
    if v_n2 <= 1e-30:
        raise ValueError("Reference direction v has zero norm")
    v_n, z_n2 = math.sqrt(v_n2), state_dot_metric(z, z)
    z_n, par = math.sqrt(z_n2), state_dot_metric(z, v) / v_n2
    p2 = z_n2 - par * par * v_n2
    if p2 < -1e-10 * max(1.0, z_n2):
        raise ArithmeticError(f"Large negative transverse norm^2: {p2}")
    out = {
        "parallel_a_v_euclid": float(par),
        "norm_ratio_b_v_euclid": float(z_n / v_n),
        "transverse_ratio_euclid": float(math.sqrt(max(0.0, p2)) / v_n),
        "cos_z_v_euclid": float((par * v_n) / z_n) if z_n > 1e-18 else 0.0,
    }
    if d_diag is not None:
        validate_spd_diag(d_diag, v)
        inv_d = {k: 1.0 / d_diag[k].detach().cpu().double() for k in sorted(v.keys())}
        vd2, zd2 = state_dot_metric(v, v, inv_d), state_dot_metric(z, z, inv_d)
        vdn, zdn, pd = math.sqrt(vd2), math.sqrt(zd2), state_dot_metric(z, v, inv_d) / vd2
        pd2 = zd2 - pd * pd * vd2
        if pd2 < -1e-10 * max(1.0, zd2):
            raise ArithmeticError(f"Large negative D^-1 transverse norm^2: {pd2}")
        out.update(
            {
                "parallel_a_v_Dinv": float(pd),
                "norm_ratio_b_v_Dinv": float(zdn / vdn),
                "transverse_ratio_Dinv": float(math.sqrt(max(0.0, pd2)) / vdn),
                "cos_z_v_Dinv": float((pd * vdn) / zdn) if zdn > 1e-18 else 0.0,
            }
        )
    return out


def compute_signed_cross_energy(
    z_rep1: Mapping[str, torch.Tensor],
    z_rep2: Mapping[str, torch.Tensor],
    *,
    d_diag: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    out = {
        "cross_energy_euclid": float(state_dot_metric(z_rep1, z_rep2)),
        "norm2_rep1_euclid": float(state_dot_metric(z_rep1, z_rep1)),
        "norm2_rep2_euclid": float(state_dot_metric(z_rep2, z_rep2)),
    }
    if d_diag is not None:
        validate_spd_diag(d_diag, z_rep1)
        inv_d = {k: 1.0 / d_diag[k].detach().cpu().double() for k in sorted(z_rep1.keys())}
        out["cross_energy_Dinv"] = float(state_dot_metric(z_rep1, z_rep2, metric_diag=inv_d))
    return out


# ---------------------------------------------------------------------------
# Full-Bank Gradient & Frozen-Bank Micro-Updates (CPU FP64 Master Default!)
# ---------------------------------------------------------------------------


def _assert_cuda_long_seq_ready(student: torch.nn.Module, max_seq_len: int) -> None:
    if next(student.parameters()).device.type != "cuda" or max_seq_len <= 2048:
        return
    cfg = getattr(student, "config", None)
    if getattr(cfg, "_attn_implementation", None) not in ("basin_fp32", "flash_attention_2"):
        raise RuntimeError(f"Long CUDA backward (seq={max_seq_len}) requires efficient FP32 attention")
    if not getattr(student, "is_gradient_checkpointing", False):
        raise RuntimeError(f"Long CUDA backward (seq={max_seq_len}) requires gradient checkpointing")
    if float(getattr(cfg, "attention_dropout", 0.0)) != 0.0:
        raise RuntimeError("Non-zero attention_dropout forbidden during deterministic response probing")


def _snapshot_weights_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def load_weights_to_module_inplace(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    expected = {n for n, _ in model.named_parameters()}
    if set(state.keys()) != expected:
        raise KeyError("Weight keys mismatch against model.named_parameters()")
    target_dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=p.device, dtype=target_dtype))


def compute_full_bank_gradient(
    student: torch.nn.Module,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head_weight: torch.Tensor,
    *,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    chunk_size: int = 512,
    vocab_precision: str = "fp64_ref",
    device: torch.device | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Exact token-weighted full-parameter gradient via single shared `vocab_eval.py` kernels."""
    validate_positive_int(chunk_size, "chunk_size")
    if mode not in ("rkl", "fkl", "term_rkl") or vocab_precision not in ("fp64_ref", "fp32_fast"):
        raise ValueError(f"Unsupported mode={mode!r} or vocab_precision={vocab_precision!r}")
    if len(trajectories) == 0 or len(trajectories) != len(teacher_hiddens):
        raise ValueError("Mismatched or empty trajectories vs teacher_hiddens")

    dev = device if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    validated = []
    max_seq = 0
    for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
        pr, rs = validate_teacher_and_trajectory(tr, ht_cpu, teacher_head_weight, vocab_size)
        validated.append((pr, rs, ht_cpu))
        max_seq = max(max_seq, len(pr) + len(rs))
    _assert_cuda_long_seq_ready(student, max_seq)

    total_tokens = sum(len(rs) for _, rs, _ in validated)
    inv_tot = 1.0 / float(total_tokens)
    use_fast = (vocab_precision == "fp32_fast") and (s_head.dtype != torch.float64)
    actions = TerminationActionMap.create(vocab_size, stop_token_ids, dev) if mode == "term_rkl" else None

    student.train()
    named_params = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    grad_acc = {n: torch.zeros(p.shape, dtype=torch.float32, device=dev) for n, p in named_params}
    s_head_name = next((n for n, p in named_params if p is s_head), None)
    if s_head_name is None:
        raise RuntimeError("Could not locate output-head parameter in student.named_parameters()")

    loss_sum_gpu = torch.zeros((), dtype=torch.float64, device=dev)
    s_head_f32 = s_head.detach().float()
    head_grad_buf = torch.zeros(s_head.shape, dtype=torch.float32, device=dev)

    with torch.enable_grad():
        for prompt, resp, ht_cpu in validated:
            p_len, r_len = len(prompt), len(resp)
            seq = torch.tensor([prompt + resp], dtype=torch.long, device=dev)
            student.zero_grad(set_to_none=True)
            hs = student.model(input_ids=seq, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
            hs_det, ht = hs.detach(), ht_cpu.to(device=dev)

            grad_hs = torch.zeros_like(hs_det)
            head_grad_buf.zero_()
            with torch.no_grad():
                for start in range(0, r_len, chunk_size):
                    end = min(r_len, start + chunk_size)
                    hs_c, ht_c = hs_det[start:end], ht[start:end]
                    s_log, t_log = project_pair_logits(hs_c, s_head, ht_c, teacher_head_weight)
                    if mode == "rkl":
                        kl_t, g_z = stable_rkl_rows(s_log, t_log, need_gradient=True, use_fast_triton=use_fast)
                    elif mode == "fkl":
                        kl_t, g_z = stable_fkl_rows(s_log, t_log, need_gradient=True, use_fast_triton=use_fast)
                    else:
                        assert actions is not None
                        kl_t, g_z = stable_term_rkl_rows(
                            s_log, t_log, actions, need_gradient=True, use_fast_triton=use_fast
                        )
                    assert g_z is not None
                    loss_sum_gpu.add_(kl_t.sum())
                    gz = g_z.float() * inv_tot
                    grad_hs[start:end] = torch.matmul(gz, s_head_f32).to(hs_det.dtype)
                    head_grad_buf.addmm_(gz.transpose(0, 1), hs_c.float())
                    del s_log, t_log, kl_t, g_z, gz

            hs.backward(grad_hs)
            with torch.no_grad():
                for pname, param in named_params:
                    if param.grad is not None:
                        grad_acc[pname].add_(param.grad.detach().float())
                        param.grad = None
                grad_acc[s_head_name].add_(head_grad_buf)
            del seq, hs, hs_det, ht, grad_hs

    del s_head_f32, head_grad_buf
    loss_mean = float(loss_sum_gpu.item()) / float(total_tokens)
    if not math.isfinite(loss_mean):
        raise FloatingPointError(f"Non-finite bank loss in compute_full_bank_gradient ({mode})")
    cpu_grad = {}
    for k, v in grad_acc.items():
        if not torch.isfinite(v).all():
            raise FloatingPointError(f"Non-finite bank gradient on {k}")
        cpu_grad[k] = v.detach().cpu().contiguous()
    return cpu_grad, loss_mean


def run_frozen_bank_micro_updates(
    student: torch.nn.Module,
    init_state: Mapping[str, torch.Tensor],
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head_weight: torch.Tensor,
    *,
    steps: Sequence[int] = (1, 4, 16),
    eta: float,
    mode: str = "rkl",
    d_diag: Mapping[str, torch.Tensor] | None = None,
    center_grad_g0: Mapping[str, torch.Tensor] | None = None,
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    chunk_size: int = 512,
    vocab_precision: str = "fp64_ref",
    device: torch.device | None = None,
) -> tuple[dict[int, dict[str, torch.Tensor]], list[dict[str, float]]]:
    """Run CPU-FP64-master frozen-bank micro-updates (OOM-safe!) and return displacements `Delta_y = y_K - y_0` only.

    Always restores `student`'s incoming weights on exit (normal return or exception!).
    """
    if not (isinstance(eta, int | float) and math.isfinite(float(eta)) and float(eta) > 0.0):
        raise ValueError(f"eta must be finite positive, got {eta!r}")
    sorted_steps = sorted({validate_positive_int(int(k), "step") for k in steps})
    if not sorted_steps:
        raise ValueError("steps must be non-empty")
    if d_diag is not None:
        validate_spd_diag(d_diag, init_state)
    if center_grad_g0 is not None:
        _validate_pair(center_grad_g0, init_state)

    dev = device if device is not None else next(student.parameters()).device
    orig_state = _snapshot_weights_cpu(student)

    init_f64 = {k: v.detach().cpu().double().clone() for k, v in init_state.items()}
    disp_f64 = {k: torch.zeros_like(v) for k, v in init_f64.items()}
    d_f64 = {k: d_diag[k].detach().cpu().double() for k in sorted(init_f64)} if d_diag is not None else None
    g0_f64 = (
        {k: center_grad_g0[k].detach().cpu().double() for k in sorted(init_f64)} if center_grad_g0 is not None else None
    )

    step_set = set(sorted_steps)
    displacements: dict[int, dict[str, torch.Tensor]] = {}
    trace: list[dict[str, float]] = []
    target_dtype = next(student.parameters()).dtype

    try:
        for j in range(1, sorted_steps[-1] + 1):
            with torch.no_grad():
                for pname, param in student.named_parameters():
                    param.copy_((init_f64[pname] + disp_f64[pname]).to(device=param.device, dtype=target_dtype))

            g_j, loss_j = compute_full_bank_gradient(
                student,
                trajectories,
                teacher_hiddens,
                teacher_head_weight,
                mode=mode,
                stop_token_ids=stop_token_ids,
                chunk_size=chunk_size,
                vocab_precision=vocab_precision,
                device=dev,
            )
            eff_n2 = step_n2 = 0.0
            for k in sorted(init_f64):
                g_eff = g_j[k].double() - g0_f64[k] if g0_f64 is not None else g_j[k].double()
                eff_n2 += float((g_eff * g_eff).sum().item())
                dk = (-float(eta)) * (d_f64[k] * g_eff if d_f64 is not None else g_eff)
                disp_f64[k].add_(dk)
                step_n2 += float((dk * dk).sum().item())
            del g_j  # Explicitly drop gradient before next step!

            trace.append(
                {
                    "step": j,
                    "loss": float(loss_j),
                    "eff_grad_norm": math.sqrt(eff_n2),
                    "step_l2_norm": math.sqrt(step_n2),
                }
            )
            if j in step_set:
                displacements[j] = {k: v.clone() for k, v in disp_f64.items()}
    finally:
        load_weights_to_module_inplace(student, orig_state)

    return displacements, trace


def calibrate_matched_step_size(
    ref_grad: Mapping[str, torch.Tensor],
    target_step_norm: float,
    *,
    d_diag: Mapping[str, torch.Tensor] | None = None,
) -> float:
    if not (
        isinstance(target_step_norm, int | float)
        and math.isfinite(float(target_step_norm))
        and float(target_step_norm) > 0.0
    ):
        raise ValueError(f"target_step_norm must be finite positive, got {target_step_norm!r}")
    if d_diag is None:
        dg_norm = state_norm_metric(ref_grad)
    else:
        validate_spd_diag(d_diag, ref_grad)
        dg = {k: d_diag[k].detach().cpu().double() * ref_grad[k].detach().cpu().double() for k in sorted(ref_grad)}
        dg_norm = state_norm_metric(dg)
    if dg_norm <= 1e-30:
        raise ValueError("Degenerate zero reference gradient during step-size calibration")
    return float(target_step_norm / dg_norm)


def evaluate_finite_step_response_certificate(
    *,
    z_candidate: Mapping[str, torch.Tensor],
    w_k_source: Mapping[str, torch.Tensor],
    c_k_of_z: Mapping[str, torch.Tensor] | None,
    v_dir: Mapping[str, torch.Tensor],
    r_v_scalar: float | None = None,
    c_k_of_v: Mapping[str, torch.Tensor] | None = None,
    m_k_combined: Mapping[str, torch.Tensor] | None = None,
    d_diag: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Corollary 6.1 finite-step certificate: requires real `C_K(z)` (marks unavailable if omitted, NEVER fakes zeros!)."""  # noqa: E501
    w_norm_e = state_norm_metric(w_k_source)
    inv_d = None
    if d_diag is not None:
        validate_spd_diag(d_diag, v_dir)
        inv_d = {k: 1.0 / d_diag[k].detach().cpu().double() for k in sorted(v_dir)}

    out: dict[str, Any] = {
        "w_k_norm_euclid": w_norm_e,
        "z_summary": summarize_vector_response(z_candidate, v_dir, d_diag=d_diag),
        "w_k_summary": summarize_vector_response(w_k_source, v_dir, d_diag=d_diag),
    }
    if c_k_of_z is not None:
        e_k = state_linear_comb(z_candidate, state_linear_comb(w_k_source, c_k_of_z, 1.0, 1.0), 1.0, -1.0)
        ek_e = state_norm_metric(e_k)
        out["finite_step_status"] = "evaluated"
        out["finite_step_residual_euclid"] = ek_e
        out["finite_step_relative_to_W_euclid"] = (ek_e / w_norm_e) if w_norm_e > 1e-18 else None
        if inv_d is not None:
            ek_d, wd = state_norm_metric(e_k, inv_d), state_norm_metric(w_k_source, inv_d)
            out["finite_step_residual_Dinv"] = ek_d
            out["finite_step_relative_to_W_Dinv"] = (ek_d / wd) if wd > 1e-18 else None
    else:
        out["finite_step_status"] = "unavailable_requires_C_K_of_z"

    if m_k_combined is not None and c_k_of_v is not None:
        add_err = state_linear_comb(m_k_combined, state_linear_comb(c_k_of_v, w_k_source, 1.0, 1.0), 1.0, -1.0)
        mn, an = state_norm_metric(m_k_combined), state_norm_metric(add_err)
        out["additivity_error_euclid"] = an
        out["additivity_relative_euclid"] = (an / mn) if mn > 1e-18 else None

    if r_v_scalar is not None and math.isfinite(float(r_v_scalar)) and c_k_of_v is not None:
        # Exact scalar finite-step residual E_K(r_v v) = r_v (v - C_K(v)) - W_K (uses linearity C_K(r_v v) = r_v C_K(v)!)  # noqa: E501
        w_pred = {k: float(r_v_scalar) * t for k, t in state_linear_comb(v_dir, c_k_of_v, 1.0, -1.0).items()}
        gap = state_linear_comb(w_k_source, w_pred, 1.0, -1.0)
        ge = state_norm_metric(gap)
        out["scalar_finite_step_gap_euclid"] = ge
        out["scalar_finite_step_rel_gap_euclid"] = (ge / w_norm_e) if w_norm_e > 1e-18 else None
        if inv_d is not None:
            gd, wd = state_norm_metric(gap, inv_d), state_norm_metric(w_k_source, inv_d)
            out["scalar_finite_step_gap_Dinv"] = gd
            out["scalar_finite_step_rel_gap_Dinv"] = (gd / wd) if wd > 1e-18 else None
    return out


def compute_h0_z_vector(
    student: torch.nn.Module,
    theta0: Mapping[str, torch.Tensor],
    z_candidate: Mapping[str, torch.Tensor],
    confirm_bank_0: Sequence[Mapping[str, Any]],
    confirm_ht_0: Sequence[torch.Tensor],
    teacher_head_weight: torch.Tensor,
    *,
    delta_h: float = 0.05,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    chunk_size: int = 512,
    vocab_precision: str = "fp64_ref",
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Compute normalized central-difference Hessian-vector product `H_0 z` on confirmation bank (restores `student`!)."""  # noqa: E501
    if not (isinstance(delta_h, int | float) and math.isfinite(float(delta_h)) and float(delta_h) > 0.0):
        raise ValueError(f"delta_h must be finite positive, got {delta_h!r}")
    z_norm = state_norm_metric(z_candidate)
    if z_norm <= 1e-18:
        return {k: torch.zeros_like(v, dtype=torch.float64) for k, v in z_candidate.items()}
    orig = _snapshot_weights_cpu(student)
    try:
        inv_zn = 1.0 / z_norm
        load_weights_to_module_inplace(student, state_linear_comb(theta0, z_candidate, 1.0, +float(delta_h) * inv_zn))
        gp, _ = compute_full_bank_gradient(
            student,
            confirm_bank_0,
            confirm_ht_0,
            teacher_head_weight,
            mode=mode,
            stop_token_ids=stop_token_ids,
            chunk_size=chunk_size,
            vocab_precision=vocab_precision,
            device=device,
        )
        load_weights_to_module_inplace(student, state_linear_comb(theta0, z_candidate, 1.0, -float(delta_h) * inv_zn))
        gm, _ = compute_full_bank_gradient(
            student,
            confirm_bank_0,
            confirm_ht_0,
            teacher_head_weight,
            mode=mode,
            stop_token_ids=stop_token_ids,
            chunk_size=chunk_size,
            vocab_precision=vocab_precision,
            device=device,
        )
        return state_linear_comb(gp, gm, alpha=z_norm / (2.0 * float(delta_h)), beta=-z_norm / (2.0 * float(delta_h)))
    finally:
        load_weights_to_module_inplace(student, orig)


def score_residual_from_vectors(
    h0_z: Mapping[str, torch.Tensor],
    gamma0_v: Mapping[str, torch.Tensor],
    *,
    z_norm: float,
    d_diag: Mapping[str, torch.Tensor] | None = None,
    denom_min_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute Euclidean and dual-D residual norms from precomputed `H_0 z` and `Gamma_0 v` (zero redundant sweeps!)."""
    gv_e = state_norm_metric(gamma0_v)
    hz_e = state_norm_metric(h0_z)
    resid = state_linear_comb(h0_z, gamma0_v, 1.0, 1.0)
    res_e = state_norm_metric(resid)
    ok_e = gv_e > float(denom_min_tol)
    out: dict[str, Any] = {
        "z_norm_euclid": float(z_norm),
        "gamma0_v_norm_euclid": gv_e,
        "H0_z_norm_euclid": hz_e,
        "residual_norm_euclid": res_e,
        "relative_residual_euclid": float(res_e / gv_e) if ok_e else None,
        "denominator_status_euclid": "resolved" if ok_e else "unresolved_small_gamma0_v",
    }
    if d_diag is not None:
        validate_spd_diag(d_diag, resid)
        d_m = {k: d_diag[k].detach().cpu().double() for k in sorted(resid)}
        res_d, gv_d = state_norm_metric(resid, d_m), state_norm_metric(gamma0_v, d_m)
        ok_d = gv_d > float(denom_min_tol)
        out.update(
            {
                "residual_norm_D": res_d,
                "gamma0_v_norm_D": gv_d,
                "relative_residual_D": float(res_d / gv_d) if ok_d else None,
                "denominator_status_D": "resolved" if ok_d else "unresolved_small_gamma0_v",
            }
        )
    return out


def evaluate_native_response_residual(
    student: torch.nn.Module,
    theta0: Mapping[str, torch.Tensor],
    z_candidate: Mapping[str, torch.Tensor],
    gamma0_v: Mapping[str, torch.Tensor],
    confirm_bank_0: Sequence[Mapping[str, Any]],
    confirm_ht_0: Sequence[torch.Tensor],
    teacher_head_weight: torch.Tensor,
    *,
    delta_h: float = 0.05,
    mode: str = "rkl",
    d_diag: Mapping[str, torch.Tensor] | None = None,
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    chunk_size: int = 512,
    vocab_precision: str = "fp64_ref",
    denom_min_tol: float = 1e-12,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Independent-bank residual `R(z) = H_0 z + Gamma_0 v` (restores student state even on exceptions)."""
    z_norm = state_norm_metric(z_candidate)
    _ = state_norm_metric(gamma0_v)  # Fail closed on NaN gamma0_v before mutating weights
    h0_z = compute_h0_z_vector(
        student,
        theta0,
        z_candidate,
        confirm_bank_0,
        confirm_ht_0,
        teacher_head_weight,
        delta_h=delta_h,
        mode=mode,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        vocab_precision=vocab_precision,
        device=device,
    )
    return score_residual_from_vectors(h0_z, gamma0_v, z_norm=z_norm, d_diag=d_diag, denom_min_tol=denom_min_tol)
