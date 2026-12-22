# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 4B bank gradients, GPU-resident FP64 micro-updates, contraction C_K(z), H_0 z, and certificates.

Single source of truth for ``evaluate_finite_step_response_certificate`` and
``score_residual_from_vectors`` (accepting both ``torch.Tensor`` and ``numpy.ndarray`` mappings).
Pure-stdlib at top level (safe under ``python3 -S``).
"""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core.artifacts import atomic_write_hashed
from examples.mirroropd.research.studies.offline_fkl._constants import STOP_TOKEN_IDS

_GPU_MICRO_HEADROOM_BYTES = 32 * (1024**3)
_GPU_MICRO_HEADROOM_FP64_BYTES = 40 * (1024**3)

__all__ = [
    "calibrate_matched_step_size",
    "compute_bank_gradient",
    "compute_contraction_response_c_k",
    "compute_h0_z_vector",
    "compute_signed_cross_energy",
    "evaluate_finite_step_response_certificate",
    "load_paired_response",
    "run_micro_updates",
    "save_paired_response_atomic",
    "score_residual_from_vectors",
    "summarize_vector_response",
]


def _apply_torch_arithmetic(arithmetic: str) -> str:
    import torch

    mode = vllm_rollout.normalize_arithmetic(arithmetic)
    allow_tf32 = mode == "tf32"
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    return mode


def _as_torch_state(state: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    if all(isinstance(v, torch.Tensor) for v in state.values()):
        return dict(state)
    return {
        k: (v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float64)) for k, v in state.items()
    }


def _resolve_metric(metric: Any, d_diag: Mapping[str, Any] | None) -> Any:
    from examples.mirroropd.research.backends.params import Metric

    if metric is not None:
        return metric
    return Metric(_as_torch_state(d_diag) if d_diag is not None else None)


def compute_bank_gradient(
    student: Any,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    *,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    activation_checkpointing: bool | None = None,
    project_dir: Mapping[str, Any] | None = None,
    device: Any = None,
    return_on_device: bool = False,
) -> tuple[dict[str, Any], float] | tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Exact token-weighted full-parameter gradient via ``hf.hidden_singleton`` + ``vocab.chunked_rkl_backward``."""
    import torch

    from examples.mirroropd.research.backends import hf, vocab
    from verl.trainer.distillation.termination import TerminationActionMap

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_precision(precision)
    _apply_torch_arithmetic(arithmetic)
    if mode not in ("rkl", "fkl", "term_rkl"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'rkl', 'fkl', or 'term_rkl'")
    if not trajectories or len(trajectories) != len(teacher_hiddens):
        raise ValueError("Mismatched or empty trajectories vs teacher_hiddens")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    max_seq = 0
    total_tokens = 0
    for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
        pr, rs = vocab.validate_trajectory_tensors(
            tr["prompt_ids"],
            tr["response_ids"],
            ht_cpu,
            teacher_head_weight,
            vocab_size,
            allow_wider_teacher=True,
            check_finite=True,
            trajectory_id=tr.get("q"),
        )
        max_seq = max(max_seq, int(pr.numel()) + int(rs.numel()))
        total_tokens += int(rs.numel())

    use_ckpt = (
        bool(dev.type == "cuda" and max_seq > 2048)
        if activation_checkpointing is None
        else bool(activation_checkpointing)
    )
    if dev.type == "cuda" and max_seq > 2048 and not use_ckpt:
        raise RuntimeError(f"Long CUDA backward (seq={max_seq}) requires activation_checkpointing=True")

    actions = (
        TerminationActionMap.create(vocab_size, sorted({int(i) for i in stop_token_ids}), dev)
        if mode == "term_rkl"
        else None
    )

    prev_req_grad = {n: p.requires_grad for n, p in student.named_parameters()}
    student.requires_grad_(True)
    named_params = list(student.named_parameters())

    proj_dev: dict[str, Any] | None = None
    if project_dir is not None:
        expected_keys = {n for n, _ in named_params}
        if set(project_dir.keys()) != expected_keys:
            raise KeyError("project_dir keys must match student.named_parameters()")
        proj_dev = {n: project_dir[n].detach().to(device=dev, dtype=torch.float64) for n in expected_keys}

    acc_dtype = torch.float64 if (precision == "fp64_ref" or s_head.dtype == torch.float64) else torch.float32
    grad_acc = {n: torch.zeros(p.shape, dtype=acc_dtype, device=dev) for n, p in named_params}
    t_head_dev = teacher_head_weight.to(device=dev)
    inv_total = 1.0 / float(total_tokens)
    loss_sum = 0.0
    per_q_proj: list[dict[str, Any]] = []

    try:
        with hf.training_mode(student, activation_checkpointing=use_ckpt), torch.enable_grad():
            for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
                r_len = len(tr["response_ids"])
                student.zero_grad(set_to_none=True)
                hs = hf.hidden_singleton(student, tr, response_only=True)
                ht = ht_cpu.to(device=dev)

                denom = 1.0 if proj_dev is not None else float(total_tokens)
                loss_q = vocab.chunked_rkl_backward(
                    student,
                    hs,
                    ht,
                    t_head_dev,
                    chunk_size=chunk_size,
                    precision=precision,
                    denominator=denom,
                    mode=mode,
                    stop_ids=actions,
                    backward_hidden=True,
                )
                loss_sum += loss_q * (1.0 if proj_dev is not None else float(total_tokens))

                with torch.no_grad():
                    if proj_dev is not None:
                        dot_acc = torch.zeros((), dtype=torch.float64, device=dev)
                        for pname, param in named_params:
                            if param.grad is not None:
                                g_t = param.grad.detach()
                                dot_acc.add_((g_t.double() * proj_dev[pname]).sum())
                                grad_acc[pname].add_(g_t.to(dtype=acc_dtype), alpha=inv_total)
                                param.grad = None
                        dot_val = float(dot_acc.item())
                        if not math.isfinite(dot_val):
                            raise FloatingPointError(f"Non-finite projection <g_q, v> on q={tr.get('q')!r}")
                        per_q_proj.append(
                            {
                                "q": tr.get("q"),
                                "L_q": int(r_len),
                                "loss_sum": float(loss_q),
                                "dot_v": dot_val,
                            }
                        )
                    else:
                        for pname, param in named_params:
                            if param.grad is not None:
                                grad_acc[pname].add_(param.grad.detach().to(dtype=acc_dtype))
                                param.grad = None
                del hs, ht
    finally:
        student.zero_grad(set_to_none=True)
        for pname, param in student.named_parameters():
            param.requires_grad_(prev_req_grad[pname])

    loss_mean = float(loss_sum / float(total_tokens))
    if not math.isfinite(loss_mean):
        raise FloatingPointError(f"Non-finite bank loss in compute_bank_gradient ({mode})")

    # Single-sync finiteness check across all accumulated gradient tensors.
    ok_t = torch.ones((), dtype=torch.bool, device=dev)
    for v in grad_acc.values():
        ok_t.logical_and_(torch.isfinite(v).all())
    if not bool(ok_t.item()):
        raise FloatingPointError(f"Non-finite bank gradient produced in compute_bank_gradient ({mode})")

    out_grad = grad_acc if return_on_device else {k: v.detach().cpu().contiguous() for k, v in grad_acc.items()}
    if project_dir is not None:
        return out_grad, loss_mean, per_q_proj
    return out_grad, loss_mean


def calibrate_matched_step_size(
    ref_grad: Mapping[str, Any],
    target_step_norm: float,
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> float:
    """Calibrate step size ``eta`` so ``||D g||_2 == target_step_norm`` via ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    if not math.isfinite(float(target_step_norm)) or float(target_step_norm) <= 0.0:
        raise ValueError(f"target_step_norm must be finite positive, got {target_step_norm!r}")

    m = _resolve_metric(metric, d_diag)
    ref_t = _as_torch_state(ref_grad)
    if m.is_identity:
        dg_norm = m.norm(ref_t)
    else:
        assert m.d is not None
        d_sq = {k: (v * v) for k, v in m.d.items()}
        dg_norm = Metric(d_sq).norm(ref_t)
    if not math.isfinite(dg_norm) or dg_norm <= 1e-30:
        raise ValueError("Degenerate zero reference gradient during step-size calibration")
    return float(target_step_norm) / float(dg_norm)


def summarize_vector_response(
    z: Mapping[str, Any],
    v: Mapping[str, Any],
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Summarize primal vector response ``z`` along ``v`` via single-pass ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    zt, vt = _as_torch_state(z), _as_torch_state(v)
    euclid = Metric(None)
    v_n2 = euclid.dot(vt, vt)
    if v_n2 <= 1e-30:
        raise ValueError("Reference direction v has zero norm")
    v_n = math.sqrt(v_n2)
    z_n2 = euclid.dot(zt, zt)
    z_n = math.sqrt(z_n2)
    par = euclid.dot(zt, vt) / v_n2
    p2 = z_n2 - par * par * v_n2
    if p2 < -1e-10 * max(1.0, z_n2):
        raise ArithmeticError(f"Large negative transverse norm^2: {p2}")
    out = {
        "parallel_a_v_euclid": float(par),
        "norm_ratio_b_v_euclid": float(z_n / v_n),
        "transverse_ratio_euclid": float(math.sqrt(max(0.0, p2)) / v_n),
        "cos_z_v_euclid": float((par * v_n) / z_n) if z_n > 1e-18 else 0.0,
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            vd2 = m.dot(vt, vt, inverse=True)
            zd2 = m.dot(zt, zt, inverse=True)
            vdn, zdn = math.sqrt(vd2), math.sqrt(zd2)
            pd = m.dot(zt, vt, inverse=True) / vd2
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
    z_rep1: Mapping[str, Any],
    z_rep2: Mapping[str, Any],
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Signed cross-energy between two independent response vectors via ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    z1, z2 = _as_torch_state(z_rep1), _as_torch_state(z_rep2)
    euclid = Metric(None)
    out = {
        "cross_energy_euclid": float(euclid.dot(z1, z2)),
        "norm2_rep1_euclid": float(euclid.dot(z1, z1)),
        "norm2_rep2_euclid": float(euclid.dot(z2, z2)),
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            out["cross_energy_Dinv"] = float(m.dot(z1, z2, inverse=True))
    return out


def evaluate_finite_step_response_certificate(
    *,
    z_candidate: Mapping[str, Any],
    w_k_source: Mapping[str, Any],
    c_k_of_z: Mapping[str, Any] | None,
    v_dir: Mapping[str, Any],
    r_v_scalar: float | None = None,
    c_k_of_v: Mapping[str, Any] | None = None,
    m_k_combined: Mapping[str, Any] | None = None,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    fit_ratio_ci: Mapping[str, Any] | None = None,
    confirm_ratio_ci: Mapping[str, Any] | None = None,
    cross_energy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single source of truth for Corollary 6.1 finite-step certificate (torch or NumPy mappings)."""
    from examples.mirroropd.research.backends.params import Metric

    z_t = _as_torch_state(z_candidate)
    w_t = _as_torch_state(w_k_source)
    v_t = _as_torch_state(v_dir)
    cz_t = _as_torch_state(c_k_of_z) if c_k_of_z is not None else None
    cv_t = _as_torch_state(c_k_of_v) if c_k_of_v is not None else None
    mk_t = _as_torch_state(m_k_combined) if m_k_combined is not None else None

    euclid = Metric(None)
    m = _resolve_metric(metric, d_diag) if (metric is not None or d_diag is not None) else euclid
    has_d = not m.is_identity

    if fit_ratio_ci is not None:
        fit_r_val = (
            fit_ratio_ci.get("r_v", {}).get("estimate") if isinstance(fit_ratio_ci.get("r_v"), Mapping) else None
        )
        fit_zero_sep = bool(
            fit_ratio_ci.get("resolved")
            and fit_ratio_ci.get("zero_separated")
            and (fit_r_val is None or math.isfinite(float(fit_r_val)))
        )
    else:
        fit_zero_sep = bool(r_v_scalar is None or math.isfinite(float(r_v_scalar)))

    confirm_zero_sep: bool | None = None
    if confirm_ratio_ci is not None:
        confirm_zero_sep = bool(confirm_ratio_ci.get("resolved") and confirm_ratio_ci.get("zero_separated"))

    w_norm_e = euclid.norm(w_t)
    out: dict[str, Any] = {
        "w_k_norm_euclid": w_norm_e,
        "z_summary": summarize_vector_response(z_t, v_t, metric=m if has_d else None),
        "w_k_summary": summarize_vector_response(w_t, v_t, metric=m if has_d else None),
        "eligible_for_certificate": fit_zero_sep,
        "fit_zero_separated": fit_zero_sep,
    }
    if confirm_zero_sep is not None:
        out["confirm_zero_separated"] = confirm_zero_sep

    if cz_t is not None:
        wc_sum = euclid.axpby(1.0, w_t, 1.0, cz_t)
        ek_e = euclid.diff_norm(z_t, wc_sum)
        out["finite_step_status"] = "evaluated"
        out["finite_step_residual_euclid"] = ek_e
        out["finite_step_relative_to_W_euclid"] = (ek_e / w_norm_e) if w_norm_e > 1e-18 else None
        if has_d:
            ek_d = m.diff_norm(z_t, wc_sum, inverse=True)
            wd = m.norm(w_t, inverse=True)
            out["finite_step_residual_Dinv"] = ek_d
            out["finite_step_relative_to_W_Dinv"] = (ek_d / wd) if wd > 1e-18 else None
    else:
        out["finite_step_status"] = "unavailable_requires_C_K_of_z"

    if mk_t is not None and cv_t is not None:
        cw_sum = euclid.axpby(1.0, cv_t, 1.0, w_t)
        mn = euclid.norm(mk_t)
        an = euclid.diff_norm(mk_t, cw_sum)
        out["additivity_error_euclid"] = an
        out["additivity_relative_euclid"] = (an / mn) if mn > 1e-18 else None

    if not fit_zero_sep:
        out["scalar_certificate_status"] = "ineligible_fit_not_zero_separated"
    elif r_v_scalar is not None and math.isfinite(float(r_v_scalar)) and cv_t is not None:
        r_f = float(r_v_scalar)
        w_pred = euclid.axpby(r_f, v_t, -r_f, cv_t)
        ge = euclid.diff_norm(w_t, w_pred)
        out["scalar_certificate_status"] = "evaluated"
        out["scalar_finite_step_gap_euclid"] = ge
        out["scalar_finite_step_rel_gap_euclid"] = (ge / w_norm_e) if w_norm_e > 1e-18 else None
        if has_d:
            gd = m.diff_norm(w_t, w_pred, inverse=True)
            wd = m.norm(w_t, inverse=True)
            out["scalar_finite_step_gap_Dinv"] = gd
            out["scalar_finite_step_rel_gap_Dinv"] = (gd / wd) if wd > 1e-18 else None

    if cross_energy is not None:
        ce_dict = dict(cross_energy)
        out["cross_energy"] = ce_dict
        if "cross_energy_euclid" in ce_dict and ce_dict["cross_energy_euclid"] is not None:
            out["cross_energy_positive"] = bool(float(ce_dict["cross_energy_euclid"]) > 0.0)

    if not fit_zero_sep:
        out["confirmation_status"] = "ineligible_fit_not_zero_separated"
        out["confirmation_passed"] = False
    elif cz_t is None:
        out["confirmation_status"] = "unavailable_requires_C_K_of_z"
        out["confirmation_passed"] = False
    elif confirm_zero_sep is False:
        out["confirmation_status"] = "unresolved_confirm_not_zero_separated"
        out["confirmation_passed"] = False
    elif out.get("cross_energy_positive") is False:
        out["confirmation_status"] = "failed_nonpositive_cross_energy"
        out["confirmation_passed"] = False
    elif out.get("finite_step_relative_to_W_euclid") is None or not math.isfinite(
        float(out["finite_step_relative_to_W_euclid"])
    ):
        out["confirmation_status"] = "unresolved_invalid_residual"
        out["confirmation_passed"] = False
    else:
        # Never rubber-stamp residual magnitudes as "confirmed" without an empirical noise floor;
        # callers must inspect finite_step_relative_to_W_* and scalar_finite_step_rel_gap_*.
        out["confirmation_status"] = "evaluated"
        out["confirmation_passed"] = None

    return out


def _try_stage_micro_state_on_gpu(
    init_state: Mapping[str, Any],
    g0_state: Mapping[str, Any] | None,
    d_state: Mapping[str, Any] | None,
    keys: Sequence[str],
    dev: Any,
    *,
    precision: str = "fp32_fast",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None] | None:
    """Keep FP64 master weights, disp_f64, and optional g0/D on GPU when VRAM headroom permits."""
    import torch

    if dev.type != "cuda":
        return None
    f64_bytes = sum(init_state[k].numel() * 8 for k in keys)
    g0_bytes = sum(g0_state[k].numel() * g0_state[k].element_size() for k in keys) if g0_state is not None else 0
    d_bytes = sum(d_state[k].numel() * d_state[k].element_size() for k in keys) if d_state is not None else 0
    headroom = _GPU_MICRO_HEADROOM_FP64_BYTES if precision == "fp64_ref" else _GPU_MICRO_HEADROOM_BYTES
    needed = 2 * f64_bytes + g0_bytes + d_bytes
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if free_bytes < needed + headroom:
        return None
    try:
        init_dev = {k: init_state[k].detach().to(device=dev, dtype=torch.float64).clone() for k in keys}
        disp_dev = {k: torch.zeros_like(init_dev[k]) for k in keys}
        g0_dev = {k: g0_state[k].detach().to(device=dev) for k in keys} if g0_state is not None else None
        d_dev = {k: d_state[k].detach().to(device=dev) for k in keys} if d_state is not None else None
        return init_dev, disp_dev, g0_dev, d_dev
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def run_micro_updates(
    student: Any,
    init_state: Mapping[str, Any],
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    *,
    steps: Sequence[int] = (1, 4, 16),
    eta: float,
    mode: str = "rkl",
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    center_grad_g0: Mapping[str, Any] | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, float]]]:
    """Run FP64-master frozen-bank micro-updates returning CPU FP64 displacements ``y_K - y_0``.

    Keeps FP64 master weights and ``disp_f64`` resident on GPU when CUDA memory headroom permits
    (eliminating 220 GiB PCIe round-trips per 16-step branch), falling back transparently to CPU.
    ALWAYS restores ``student``'s incoming weights inside ``finally``.
    """
    import torch

    from examples.mirroropd.research.backends import params, vocab

    if not math.isfinite(float(eta)) or float(eta) <= 0.0:
        raise ValueError(f"eta must be finite positive, got {eta!r}")
    sorted_steps = sorted({vocab.validate_positive_int(int(k), "step") for k in steps})
    if not sorted_steps:
        raise ValueError("steps must be non-empty")

    m = _resolve_metric(metric, d_diag)
    if not m.is_identity:
        m._validate_states(init_state)
    if center_grad_g0 is not None:
        params.Metric(None)._validate_states(init_state, center_grad_g0)

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    orig_state = params.snapshot_weights_cpu(student)
    keys = sorted(init_state.keys())
    d_f64 = m.d if not m.is_identity else None

    gpu_pack = _try_stage_micro_state_on_gpu(init_state, center_grad_g0, d_f64, keys, dev, precision=precision)
    on_gpu = gpu_pack is not None
    if gpu_pack is not None:
        init_work, disp_work, g0_work, d_work = gpu_pack
    else:
        init_work = {k: init_state[k].detach().cpu().double().clone() for k in keys}
        disp_work = {k: torch.zeros_like(init_work[k]) for k in keys}
        g0_work = {k: center_grad_g0[k].detach().cpu().double() for k in keys} if center_grad_g0 is not None else None
        d_work = d_f64

    step_set = set(sorted_steps)
    displacements: dict[int, dict[str, Any]] = {}
    trace: list[dict[str, float]] = []
    neg_eta = -float(eta)

    try:
        for step_i in range(1, sorted_steps[-1] + 1):
            # Always use apply_linear_weights_inplace: zero PCIe round-trip when on GPU AND preserves all invariants.
            params.apply_linear_weights_inplace(student, init_work, disp_work, 1.0)

            grad_fn = getattr(
                sys.modules.get("examples.mirroropd.research.studies.offline_fkl.scoring"),
                "compute_bank_gradient",
                compute_bank_gradient,
            )
            grad_kw: dict[str, Any] = {
                "mode": mode,
                "stop_token_ids": stop_token_ids,
                "chunk_size": chunk_size,
                "precision": precision,
                "arithmetic": arithmetic,
                "device": dev,
            }
            if on_gpu:
                grad_kw["return_on_device"] = True
            try:
                g_j, loss_j = grad_fn(student, trajectories, teacher_hiddens, teacher_head_weight, **grad_kw)
            except torch.cuda.OutOfMemoryError:
                if not (on_gpu and step_i == 1):
                    raise
                init_work = {k: v.detach().cpu() for k, v in init_work.items()}
                disp_work = {k: v.detach().cpu() for k, v in disp_work.items()}
                g0_work = {k: v.detach().cpu().double() for k, v in g0_work.items()} if g0_work is not None else None
                d_work = d_f64
                on_gpu = False
                torch.cuda.empty_cache()
                grad_kw.pop("return_on_device", None)
                g_j, loss_j = grad_fn(student, trajectories, teacher_hiddens, teacher_head_weight, **grad_kw)

            with torch.no_grad():
                if on_gpu:
                    eff_n2_t = torch.zeros((), dtype=torch.float64, device=dev)
                    step_n2_t = torch.zeros((), dtype=torch.float64, device=dev)
                    for k in keys:
                        g_eff = g_j[k].double()
                        if g0_work is not None:
                            g_eff = g_eff - g0_work[k].double()
                        eff_n2_t.add_((g_eff * g_eff).sum())
                        dk = neg_eta * (d_work[k].double() * g_eff if d_work is not None else g_eff)
                        disp_work[k].add_(dk)
                        step_n2_t.add_((dk * dk).sum())
                    eff_n2, step_n2 = torch.stack((eff_n2_t, step_n2_t)).cpu().tolist()
                else:
                    eff_n2 = 0.0
                    step_n2 = 0.0
                    for k in keys:
                        g_eff = g_j[k].double() - g0_work[k] if g0_work is not None else g_j[k].double()
                        eff_n2 += float((g_eff * g_eff).sum().item())
                        dk = neg_eta * (d_work[k] * g_eff if d_work is not None else g_eff)
                        disp_work[k].add_(dk)
                        step_n2 += float((dk * dk).sum().item())
            del g_j

            trace.append(
                {
                    "step": step_i,
                    "loss": float(loss_j),
                    "eff_grad_norm": math.sqrt(eff_n2),
                    "step_l2_norm": math.sqrt(step_n2),
                }
            )
            if step_i in step_set:
                displacements[step_i] = {k: v.detach().cpu().clone() for k, v in disp_work.items()}
    finally:
        if on_gpu:
            del init_work, disp_work, g0_work, d_work
        params.apply_linear_weights_inplace(student, orig_state, None, 0.0)

    return displacements, trace


def compute_contraction_response_c_k(
    student: Any,
    theta0: Mapping[str, Any],
    z_candidate: Mapping[str, Any],
    bank_0: Sequence[Mapping[str, Any]],
    ht_0: Sequence[Any],
    teacher_head_weight: Any,
    *,
    steps: Sequence[int] = (1, 4, 16),
    eta: float,
    eps: float,
    mode: str = "rkl",
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    center_grad_g0: Mapping[str, Any] | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
) -> dict[int, dict[str, Any]]:
    """Linearized K-step contraction ``C_K(z) = z + ||z|| * (Delta_K(+eps*z_hat) - Delta_K(-eps*z_hat)) / (2*eps)``."""
    import torch

    from examples.mirroropd.research.backends import params, vocab

    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite positive, got {eps!r}")
    sorted_steps = sorted({vocab.validate_positive_int(int(k), "step") for k in steps})
    if not sorted_steps:
        raise ValueError("steps must be non-empty")

    euclid = params.Metric(None)
    z_norm = euclid.norm(z_candidate)
    if z_norm <= 1e-18:
        return {
            int(ks): {k: torch.zeros_like(v, dtype=torch.float64) for k, v in z_candidate.items()}
            for ks in sorted_steps
        }

    inv_zn = 1.0 / z_norm
    init_plus = euclid.axpby(1.0, theta0, +float(eps) * inv_zn, z_candidate)
    init_minus = euclid.axpby(1.0, theta0, -float(eps) * inv_zn, z_candidate)
    common_kw = dict(
        steps=sorted_steps,
        eta=eta,
        mode=mode,
        metric=metric,
        d_diag=d_diag,
        center_grad_g0=center_grad_g0,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        precision=precision,
        arithmetic=arithmetic,
        device=device,
    )
    disp_p, _ = run_micro_updates(student, init_plus, bank_0, ht_0, teacher_head_weight, **common_kw)
    disp_m, _ = run_micro_updates(student, init_minus, bank_0, ht_0, teacher_head_weight, **common_kw)

    return {
        int(ks): euclid.axpby(
            1.0,
            z_candidate,
            z_norm,
            euclid.central_diff(disp_p[ks], disp_m[ks], float(eps), out_dtype=torch.float64),
            out_dtype=torch.float64,
        )
        for ks in sorted_steps
    }


def compute_h0_z_vector(
    student: Any,
    theta0: Mapping[str, Any],
    z_candidate: Mapping[str, Any],
    confirm_bank_0: Sequence[Mapping[str, Any]],
    confirm_ht_0: Sequence[Any],
    teacher_head_weight: Any,
    *,
    delta_h: float = 0.05,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    project_dir: Mapping[str, Any] | None = None,
    device: Any = None,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Normalized central-difference ``H_0 z`` (always restores ``student`` in ``finally``)."""
    import torch

    from examples.mirroropd.research.backends import params

    if not math.isfinite(float(delta_h)) or float(delta_h) <= 0.0:
        raise ValueError(f"delta_h must be finite positive, got {delta_h!r}")
    euclid = params.Metric(None)
    z_norm = euclid.norm(z_candidate)
    if z_norm <= 1e-18:
        zeros = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in z_candidate.items()}
        if project_dir is not None:
            zero_q = [0.0] * len(confirm_bank_0)
            l0_q = [float(len(tr["response_ids"])) for tr in confirm_bank_0]
            return zeros, {"gp_h": zero_q, "gm_h": zero_q, "l0": l0_q, "delta_h": float(delta_h)}
        return zeros

    orig = params.snapshot_weights_cpu(student)
    inv_zn = 1.0 / z_norm
    grad_kw = dict(
        mode=mode,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        precision=precision,
        arithmetic=arithmetic,
        project_dir=project_dir,
        device=device,
    )
    try:
        params.apply_linear_weights_inplace(student, theta0, z_candidate, +float(delta_h) * inv_zn)
        res_p = compute_bank_gradient(student, confirm_bank_0, confirm_ht_0, teacher_head_weight, **grad_kw)
        params.apply_linear_weights_inplace(student, theta0, z_candidate, -float(delta_h) * inv_zn)
        res_m = compute_bank_gradient(student, confirm_bank_0, confirm_ht_0, teacher_head_weight, **grad_kw)
    finally:
        params.apply_linear_weights_inplace(student, orig, None, 0.0)

    scale = z_norm / (2.0 * float(delta_h))
    h0_z = euclid.axpby(scale, res_p[0], -scale, res_m[0])
    if project_dir is not None:
        proj_p, proj_m = res_p[2], res_m[2]  # type: ignore[index]
        return h0_z, {
            "gp_h": [float(x["dot_v"]) * z_norm for x in proj_p],
            "gm_h": [float(x["dot_v"]) * z_norm for x in proj_m],
            "l0": [float(x["L_q"]) for x in proj_p],
            "delta_h": float(delta_h),
        }
    return h0_z


def score_residual_from_vectors(
    h0_z: Mapping[str, Any],
    gamma0_v: Mapping[str, Any],
    *,
    z_norm: float,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    denom_min_tol: float = 1e-12,
) -> dict[str, Any]:
    """Single source of truth for Euclidean and dual-``D`` residual norms of ``R(z) = H_0 z + Gamma_0 v``."""
    from examples.mirroropd.research.backends.params import Metric

    hz_t, gv_t = _as_torch_state(h0_z), _as_torch_state(gamma0_v)
    euclid = Metric(None)
    gv_e = euclid.norm(gv_t)
    hz_e = euclid.norm(hz_t)
    resid = euclid.axpby(1.0, hz_t, 1.0, gv_t)
    res_e = euclid.norm(resid)
    ok_e = gv_e > float(denom_min_tol)
    out: dict[str, Any] = {
        "z_norm_euclid": float(z_norm),
        "gamma0_v_norm_euclid": gv_e,
        "H0_z_norm_euclid": hz_e,
        "residual_norm_euclid": res_e,
        "relative_residual_euclid": float(res_e / gv_e) if ok_e else None,
        "denominator_status_euclid": "resolved" if ok_e else "unresolved_small_gamma0_v",
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            res_d = m.norm(resid, inverse=False)
            gv_d = m.norm(gv_t, inverse=False)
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


def save_paired_response_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> dict[str, str]:
    """Atomically store paired FP64 Stage 4B response vectors with streaming SHA-256."""
    import torch

    def _write(writer: Any) -> None:
        torch.save(dict(payload), writer, pickle_protocol=pickle.HIGHEST_PROTOCOL)

    target, digest = atomic_write_hashed(path, _write)
    return {"path": str(target), "filename": target.name, "sha256": digest}


def load_paired_response(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str | None = None,
    expected_artifact_id: str | None = None,
) -> dict[str, Any]:
    """Load paired FP64 Stage 4B response payload via streaming SHA-256 + seekable file handle."""
    import torch

    source = Path(path)
    with source.open("rb") as fh:
        if expected_sha256 is not None:
            digest = hashlib.sha256()
            while chunk := fh.read(4 * 1024 * 1024):
                digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"Streaming digest mismatch for {source}: expected {expected_sha256}, got {actual}")
            fh.seek(0)
        loaded = torch.load(fh, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict payload in paired response file {source}")
    if expected_artifact_id is not None and loaded.get("artifact_id") != expected_artifact_id:
        raise ValueError(
            f"Paired response artifact_id mismatch for {source}: "
            f"expected {expected_artifact_id!r}, got {loaded.get('artifact_id')!r}"
        )
    return loaded
