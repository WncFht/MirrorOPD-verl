# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-outer optimizer replay & preconditioned coherence/projection probe.

Clean standalone replacement for ``single_outer_coherence_probe``:
  - Recovers real FSDP2 AdamW first and second moments (``exp_avg``, ``exp_avg_sq``)
    via ``backends.params.load_fsdp_optimizer_moments`` without conflating optimizer
    state with the narrow immutable SPD ``backends.params.Metric``.
  - Replays single-outer AdamW, Muon (delegating to mainline
    ``verl.utils.fsdp_optimizers.MuonAdamW``), or SGD updates under configurable
    causal prefix-weighting branches (TIM on/off).
  - Measures raw vs preconditioned gradient coherence, directional alignment,
    step projections (``Metric.reduce_projection``), and per-parameter-group
    decompositions via ``params.classify_param_group`` and ``params.Metric``.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd.research.backends import hf, params, vocab
from examples.mirroropd.research.core import io, statistics
from examples.mirroropd.research.studies.coherence_plateau.coherence import (
    Trajectory,
    _coherence_from_gram,
    _coherence_report_from_group_grams,
    _param_group_label,
    compute_coherence_from_gradients,
    compute_group_gram_matrices_blas,
    compute_mean_gradient,
    compute_per_question_gradients,
    extract_teacher_hiddens,
    load_model_for_probe,
    load_trajectories,
)

if TYPE_CHECKING:
    import torch

REPLAY_BRANCHES: tuple[str, ...] = (
    "unweighted_keep_m",
    "unweighted_reset_m",
    "gspo_tim_on",
    "power25_tim_on",
    "rational3_tim_on",
    "rational3_tim_off",
)
SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon", "sgd")

__all__ = [
    "REPLAY_BRANCHES",
    "SUPPORTED_OPTIMIZERS",
    "build_adam_preconditioner_metric",
    "build_parser",
    "compare_optimizer_steps",
    "compute_adamw_step_direction",
    "compute_muon_step_direction",
    "compute_prefix_weights",
    "compute_replay_alignment_and_coherence",
    "compute_sgd_step_direction",
    "load_optimizer_moments",
    "main",
    "replay_single_outer",
]


# ---------------------------------------------------------------------------
# Optimizer Moments & Preconditioner Separation
# ---------------------------------------------------------------------------


def load_optimizer_moments(
    optim_dir: str | Path,
    *,
    reference_param_names: Sequence[str] | None = None,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> params.OptimizerMoments:
    """Recover verified FSDP2 ``exp_avg`` and ``exp_avg_sq`` via ``params.load_fsdp_optimizer_moments``."""
    return params.load_fsdp_optimizer_moments(
        optim_dir,
        reference_param_names=reference_param_names,
        config=config,
        tie_word_embeddings=tie_word_embeddings,
    )


def build_adam_preconditioner_metric(
    moments: params.OptimizerMoments,
    *,
    eps_override: float | None = None,
    device: str | torch.device | None = None,
) -> tuple[params.Metric, dict[str, torch.Tensor], dict[str, Any]]:
    """Construct immutable SPD ``Metric(d_diag)`` from ``OptimizerMoments`` while keeping ``m_hat`` separate.

    ``d_diag[k] = 1 / (sqrt(v_hat[k]) + eps)`` is strictly positive and finite;
    ``m_hat[k] = exp_avg[k] / (1 - beta1**step)`` stays cleanly outside ``Metric``.
    """
    import torch

    if eps_override is not None and (not math.isfinite(float(eps_override)) or float(eps_override) <= 0.0):
        raise ValueError(f"eps_override must be finite and positive, got {eps_override!r}")

    d_diag: dict[str, torch.Tensor] = {}
    m_hat: dict[str, torch.Tensor] = {}
    for key in sorted(moments.exp_avg_sq.keys()):
        hp = moments.hparams[key]
        step = max(1, int(moments.steps[key]))
        beta1 = float(hp["beta1"])
        beta2 = float(hp["beta2"])
        eps = float(hp["eps"]) if eps_override is None else float(eps_override)
        bc1 = max(1.0 - (beta1**step), 1e-12)
        bc2 = max(1.0 - (beta2**step), 1e-12)

        v64 = moments.exp_avg_sq[key].detach().cpu().to(torch.float64)
        p64 = 1.0 / (torch.sqrt(v64 / bc2) + eps)
        d_diag[key] = p64.to(torch.float32).contiguous()

        m64 = moments.exp_avg[key].detach().cpu().to(torch.float64)
        m_hat[key] = (m64 / bc1).to(torch.float32).contiguous()

    metric = params.Metric(d_diag, device=device)
    summary = {
        "n_params": len(d_diag),
        "adam_step": max(moments.steps.values()) if moments.steps else 0,
        "eps_override": eps_override,
    }
    return metric, m_hat, summary


def compute_adamw_step_direction(
    grad: Mapping[str, torch.Tensor],
    moments: params.OptimizerMoments | None = None,
    *,
    weights: Mapping[str, torch.Tensor] | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float | None = None,
    reset_momentum: bool = False,
) -> tuple[dict[str, torch.Tensor], params.Metric, params.OptimizerMoments]:
    """Compute exact single-step AdamW preconditioned update direction ``u_adamw`` and updated moments.

    Returns ``(step_dir, step_metric, next_moments)`` where ``theta_next = theta - lr * step_dir``
    and ``step_metric = Metric(1 / (sqrt(v_hat_next) + eps))``.
    Pass ``weight_decay=None`` to inherit each parameter's recovered hyperparameter when
    ``moments`` is supplied, or pass an explicit float (including ``0.0``) to override it.
    """
    import torch

    keys = sorted(grad.keys())
    step_dir: dict[str, torch.Tensor] = {}
    next_m: dict[str, torch.Tensor] = {}
    next_v: dict[str, torch.Tensor] = {}
    next_steps: dict[str, int] = {}
    next_hparams: dict[str, dict[str, float]] = {}
    d_diag: dict[str, torch.Tensor] = {}

    for key in keys:
        g64 = grad[key].detach().cpu().to(torch.float64)
        if moments is not None and key in moments.exp_avg_sq:
            hp = dict(moments.hparams[key])
            b1 = float(hp.get("beta1", betas[0]))
            b2 = float(hp.get("beta2", betas[1]))
            ep = float(hp.get("eps", eps))
            wd = float(hp.get("weight_decay", 0.0)) if weight_decay is None else float(weight_decay)
            prev_step = int(moments.steps[key])
            m_prev = torch.zeros_like(g64) if reset_momentum else moments.exp_avg[key].detach().cpu().to(torch.float64)
            v_prev = moments.exp_avg_sq[key].detach().cpu().to(torch.float64)
        else:
            b1 = float(betas[0])
            b2 = float(betas[1])
            ep = float(eps)
            wd = 0.0 if weight_decay is None else float(weight_decay)
            hp = {"lr": 1.0, "beta1": b1, "beta2": b2, "eps": ep, "weight_decay": wd}
            prev_step = 0
            m_prev = torch.zeros_like(g64)
            v_prev = torch.zeros_like(g64)

        t_next = prev_step + 1
        m_cur = b1 * m_prev + (1.0 - b1) * g64
        v_cur = b2 * v_prev + (1.0 - b2) * (g64 * g64)
        bc1 = max(1.0 - (b1**t_next), 1e-12)
        bc2 = max(1.0 - (b2**t_next), 1e-12)
        m_hat = m_cur / bc1
        denom = torch.sqrt(v_cur / bc2) + ep
        u = m_hat / denom
        if wd != 0.0 and weights is not None and key in weights:
            u = u + wd * weights[key].detach().cpu().to(torch.float64)

        step_dir[key] = u.to(torch.float32).contiguous()
        next_m[key] = m_cur.to(torch.float32).contiguous()
        next_v[key] = v_cur.to(torch.float32).contiguous()
        next_steps[key] = t_next
        next_hparams[key] = hp
        d_diag[key] = (1.0 / denom).to(torch.float32).contiguous()

    next_moments = params.OptimizerMoments(
        exp_avg=next_m,
        exp_avg_sq=next_v,
        steps=next_steps,
        hparams=next_hparams,
        meta={"source": "adamw_single_step_replay", "n_params": len(keys)},
    )
    return step_dir, params.Metric(d_diag), next_moments


def compute_sgd_step_direction(
    grad: Mapping[str, torch.Tensor],
    *,
    weights: Mapping[str, torch.Tensor] | None = None,
    momentum_buffer: Mapping[str, torch.Tensor] | None = None,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute raw SGD (optionally with momentum & weight decay) update direction."""
    import torch

    step_dir: dict[str, torch.Tensor] = {}
    next_buf: dict[str, torch.Tensor] = {}
    mom = float(momentum)
    wd = float(weight_decay)
    for key in sorted(grad.keys()):
        g64 = grad[key].detach().cpu().to(torch.float64)
        if wd != 0.0 and weights is not None and key in weights:
            g64 = g64 + wd * weights[key].detach().cpu().to(torch.float64)
        if mom != 0.0 and momentum_buffer is not None and key in momentum_buffer:
            buf = mom * momentum_buffer[key].detach().cpu().to(torch.float64) + g64
        else:
            buf = g64
        next_buf[key] = buf.to(torch.float32).contiguous()
        step_dir[key] = buf.to(torch.float32).contiguous()
    return step_dir, next_buf


def compute_muon_step_direction(
    grad: Mapping[str, torch.Tensor],
    *,
    weights: Mapping[str, torch.Tensor] | None = None,
    moments: params.OptimizerMoments | None = None,
    lr: float = 1e-3,
    aux_lr: float | None = None,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    ns_steps: int = 5,
    reset_momentum: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute single-step Muon+AdamW update direction delegating directly to mainline ``MuonAdamW``."""
    import torch

    from verl.utils.fsdp_optimizers import MuonAdamW

    eff_lr = float(lr)
    if not math.isfinite(eff_lr) or eff_lr <= 0.0:
        raise ValueError(f"lr must be finite and positive, got {lr!r}")
    aux_ratio = (float(aux_lr) / eff_lr) if aux_lr is not None else 1.0
    wd = float(weight_decay)

    keys = sorted(grad.keys())
    clone_params: dict[str, torch.nn.Parameter] = {}
    muon_list: list[torch.nn.Parameter] = []
    aux_list: list[torch.nn.Parameter] = []
    for key in keys:
        p = torch.nn.Parameter(torch.zeros_like(grad[key], device="cpu", dtype=torch.float32))
        p.grad = grad[key].detach().cpu().to(torch.float32).clone()
        clone_params[key] = p
        mod, _ = params.classify_param_group(key)
        if p.ndim == 2 and mod != "emb":
            muon_list.append(p)
        else:
            aux_list.append(p)

    groups: list[dict[str, Any]] = []
    if muon_list:
        groups.append({"params": muon_list, "use_muon": True})
    if aux_list:
        groups.append({"params": aux_list, "use_muon": False})

    # Step from zero with lr=1.0 and weight_decay=0.0 to avoid FP32 catastrophic cancellation at small lr.
    opt = MuonAdamW(
        groups,
        lr=1.0,
        aux_lr=aux_ratio,
        momentum=float(momentum),
        weight_decay=0.0,
        betas=betas,
        eps=float(eps),
        ns_steps=int(ns_steps),
    )

    muon_set = {id(p) for p in muon_list}
    aux_set = {id(p) for p in aux_list}
    if moments is not None:
        for key, p in clone_params.items():
            if id(p) in aux_set and key in moments.exp_avg_sq:
                m_init = (
                    torch.zeros_like(p)
                    if reset_momentum
                    else moments.exp_avg[key].detach().cpu().to(torch.float32).clone()
                )
                opt.state[p] = {
                    "step": torch.tensor(float(moments.steps[key])),
                    "exp_avg": m_init,
                    "exp_avg_sq": moments.exp_avg_sq[key].detach().cpu().to(torch.float32).clone(),
                }
            elif id(p) in muon_set and key in moments.exp_avg:
                m_init = (
                    torch.zeros_like(p)
                    if reset_momentum
                    else moments.exp_avg[key].detach().cpu().to(torch.float32).clone()
                )
                opt.state[p] = {"momentum_buffer": m_init}

    opt.step()
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        direction = -clone_params[key].detach()
        if wd != 0.0 and weights is not None and key in weights:
            scale = wd if id(clone_params[key]) in muon_set else (aux_ratio * wd)
            direction = direction + scale * weights[key].detach().cpu().to(torch.float32)
        out[key] = direction.contiguous()
    return out


# ---------------------------------------------------------------------------
# Preconditioned vs Raw Coherence, Alignment & Parameter-Group Projections
# ---------------------------------------------------------------------------


def _cosine_metric(
    metric: params.Metric,
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    *,
    inverse: bool = False,
) -> float:
    na = metric.norm(a, inverse=inverse)
    nb = metric.norm(b, inverse=inverse)
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(metric.dot(a, b, inverse=inverse) / (na * nb))


def compute_replay_alignment_and_coherence(
    per_q_grads: Sequence[Mapping[str, torch.Tensor]],
    *,
    preconditioner_metric: params.Metric | None = None,
    step_direction: Mapping[str, torch.Tensor] | None = None,
    momentum: Mapping[str, torch.Tensor] | None = None,
    heldout_grad: Mapping[str, torch.Tensor] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure raw vs preconditioned coherence, directional alignment, step projections, and group breakdown."""
    import torch

    n_q = len(per_q_grads)
    if n_q < 2:
        raise ValueError(f"Replay coherence requires at least 2 per-question gradients, got {n_q}")

    id_metric = params.Metric()
    keys = tuple(sorted(per_q_grads[0].keys()))
    mean_grad = {k: sum(g[k].detach().cpu().to(torch.float64) for g in per_q_grads) / float(n_q) for k in keys}

    has_precond = preconditioner_metric is not None and not preconditioner_metric.is_identity
    precond_m = id_metric

    # Step-space metric D^2 measures coherence of per-question preconditioned updates D * g_i
    step_space_m: params.Metric | None = None
    precond_mean_grad: dict[str, torch.Tensor] | None = None
    if has_precond:
        assert preconditioner_metric is not None and preconditioner_metric.d is not None
        d_cpu64 = {k: preconditioner_metric.d[k].detach().cpu().to(torch.float64) for k in keys}
        d2: dict[str, torch.Tensor] = {}
        for k in keys:
            sq64 = d_cpu64[k] * d_cpu64[k]
            if not bool(torch.isfinite(sq64).all().item()) or bool((sq64 <= 0.0).any().item()):
                raise ValueError(f"Squared preconditioner metric must be finite and positive on {k!r}")
            d2[k] = sq64.contiguous()
        precond_m = params.Metric(d_cpu64)
        step_space_m = params.Metric(d2)
        precond_mean_grad = {k: mean_grad[k] * d_cpu64[k] for k in keys}

    raw_group_grams, raw_gram_all = compute_group_gram_matrices_blas(per_q_grads, metric=id_metric)
    raw_coh = _coherence_report_from_group_grams(raw_group_grams, raw_gram_all, n_bootstrap=n_bootstrap, seed=seed)
    pre_group_grams: dict[str, torch.Tensor] | None = None
    precond_coh: dict[str, Any] | None = None
    if has_precond:
        pre_group_grams, pre_gram_all = compute_group_gram_matrices_blas(per_q_grads, metric=precond_m)
        precond_coh = _coherence_report_from_group_grams(
            pre_group_grams, pre_gram_all, n_bootstrap=n_bootstrap, seed=seed
        )
    step_space_coh = (
        compute_coherence_from_gradients(per_q_grads, metric=step_space_m, n_bootstrap=n_bootstrap, seed=seed)
        if step_space_m is not None
        else None
    )

    # Basis projections via params.Metric.reduce_projection
    basis_raw: dict[str, Mapping[str, torch.Tensor]] = {"mean_grad": mean_grad}
    if step_direction is not None:
        basis_raw["step_direction"] = step_direction
    if momentum is not None:
        basis_raw["momentum"] = momentum
    if heldout_grad is not None:
        basis_raw["heldout_grad"] = heldout_grad

    raw_norm, raw_proj = id_metric.reduce_projection(mean_grad, basis_raw)
    step_projections: dict[str, Any] = {"raw_grad_norm": raw_norm, "raw_grad_projections": raw_proj}
    if step_direction is not None:
        step_norm, step_proj_raw = id_metric.reduce_projection(step_direction, basis_raw)
        step_projections["step_norm"] = step_norm
        step_projections["step_projections"] = step_proj_raw
    if heldout_grad is not None:
        ho_norm, ho_proj = id_metric.reduce_projection(heldout_grad, basis_raw)
        step_projections["heldout_norm"] = ho_norm
        step_projections["heldout_projections"] = ho_proj

    alignments: dict[str, float | None] = {
        "cos_step_vs_raw_grad": _cosine_metric(id_metric, step_direction, mean_grad)
        if step_direction is not None
        else None,
        "cos_step_vs_precond_grad": (
            _cosine_metric(id_metric, step_direction, precond_mean_grad)
            if (step_direction is not None and precond_mean_grad is not None)
            else None
        ),
        "cos_momentum_vs_raw_grad": _cosine_metric(id_metric, momentum, mean_grad) if momentum is not None else None,
        "cos_momentum_vs_raw_grad_M": _cosine_metric(precond_m, momentum, mean_grad)
        if (momentum is not None and has_precond)
        else None,
        "cos_raw_in_vs_heldout": _cosine_metric(id_metric, mean_grad, heldout_grad)
        if heldout_grad is not None
        else None,
        "cos_precond_in_vs_heldout": (
            _cosine_metric(precond_m, mean_grad, heldout_grad) if (heldout_grad is not None and has_precond) else None
        ),
        "cos_step_vs_heldout": _cosine_metric(id_metric, step_direction, heldout_grad)
        if (step_direction is not None and heldout_grad is not None)
        else None,
        "cos_momentum_vs_heldout": _cosine_metric(id_metric, momentum, heldout_grad)
        if (momentum is not None and heldout_grad is not None)
        else None,
    }

    # Per-parameter-group decomposition reusing fine-grained BLAS Gram matrices (zero extra grad passes)
    group_buckets: dict[str, list[str]] = {}
    bucket_fine_labels: dict[str, set[str]] = {}
    for k in keys:
        mod, depth = params.classify_param_group(k)
        fine = _param_group_label(k)
        labels_for_k = [f"module:{mod}", f"depth:{depth}", fine]
        if mod != "emb":
            labels_for_k.append("backbone")
        for lbl in labels_for_k:
            group_buckets.setdefault(lbl, []).append(k)
            bucket_fine_labels.setdefault(lbl, set()).add(fine)

    total_raw_e = max(raw_coh["all"]["sum_norm2"], 1e-30)
    total_step_n2 = (id_metric.norm(step_direction) ** 2) if step_direction is not None else 0.0
    per_group: dict[str, Any] = {}
    for label, gkeys in sorted(group_buckets.items()):
        sub_id = params.Metric()
        fine_set = bucket_fine_labels[label]
        gram_r = sum(raw_group_grams[fl] for fl in fine_set)
        g_raw = _coherence_from_gram(gram_r, with_bootstrap=False, n_bootstrap=0, seed=seed)
        g_pre = (
            _coherence_from_gram(
                sum(pre_group_grams[fl] for fl in fine_set), with_bootstrap=False, n_bootstrap=0, seed=seed
            )
            if pre_group_grams is not None
            else None
        )
        sub_mu = {k: mean_grad[k] for k in gkeys}
        entry: dict[str, Any] = {
            "n_tensors": len(gkeys),
            "raw_D_Q": g_raw["D_Q"],
            "raw_B_noise": g_raw["B_noise"],
            "raw_energy_share": float(g_raw["sum_norm2"] / total_raw_e),
            "precond_D_Q": g_pre["D_Q"] if g_pre is not None else None,
            "precond_B_noise": g_pre["B_noise"] if g_pre is not None else None,
        }
        if step_direction is not None:
            sub_step = {k: step_direction[k] for k in gkeys}
            _, g_proj = sub_id.reduce_projection(sub_mu, {"step": sub_step})
            step_n2_g = sub_id.norm(sub_step) ** 2
            entry["step_energy_share"] = float(step_n2_g / total_step_n2) if total_step_n2 > 1e-30 else 0.0
            entry["cos_step_vs_raw_grad"] = _cosine_metric(sub_id, sub_step, sub_mu)
            entry["raw_grad_on_step_unit_deriv"] = g_proj["step"]["unit_derivative"]
            if heldout_grad is not None:
                sub_ho = {k: heldout_grad[k] for k in gkeys}
                entry["cos_step_vs_heldout"] = _cosine_metric(sub_id, sub_step, sub_ho)
        per_group[label] = entry

    return {
        "n_questions": n_q,
        "raw_coherence": raw_coh["all"],
        "backbone_raw_coherence": raw_coh.get("backbone"),
        "precond_coherence": precond_coh["all"] if precond_coh is not None else None,
        "backbone_precond_coherence": precond_coh.get("backbone") if precond_coh is not None else None,
        "step_space_coherence": step_space_coh["all"] if step_space_coh is not None else None,
        "alignments": alignments,
        "step_projections": step_projections,
        "per_group": per_group,
    }


def compare_optimizer_steps(
    per_q_grads: Sequence[Mapping[str, torch.Tensor]],
    moments: params.OptimizerMoments | None,
    *,
    weights: Mapping[str, torch.Tensor] | None = None,
    heldout_grad: Mapping[str, torch.Tensor] | None = None,
    optimizers: Sequence[str] = SUPPORTED_OPTIMIZERS,
    reset_momentum: bool = False,
    eps_override: float | None = None,
    lr: float = 1e-4,
    weight_decay: float | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare SGD, AdamW (with recovered FSDP2 moments), and Muon step coherence & projections side by side."""
    import torch

    n_q = len(per_q_grads)
    keys = sorted(per_q_grads[0].keys())
    mean_grad = {k: sum(g[k].detach().cpu().to(torch.float64) for g in per_q_grads) / float(n_q) for k in keys}

    adam_metric: params.Metric | None = None
    adam_m_hat: dict[str, torch.Tensor] | None = None
    if moments is not None:
        adam_metric, adam_m_hat, _ = build_adam_preconditioner_metric(moments, eps_override=eps_override)

    wd_non_adam = 0.0 if weight_decay is None else float(weight_decay)
    results: dict[str, Any] = {}
    for opt_name in optimizers:
        if opt_name not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer: {opt_name!r}; expected one of {SUPPORTED_OPTIMIZERS}")
        if opt_name == "sgd":
            step_dir, _ = compute_sgd_step_direction(mean_grad, weights=weights, weight_decay=wd_non_adam)
            results[opt_name] = compute_replay_alignment_and_coherence(
                per_q_grads,
                preconditioner_metric=None,
                step_direction=step_dir,
                momentum=None,
                heldout_grad=heldout_grad,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        elif opt_name == "adamw":
            ep = 1e-8 if eps_override is None else float(eps_override)
            step_dir, step_m, _ = compute_adamw_step_direction(
                mean_grad,
                moments,
                weights=weights,
                eps=ep,
                weight_decay=weight_decay,
                reset_momentum=reset_momentum,
            )
            results[opt_name] = compute_replay_alignment_and_coherence(
                per_q_grads,
                preconditioner_metric=adam_metric if adam_metric is not None else step_m,
                step_direction=step_dir,
                momentum=adam_m_hat,
                heldout_grad=heldout_grad,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        elif opt_name == "muon":
            step_dir = compute_muon_step_direction(
                mean_grad,
                weights=weights,
                moments=moments,
                lr=lr,
                weight_decay=wd_non_adam,
                eps=1e-8 if eps_override is None else float(eps_override),
                reset_momentum=reset_momentum,
            )
            results[opt_name] = compute_replay_alignment_and_coherence(
                per_q_grads,
                preconditioner_metric=adam_metric,
                step_direction=step_dir,
                momentum=adam_m_hat,
                heldout_grad=heldout_grad,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
    return results


# ---------------------------------------------------------------------------
# Causal Prefix Weighting & Single-Outer Replay Loop
# ---------------------------------------------------------------------------


def compute_prefix_weights(
    cur_lps: Sequence[torch.Tensor],
    beh_lps: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    branch: str,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Strictly causal prefix importance weights and ESS/depth diagnostics for a reuse branch."""
    import torch

    if branch not in REPLAY_BRANCHES:
        raise ValueError(f"Unknown replay branch: {branch!r}; expected one of {REPLAY_BRANCHES}")

    weights: list[torch.Tensor] = []
    w_sum = 0.0
    w_sq_sum = 0.0
    tok_count = 0
    depth_num = 0.0
    depth_den = 0.0
    q_weights: list[float] = []

    for cur, beh, mask in zip(cur_lps, beh_lps, masks, strict=True):
        m_f = mask.detach().to(torch.float64)
        n_tok = int(cur.numel())
        delta = (cur.detach().to(torch.float64) - beh.detach().to(torch.float64)) * m_f
        ell = torch.zeros(n_tok, dtype=torch.float64)
        if n_tok > 1:
            ell[1:] = torch.cumsum(delta[:-1], dim=0)

        if branch in ("unweighted_keep_m", "unweighted_reset_m"):
            w = torch.ones(n_tok, dtype=torch.float64)
        elif branch == "gspo_tim_on":
            denom = torch.arange(n_tok, dtype=torch.float64).clamp_min(1.0)
            w = torch.exp((ell / denom).clamp(-60.0, 60.0))
        elif branch == "power25_tim_on":
            w = torch.exp((0.25 * ell).clamp(-60.0, 60.0))
        elif branch in ("rational3_tim_on", "rational3_tim_off"):
            neg_ell = (-ell).clamp(-60.0, 80.0)
            w = 4.0 / (torch.exp(neg_ell) + 3.0)
        else:
            raise ValueError(f"Unknown replay branch: {branch!r}")

        w = w * m_f
        weights.append(w.to(torch.float32))
        n_valid = int(m_f.sum().item())
        tok_count += n_valid
        ws = float(w.sum().item())
        w_sum += ws
        w_sq_sum += float((w * w).sum().item())
        depths = torch.arange(n_tok, dtype=torch.float64)
        depth_num += float((w * depths).sum().item())
        depth_den += ws
        q_weights.append(ws)

    tok_ess = (w_sum * w_sum) / max(w_sq_sum * max(tok_count, 1), 1e-30)
    qw_sum = sum(q_weights)
    qw_sq = sum(x * x for x in q_weights)
    q_w_ess = (qw_sum * qw_sum) / max(qw_sq * max(len(q_weights), 1), 1e-30)
    return weights, {
        "mean_weight": float(w_sum / max(tok_count, 1)),
        "weighted_mean_depth": float(depth_num / max(depth_den, 1e-30)),
        "tok_ess_frac": float(tok_ess),
        "q_weight_ess_frac": float(q_w_ess),
    }


def _compute_action_logprobs(
    model: Any, trajectories: Sequence[Trajectory], *, chunk_size: int = 512
) -> list[torch.Tensor]:
    import torch

    s_head = model.get_output_embeddings().weight.detach()
    device = s_head.device
    out: list[torch.Tensor] = []
    with torch.inference_mode():
        for traj in trajectories:
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(model, row, response_only=True)
            resp = torch.tensor(traj.response_ids, dtype=torch.long, device=device)
            parts: list[torch.Tensor] = []
            for st in range(0, sh.shape[0], chunk_size):
                ed = min(st + chunk_size, sh.shape[0])
                zs = vocab.project_student_logits(sh[st:ed], s_head)
                norm = vocab.prepare_shifted_normalizer(zs)
                parts.append(vocab.replay_log_probs(zs, norm, resp[st:ed]).to(torch.float32).cpu())
            out.append(torch.cat(parts))
    return out


def _eval_bank_rkl(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head: torch.Tensor,
    *,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
) -> float:
    import torch

    s_head = model.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = teacher_head.detach().to(device=device)
    tot_rkl = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for qi, traj in enumerate(trajectories):
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(model, row, response_only=True)
            th = teacher_hiddens[qi].to(device=device)
            for st in range(0, sh.shape[0], chunk_size):
                ed = min(st + chunk_size, sh.shape[0])
                zs, zt = vocab.project_pair_logits(sh[st:ed], s_head, th[st:ed], t_head_dev)
                rkl, _ = vocab.stable_rkl_rows(zs, zt, precision=precision, need_grad=False)
                tot_rkl += float(rkl.sum().item())
            tot_tok += traj.resp_len
    return float(tot_rkl / max(1, tot_tok))


def replay_single_outer(
    model: Any,
    train_trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head: torch.Tensor,
    *,
    heldout_init: Sequence[Trajectory] | None = None,
    heldout_init_hiddens: Sequence[torch.Tensor] | None = None,
    heldout_teach: Sequence[Trajectory] | None = None,
    heldout_teach_hiddens: Sequence[torch.Tensor] | None = None,
    optimizer_kind: str = "adamw",
    moments: params.OptimizerMoments | None = None,
    branch: str = "unweighted_keep_m",
    steps: int = 4,
    eval_steps: Sequence[int] = (0, 1, 2, 4),
    lr: float = 1e-6,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Replay a single outer step (reuse ``0..steps``) with AdamW, Muon, or SGD and measure coherence/alignment."""
    import torch

    if optimizer_kind not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer_kind={optimizer_kind!r}; expected one of {SUPPORTED_OPTIMIZERS}")
    if branch not in REPLAY_BRANCHES:
        raise ValueError(f"Unsupported branch={branch!r}; expected one of {REPLAY_BRANCHES}")

    t_start = time.time()
    eval_set = set(int(s) for s in eval_steps)
    reset_m = branch != "unweighted_keep_m"
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    device = named_params[0][1].device
    master_params = [p.detach().float().clone().requires_grad_(True) for _, p in named_params]
    name_to_master = {n: mp for (n, _), mp in zip(named_params, master_params, strict=True)}

    if optimizer_kind == "adamw":
        opt: Any = torch.optim.AdamW(master_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    elif optimizer_kind == "sgd":
        opt = torch.optim.SGD(master_params, lr=lr, weight_decay=weight_decay)
    else:
        from verl.utils.fsdp_optimizers import MuonAdamW

        muon_ps: list[torch.nn.Parameter] = []
        aux_ps: list[torch.nn.Parameter] = []
        for (n, _), mp in zip(named_params, master_params, strict=True):
            mod, _ = params.classify_param_group(n)
            if mp.ndim == 2 and mod != "emb":
                muon_ps.append(mp)
            else:
                aux_ps.append(mp)
        opt_groups = []
        if muon_ps:
            opt_groups.append({"params": muon_ps, "use_muon": True})
        if aux_ps:
            opt_groups.append({"params": aux_ps, "use_muon": False})
        opt = MuonAdamW(opt_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    aux_set: set[int] = {id(mp) for mp in master_params}
    muon_set: set[int] = set()
    if optimizer_kind == "muon":
        aux_set = {id(p) for g in opt.param_groups if not g["use_muon"] for p in g["params"]}
        muon_set = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}

    # Restore verified FSDP2 optimizer moments into AdamW / Muon state (including Muon momentum_buffer)
    if moments is not None and optimizer_kind in ("adamw", "muon"):
        for name, mp in name_to_master.items():
            if id(mp) in aux_set and name in moments.exp_avg_sq:
                m_init = (
                    torch.zeros_like(mp)
                    if reset_m
                    else moments.exp_avg[name].detach().to(device=device, dtype=torch.float32).clone()
                )
                opt.state[mp] = {
                    "step": torch.tensor(float(moments.steps[name])),
                    "exp_avg": m_init,
                    "exp_avg_sq": moments.exp_avg_sq[name].detach().to(device=device, dtype=torch.float32).clone(),
                }
            elif id(mp) in muon_set and name in moments.exp_avg:
                m_init = (
                    torch.zeros_like(mp)
                    if reset_m
                    else moments.exp_avg[name].detach().to(device=device, dtype=torch.float32).clone()
                )
                opt.state[mp] = {"momentum_buffer": m_init}

    inner0_lps = _compute_action_logprobs(model, train_trajectories, chunk_size=chunk_size)
    masks = [
        torch.tensor(t.response_mask if t.response_mask is not None else [1] * t.resp_len, dtype=torch.float32)
        for t in train_trajectories
    ]
    if branch == "rational3_tim_off":
        beh_lps = []
        for t in train_trajectories:
            if t.behavior_logprobs is None:
                raise ValueError("rational3_tim_off requires behavior_logprobs on trajectories")
            beh_lps.append(torch.tensor(t.behavior_logprobs, dtype=torch.float32))
    else:
        beh_lps = inner0_lps

    def _current_moments(cur_step: int) -> params.OptimizerMoments | None:
        if optimizer_kind == "sgd":
            return None
        exp_avg_d: dict[str, torch.Tensor] = {}
        exp_avg_sq_d: dict[str, torch.Tensor] = {}
        steps_d: dict[str, int] = {}
        hparams_d: dict[str, dict[str, float]] = {}
        aux_steps = [
            max(
                1,
                int(opt.state[mp]["step"].item() if torch.is_tensor(opt.state[mp]["step"]) else opt.state[mp]["step"]),
            )
            for mp in master_params
            if id(mp) in aux_set and mp in opt.state and "step" in opt.state[mp]
        ]
        fallback_step = max(aux_steps) if aux_steps else max(1, int(cur_step))
        for name, mp in name_to_master.items():
            st = opt.state.get(mp)
            if not st:
                return None
            if id(mp) in muon_set:
                if "momentum_buffer" not in st:
                    return None
                exp_avg_d[name] = st["momentum_buffer"].detach().cpu().to(torch.float32).clone()
                steps_d[name] = fallback_step
                hparams_d[name] = {"lr": lr, "momentum": 0.95, "weight_decay": weight_decay}
            else:
                if "exp_avg_sq" not in st or "exp_avg" not in st:
                    return None
                step_v = st["step"]
                step_int = max(1, int(step_v.item() if torch.is_tensor(step_v) else step_v))
                steps_d[name] = step_int
                exp_avg_d[name] = st["exp_avg"].detach().cpu().to(torch.float32).clone()
                exp_avg_sq_d[name] = st["exp_avg_sq"].detach().cpu().to(torch.float32).clone()
                hparams_d[name] = {
                    "lr": lr,
                    "beta1": betas[0],
                    "beta2": betas[1],
                    "eps": eps,
                    "weight_decay": weight_decay,
                }
        return params.OptimizerMoments(
            exp_avg=exp_avg_d,
            exp_avg_sq=exp_avg_sq_d,
            steps=steps_d,
            hparams=hparams_d,
            meta={"step": max(steps_d.values())},
        )

    snapshots: list[dict[str, Any]] = []
    mask_sums = [float(m.sum().item()) for m in masks]
    tot_tokens = max(1, sum(int(s) for s in mask_sums))

    for step in range(int(steps) + 1):
        cur_lps = (
            inner0_lps
            if (step == 0 or branch in ("unweighted_keep_m", "unweighted_reset_m"))
            else _compute_action_logprobs(model, train_trajectories, chunk_size=chunk_size)
        )
        w_list, w_diag = compute_prefix_weights(cur_lps, beh_lps, masks, branch)

        if step in eval_set:
            # Per-question normalized gradients for in-batch coherence
            q_weights = [w / max(1.0, ms) for w, ms in zip(w_list, mask_sums, strict=True)]
            in_grads, in_losses = compute_per_question_gradients(
                model,
                train_trajectories,
                teacher_hiddens,
                teacher_head,
                objective="rkl",
                chunk_size=chunk_size,
                precision=precision,
                row_weights_list=q_weights,
            )
            keys_in = sorted(in_grads[0].keys())
            cur_moms = _current_moments(step)
            pre_metric: params.Metric | None = None
            m_hat: dict[str, torch.Tensor] | None = None
            if cur_moms is not None:
                if set(cur_moms.exp_avg_sq.keys()) == set(keys_in):
                    pre_metric, m_hat, _ = build_adam_preconditioner_metric(cur_moms)
                else:
                    # Muon hybrid: aux params use bias-corrected AdamW m_hat, 2D Muon params use momentum_buffer
                    aux_m_hat = build_adam_preconditioner_metric(cur_moms)[1] if cur_moms.exp_avg_sq else {}
                    m_hat = {k: (aux_m_hat[k] if k in aux_m_hat else cur_moms.exp_avg[k]) for k in keys_in}

            heldout_grad: dict[str, torch.Tensor] | None = None
            heldout_init_rkl: float | None = None
            if heldout_init is not None and heldout_init_hiddens is not None:
                heldout_grad, ho_losses = compute_mean_gradient(
                    model,
                    heldout_init,
                    heldout_init_hiddens,
                    teacher_head,
                    objective="rkl",
                    chunk_size=chunk_size,
                    precision=precision,
                )
                heldout_init_rkl = float(sum(ho_losses) / max(1, len(ho_losses)))

            heldout_teach_rkl = (
                _eval_bank_rkl(
                    model,
                    heldout_teach,
                    heldout_teach_hiddens,
                    teacher_head,
                    chunk_size=chunk_size,
                    precision=precision,
                )
                if (heldout_teach is not None and heldout_teach_hiddens is not None)
                else None
            )

            # Reconstruct exact token-mean & clipped batch gradient matching opt.step()
            batch_g = {
                k: sum(
                    (
                        (ms / float(tot_tokens)) * g[k].to(torch.float64)
                        for g, ms in zip(in_grads, mask_sums, strict=True)
                    ),
                    torch.zeros_like(in_grads[0][k], dtype=torch.float64),
                )
                for k in keys_in
            }
            if grad_clip > 0.0:
                total_norm = math.sqrt(sum(float((v * v).sum().item()) for v in batch_g.values()))
                if total_norm > grad_clip:
                    clip_scale = grad_clip / (total_norm + 1e-6)
                    batch_g = {k: v * clip_scale for k, v in batch_g.items()}

            cur_w_cpu = params.snapshot_weights_cpu(model)
            if optimizer_kind == "adamw":
                step_dir, _, _ = compute_adamw_step_direction(
                    batch_g, cur_moms, weights=cur_w_cpu, betas=betas, eps=eps, weight_decay=weight_decay
                )
            elif optimizer_kind == "muon":
                step_dir = compute_muon_step_direction(
                    batch_g,
                    weights=cur_w_cpu,
                    moments=cur_moms,
                    lr=lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=weight_decay,
                )
            else:
                step_dir, _ = compute_sgd_step_direction(batch_g, weights=cur_w_cpu, weight_decay=weight_decay)

            analysis = compute_replay_alignment_and_coherence(
                in_grads,
                preconditioner_metric=pre_metric,
                step_direction=step_dir,
                momentum=m_hat,
                heldout_grad=heldout_grad,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            snapshots.append(
                {
                    "inner": step,
                    "train_loss": float(sum(in_losses) / max(1, len(in_losses))),
                    "heldout_init_rkl": heldout_init_rkl,
                    "heldout_teach_rkl": heldout_teach_rkl,
                    "prefix_weights": w_diag,
                    **analysis,
                }
            )

        if step == int(steps):
            break

        # Execute one full-batch token-mean optimizer step
        model.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        with hf.training_mode(model, activation_checkpointing=False):
            for qi, traj in enumerate(train_trajectories):
                row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
                sh = hf.hidden_singleton(model, row, response_only=True)
                vocab.chunked_rkl_backward(
                    model,
                    sh,
                    teacher_hiddens[qi],
                    teacher_head,
                    chunk_size=chunk_size,
                    precision=precision,
                    denominator=float(tot_tokens),
                    row_weights=w_list[qi],
                    mode="rkl",
                )
        for (_, p), mp in zip(named_params, master_params, strict=True):
            mp.grad = p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(mp)
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(master_params, grad_clip)
        opt.step()
        with torch.no_grad():
            for (_, p), mp in zip(named_params, master_params, strict=True):
                p.copy_(mp.to(dtype=p.dtype))
        model.zero_grad(set_to_none=True)

    return {
        "optimizer": optimizer_kind,
        "branch": branch,
        "steps": int(steps),
        "n_train": len(train_trajectories),
        "n_heldout_init": len(heldout_init) if heldout_init is not None else 0,
        "n_heldout_teach": len(heldout_teach) if heldout_teach is not None else 0,
        "elapsed_s": round(time.time() - t_start, 3),
        "snapshots": snapshots,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m examples.mirroropd.research.studies.coherence_plateau.optimizer_replay",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("replay", help="Replay single-outer AdamW/Muon/SGD updates with real FSDP2 moments.")
    p_rep.add_argument("--student", required=True, help="HF model dir, FSDP2 dir, or model alias")
    p_rep.add_argument("--base-hf-model", default=None, help="Base HF model when --student is raw FSDP2 shards")
    p_rep.add_argument("--optim-dir", default=None, help="Optional FSDP2 checkpoint dir with optim_* shards")
    p_rep.add_argument("--teacher", required=True, help="Teacher HF model dir or alias")
    p_rep.add_argument("--eval-dir", default=None)
    p_rep.add_argument("--rollout-dir", default=None)
    p_rep.add_argument("--panel-path", default=None)
    p_rep.add_argument(
        "--heldout-panel", default=None, help="Optional frozen panel for heldout initial & teacher banks"
    )
    p_rep.add_argument("--optimizer", default="adamw", choices=list(SUPPORTED_OPTIMIZERS))
    p_rep.add_argument("--branch", default="unweighted_keep_m", choices=list(REPLAY_BRANCHES))
    p_rep.add_argument("--steps", type=int, default=4)
    p_rep.add_argument("--eval-steps", default="0,1,2,4")
    p_rep.add_argument("--n-train", type=int, default=32)
    p_rep.add_argument("--n-heldout", type=int, default=16)
    p_rep.add_argument("--max-resp", type=int, default=2048)
    p_rep.add_argument("--lr", type=float, default=1e-6)
    p_rep.add_argument("--beta1", type=float, default=0.9)
    p_rep.add_argument("--beta2", type=float, default=0.999)
    p_rep.add_argument("--eps", type=float, default=1e-8)
    p_rep.add_argument("--wd", type=float, default=0.01)
    p_rep.add_argument("--clip", type=float, default=1.0)
    p_rep.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p_rep.add_argument("--device", default="cpu")
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--out", required=True, type=Path)

    p_ins = sub.add_parser("inspect-moments", help="Inspect FSDP2 optimizer moments & per-group preconditioner stats.")
    p_ins.add_argument("--optim-dir", required=True, help="FSDP2 checkpoint dir with optim_* shards")
    p_ins.add_argument("--eps-override", type=float, default=None)
    p_ins.add_argument("--out", required=True, type=Path)

    return parser


def _cmd_inspect_moments(args: argparse.Namespace) -> dict[str, Any]:
    moments = load_optimizer_moments(args.optim_dir)
    metric, m_hat, summary = build_adam_preconditioner_metric(moments, eps_override=args.eps_override)
    assert metric.d is not None
    per_group: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[str]] = {}
    for k in sorted(metric.d.keys()):
        mod, depth = params.classify_param_group(k)
        label = "emb" if mod == "emb" else f"{depth}_{mod}"
        buckets.setdefault(label, []).append(k)
    for label, gkeys in sorted(buckets.items()):
        d_means = [float(metric.d[k].mean().item()) for k in gkeys]
        m_norms = [float(m_hat[k].norm().item()) for k in gkeys]
        per_group[label] = {
            "n_tensors": len(gkeys),
            "mean_precond_diag": float(sum(d_means) / len(d_means)),
            "mean_m_hat_norm": float(sum(m_norms) / len(m_norms)),
            "m_hat_norm_ci95": statistics.mean_ci(m_norms, n=200) if len(m_norms) >= 2 else None,
        }
    payload = {"meta": moments.meta, "summary": summary, "per_group": per_group}
    io.dump(args.out, payload)
    return payload


def _cmd_replay(args: argparse.Namespace) -> dict[str, Any]:
    train_trajs, seq_meta = load_trajectories(
        eval_dir=args.eval_dir,
        rollout_dir=args.rollout_dir,
        panel_path=args.panel_path,
        n_questions=args.n_train,
        max_resp=args.max_resp,
        seed=args.seed,
    )
    ho_init, ho_teach = None, None
    if args.heldout_panel:
        ho_init, _ = load_trajectories(
            panel_path=args.heldout_panel, panel_bank="initial", n_questions=args.n_heldout, max_resp=1024
        )
        ho_teach, _ = load_trajectories(
            panel_path=args.heldout_panel, panel_bank="teacher", n_questions=args.n_heldout, max_resp=1024
        )

    student = load_model_for_probe(
        args.student,
        base_hf_model=args.base_hf_model,
        dtype=args.dtype,
        device=args.device,
        trainable=True,
    )
    teacher = load_model_for_probe(args.teacher, dtype=args.dtype, device=args.device, trainable=False)
    train_th, t_head = extract_teacher_hiddens(teacher, train_trajs)
    ho_init_th = extract_teacher_hiddens(teacher, ho_init)[0] if ho_init else None
    ho_teach_th = extract_teacher_hiddens(teacher, ho_teach)[0] if ho_teach else None
    del teacher
    gc.collect()

    moments = (
        load_optimizer_moments(
            args.optim_dir,
            reference_param_names=[n for n, _ in student.named_parameters()],
            config=student.config,
        )
        if args.optim_dir
        else None
    )
    eval_steps = [int(s.strip()) for s in args.eval_steps.split(",") if s.strip()]
    payload = replay_single_outer(
        student,
        train_trajs,
        train_th,
        t_head,
        heldout_init=ho_init,
        heldout_init_hiddens=ho_init_th,
        heldout_teach=ho_teach,
        heldout_teach_hiddens=ho_teach_th,
        optimizer_kind=args.optimizer,
        moments=moments,
        branch=args.branch,
        steps=args.steps,
        eval_steps=eval_steps,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.wd,
        grad_clip=args.clip,
        seed=args.seed,
    )
    payload["meta"] = seq_meta
    io.dump(args.out, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "replay":
        _cmd_replay(args)
    elif args.command == "inspect-moments":
        _cmd_inspect_moments(args)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
