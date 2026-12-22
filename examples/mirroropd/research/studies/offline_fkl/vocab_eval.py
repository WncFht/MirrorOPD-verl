# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for full-vocabulary projections, stable KL losses, and behavior scores.

Shared across `native_jvp.py`, `native_cross_eval.py`, and `native_response.py` so every
forward-only, JVP, and full-bank VJP path executes the exact same audited numerics:
  - Native RKL: `verl.trainer.distillation.full_vocab_triton.weighted_rows` (CUDA `fp32_fast`)
    or `verl.trainer.distillation.numerics.kl_rows` / `kl_values` (`fp64_ref` / CPU).
  - Native FKL: `verl.trainer.distillation.forward_vocab.forward_rows(fused=True/False)` (exact
    stable `expm1` gradient & non-negative loss — zero negative-KL cancellation!).
  - Coarsened `term_rkl`: `TerminationActionMap` (`compensated=True` + Triton `weighted_rows` on
    CUDA `fp32_fast`, or exact FP64 `verl_kl_rows` / `kl_values`).
  - Direct stopping disagreement: exact two-action FP64 `D_stop = P_S * KL(p(.|S) || q(.|S))`
    reusing a single per-chunk normalizer `(log_z_s, log_z_t)`.
  - Shifted-pivot masked behavior score:
        xi_a = (dz_a - dz_c) - sum_{i in legal} w_i (dz_i - dz_c) / sum_{i in legal} w_i
    where `c` is a legal pivot (`argmax_{legal} z`), preserving `xi == 0` identically under
    constant logit shifts `dz = const` even in FP32!

Zero CUDA is initialized on import.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from verl.trainer.distillation.forward_vocab import forward_rows as verl_forward_rows
from verl.trainer.distillation.numerics import kl_rows as verl_kl_rows
from verl.trainer.distillation.numerics import kl_values as verl_kl_values
from verl.trainer.distillation.termination import TerminationActionMap

DEFAULT_STOP_TOKEN_IDS: tuple[int, ...] = (151643, 151645)
DEFAULT_EOS_PRIMARY_ID: int = 151645
DEFAULT_EOS_ALT_ID: int = 151643


def validate_positive_int(val: Any, name: str) -> int:
    if type(val) is not int or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def validate_teacher_and_trajectory(
    trajectory: Mapping[str, Any],
    teacher_hidden: torch.Tensor,
    teacher_head_weight: torch.Tensor,
    student_vocab_size: int,
) -> tuple[list[int], list[int]]:
    """Shared strict validation across JVP, forward-only, and VJP full-bank paths."""
    prompt = trajectory.get("prompt_ids")
    resp = trajectory.get("response_ids")
    if not isinstance(prompt, Sequence) or len(prompt) == 0:
        raise ValueError(f"Trajectory q={trajectory.get('q')!r} has empty/invalid prompt_ids")
    if not isinstance(resp, Sequence) or len(resp) == 0:
        raise ValueError(f"Trajectory q={trajectory.get('q')!r} has empty/invalid response_ids")
    r_len = len(resp)
    if teacher_hidden.ndim != 2 or teacher_head_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D teacher_hidden/head, got {tuple(teacher_hidden.shape)} / {tuple(teacher_head_weight.shape)}"
        )
    if int(teacher_hidden.shape[0]) != r_len:
        raise ValueError(
            f"teacher_hidden len {int(teacher_hidden.shape[0])} != response len {r_len} on q={trajectory.get('q')!r}"
        )
    if int(teacher_hidden.shape[1]) != int(teacher_head_weight.shape[1]):
        raise ValueError(
            f"teacher_hidden dim {int(teacher_hidden.shape[1])} != head dim {int(teacher_head_weight.shape[1])}"
        )
    if int(teacher_head_weight.shape[0]) != int(student_vocab_size):
        raise ValueError(
            f"teacher vocab {int(teacher_head_weight.shape[0])} != student vocab {int(student_vocab_size)}"
        )
    if not torch.isfinite(teacher_hidden).all():
        raise FloatingPointError(f"Non-finite teacher_hidden on q={trajectory.get('q')!r}")
    if any(
        (not isinstance(t, int | np.integer)) or isinstance(t, bool) or not (0 <= int(t) < student_vocab_size)
        for t in resp
    ):
        raise ValueError(f"Out-of-range response token ID in q={trajectory.get('q')!r}")
    return [int(t) for t in prompt], [int(t) for t in resp]


def project_student_logits(hs: torch.Tensor, s_head: torch.Tensor) -> torch.Tensor:
    """Project one token chunk to student logits with audited precision contract."""
    from verl.utils.linear import project as verl_project

    if s_head.dtype == torch.float64:
        return F.linear(hs, s_head).contiguous()
    return verl_project(hs, s_head).float().contiguous()


def project_pair_logits(
    hs: torch.Tensor,
    s_head: torch.Tensor,
    ht: torch.Tensor,
    t_head: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project one token chunk to student & teacher logits with audited precision contract."""
    from verl.utils.linear import project as verl_project

    if s_head.dtype == torch.float64:
        return F.linear(hs, s_head).contiguous(), F.linear(ht.to(torch.float64), t_head.to(torch.float64)).contiguous()
    return verl_project(hs, s_head).float().contiguous(), verl_project(ht, t_head).float().contiguous()


def direct_conditional_stop_disagreement(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    stop_ids_t: torch.Tensor,
    *,
    log_z_s: torch.Tensor | None = None,
    log_z_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact cancellation-free two-action conditional stopping disagreement in FP64.

    Reuses precomputed `(log_z_s, log_z_t)` when supplied to avoid redundant full-vocab logsumexp!
    Returns `(d_stop [C], stop_grad_w [C, |S|] = p_S * log(alpha/beta), p_stop [C], q_stop [C])`.
    """
    s_stop = s_logits.index_select(1, stop_ids_t).double()
    t_stop = t_logits.index_select(1, stop_ids_t).double()
    log_alpha = F.log_softmax(s_stop, dim=-1)
    log_beta = F.log_softmax(t_stop, dim=-1)
    cond_kl = verl_kl_values(s_stop, t_stop).double()

    lzs = log_z_s if log_z_s is not None else s_logits.double().logsumexp(dim=-1)
    lzt = log_z_t if log_z_t is not None else t_logits.double().logsumexp(dim=-1)
    p_stop = (s_stop.logsumexp(dim=-1) - lzs).exp()
    q_stop = (t_stop.logsumexp(dim=-1) - lzt).exp()
    p_on_stop = (s_stop - lzs.unsqueeze(-1)).exp()
    return p_stop * cond_kl, p_on_stop * (log_alpha - log_beta), p_stop, q_stop


def stable_rkl_rows(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    *,
    need_gradient: bool,
    use_fast_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact stable RKL value (FP64) and optional logit gradient via repository Triton / FP64 kernels."""
    if use_fast_triton and s_logits.is_cuda and s_logits.dtype == torch.float32:
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        val, grad, _ = weighted_rows(
            s_logits.contiguous(),
            difference(s_logits.contiguous(), t_logits.contiguous()),
            torch.float32,
            gradient=need_gradient,
        )
        return val.double(), grad
    s64, t64 = s_logits.double(), t_logits.double()
    if need_gradient:
        val, grad = verl_kl_rows(s64, t64)
        return val.double(), grad.double()
    return verl_kl_values(s64, t64).double(), None


def stable_fkl_rows(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    *,
    need_gradient: bool,
    use_fast_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact stable non-negative FKL = KL(q || p) reusing `verl.trainer.distillation.forward_vocab`."""
    if use_fast_triton and s_logits.is_cuda and s_logits.dtype == torch.float32:
        if need_gradient:
            val, grad, _ = verl_forward_rows(
                s_logits.contiguous(), t_logits.contiguous(), fused=True, grad_dtype=torch.float32
            )
            return val.double(), grad
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        val, _, _ = weighted_rows(
            t_logits.contiguous(),
            difference(t_logits.contiguous(), s_logits.contiguous()),
            torch.float32,
            gradient=False,
        )
        return val.double(), None
    s64, t64 = s_logits.double(), t_logits.double()
    if need_gradient:
        val, grad, _ = verl_forward_rows(s64, t64, fused=False, grad_dtype=torch.float64)
        return val.double(), grad.double()
    return verl_kl_values(t64, s64).double(), None


def stable_term_rkl_rows(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    actions: TerminationActionMap,
    *,
    need_gradient: bool,
    use_fast_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact termination-equivalent coarsened RKL via `TerminationActionMap`."""
    if use_fast_triton and s_logits.is_cuda and s_logits.dtype == torch.float32:
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        sc, se = actions.coarsen(s_logits, compensated=True)
        tc, te = actions.coarsen(t_logits, compensated=True)
        val, cg, _ = weighted_rows(sc, difference(sc, tc, corrections=(se, te)), torch.float32, gradient=need_gradient)
        grad = actions.expand_gradient(cg, s_logits) if (need_gradient and cg is not None) else None
        return val.double(), grad
    sc, _ = actions.coarsen(s_logits, compensated=False)
    tc, _ = actions.coarsen(t_logits, compensated=False)
    if need_gradient:
        val, cg = verl_kl_rows(sc, tc)
        return val.double(), actions.expand_gradient(cg, s_logits).double()
    return verl_kl_values(sc, tc).double(), None


def prepare_shifted_normalizer(
    logits: torch.Tensor,
    illegal_t: torch.Tensor | None = None,
    *,
    use_fp64_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared shifted-pivot normalizer for BOTH full-vocab and legal-masked distributions.

    Returns `(w_shift, z_sum_f64, pivot_idx, log_z_f64, z_work)` where `w_shift = exp(z - z_max)`
    stays unnormalized (no intermediate FP32 division!) and `z_sum_f64 = sum_i w_i` in FP64.
    """
    z_work = logits.double() if use_fp64_weights else logits.float()
    if illegal_t is not None:
        z_work = z_work.clone()
        z_work.index_fill_(-1, illegal_t, float("-inf"))
    z_max, pivot = z_work.max(dim=-1, keepdim=True)
    w_shift = (z_work - z_max).exp()  # exact 0.0 on -inf illegal tokens
    z_sum = w_shift.sum(dim=-1, dtype=torch.float64)
    log_z = z_max.squeeze(-1).double() + torch.log(z_sum)
    return w_shift, z_sum, pivot, log_z, z_work


def prepare_behavior_normalizer(
    s_logits: torch.Tensor,
    act_c: torch.Tensor,
    illegal_t: torch.Tensor | None,
    *,
    use_fp64_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build shifted-pivot masked behavior weights `(w_shift, z_sum_f64, pivot_idx, replay_lp, valid_flag)`.

    Uses the EXACT same unnormalized `w_shift` and FP64 `z_sum_f64` for both `replay_lp` and
    `compute_shifted_pivot_xi` (no intermediate FP32 probability rounding!).
    """
    w_shift, z_sum, pivot, log_z, z_beh = prepare_shifted_normalizer(
        s_logits, illegal_t, use_fp64_weights=use_fp64_weights
    )
    z_act = z_beh.gather(1, act_c.unsqueeze(1)).squeeze(1).double()
    replay_lp = z_act - log_z
    valid_flag = torch.isfinite(replay_lp).all()
    return w_shift, z_sum, pivot, replay_lp, valid_flag


def shifted_pivot_mean_rel(
    dz_k: torch.Tensor,
    w_shift: torch.Tensor,
    z_sum: torch.Tensor,
    pivot: torch.Tensor,
    *,
    tile_vocab: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(dz_piv64 [C,1], mean_rel [C]) = E_p[dz - dz_pivot]` in exact FP64 without dense FP64 allocation."""
    dz_piv64 = dz_k.gather(1, pivot).double()
    if dz_k.dtype == torch.float64 and w_shift.dtype == torch.float64:
        num = (w_shift * (dz_k - dz_piv64)).sum(dim=-1)
        return dz_piv64, num / z_sum
    vocab = int(dz_k.shape[1])
    num = torch.zeros(dz_k.shape[0], dtype=torch.float64, device=dz_k.device)
    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        num.add_((w_shift[:, v0:v1].double() * (dz_k[:, v0:v1].double() - dz_piv64)).sum(dim=-1))
    return dz_piv64, num / z_sum


def compute_shifted_pivot_xi(
    dz_k: torch.Tensor,
    act_c: torch.Tensor,
    w_shift: torch.Tensor,
    z_sum: torch.Tensor,
    pivot: torch.Tensor,
    *,
    tile_vocab: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constant-shift-invariant masked behavior score `xi_t` and exact centering residual `|E_pi[xi]|`.

    Promotes BOTH gathered action and pivot tangents to FP64 BEFORE subtracting, matching the exact
    FP64 tiled expectation contraction over `(w_shift, z_sum)` so `E_pi[xi_returned] == 0` to ~1e-16!
    """
    dz_piv64, mean_rel = shifted_pivot_mean_rel(dz_k, w_shift, z_sum, pivot, tile_vocab=tile_vocab)
    dz_act_rel = (dz_k.gather(1, act_c.unsqueeze(1)).double() - dz_piv64).squeeze(1)
    xi = dz_act_rel - mean_rel

    if dz_k.dtype == torch.float64 and w_shift.dtype == torch.float64:
        c_acc = (w_shift * ((dz_k - dz_piv64) - mean_rel.unsqueeze(-1))).sum(dim=-1) / z_sum
        return xi, c_acc.abs()

    vocab = int(dz_k.shape[1])
    c_num = torch.zeros(dz_k.shape[0], dtype=torch.float64, device=dz_k.device)
    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        c_num.add_(
            (w_shift[:, v0:v1].double() * ((dz_k[:, v0:v1].double() - dz_piv64) - mean_rel.unsqueeze(-1))).sum(dim=-1)
        )
    return xi, (c_num / z_sum).abs()
