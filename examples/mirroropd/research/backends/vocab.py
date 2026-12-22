# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference full-vocabulary distribution, loss, behavior-score, and Hessian backend.

Built directly on Layer 0 `verl/trainer/distillation/` primitives and
`verl/utils/linear.py:project`. All third-party imports (`torch`, `numpy`, `verl`,
optional Wave 2B `_vocab_triton`) are deferred to runtime so this module imports
cleanly under `python3 -S` with zero CUDA initialization.

Key numerical invariants enforced in this Wave 2A reference backend:
  - Vectorized integer dtype/range trajectory boundary validation supporting
    wider teacher vocabularies (`V_t >= V_s`) with explicit `support_correction`.
  - Shift-invariant FP64 entropy (`shifted_entropy_rows`) with non-negative
    pivot-split accumulation and `p > 0` guarding (zero drift under `+1e4` shift).
  - Exact masked policy KL (`masked_policy_kl_rows`) slicing deduplicated legal
    IDs and delegating to `verl` `stable_rkl_rows` / `stable_fkl_rows` (zero
    negative-KL cancellation).
  - Boolean `[V]` illegal mask (`build_illegal_mask`, `dtype=torch.bool` after
    `torch.unique`) with additive legal-only accumulation and safe-pivot fallback
    (`safe_t = (~is_illegal[piv_full]) & (mass_ill <= 0.5 * mass_full)`).
  - Shift-invariant behavior score (`compute_shifted_pivot_xi`) promoting
    `dz_act` and `dz_piv` to FP64 prior to subtraction, skipping redundant
    double-pass centering residual unless `audit_c_res=True`.
  - Division-free stopping disagreement directional derivative
    (`disagreement_directional_derivative`) guarding `P_S == 0`, `alpha == beta`,
    `alpha == beta + 1e-8`, and `D_stop == 0`.
  - Signed FP64 Gauss-Newton RKL Hessian (`rkl_gn_hessian_chunk`) using
    `p + g_rkl` directly without invalid `sqrt` Gram factorization.
  - Chunked RKL/FKL/term-RKL backward (`chunked_rkl_backward`) using `verl`
    `stable_*_rows(..., need_grad=True)` and `verl.trainer.distillation.vjp.add_product`.

Wave 2B hook point: if `examples.mirroropd.research.backends._vocab_triton` is
present, CUDA `fp32_fast` paths automatically dispatch to matching fused Triton
kernels behind the identical public API.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from verl.trainer.distillation.termination import TerminationActionMap

_VALID_PRECISIONS: tuple[str, str] = ("fp32_fast", "fp64_ref")
_TRITON_UNSET: object = object()
_TRITON_BACKEND: Any = _TRITON_UNSET


# ---------------------------------------------------------------------------
# Wave 2B Triton Hook Point (Lazy, Zero Import Overhead on CPU)
# ---------------------------------------------------------------------------


def _load_triton_backend() -> Any | None:
    """Lazily load optional Wave 2B `_vocab_triton` kernel module if installed."""
    global _TRITON_BACKEND
    if _TRITON_BACKEND is not _TRITON_UNSET:
        return _TRITON_BACKEND
    try:
        _TRITON_BACKEND = importlib.import_module("examples.mirroropd.research.backends._vocab_triton")
    except ModuleNotFoundError as exc:
        if exc.name in ("examples.mirroropd.research.backends._vocab_triton", "_vocab_triton"):
            _TRITON_BACKEND = None
        else:
            raise
    return _TRITON_BACKEND


def has_triton_vocab_kernels() -> bool:
    """Return True if optional Wave 2B `_vocab_triton` kernels are available."""
    return _load_triton_backend() is not None


def reset_triton_backend_cache() -> None:
    """Reset cached Wave 2B backend lookup (intended for tests and dynamic loading)."""
    global _TRITON_BACKEND
    _TRITON_BACKEND = _TRITON_UNSET


# ---------------------------------------------------------------------------
# Scalar & Vectorized Boundary Validation
# ---------------------------------------------------------------------------


def validate_positive_int(val: Any, name: str) -> int:
    """Validate that `val` is a strict positive Python integer (rejecting bool/float)."""
    if type(val) is not int or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def validate_precision(precision: str) -> str:
    """Validate vocabulary precision mode (`fp32_fast` or `fp64_ref`)."""
    if precision not in _VALID_PRECISIONS:
        raise ValueError(f"Unknown precision={precision!r}; expected one of {_VALID_PRECISIONS}")
    return precision


def _coerce_int_ids_1d(
    ids: Any,
    name: str,
    *,
    allow_empty: bool = False,
    device: Any = None,
) -> torch.Tensor:
    """Vectorized conversion of token ID sequences/arrays/tensors into 1D `int64` tensor.

    Rejects booleans, floating-point values, strings, nested arrays, and (unless
    `allow_empty=True`) empty inputs without per-element Python loops.
    """
    import numpy as np
    import torch

    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(ids.shape)}")
        if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
            raise ValueError(f"{name} must have an integer dtype (not bool/float), got {ids.dtype}")
        if not allow_empty and ids.numel() == 0:
            raise ValueError(f"{name} must be non-empty")
        out = ids.detach().to(dtype=torch.int64)
        return out.to(device=device) if device is not None else out

    if isinstance(ids, np.ndarray):
        if ids.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {ids.shape}")
        if ids.dtype == np.bool_ or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"{name} must have an integer dtype (not bool/float), got {ids.dtype}")
        if not allow_empty and ids.size == 0:
            raise ValueError(f"{name} must be non-empty")
        out = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64))
        return out.to(device=device) if device is not None else out

    if isinstance(ids, str | bytes | bytearray) or not isinstance(ids, Sequence):
        raise ValueError(f"{name} must be a 1D integer sequence, ndarray, or tensor, got {type(ids).__name__}")

    n = len(ids)
    if n == 0:
        if not allow_empty:
            raise ValueError(f"{name} must be non-empty")
        return torch.empty(0, dtype=torch.int64, device=device)

    # C-level type-set inspection catches mixed `bool` (e.g. `[1, True]`) without a Python loop.
    elem_types = set(map(type, ids))
    has_invalid_type = bool in elem_types or any(
        not issubclass(t, int | np.integer) or issubclass(t, bool | np.bool_) for t in elem_types
    )
    if has_invalid_type:
        raise ValueError(f"{name} must contain only integer token IDs (no bool/float/str)")

    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    out = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64))
    return out.to(device=device) if device is not None else out


def _validate_logit_pair(zs: torch.Tensor, zt: torch.Tensor) -> tuple[int, int]:
    """Validate aligned `[N, V_s]` student and `[N, V_t]` teacher logits (`V_t >= V_s > 0`)."""
    if zs.ndim != 2 or zt.ndim != 2:
        raise ValueError(f"Expected 2D logits, got zs={tuple(zs.shape)}, zt={tuple(zt.shape)}")
    if zs.shape[0] != zt.shape[0]:
        raise ValueError(f"Mismatched row counts: zs={tuple(zs.shape)} vs zt={tuple(zt.shape)}")
    v_s, v_t = int(zs.shape[1]), int(zt.shape[1])
    if v_s <= 0 or v_t < v_s:
        raise ValueError(f"Teacher vocab ({v_t}) must cover non-empty student vocab ({v_s})")
    return v_s, v_t


def validate_trajectory_tensors(
    prompt_ids: Any,
    response_ids: Any,
    teacher_hidden: torch.Tensor,
    teacher_head_weight: torch.Tensor,
    student_vocab_size: int,
    *,
    allow_wider_teacher: bool = True,
    check_finite: bool = True,
    illegal_mask: torch.Tensor | None = None,
    trajectory_id: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized boundary validation for trajectory token IDs and teacher tensors.

    Replaces per-token Python `isinstance` loops with vectorized integer dtype and
    `min`/`max` range checks. Supports wider teacher vocabularies (`V_t >= V_s`)
    under `support_correction` semantics when `allow_wider_teacher=True`.

    Returns:
        `(prompt_t, response_t)` as 1D `torch.int64` tensors on CPU (or their input device).
    """
    import torch

    v_s = validate_positive_int(student_vocab_size, "student_vocab_size")
    tag = "" if trajectory_id is None else f" on q={trajectory_id!r}"

    prompt_t = _coerce_int_ids_1d(prompt_ids, f"prompt_ids{tag}", allow_empty=False)
    resp_t = _coerce_int_ids_1d(response_ids, f"response_ids{tag}", allow_empty=False)

    if int(prompt_t.min().item()) < 0 or int(prompt_t.max().item()) >= v_s:
        raise ValueError(f"Out-of-range prompt token ID for vocab={v_s}{tag}")
    if int(resp_t.min().item()) < 0 or int(resp_t.max().item()) >= v_s:
        raise ValueError(f"Out-of-range response token ID for vocab={v_s}{tag}")

    if teacher_hidden.ndim != 2 or teacher_head_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D teacher_hidden/teacher_head_weight{tag}, got "
            f"{tuple(teacher_hidden.shape)} / {tuple(teacher_head_weight.shape)}"
        )
    r_len = int(resp_t.numel())
    if int(teacher_hidden.shape[0]) != r_len:
        raise ValueError(f"teacher_hidden len {int(teacher_hidden.shape[0])} != response len {r_len}{tag}")
    if int(teacher_hidden.shape[1]) != int(teacher_head_weight.shape[1]):
        raise ValueError(
            f"teacher_hidden dim {int(teacher_hidden.shape[1])} != head dim {int(teacher_head_weight.shape[1])}{tag}"
        )
    v_t = int(teacher_head_weight.shape[0])
    if v_t < v_s:
        raise ValueError(f"Teacher vocab {v_t} < student vocab {v_s}{tag}")
    if v_t > v_s and not allow_wider_teacher:
        raise ValueError(f"Teacher vocab {v_t} != student vocab {v_s} (allow_wider_teacher=False){tag}")

    if check_finite and not bool(torch.isfinite(teacher_hidden).all().item()):
        raise FloatingPointError(f"Non-finite teacher_hidden{tag}")

    if illegal_mask is not None:
        if illegal_mask.ndim != 1 or int(illegal_mask.shape[0]) != v_s or illegal_mask.dtype != torch.bool:
            raise ValueError(
                f"illegal_mask must be 1D torch.bool of shape ({v_s},), got {illegal_mask.shape}/{illegal_mask.dtype}"
            )
        if bool(illegal_mask[resp_t.to(device=illegal_mask.device)].any().item()):
            raise ValueError(f"Response contains illegal token ID(s){tag}")

    return prompt_t, resp_t


# ---------------------------------------------------------------------------
# Audited Logit Projections (Delegating to `verl.utils.linear.project`)
# ---------------------------------------------------------------------------


def project_student_logits(hs: torch.Tensor, s_head: torch.Tensor) -> torch.Tensor:
    """Project 2D hidden states `[C, H]` to logits `[C, V]` with audited precision.

    Delegates CUDA BF16/FP16 (`hidden.dtype == weight.dtype`) to
    `verl.utils.linear.project` (outputting FP32), and preserves native FP32/FP64.
    """
    import torch
    import torch.nn.functional as F

    from verl.utils.linear import project as verl_project

    if hs.ndim != 2 or s_head.ndim != 2 or hs.shape[1] != s_head.shape[1]:
        raise ValueError(f"Expected aligned 2D hidden/head, got {tuple(hs.shape)} / {tuple(s_head.shape)}")

    if hs.dtype == torch.float64 or s_head.dtype == torch.float64:
        return F.linear(hs.to(torch.float64), s_head.to(torch.float64)).contiguous()
    if hs.dtype == s_head.dtype:
        out = verl_project(hs, s_head)
        return out.float().contiguous() if out.dtype != torch.float32 else out.contiguous()
    return F.linear(hs.float(), s_head.float()).contiguous()


def project_pair_logits(
    hs: torch.Tensor,
    s_head: torch.Tensor,
    ht: torch.Tensor,
    t_head: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project aligned student and teacher hidden-state chunks to logits."""
    import torch
    import torch.nn.functional as F

    if hs.ndim != 2 or ht.ndim != 2 or hs.shape[0] != ht.shape[0]:
        raise ValueError(
            f"Expected aligned 2D student/teacher hidden states, got {tuple(hs.shape)} / {tuple(ht.shape)}"
        )
    if hs.dtype == torch.float64 or s_head.dtype == torch.float64:
        zs = F.linear(hs.to(torch.float64), s_head.to(torch.float64)).contiguous()
        zt = F.linear(ht.to(torch.float64), t_head.to(torch.float64)).contiguous()
        return zs, zt
    return project_student_logits(hs, s_head), project_student_logits(ht, t_head)


# ---------------------------------------------------------------------------
# Core Distribution & Loss Primitives (verl-Backed)
# ---------------------------------------------------------------------------


def _resolve_stop_ids(
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap,
    vocab_size: int,
    device: torch.device,
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Validate explicit stop token IDs (`>= 2` distinct IDs inside `[0, vocab_size)`)."""
    from verl.trainer.distillation.termination import TerminationActionMap

    if isinstance(stop_ids, TerminationActionMap):
        if stop_ids.vocab != vocab_size:
            raise ValueError(f"TerminationActionMap vocab {stop_ids.vocab} != {vocab_size}")
        ids_t = stop_ids.stop.to(device=device, dtype=torch.long)
        return tuple(int(i) for i in ids_t.tolist()), ids_t

    ids_t = _coerce_int_ids_1d(stop_ids, "stop_ids", allow_empty=False, device=device)
    if int(ids_t.min().item()) < 0 or int(ids_t.max().item()) >= vocab_size:
        raise ValueError(f"stop_ids out of range [0, {vocab_size})")
    ids_sorted = tuple(sorted(set(int(i) for i in ids_t.tolist())))
    if len(ids_sorted) != int(ids_t.numel()):
        raise ValueError("stop_ids must contain distinct token IDs")
    if len(ids_sorted) < 2:
        raise ValueError(f"stop_ids requires at least 2 distinct token IDs, got {ids_sorted!r}")
    return ids_sorted, ids_t.new_tensor(ids_sorted)


def stable_rkl_rows(
    zs: torch.Tensor,
    zt: torch.Tensor,
    *,
    precision: str = "fp32_fast",
    need_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact stable reverse KL `KL(p || q)` and optional logit gradient via `verl`.

    Supports wider teacher vocabularies (`V_t >= V_s`) via `support_correction`.
    Returns `(values_fp64 [N], grad [N, V_s] | None)`.
    """
    import torch

    from verl.trainer.distillation.numerics import kl_rows as verl_kl_rows
    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import support_correction

    validate_precision(precision)
    v_s, v_t = _validate_logit_pair(zs, zt)

    if precision == "fp32_fast" and zs.is_cuda and zs.dtype == torch.float32 and zt.dtype == torch.float32:
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        zs_c = zs.contiguous()
        zt_shared = zt[:, :v_s].contiguous()
        val, grad, _ = weighted_rows(zs_c, difference(zs_c, zt_shared), torch.float32, gradient=need_grad)
        val64 = val.double()
        if v_t > v_s:
            val64 = val64 + support_correction(zt.double(), v_s)
        return val64, grad

    s64, t64 = zs.double(), zt.double()
    if need_grad:
        val, grad = verl_kl_rows(s64, t64)
        return val.double(), grad.double()
    return verl_kl_values(s64, t64).double(), None


def stable_fkl_rows(
    zs: torch.Tensor,
    zt: torch.Tensor,
    *,
    precision: str = "fp32_fast",
    need_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact stable forward KL `KL(q(.|V_s) || p)` and optional `expm1` gradient via `verl`.

    Preserves `verl.trainer.distillation.forward_vocab.forward_rows` `expm1`
    compensated gradient and zero-sum pivot reconstruction.
    Returns `(values_fp64 [N], grad [N, V_s] | None)`.
    """
    import torch

    from verl.trainer.distillation.forward_vocab import forward_rows as verl_forward_rows
    from verl.trainer.distillation.numerics import kl_values as verl_kl_values

    validate_precision(precision)
    v_s, v_t = _validate_logit_pair(zs, zt)
    zt_shared = zt[:, :v_s]
    extra = zt[:, v_s:] if v_t > v_s else None

    if precision == "fp32_fast" and zs.is_cuda and zs.dtype == torch.float32 and zt.dtype == torch.float32:
        triton_mod = _load_triton_backend()
        if triton_mod is not None and hasattr(triton_mod, "fused_stable_fkl_rows"):
            return triton_mod.fused_stable_fkl_rows(zs, zt, need_grad=need_grad)
        if need_grad:
            val, grad, _ = verl_forward_rows(
                zs.contiguous(),
                zt_shared.contiguous(),
                None if extra is None else extra.contiguous(),
                fused=True,
                grad_dtype=torch.float32,
            )
            return val.double(), grad
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        zt_c = zt_shared.contiguous()
        val, _, _ = weighted_rows(zt_c, difference(zt_c, zs.contiguous()), torch.float32, gradient=False)
        return val.double(), None

    s64, t64 = zs.double(), zt_shared.double()
    if need_grad:
        ex64 = None if extra is None else extra.double()
        val, grad, _ = verl_forward_rows(s64, t64, ex64, fused=False, grad_dtype=torch.float64)
        return val.double(), grad.double()
    return verl_kl_values(t64, s64).double(), None


def stable_term_rkl_rows(
    zs: torch.Tensor,
    zt: torch.Tensor,
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap,
    *,
    precision: str = "fp32_fast",
    need_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact termination-equivalent coarsened RKL via `TerminationActionMap`.

    Uses `compensated=True` + `difference(..., corrections=...)` + `weighted_rows`
    on CUDA `fp32_fast`, and `compensated=False` + FP64 `verl` `numerics` on
    `fp64_ref`/CPU. Adds exact `support_correction` when `V_t > V_s`.
    """
    import torch

    from verl.trainer.distillation.numerics import kl_rows as verl_kl_rows
    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import support_correction
    from verl.trainer.distillation.termination import TerminationActionMap

    validate_precision(precision)
    v_s, v_t = _validate_logit_pair(zs, zt)
    if isinstance(stop_ids, TerminationActionMap):
        if stop_ids.vocab != v_s:
            raise ValueError(f"TerminationActionMap vocab {stop_ids.vocab} != student vocab {v_s}")
        actions = stop_ids
    else:
        ids_sorted, _ = _resolve_stop_ids(stop_ids, v_s, zs.device)
        actions = TerminationActionMap.create(v_s, ids_sorted, zs.device)

    zt_shared = zt[:, :v_s]
    if precision == "fp32_fast" and zs.is_cuda and zs.dtype == torch.float32 and zt.dtype == torch.float32:
        from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows

        zs_c = zs.contiguous()
        sc, se = actions.coarsen(zs_c, compensated=True)
        tc, te = actions.coarsen(zt_shared.contiguous(), compensated=True)
        val, cg, _ = weighted_rows(sc, difference(sc, tc, corrections=(se, te)), torch.float32, gradient=need_grad)
        grad = actions.expand_gradient(cg, zs_c) if (need_grad and cg is not None) else None
        val64 = val.double()
        if v_t > v_s:
            val64 = val64 + support_correction(zt.double(), v_s)
        return val64, grad

    sc, _ = actions.coarsen(zs, compensated=False)
    tc, _ = actions.coarsen(zt_shared, compensated=False)
    if need_grad:
        val, cg = verl_kl_rows(sc, tc)
        grad = actions.expand_gradient(cg, zs).double()
    else:
        val = verl_kl_values(sc, tc)
        grad = None
    val64 = val.double()
    if v_t > v_s:
        val64 = val64 + support_correction(zt.double(), v_s)
    return val64, grad


def shifted_entropy_rows(
    logits: torch.Tensor,
    *,
    is_illegal: torch.Tensor | None = None,
    tile_vocab: int = 16384,
) -> torch.Tensor:
    """Exact shift-invariant row entropy in FP64 with `p > 0` guarding.

    Shifts each row by its maximum logit `m` BEFORE `exp` and evaluates the
    non-negative pivot-split identity:
        `H(p) = log1p(tail) + sum_{j != piv, w_j > 0} (-w_j * (z_j - m)) / (1 + tail)`
    in tiled FP64, eliminating `+1e4` global logit shift drift while preserving
    `NaN` propagation on invalid (`NaN`, `+inf`, all-`-inf`) rows.
    """
    import torch

    if logits.ndim != 2 or logits.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty logits, got {tuple(logits.shape)}")
    validate_positive_int(tile_vocab, "tile_vocab")

    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if n_rows == 0:
        return torch.empty(0, dtype=torch.float64, device=logits.device)

    if is_illegal is not None:
        if is_illegal.ndim != 1 or int(is_illegal.shape[0]) != vocab or is_illegal.dtype != torch.bool:
            raise ValueError(
                f"is_illegal must be 1D torch.bool of shape ({vocab},), "
                f"got {tuple(is_illegal.shape)}/{is_illegal.dtype}"
            )
        is_illegal = is_illegal.to(device=logits.device)
        if bool(is_illegal.all().item()):
            raise ValueError("All vocabulary tokens are marked illegal")

    if logits.is_cuda and logits.dtype == torch.float32 and is_illegal is None:
        triton_mod = _load_triton_backend()
        if triton_mod is not None and hasattr(triton_mod, "fused_shifted_entropy_rows"):
            return triton_mod.fused_shifted_entropy_rows(logits)

    # First pass over tiles to find exact row max/pivot and detect invalid NaN/+inf entries.
    dev = logits.device
    neg_inf = float("-inf")
    z_max = torch.full((n_rows,), neg_inf, dtype=torch.float64, device=dev)
    piv = torch.zeros(n_rows, dtype=torch.int64, device=dev)
    bad_row = torch.zeros(n_rows, dtype=torch.bool, device=dev)

    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        tile = logits[:, v0:v1].double()
        if is_illegal is not None:
            ill_tile = is_illegal[v0:v1].unsqueeze(0)
            tile = tile.masked_fill(ill_tile, neg_inf)
        bad_row |= torch.isnan(tile).any(dim=-1) | torch.isposinf(tile).any(dim=-1)
        tile_max, tile_arg = tile.max(dim=-1)
        better = tile_max > z_max
        z_max = torch.where(better, tile_max, z_max)
        piv = torch.where(better, tile_arg + v0, piv)

    bad_row |= ~torch.isfinite(z_max)
    safe_z_max = torch.where(bad_row, torch.zeros_like(z_max), z_max).unsqueeze(-1)

    tail = torch.zeros(n_rows, dtype=torch.float64, device=dev)
    neg_w_s = torch.zeros(n_rows, dtype=torch.float64, device=dev)
    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        tile = logits[:, v0:v1].double()
        if is_illegal is not None:
            tile = tile.masked_fill(is_illegal[v0:v1].unsqueeze(0), neg_inf)
        shifted = tile - safe_z_max
        w = shifted.exp()
        col = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        is_piv = col == piv.unsqueeze(-1)
        tail.add_(torch.where(is_piv, torch.zeros_like(w), w).sum(dim=-1))
        # Guard w > 0 and finite shifted so 0 * (-inf) never produces NaN on masked entries.
        term = torch.where((w > 0.0) & torch.isfinite(shifted), -w * shifted, torch.zeros_like(w))
        neg_w_s.add_(term.sum(dim=-1))

    ent = torch.log1p(tail) + neg_w_s / (1.0 + tail)
    return torch.where(bad_row, torch.full_like(ent, float("nan")), ent)


def masked_policy_kl_rows(
    zs: torch.Tensor,
    zt: torch.Tensor,
    illegal_ids: Sequence[int] | torch.Tensor | None = (),
    *,
    precision: str = "fp32_fast",
    modes: Sequence[str] = ("rkl", "fkl"),
) -> dict[str, torch.Tensor]:
    """Exact policy-matched KL over legal support via deduplicated slicing + `verl` kernels.

    Eliminates negative-KL cancellation (e.g. `-5.55e-17` on `s=[0,0,50], t=[0,1e-9,50]`
    with `illegal_ids=[2]` becomes exact `+1.25e-19`).
    """
    import torch

    validate_precision(precision)
    v_s, _ = _validate_logit_pair(zs, zt)
    modes_t = tuple(modes)
    valid_modes = {"rkl", "fkl"}
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"modes must be a non-empty subset of {sorted(valid_modes)}, got {modes!r}")

    is_illegal = build_illegal_mask(v_s, illegal_ids, device=zs.device)
    n_illegal = int(is_illegal.sum().item())
    if n_illegal >= v_s:
        raise ValueError("No legal tokens remain after applying illegal_ids")

    if n_illegal == 0:
        zs_leg = zs
        zt_leg = zt[:, :v_s]
    else:
        legal_len = v_s - n_illegal
        # Fast contiguous prefix slice (common case: padded vocabulary tail).
        if not bool(is_illegal[:legal_len].any().item()):
            zs_leg = zs[:, :legal_len].contiguous()
            zt_leg = zt[:, :legal_len].contiguous()
        else:
            legal_ids = torch.nonzero(~is_illegal, as_tuple=False).squeeze(-1)
            zs_leg = zs.index_select(1, legal_ids).contiguous()
            zt_leg = zt.index_select(1, legal_ids).contiguous()

    out: dict[str, torch.Tensor] = {}
    if "rkl" in modes_t:
        out["rkl"] = stable_rkl_rows(zs_leg, zt_leg, precision=precision, need_grad=False)[0]
    if "fkl" in modes_t:
        out["fkl"] = stable_fkl_rows(zs_leg, zt_leg, precision=precision, need_grad=False)[0]
    return out


def distribution_distances(
    zs: torch.Tensor,
    zt: torch.Tensor,
    *,
    precision: str = "fp32_fast",
) -> dict[str, torch.Tensor]:
    """`verl`-backed full-vocabulary RKL, FKL, JS, TV, entropies, and extra teacher mass.

    Replaces naive `core/metrics.py` with shift-invariant, non-negative FP64 metrics
    supporting wider teacher vocabularies (`V_t >= V_s`).
    """
    import torch

    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax
    from verl.trainer.distillation.numerics import support_correction

    validate_precision(precision)
    v_s, v_t = _validate_logit_pair(zs, zt)

    rkl, _ = stable_rkl_rows(zs, zt, precision=precision, need_grad=False)
    fkl, _ = stable_fkl_rows(zs, zt, precision=precision, need_grad=False)
    student_entropy = shifted_entropy_rows(zs)
    teacher_entropy = shifted_entropy_rows(zt)

    s64, t64 = zs.double(), zt.double()
    lp = verl_log_softmax(s64)
    lq = verl_log_softmax(t64)
    p = lp.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    q = lq.exp()
    q = q / q.sum(dim=-1, keepdim=True)

    log2 = math.log(2.0)
    lm_shared = torch.logaddexp(lp, lq[:, :v_s]) - log2
    if v_t > v_s:
        corr = support_correction(t64, v_s)
        extra_teacher_mass = -torch.expm1(-corr)
        lm_full = torch.cat((lm_shared, lq[:, v_s:] - log2), dim=-1)
        js = 0.5 * (verl_kl_values(lp, lm_full) + verl_kl_values(lq, lm_full))
        tv = 0.5 * ((p - q[:, :v_s]).abs().sum(dim=-1) + extra_teacher_mass)
    else:
        extra_teacher_mass = torch.zeros(zs.shape[0], dtype=torch.float64, device=zs.device)
        js = 0.5 * (verl_kl_values(lp, lm_shared) + verl_kl_values(lq, lm_shared))
        tv = 0.5 * (p - q).abs().sum(dim=-1)

    return {
        "rkl": rkl,
        "fkl": fkl,
        "js": js,
        "tv": tv,
        "student_entropy": student_entropy,
        "teacher_entropy": teacher_entropy,
        "extra_teacher_mass": extra_teacher_mass,
    }


def _extract_head_weight(model_or_head: Any) -> torch.Tensor:
    """Resolve output projection weight `[V, H]` from a Tensor, Linear, or CausalLM module."""
    import torch

    if isinstance(model_or_head, torch.Tensor):
        weight = model_or_head
    elif hasattr(model_or_head, "get_output_embeddings") and callable(model_or_head.get_output_embeddings):
        out_emb = model_or_head.get_output_embeddings()
        if out_emb is None or not hasattr(out_emb, "weight"):
            raise ValueError("model_or_head.get_output_embeddings() returned no weight")
        weight = out_emb.weight
    elif hasattr(model_or_head, "weight") and isinstance(model_or_head.weight, torch.Tensor):
        weight = model_or_head.weight
    else:
        raise TypeError(f"Expected Tensor, Linear, or CausalLM module, got {type(model_or_head).__name__}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D head weight, got shape {tuple(weight.shape)}")
    return weight


def chunked_rkl_backward(
    model_or_head: Any,
    hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_head: Any,
    *,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    denominator: float | None = None,
    row_weights: torch.Tensor | None = None,
    mode: str = "rkl",
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap | None = None,
    backward_hidden: bool = True,
) -> float:
    """Chunked full-vocabulary RKL/FKL/term-RKL backward using `verl` kernels + `vjp.add_product`.

    Replaces naive `backends/hf_rkl.py` without materializing `[N, V]` autograd
    graphs. Properly handles tied and untied output heads, leaf or backbone-attached
    `hidden`, and wider teacher vocabularies (`V_t >= V_s`).

    Returns:
        Scalar total (or weighted/normalized) loss as a Python `float`.
    """
    import torch

    from verl.trainer.distillation.termination import TerminationActionMap
    from verl.trainer.distillation.vjp import add_product

    validate_positive_int(chunk_size, "chunk_size")
    validate_precision(precision)
    if mode not in ("rkl", "fkl", "term_rkl"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'rkl', 'fkl', or 'term_rkl'")
    if denominator is not None:
        invalid_denom = (
            isinstance(denominator, bool)
            or not isinstance(denominator, int | float)
            or not math.isfinite(float(denominator))
            or float(denominator) <= 0.0
        )
        if invalid_denom:
            raise ValueError(f"denominator must be a finite positive scalar, got {denominator!r}")

    s_head = _extract_head_weight(model_or_head)
    t_head = _extract_head_weight(teacher_head).detach()

    if hidden.ndim != 2 or teacher_hidden.ndim != 2:
        raise ValueError(f"Expected 2D hidden tensors, got {tuple(hidden.shape)} / {tuple(teacher_hidden.shape)}")
    n_tok = int(hidden.shape[0])
    if int(teacher_hidden.shape[0]) != n_tok:
        raise ValueError(f"Row mismatch: hidden={tuple(hidden.shape)} vs teacher_hidden={tuple(teacher_hidden.shape)}")
    if int(hidden.shape[1]) != int(s_head.shape[1]):
        raise ValueError(f"Hidden dim {int(hidden.shape[1])} != student head dim {int(s_head.shape[1])}")
    if int(teacher_hidden.shape[1]) != int(t_head.shape[1]):
        raise ValueError(
            f"Teacher hidden dim {int(teacher_hidden.shape[1])} != teacher head dim {int(t_head.shape[1])}"
        )
    v_s, v_t = int(s_head.shape[0]), int(t_head.shape[0])
    if v_t < v_s:
        raise ValueError(f"Teacher vocab {v_t} < student vocab {v_s}")

    if row_weights is not None:
        if row_weights.ndim != 1 or int(row_weights.shape[0]) != n_tok:
            raise ValueError(f"row_weights must have shape ({n_tok},), got {tuple(row_weights.shape)}")
        if not bool(torch.isfinite(row_weights).all().item()):
            raise FloatingPointError("Non-finite row_weights in chunked_rkl_backward")

    if n_tok == 0:
        return 0.0

    dev = hidden.device
    s_head_det = s_head.detach()
    hs_det = hidden.detach()
    ht_dev = teacher_hidden.detach().to(device=dev)
    t_head_dev = t_head.to(device=dev)
    rw_dev = None if row_weights is None else row_weights.detach().to(device=dev, dtype=torch.float64)
    inv_denom = 1.0 if denominator is None else (1.0 / float(denominator))

    actions = None
    if mode == "term_rkl":
        if stop_ids is None:
            raise ValueError("mode='term_rkl' requires explicit stop_ids")
        if isinstance(stop_ids, TerminationActionMap):
            if stop_ids.vocab != v_s:
                raise ValueError(f"TerminationActionMap vocab {stop_ids.vocab} != student vocab {v_s}")
            actions = stop_ids
        else:
            ids_sorted, _ = _resolve_stop_ids(stop_ids, v_s, dev)
            actions = TerminationActionMap.create(v_s, ids_sorted, dev)

    acc_dtype = (
        torch.float64
        if (precision == "fp64_ref" or hidden.dtype == torch.float64 or s_head.dtype == torch.float64)
        else torch.float32
    )
    need_dh = bool(hidden.requires_grad and backward_hidden)
    need_dw = bool(s_head.requires_grad)
    dh = torch.zeros(hidden.shape, dtype=acc_dtype, device=dev) if need_dh else None
    dw = torch.zeros(s_head.shape, dtype=acc_dtype, device=dev) if need_dw else None
    loss_acc = torch.zeros((), dtype=torch.float64, device=dev)

    with torch.no_grad():
        for start in range(0, n_tok, chunk_size):
            end = min(n_tok, start + chunk_size)
            hs_c = hs_det[start:end]
            ht_c = ht_dev[start:end]
            zs, zt = project_pair_logits(hs_c, s_head_det, ht_c, t_head_dev)
            if mode == "rkl":
                vals, gz = stable_rkl_rows(zs, zt, precision=precision, need_grad=(need_dh or need_dw))
            elif mode == "fkl":
                vals, gz = stable_fkl_rows(zs, zt, precision=precision, need_grad=(need_dh or need_dw))
            else:
                assert actions is not None
                vals, gz = stable_term_rkl_rows(zs, zt, actions, precision=precision, need_grad=(need_dh or need_dw))

            if rw_dev is not None:
                w_c = rw_dev[start:end] * inv_denom
                loss_acc.add_((vals * w_c).sum())
                if gz is not None:
                    gz = gz.to(acc_dtype) * w_c.to(acc_dtype).unsqueeze(-1)
            else:
                loss_acc.add_(vals.sum() * inv_denom)
                if gz is not None:
                    gz = gz.to(acc_dtype)
                    if inv_denom != 1.0:
                        gz = gz * inv_denom

            if gz is not None:
                if dh is not None:
                    add_product(dh[start:end], gz, s_head_det)
                if dw is not None:
                    add_product(dw, gz.transpose(0, 1), hs_c)
            del zs, zt, vals, gz

    loss_val = float(loss_acc.item())
    if not math.isfinite(loss_val):
        raise FloatingPointError(f"Non-finite loss in chunked_rkl_backward ({mode})")
    if dh is not None and not bool(torch.isfinite(dh).all().item()):
        raise FloatingPointError(f"Non-finite hidden gradient in chunked_rkl_backward ({mode})")
    if dw is not None and not bool(torch.isfinite(dw).all().item()):
        raise FloatingPointError(f"Non-finite head gradient in chunked_rkl_backward ({mode})")

    # Apply head gradient first; if tied to embed_tokens, `hidden.backward(dh)` adds
    # the embedding contribution into the exact same `s_head.grad` buffer.
    if dw is not None:
        dw_cast = dw.to(dtype=s_head.dtype)
        if s_head.grad is None:
            s_head.grad = dw_cast
        else:
            s_head.grad.add_(dw_cast)
    if dh is not None:
        hidden.backward(dh.to(dtype=hidden.dtype))

    return loss_val


# ---------------------------------------------------------------------------
# Shifted-Pivot Behavior Score & Boolean Illegal Mask (Astra P1-9 Fix)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftedNormalizer:
    """Shifted-pivot unnormalized weights and exact FP64 partition statistics."""

    w_shift: torch.Tensor
    z_sum: torch.Tensor
    z_max: torch.Tensor
    pivot: torch.Tensor
    log_z: torch.Tensor
    is_illegal: torch.Tensor | None = None
    fallback_rows: torch.Tensor | None = None


def build_illegal_mask(
    vocab_size: int,
    illegal_ids: Sequence[int] | torch.Tensor | None,
    *,
    device: Any = None,
) -> torch.Tensor:
    """Construct a sanitized 1D `torch.bool` illegal-token mask of shape `[V]`.

    Deduplicates indices via `torch.unique`, validates bounds `[0, V)`, and
    strictly returns `dtype=torch.bool` (NEVER `uint8` with bitwise `~`).
    """
    import torch

    v = validate_positive_int(vocab_size, "vocab_size")
    dev = torch.device("cpu") if device is None else torch.device(device)
    mask = torch.zeros(v, dtype=torch.bool, device=dev)
    if illegal_ids is None:
        return mask

    ids = _coerce_int_ids_1d(illegal_ids, "illegal_ids", allow_empty=True, device=dev)
    if ids.numel() == 0:
        return mask
    if int(ids.min().item()) < 0 or int(ids.max().item()) >= v:
        raise ValueError(f"illegal_ids out of range [0, {v})")
    unique_ids = torch.unique(ids)
    mask[unique_ids] = True
    return mask


def prepare_shifted_normalizer(
    logits: torch.Tensor,
    *,
    use_fp64_weights: bool | None = None,
) -> ShiftedNormalizer:
    """Build full-vocabulary shifted-pivot normalizer with exact FP64 partition sum.

    Stores unnormalized `w_shift = exp(z - z_max)` (no intermediate FP32 division)
    with `z_sum = 1 + sum_{j != piv} w_j` and `log_z = z_max + log1p(tail)` in FP64.
    """
    import torch

    if logits.ndim != 2 or logits.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty logits, got {tuple(logits.shape)}")

    fp64_w = (logits.dtype == torch.float64) if use_fp64_weights is None else bool(use_fp64_weights)
    z_work = logits.double() if fp64_w else logits.float()
    z_max_k, pivot = z_work.max(dim=-1, keepdim=True)
    w_shift = (z_work - z_max_k).exp()
    tail = w_shift.scatter(-1, pivot, 0.0).sum(dim=-1, dtype=torch.float64)
    z_sum = 1.0 + tail
    z_max = z_max_k.squeeze(-1).double()
    log_z = z_max + torch.log1p(tail)
    return ShiftedNormalizer(
        w_shift=w_shift,
        z_sum=z_sum,
        z_max=z_max,
        pivot=pivot,
        log_z=log_z,
        is_illegal=None,
        fallback_rows=None,
    )


def prepare_behavior_normalizer(
    logits: torch.Tensor,
    is_illegal: torch.Tensor | None,
    *,
    act_ids: torch.Tensor | Sequence[int] | None = None,
    use_fp64_weights: bool | None = None,
    full_normalizer: ShiftedNormalizer | None = None,
) -> ShiftedNormalizer:
    """Build legal-masked behavior normalizer with additive accumulation & safe pivot fallback.

    Enforces:
      - `is_illegal` MUST have `dtype=torch.bool` and shape `[V]` (or `None`).
      - Explicit rejection (`ValueError`) whenever any supplied `act_ids` falls in `is_illegal`.
      - Safe row predicate `safe_t = (~is_illegal[piv_full]) & (mass_ill <= 0.5 * mass_full)`
        evaluated purely on boolean tensors.
      - Safe rows accumulate legal mass additively in FP64 without subtracting `mass_ill`;
        unsafe rows (`~safe_t`) slice and recompute masked `(m_beh, piv_beh)` cleanly so
        large illegal logits cannot cause legal weight underflow.
    """
    import torch

    if logits.ndim != 2 or logits.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty logits, got {tuple(logits.shape)}")
    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])

    if is_illegal is not None:
        if is_illegal.ndim != 1 or int(is_illegal.shape[0]) != vocab or is_illegal.dtype != torch.bool:
            raise ValueError(
                f"is_illegal must be 1D torch.bool of shape ({vocab},), "
                f"got {tuple(is_illegal.shape)}/{is_illegal.dtype}"
            )
        is_illegal = is_illegal.to(device=logits.device)
        if bool(is_illegal.all().item()):
            raise ValueError("All vocabulary tokens are marked illegal")

    if act_ids is not None:
        act_t = _coerce_int_ids_1d(act_ids, "act_ids", allow_empty=(n_rows == 0), device=logits.device)
        if int(act_t.numel()) != n_rows:
            raise ValueError(f"act_ids length {int(act_t.numel())} != batch rows {n_rows}")
        if n_rows > 0 and (int(act_t.min().item()) < 0 or int(act_t.max().item()) >= vocab):
            raise ValueError(f"act_ids out of range [0, {vocab})")
        if is_illegal is not None and n_rows > 0 and bool(is_illegal[act_t].any().item()):
            raise ValueError("Sampled action token ID is marked illegal in is_illegal mask")

    fp64_w = (logits.dtype == torch.float64) if use_fp64_weights is None else bool(use_fp64_weights)
    base = (
        full_normalizer if full_normalizer is not None else prepare_shifted_normalizer(logits, use_fp64_weights=fp64_w)
    )

    if is_illegal is None or not bool(is_illegal.any().item()):
        return ShiftedNormalizer(
            w_shift=base.w_shift,
            z_sum=base.z_sum,
            z_max=base.z_max,
            pivot=base.pivot,
            log_z=base.log_z,
            is_illegal=is_illegal,
            fallback_rows=torch.zeros(n_rows, dtype=torch.bool, device=logits.device),
        )

    piv_1d = base.pivot.squeeze(-1)
    mass_full = base.z_sum
    mass_ill = base.w_shift[:, is_illegal].sum(dim=-1, dtype=torch.float64)
    # Boolean negation (never bitwise ~ on uint8!):
    safe_t = (~is_illegal[piv_1d]) & (mass_ill <= 0.5 * mass_full)
    fallback_rows = ~safe_t

    w_beh = torch.where(is_illegal.unsqueeze(0), torch.zeros_like(base.w_shift), base.w_shift)
    piv_beh = base.pivot.clone()
    z_max_beh = base.z_max.clone()
    # Additive legal-only tail accumulation (zero `mass_full - mass_ill` cancellation):
    tail_beh = w_beh.scatter(-1, piv_beh, 0.0).sum(dim=-1, dtype=torch.float64)
    z_sum_beh = 1.0 + tail_beh
    log_z_beh = z_max_beh + torch.log1p(tail_beh)

    if bool(fallback_rows.any().item()):
        fb_idx = torch.nonzero(fallback_rows, as_tuple=False).squeeze(-1)
        z_fb = logits.index_select(0, fb_idx)
        z_fb = z_fb.double() if fp64_w else z_fb.float()
        z_fb = z_fb.masked_fill(is_illegal.unsqueeze(0), float("-inf"))
        z_max_fb_k, piv_fb = z_fb.max(dim=-1, keepdim=True)
        w_fb = (z_fb - z_max_fb_k).exp()
        tail_fb = w_fb.scatter(-1, piv_fb, 0.0).sum(dim=-1, dtype=torch.float64)
        z_sum_fb = 1.0 + tail_fb
        z_max_fb = z_max_fb_k.squeeze(-1).double()
        log_z_fb = z_max_fb + torch.log1p(tail_fb)

        w_beh.index_copy_(0, fb_idx, w_fb.to(dtype=w_beh.dtype))
        piv_beh.index_copy_(0, fb_idx, piv_fb)
        z_max_beh.index_copy_(0, fb_idx, z_max_fb)
        z_sum_beh.index_copy_(0, fb_idx, z_sum_fb)
        log_z_beh.index_copy_(0, fb_idx, log_z_fb)

    return ShiftedNormalizer(
        w_shift=w_beh,
        z_sum=z_sum_beh,
        z_max=z_max_beh,
        pivot=piv_beh,
        log_z=log_z_beh,
        is_illegal=is_illegal,
        fallback_rows=fallback_rows,
    )


def replay_log_probs(
    logits: torch.Tensor,
    normalizer: ShiftedNormalizer,
    act_ids: torch.Tensor | Sequence[int],
) -> torch.Tensor:
    """Compute exact FP64 replay log-probabilities using the exact same `normalizer` as `xi`."""
    import torch

    if logits.ndim != 2 or logits.shape != normalizer.w_shift.shape:
        raise ValueError(f"logits shape {tuple(logits.shape)} != normalizer shape {tuple(normalizer.w_shift.shape)}")
    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    act_t = _coerce_int_ids_1d(act_ids, "act_ids", allow_empty=(n_rows == 0), device=logits.device)
    if int(act_t.numel()) != n_rows:
        raise ValueError(f"act_ids length {int(act_t.numel())} != rows {n_rows}")
    if n_rows > 0 and (int(act_t.min().item()) < 0 or int(act_t.max().item()) >= vocab):
        raise ValueError(f"act_ids out of range [0, {vocab})")
    if normalizer.is_illegal is not None and n_rows > 0 and bool(normalizer.is_illegal[act_t].any().item()):
        raise ValueError("Sampled action token ID is marked illegal in normalizer.is_illegal")

    z_act = logits.gather(1, act_t.unsqueeze(1)).squeeze(1).double()
    lp = z_act - normalizer.log_z
    if not bool(torch.isfinite(lp).all().item()):
        raise FloatingPointError("Non-finite replay log-probability")
    return lp


def shifted_pivot_mean_rel(
    dz_k: torch.Tensor,
    normalizer: ShiftedNormalizer,
    *,
    tile_vocab: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(dz_piv64 [C, 1], mean_rel [C]) = E_p[dz - dz_pivot]` in tiled FP64."""
    import torch

    if dz_k.ndim != 2 or dz_k.shape != normalizer.w_shift.shape:
        raise ValueError(f"dz_k shape {tuple(dz_k.shape)} != normalizer shape {tuple(normalizer.w_shift.shape)}")
    validate_positive_int(tile_vocab, "tile_vocab")

    dz_piv64 = dz_k.gather(1, normalizer.pivot).double()
    w_shift = normalizer.w_shift
    if dz_k.dtype == torch.float64 and w_shift.dtype == torch.float64:
        num = (w_shift * (dz_k - dz_piv64)).sum(dim=-1)
        return dz_piv64, num / normalizer.z_sum

    vocab = int(dz_k.shape[1])
    num = torch.zeros(dz_k.shape[0], dtype=torch.float64, device=dz_k.device)
    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        num.add_((w_shift[:, v0:v1].double() * (dz_k[:, v0:v1].double() - dz_piv64)).sum(dim=-1))
    return dz_piv64, num / normalizer.z_sum


def compute_shifted_pivot_xi(
    dz_k: torch.Tensor,
    normalizer: ShiftedNormalizer,
    act_ids: torch.Tensor | Sequence[int],
    *,
    audit_c_res: bool = False,
    tile_vocab: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Constant-shift-invariant behavior score `xi` and optional audit residual `|E_pi[xi]|`.

    Promotes BOTH gathered action and pivot tangents to FP64 BEFORE subtracting,
    ensuring `xi == 0` to `<= 1e-15` under `dz = const` and `|E_pi[xi]| <= 1e-15`.
    Skips the redundant second full-vocabulary pass unless `audit_c_res=True`.
    """
    import torch

    if dz_k.ndim != 2 or dz_k.shape != normalizer.w_shift.shape:
        raise ValueError(f"dz_k shape {tuple(dz_k.shape)} != normalizer shape {tuple(normalizer.w_shift.shape)}")
    n_rows, vocab = int(dz_k.shape[0]), int(dz_k.shape[1])
    act_t = _coerce_int_ids_1d(act_ids, "act_ids", allow_empty=(n_rows == 0), device=dz_k.device)
    if int(act_t.numel()) != n_rows:
        raise ValueError(f"act_ids length {int(act_t.numel())} != rows {n_rows}")
    if n_rows > 0 and (int(act_t.min().item()) < 0 or int(act_t.max().item()) >= vocab):
        raise ValueError(f"act_ids out of range [0, {vocab})")
    if normalizer.is_illegal is not None and n_rows > 0 and bool(normalizer.is_illegal[act_t].any().item()):
        raise ValueError("Sampled action token ID is marked illegal in normalizer.is_illegal")

    if dz_k.is_cuda and dz_k.dtype == torch.float32 and not audit_c_res:
        triton_mod = _load_triton_backend()
        if triton_mod is not None and hasattr(triton_mod, "fused_shifted_pivot_xi"):
            return triton_mod.fused_shifted_pivot_xi(dz_k, normalizer, act_t), None

    dz_piv64, mean_rel = shifted_pivot_mean_rel(dz_k, normalizer, tile_vocab=tile_vocab)
    dz_act64 = dz_k.gather(1, act_t.unsqueeze(1)).double()
    xi = (dz_act64 - dz_piv64).squeeze(1) - mean_rel

    if not audit_c_res:
        return xi, None

    w_shift = normalizer.w_shift
    if dz_k.dtype == torch.float64 and w_shift.dtype == torch.float64:
        c_acc = (w_shift * ((dz_k - dz_piv64) - mean_rel.unsqueeze(-1))).sum(dim=-1) / normalizer.z_sum
        return xi, c_acc.abs()

    c_num = torch.zeros(n_rows, dtype=torch.float64, device=dz_k.device)
    for v0 in range(0, vocab, tile_vocab):
        v1 = min(vocab, v0 + tile_vocab)
        c_num.add_(
            (w_shift[:, v0:v1].double() * ((dz_k[:, v0:v1].double() - dz_piv64) - mean_rel.unsqueeze(-1))).sum(dim=-1)
        )
    return xi, (c_num / normalizer.z_sum).abs()


# ---------------------------------------------------------------------------
# Exact Division-Free Stopping Disagreement & Adjoint (Astra P0-4 Fix)
# ---------------------------------------------------------------------------


def _stop_disagreement_terms(
    zs: torch.Tensor,
    zt: torch.Tensor,
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap,
    *,
    normalizer_s: ShiftedNormalizer | None = None,
    normalizer_t: ShiftedNormalizer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP64 `(d_stop, p_s, alpha_s, alpha_t, w_s, stop_ids_t)` without division by `D_stop`.

    Uses the cancellation-free relative identity on `S`:
        `log(alpha_s / alpha_t) = (Delta_s - E_alpha[Delta]) + KL(alpha_s || alpha_t)`
    where `Delta = relative_difference(z_{s,S}, z_{t,S}, piv_S)` and `KL(alpha_s || alpha_t)`
    comes from `verl.trainer.distillation.numerics.kl_values`. This keeps full 16-digit
    precision at `alpha == beta + 1e-8` and evaluates identically to `0.0` at `alpha == beta`
    and `P_S == 0`.
    """
    import torch

    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax
    from verl.trainer.distillation.numerics import relative_difference

    v_s, _ = _validate_logit_pair(zs, zt)
    if normalizer_s is not None and normalizer_s.w_shift.shape != zs.shape:
        raise ValueError(f"normalizer_s shape {tuple(normalizer_s.w_shift.shape)} != zs shape {tuple(zs.shape)}")
    if normalizer_t is not None and normalizer_t.w_shift.shape != zt.shape:
        raise ValueError(f"normalizer_t shape {tuple(normalizer_t.w_shift.shape)} != zt shape {tuple(zt.shape)}")

    _, stop_ids_t = _resolve_stop_ids(stop_ids, v_s, zs.device)
    s_stop = zs.index_select(1, stop_ids_t).double()
    t_stop = zt.index_select(1, stop_ids_t).double()

    log_alpha = verl_log_softmax(s_stop)
    log_beta = verl_log_softmax(t_stop)
    alpha_s = log_alpha.exp()
    alpha_s = alpha_s / alpha_s.sum(dim=-1, keepdim=True)
    alpha_t = log_beta.exp()
    alpha_t = alpha_t / alpha_t.sum(dim=-1, keepdim=True)

    cond_kl = verl_kl_values(s_stop, t_stop).double()

    if normalizer_s is not None:
        lzs = normalizer_s.log_z
        p_on_stop = normalizer_s.w_shift.index_select(1, stop_ids_t).double() / normalizer_s.z_sum.unsqueeze(-1)
        p_s = p_on_stop.sum(dim=-1)
    else:
        lzs = zs.double().logsumexp(dim=-1)
        p_on_stop = (s_stop - lzs.unsqueeze(-1)).exp()
        p_s = (s_stop.logsumexp(dim=-1) - lzs).exp()

    # Exact cancellation-free log(alpha_s / alpha_t) on S:
    piv_stop = s_stop.argmax(dim=-1, keepdim=True)
    delta = relative_difference(s_stop, t_stop, piv_stop)
    mean_delta = (alpha_s * delta).sum(dim=-1, keepdim=True)
    log_ratio = (delta - mean_delta) + cond_kl.unsqueeze(-1)

    d_stop = torch.where(p_s > 0.0, p_s * cond_kl, torch.zeros_like(p_s))
    w_s = torch.where(p_on_stop > 0.0, p_on_stop * log_ratio, torch.zeros_like(p_on_stop))
    return d_stop, p_s, alpha_s, alpha_t, w_s, stop_ids_t


def direct_conditional_stop_disagreement(
    zs: torch.Tensor,
    zt: torch.Tensor,
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap,
    *,
    normalizer_s: ShiftedNormalizer | None = None,
    normalizer_t: ShiftedNormalizer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 conditional stopping disagreement `(d_stop, p_s, alpha_s, alpha_t)`.

    Reuses `normalizer_s` when provided to avoid redundant full-vocab logsumexp.
    """
    d_stop, p_s, alpha_s, alpha_t, _, _ = _stop_disagreement_terms(
        zs, zt, stop_ids, normalizer_s=normalizer_s, normalizer_t=normalizer_t
    )
    return d_stop, p_s, alpha_s, alpha_t


def disagreement_directional_derivative(
    zs: torch.Tensor,
    zt: torch.Tensor,
    dz_k: torch.Tensor,
    stop_ids: Sequence[int] | torch.Tensor | TerminationActionMap,
    *,
    normalizer_s: ShiftedNormalizer | None = None,
    normalizer_t: ShiftedNormalizer | None = None,
    tile_vocab: int = 16384,
) -> torch.Tensor:
    """Exact division-free directional derivative `<g_dis, dz>` of stopping disagreement.

    Evaluates the exact identity WITHOUT dividing by `D_stop`:
        `<g_dis, dz> = sum_{s in S} w_{S,s} (dz_s - dz_c) - D_stop * sum_{j != c} p_j (dz_j - dz_c)`
    where `w_{S,s} = p_s * log(alpha_s / beta_s)` and `c` is the student pivot.
    Explicitly guards `P_S == 0`, `alpha == beta`, `alpha == beta + 1e-8`, and `D_stop == 0`.

    Accepts `dz_k` of shape `[C, V_s]` (returning `[C]`) or `[K, C, V_s]` (returning `[K, C]`).
    """
    import torch

    d_stop, _, _, _, w_s, stop_ids_t = _stop_disagreement_terms(
        zs, zt, stop_ids, normalizer_s=normalizer_s, normalizer_t=normalizer_t
    )
    norm_s = normalizer_s if normalizer_s is not None else prepare_shifted_normalizer(zs)

    def _one_dir(dz_2d: torch.Tensor) -> torch.Tensor:
        dz_piv64, mean_rel = shifted_pivot_mean_rel(dz_2d, norm_s, tile_vocab=tile_vocab)
        dz_stop_rel = dz_2d.index_select(1, stop_ids_t).double() - dz_piv64
        sparse_term = (w_s * dz_stop_rel).sum(dim=-1)
        dense_term = torch.where(d_stop != 0.0, d_stop * mean_rel, torch.zeros_like(d_stop))
        return sparse_term - dense_term

    if dz_k.ndim == 2:
        return _one_dir(dz_k)
    if dz_k.ndim == 3:
        if dz_k.shape[1:] != zs.shape:
            raise ValueError(f"Expected dz_k shape [K, {zs.shape[0]}, {zs.shape[1]}], got {tuple(dz_k.shape)}")
        n_dirs = int(dz_k.shape[0])
        if n_dirs == 0:
            return torch.empty((0, zs.shape[0]), dtype=torch.float64, device=zs.device)
        return torch.stack([_one_dir(dz_k[k]) for k in range(n_dirs)], dim=0)
    raise ValueError(f"Expected 2D [C, V] or 3D [K, C, V] dz_k, got {tuple(dz_k.shape)}")


# ---------------------------------------------------------------------------
# Signed FP64 Gauss-Newton Hessian Contraction (R2 P1-8 Fix)
# ---------------------------------------------------------------------------


def _normalize_dz_collection(
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    expected_shape: tuple[int, int],
) -> list[torch.Tensor]:
    """Normalize `[K, C, V]` tensor or sequence of `[C, V]` tensors to a list."""
    import torch

    if isinstance(dz_k, torch.Tensor):
        if dz_k.ndim != 3 or tuple(dz_k.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected 3D dz_k of shape [K, {expected_shape[0]}, {expected_shape[1]}], got {tuple(dz_k.shape)}"
            )
        return [dz_k[i] for i in range(int(dz_k.shape[0]))]
    dz_list = list(dz_k)
    for idx, t in enumerate(dz_list):
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or tuple(t.shape) != expected_shape:
            raise ValueError(f"dz_k[{idx}] must be 2D of shape {expected_shape}")
    return dz_list


def rkl_gn_hessian_chunk(
    zs: torch.Tensor,
    zt: torch.Tensor,
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    *,
    normalizer_s: ShiftedNormalizer | None = None,
    rkl_grad: torch.Tensor | None = None,
    precision: str = "fp32_fast",
    reduce: str = "none",
    tile_vocab: int = 16384,
) -> torch.Tensor:
    """Signed FP64 RKL logit-pullback Hessian `H_{ij} = sum_v (p_v + g_{rkl,v}) u_i u_j`.

    Uses the exact signed weight `w_rkl / Z_full = p + g_rkl` directly in tiled FP64
    accumulation (NEVER `sqrt` weighted Gram, because `p + g_rkl` can be negative
    and RKL is non-convex in logit space).

    Args:
        zs: Student logits `[C, V_s]`.
        zt: Teacher logits `[C, V_t]` with `V_t >= V_s`.
        dz_k: Tangent logits `[K, C, V_s]` or sequence of `K` `[C, V_s]` tensors.
        normalizer_s: Optional precomputed student `ShiftedNormalizer`.
        rkl_grad: Optional precomputed RKL logit gradient `[C, V_s]`.
        precision: `'fp32_fast'` or `'fp64_ref'`.
        reduce: `'none'` returns `[C, K, K]`, `'sum'` returns `[K, K]`.
        tile_vocab: Vocabulary tile width for bounded-memory FP64 accumulation.
    """
    import torch

    validate_precision(precision)
    validate_positive_int(tile_vocab, "tile_vocab")
    if reduce not in ("none", "sum"):
        raise ValueError(f"reduce must be 'none' or 'sum', got {reduce!r}")

    v_s, _ = _validate_logit_pair(zs, zt)
    chunk_len = int(zs.shape[0])
    dz_list = _normalize_dz_collection(dz_k, (chunk_len, v_s))
    k_count = len(dz_list)

    if k_count == 0:
        shape = (0, 0) if reduce == "sum" else (chunk_len, 0, 0)
        return torch.empty(shape, dtype=torch.float64, device=zs.device)

    use_fp64 = (precision == "fp64_ref") or (zs.dtype == torch.float64)
    norm_s = normalizer_s if normalizer_s is not None else prepare_shifted_normalizer(zs, use_fp64_weights=use_fp64)
    if norm_s.w_shift.shape != zs.shape:
        raise ValueError(f"normalizer_s shape {tuple(norm_s.w_shift.shape)} != zs shape {tuple(zs.shape)}")

    if rkl_grad is None:
        _, g_rkl = stable_rkl_rows(zs, zt, precision=precision, need_grad=True)
        assert g_rkl is not None
    else:
        if rkl_grad.shape != zs.shape:
            raise ValueError(f"rkl_grad shape {tuple(rkl_grad.shape)} != zs shape {tuple(zs.shape)}")
        g_rkl = rkl_grad

    if zs.is_cuda and zs.dtype == torch.float32 and precision == "fp32_fast":
        triton_mod = _load_triton_backend()
        if triton_mod is not None and hasattr(triton_mod, "fused_rkl_gn_hessian_chunk"):
            h_tok = triton_mod.fused_rkl_gn_hessian_chunk(zs, g_rkl, dz_list, norm_s)
            return h_tok.sum(dim=0) if reduce == "sum" else h_tok

    dz_pivs: list[torch.Tensor] = []
    mean_rels: list[torch.Tensor] = []
    for k in range(k_count):
        piv64, mean_rel = shifted_pivot_mean_rel(dz_list[k], norm_s, tile_vocab=tile_vocab)
        dz_pivs.append(piv64)
        mean_rels.append(mean_rel.unsqueeze(-1))

    out = torch.zeros((chunk_len, k_count, k_count), dtype=torch.float64, device=zs.device)
    inv_z_sum = (1.0 / norm_s.z_sum).unsqueeze(-1)
    for v0 in range(0, v_s, tile_vocab):
        v1 = min(v_s, v0 + tile_vocab)
        p_tile = norm_s.w_shift[:, v0:v1].double() * inv_z_sum
        w_tile = p_tile + g_rkl[:, v0:v1].double()
        u_tiles = [(dz_list[k][:, v0:v1].double() - dz_pivs[k]) - mean_rels[k] for k in range(k_count)]
        for i in range(k_count):
            wi = w_tile * u_tiles[i]
            for j in range(i, k_count):
                out[:, i, j].add_((wi * u_tiles[j]).sum(dim=-1))

    for i in range(k_count):
        for j in range(i + 1, k_count):
            out[:, j, i] = out[:, i, j]
    return out.sum(dim=0) if reduce == "sum" else out


def fkl_gn_hessian_chunk(
    zs: torch.Tensor,
    dz_k: torch.Tensor | Sequence[torch.Tensor],
    *,
    normalizer_s: ShiftedNormalizer | None = None,
    precision: str = "fp32_fast",
    reduce: str = "none",
    tile_vocab: int = 16384,
) -> torch.Tensor:
    """Exact FP64 FKL Fisher/Gauss-Newton Hessian `H_{ij} = sum_v p_v u_i u_j`."""
    import torch

    validate_precision(precision)
    validate_positive_int(tile_vocab, "tile_vocab")
    if reduce not in ("none", "sum"):
        raise ValueError(f"reduce must be 'none' or 'sum', got {reduce!r}")
    if zs.ndim != 2 or zs.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty logits, got {tuple(zs.shape)}")

    chunk_len, v_s = int(zs.shape[0]), int(zs.shape[1])
    dz_list = _normalize_dz_collection(dz_k, (chunk_len, v_s))
    k_count = len(dz_list)
    if k_count == 0:
        shape = (0, 0) if reduce == "sum" else (chunk_len, 0, 0)
        return torch.empty(shape, dtype=torch.float64, device=zs.device)

    use_fp64 = (precision == "fp64_ref") or (zs.dtype == torch.float64)
    norm_s = normalizer_s if normalizer_s is not None else prepare_shifted_normalizer(zs, use_fp64_weights=use_fp64)
    if norm_s.w_shift.shape != zs.shape:
        raise ValueError(f"normalizer_s shape {tuple(norm_s.w_shift.shape)} != zs shape {tuple(zs.shape)}")

    dz_pivs: list[torch.Tensor] = []
    mean_rels: list[torch.Tensor] = []
    for k in range(k_count):
        piv64, mean_rel = shifted_pivot_mean_rel(dz_list[k], norm_s, tile_vocab=tile_vocab)
        dz_pivs.append(piv64)
        mean_rels.append(mean_rel.unsqueeze(-1))

    out = torch.zeros((chunk_len, k_count, k_count), dtype=torch.float64, device=zs.device)
    inv_z_sum = (1.0 / norm_s.z_sum).unsqueeze(-1)
    for v0 in range(0, v_s, tile_vocab):
        v1 = min(v_s, v0 + tile_vocab)
        p_tile = norm_s.w_shift[:, v0:v1].double() * inv_z_sum
        u_tiles = [(dz_list[k][:, v0:v1].double() - dz_pivs[k]) - mean_rels[k] for k in range(k_count)]
        for i in range(k_count):
            wi = p_tile * u_tiles[i]
            for j in range(i, k_count):
                out[:, i, j].add_((wi * u_tiles[j]).sum(dim=-1))

    for i in range(k_count):
        for j in range(i + 1, k_count):
            out[:, j, i] = out[:, i, j]
    return out.sum(dim=0) if reduce == "sum" else out


__all__ = [
    "ShiftedNormalizer",
    "build_illegal_mask",
    "chunked_rkl_backward",
    "compute_shifted_pivot_xi",
    "direct_conditional_stop_disagreement",
    "disagreement_directional_derivative",
    "distribution_distances",
    "fkl_gn_hessian_chunk",
    "has_triton_vocab_kernels",
    "masked_policy_kl_rows",
    "prepare_behavior_normalizer",
    "prepare_shifted_normalizer",
    "project_pair_logits",
    "project_student_logits",
    "replay_log_probs",
    "reset_triton_backend_cache",
    "rkl_gn_hessian_chunk",
    "shifted_entropy_rows",
    "shifted_pivot_mean_rel",
    "stable_fkl_rows",
    "stable_rkl_rows",
    "stable_term_rkl_rows",
    "validate_positive_int",
    "validate_precision",
    "validate_trajectory_tensors",
]
