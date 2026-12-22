# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""v2.3 FP32 Cross-Policy 1D Phase-Portrait, Loss-Barrier & Finite-Chord Feedback Probe.

Thin chord-geometry orchestrator built on `fp32_probe_core.py` (zero duplicated GPU/vLLM/gradient logic):
  1. True FP32 weight interpolation (`real_a`, `perp_error`) staged in `/dev/shm` with bit-exact reload checks.
  2. Production-parity 16,384-token rollouts via 8-GPU persistent vLLM (`TRITON_ATTN`, GPU vocab mask).
  3. Full cross-policy semi-gradient matrix `V(alpha, beta)` reporting BOTH token-weighted and
     question-equal-weighted four-corner finite-chord secant ratios `r_u^sec = -D_beta / D_alpha`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import shutil
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import (
    CANONICAL_PANEL,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    INST_BASE_MODEL,
    MODELS_ROOT,
    NESTED_HORIZONS,
    RAW_BASE_MODEL,
    REP_MAX_PATTERN,
    REP_MIN_COUNT,
    REP_MIN_PATTERN,
    STOP_TOKEN_IDS,
    TEACHER_MODEL,
    BasinVLLMWorkerExtension,
    ProductionSamplingLogitsProcessor,
    RolloutSpec,
    _sanitize_json,
    apply_linear_weights_inplace,
    assert_finite_core,
    atomic_write_json,
    build_illegal_token_ids,
    cache_teacher_hiddens_parallel,
    check_vllm_tail_repetition,
    checkpoint_fingerprint,
    classify_param_group,
    compute_linear_fidelity,
    compute_nested_horizon_rollout_stats,
    compute_phase1_shard_count,
    configure_cpu_worker_threads,
    derive_question_seed,
    evaluate_bank_multi_dir,
    export_linear_checkpoint_to_shm,
    extract_vllm_model_weight_sample,
    file_sha256,
    load_fp32_student_with_efficient_attn,
    load_frozen_panel,
    load_lm_head_weight_bf16,
    load_rollouts_gz,
    load_state_dict_f32_cpu,
    normalize_vllm_completion,
    paired_question_mean_bootstrap_ci,
    paired_question_mean_diff_bootstrap_ci,
    paired_ratio_bootstrap_ci,
    paired_ratio_diff_bootstrap_ci,
    replay_production_stopping,
    resolve_visible_gpu_tokens,
    run_pool_fail_fast,
    run_sharded_vllm_rollouts,
    save_rollouts_gz,
    split_prompts_interleaved,
)

__all__ = [
    "BasinVLLMWorkerExtension",
    "CANONICAL_PANEL",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "INST_BASE_MODEL",
    "MODELS_ROOT",
    "NESTED_HORIZONS",
    "PROTOCOL_VERSION",
    "PairSpec",
    "ProductionSamplingLogitsProcessor",
    "RAW_BASE_MODEL",
    "REP_MAX_PATTERN",
    "REP_MIN_COUNT",
    "REP_MIN_PATTERN",
    "STOP_TOKEN_IDS",
    "TEACHER_MODEL",
    "alpha_tag",
    "atomic_write_json",
    "build_illegal_token_ids",
    "check_vllm_tail_repetition",
    "compute_interpolation_fidelity",
    "compute_loss_barrier",
    "compute_native_feedback_ratio",
    "compute_nested_horizon_rollout_stats",
    "compute_nonuniform_derivatives",
    "compute_phase1_shard_count",
    "derive_question_seed",
    "detect_phase_portrait_zeros",
    "evaluate_bank_with_grad_projections",
    "export_interpolated_checkpoint_to_shm",
    "normalize_vllm_completion",
    "paired_barrier_bootstrap_ci",
    "paired_question_mean_bootstrap_ci",
    "paired_question_mean_diff_bootstrap_ci",
    "paired_ratio_bootstrap_ci",
    "paired_ratio_diff_bootstrap_ci",
    "replay_production_stopping",
    "resolve_visible_gpu_tokens",
    "run_probe",
    "select_pair_specs",
    "split_prompts_interleaved",
    "summarize_pair_geometry",
    "validate_alpha_grid",
]

PROTOCOL_VERSION = "basin_phase_portrait_v2.4"
STAGE1_ALPHAS: tuple[float, ...] = (0.0, 0.5, 1.0)
COARSE_ALPHAS: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
FULL_ALPHAS: tuple[float, ...] = tuple(round(0.1 * i, 2) for i in range(11))

# Backward-compatible aliases for existing unit tests and scripts
_file_sha256 = file_sha256
_checkpoint_fingerprint = checkpoint_fingerprint
_save_rollouts_gz = save_rollouts_gz
_load_rollouts_gz = load_rollouts_gz
_load_state_dict_f32_cpu = load_state_dict_f32_cpu
_load_lm_head_weight_bf16 = load_lm_head_weight_bf16
_classify_param_group = classify_param_group
_extract_vllm_model_weight_sample = extract_vllm_model_weight_sample
_run_pool_fail_fast = run_pool_fail_fast


@dataclass(frozen=True)
class PairSpec:
    name: str
    family: str  # "base" or "inst"
    tier: str  # "stage1", "core", "case_study", or "exploratory"
    label_a: str
    path_a: str
    label_b: str
    path_b: str
    question: str


def default_pair_specs() -> list[PairSpec]:
    """Nine Base + Inst interpolation slices organized by causal cleanliness tier."""
    return [
        PairSpec(
            name="B1_base_threshold_opd",
            family="base",
            tier="stage1",
            label_a="base_wk1e6_u160_opd_u160",
            path_a=str(MODELS_ROOT / "base-lr1e6-u160-to-opd-rkl/ckpts/u160/hf"),
            label_b="base_st1e5_u160_opd_u160",
            path_b=str(MODELS_ROOT / "base-lr1e5-u160-to-opd-rkl/ckpts/u160/hf"),
            question="Matched 160u Base OPD after 1e-6 vs 1e-5 warmup (d=0.298%): projected crossing + cross-policy feedback?",  # noqa: E501
        ),
        PairSpec(
            name="I1_inst_twarm_vs_s0warm",
            family="inst",
            tier="stage1",
            label_a="inst_twarm960_opd_u320",
            path_a=str(MODELS_ROOT / "inst-warmup-t-u960-to-opd-rkl-r16-u320/ckpts/u320/hf"),
            label_b="inst_s0warm960_opd_u320",
            path_b=str(MODELS_ROOT / "inst-warmup-s0-u960-to-opd-rkl-r16-u320/ckpts/u320/hf"),
            question="Matched 320u Inst OPD after T vs S0 960u warmup (d=0.573%, note 2.45x offline token ratio).",
        ),
        PairSpec(
            name="B3_base_preopd_warmup",
            family="base",
            tier="core",
            label_a="base_off1e6_u160",
            path_a=str(MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e6/ckpts/u160/hf"),
            label_b="base_off1e5_u160",
            path_b=str(MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/ckpts/u160/hf"),
            question="Pre-OPD Base warmups paired with B1 (d=0.285%): prospective online field before OPD.",
        ),
        PairSpec(
            name="B2_base_cold_vs_warm640",
            family="base",
            tier="core",
            label_a="base_cold_opd_u640",
            path_a=str(MODELS_ROOT / "base-u0-to-opd-rkl-r16-u640/ckpts/u640/hf"),
            label_b="base_warm960_opd_u640",
            path_b=str(MODELS_ROOT / "base-warmup-u960-to-opd-rkl-r16-u640/ckpts/u640/hf"),
            question="Long-horizon 640u Base endpoints (d=0.696%): macroscopic chord barrier & cross-policy feedback.",
        ),
        PairSpec(
            name="I3_inst_twarm_preopd_vs_s0warm_preopd",
            family="inst",
            tier="core",
            label_a="inst_twarm_off_u960",
            path_a=str(MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5/ckpts/u960/hf"),
            label_b="inst_s0warm_off_u960",
            path_b=str(MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5/ckpts/u960/hf"),
            question="Pre-OPD Inst T vs S0 960u warmups paired with I1: prospective online field before OPD.",
        ),
        PairSpec(
            name="I2_inst_cold_vs_s0warm",
            family="inst",
            tier="core",
            label_a="inst_cold_opd_u160",
            path_a=str(MODELS_ROOT / "qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160/hf"),
            label_b="inst_s0warm960_opd_u160",
            path_b=str(MODELS_ROOT / "inst-warmup-s0-u960-to-opd-rkl-r16-u320/ckpts/u160/hf"),
            question="Inst Cold vs S0-Warm at matched u160 (d=0.525%).",
        ),
        PairSpec(
            name="I5_inst_s0rkl_collapse_recovery",
            family="inst",
            tier="case_study",
            label_a="inst_s0rkl_1e5_u160_collapse",
            path_a=str(MODELS_ROOT / "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/ckpts/u160/hf"),
            label_b="inst_s0rkl_1e5_u320_recover",
            path_b=str(MODELS_ROOT / "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/ckpts/u320/hf"),
            question="Offline S0-RKL 1e-5 collapse->recovery (d=0.204%).",
        ),
        PairSpec(
            name="B4_base_cold640_vs_short1e5",
            family="base",
            tier="exploratory",
            label_a="base_cold_opd_u640",
            path_a=str(MODELS_ROOT / "base-u0-to-opd-rkl-r16-u640/ckpts/u640/hf"),
            label_b="base_st1e5_u160_opd_u160",
            path_b=str(MODELS_ROOT / "base-lr1e5-u160-to-opd-rkl/ckpts/u160/hf"),
            question="Exploratory (unmatched age): Cold 640u vs Short-1e5+OPD 160u.",
        ),
        PairSpec(
            name="I4_inst_off1e6_vs_s0warm_opd",
            family="inst",
            tier="exploratory",
            label_a="inst_off_s0_1e6_u160",
            path_a=str(MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6/ckpts/u160/hf"),
            label_b="inst_s0warm960_opd_u320",
            path_b=str(MODELS_ROOT / "inst-warmup-s0-u960-to-opd-rkl-r16-u320/ckpts/u320/hf"),
            question="Exploratory (unmatched LR/objective/age).",
        ),
    ]


def select_pair_specs(tier: str = "stage1", explicit_pairs: str | None = None) -> list[PairSpec]:
    all_specs = default_pair_specs()
    by_name = {p.name: p for p in all_specs}
    if explicit_pairs:
        names = [x.strip() for x in explicit_pairs.split(",") if x.strip()]
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise ValueError(f"Unknown pair names: {unknown}. Valid: {sorted(by_name)}")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate pair names in --pairs: {names}")
        return [by_name[n] for n in names]
    if tier == "stage1":
        return [p for p in all_specs if p.tier == "stage1"]
    if tier == "core":
        return [p for p in all_specs if p.tier in ("stage1", "core")]
    if tier == "all":
        return all_specs
    raise ValueError(f"Unknown tier: {tier}. Expected stage1, core, or all.")


def alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 10000)):05d}"


def validate_alpha_grid(alphas: Sequence[float]) -> tuple[float, ...]:
    vals = [float(a) for a in alphas]
    if len(vals) < 2:
        raise ValueError(f"Alpha grid needs at least 2 points, got {vals}")
    if any(not math.isfinite(a) or a < 0.0 or a > 1.0 for a in vals):
        raise ValueError(f"Alphas must be finite in [0, 1], got {vals}")
    if len(set(round(a, 8) for a in vals)) != len(vals):
        raise ValueError(f"Duplicate alpha values detected: {vals}")
    sorted_vals = tuple(sorted(vals))
    if len({alpha_tag(a) for a in sorted_vals}) != len(sorted_vals):
        raise ValueError(f"alpha_tag filename collision detected in alpha grid: {sorted_vals}")
    if abs(sorted_vals[0] - 0.0) > 1e-9 or abs(sorted_vals[-1] - 1.0) > 1e-9:
        raise ValueError(f"Alpha grid must include endpoints 0.0 and 1.0, got {sorted_vals}")
    return sorted_vals


# ---------------------------------------------------------------------------
# Thin Wrappers Preserving Exact Unit-Test Signatures
# ---------------------------------------------------------------------------


def compute_interpolation_fidelity(
    student: torch.nn.Module,
    state_a_f32: dict[str, torch.Tensor],
    state_b_f32: dict[str, torch.Tensor],
    alpha: float,
    seg_norm: float,
) -> dict[str, float]:
    delta = {k: state_b_f32[k] - state_a_f32[k] for k in state_a_f32}
    return compute_linear_fidelity(student, state_a_f32, delta, alpha, seg_norm)


def export_interpolated_checkpoint_to_shm(
    template_dir: str | Path,
    state_a_f32: dict[str, torch.Tensor],
    state_b_f32: dict[str, torch.Tensor],
    alpha: float,
    target_dtype: torch.dtype,
    stage_dir: Path,
) -> dict[str, Any]:
    if set(state_a_f32.keys()) != set(state_b_f32.keys()):
        raise KeyError("Endpoint state_dict key mismatch between A and B")
    delta = {k: state_b_f32[k] - state_a_f32[k] for k in state_a_f32}
    return export_linear_checkpoint_to_shm(template_dir, state_a_f32, delta, alpha, target_dtype, stage_dir)


def evaluate_bank_with_grad_projections(
    student: torch.nn.Module,
    teacher: torch.nn.Module | None,
    trajectories: list[dict[str, Any]],
    u_hat_gpu: dict[str, torch.Tensor],
    *,
    modes: Sequence[str] = ("rkl", "fkl"),
    chunk_size: int = 512,
    device: torch.device = torch.device("cuda:0"),  # noqa: B008
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    teacher_hiddens_cache: list[torch.Tensor] | None = None,
    teacher_head_weight: torch.Tensor | None = None,
    n_boot: int = 2000,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    return evaluate_bank_multi_dir(
        student,
        teacher,
        trajectories,
        {"chord": u_hat_gpu},
        modes=modes,
        chunk_size=chunk_size,
        device=device,
        eos_primary_id=eos_primary_id,
        eos_alt_id=eos_alt_id,
        teacher_hiddens_cache=teacher_hiddens_cache,
        teacher_head_weight=teacher_head_weight,
        n_boot=n_boot,
    )


# ---------------------------------------------------------------------------
# 1D Chord Geometry, Barriers, Zero-Crossings & Four-Corner Secant Feedback
# ---------------------------------------------------------------------------


def compute_loss_barrier(alphas: Sequence[float], values: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(a)
    a, v = a[order], v[order]
    span = float(a[-1] - a[0])
    if span <= 1e-12:
        raise ValueError(f"Degenerate coordinate span: {a}")
    t = (a - a[0]) / span
    v0, v1 = float(v[0]), float(v[-1])
    excess = v - ((1.0 - t) * v0 + t * v1)
    max_ex_idx, min_ex_idx = int(np.argmax(excess)), int(np.argmin(excess))
    interior_max = float(np.max(v[1:-1]) - max(v0, v1)) if len(v) >= 3 else None
    return {
        "v0": v0,
        "v1": v1,
        "midpoint_barrier": float(np.interp(0.5, t, v)) - 0.5 * (v0 + v1),
        "max_above_endpoints": float(np.max(v) - max(v0, v1)),
        "interior_max_above_endpoints": interior_max,
        "max_above_mean_endpoints": float(np.max(v) - 0.5 * (v0 + v1)),
        "max_chord_excess": float(excess[max_ex_idx]),
        "max_chord_excess_alpha": float(a[max_ex_idx]),
        "min_chord_excess": float(excess[min_ex_idx]),
        "min_chord_excess_alpha": float(a[min_ex_idx]),
        "peak_alpha": float(a[int(np.argmax(v))]),
    }


def detect_phase_portrait_zeros(
    alphas: Sequence[float],
    velocities: Sequence[float],
    ci_lows: Sequence[float] | None = None,
    ci_highs: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    order = np.argsort(a)
    a, v = a[order], v[order]
    lo = np.asarray(ci_lows, dtype=np.float64)[order] if ci_lows is not None else None
    hi = np.asarray(ci_highs, dtype=np.float64)[order] if ci_highs is not None else None
    n = len(a)
    crossings: list[dict[str, Any]] = []
    for i in range(n):
        if v[i] == 0.0:
            if 0 < i < n - 1:
                vl, vr = float(v[i - 1]), float(v[i + 1])
                kind = (
                    "upward_crossing"
                    if (vl < 0.0 and vr > 0.0)
                    else (
                        "downward_crossing"
                        if (vl > 0.0 and vr < 0.0)
                        else ("flat_zero" if vl == 0.0 and vr == 0.0 else "tangency")
                    )
                )
                slope = (vr - vl) / max(1e-12, float(a[i + 1] - a[i - 1]))
                ci_sup = bool(
                    lo is not None
                    and hi is not None
                    and ((hi[i - 1] < 0.0 and lo[i + 1] > 0.0) or (lo[i - 1] > 0.0 and hi[i + 1] < 0.0))
                )
            elif i == 0 and n >= 2:
                slope, kind, ci_sup = float(v[1] - v[0]) / max(1e-12, float(a[1] - a[0])), "endpoint_zero", False
            elif i == n - 1 and n >= 2:
                slope, kind, ci_sup = float(v[-1] - v[-2]) / max(1e-12, float(a[-1] - a[-2])), "endpoint_zero", False
            else:
                slope, kind, ci_sup = 0.0, "endpoint_zero", False
            crossings.append({"alpha_star": float(a[i]), "slope": float(slope), "kind": kind, "ci_supported": ci_sup})
        elif i < n - 1 and v[i] * v[i + 1] < 0.0:
            vl, vr, al, ar = float(v[i]), float(v[i + 1]), float(a[i]), float(a[i + 1])
            a_star = al + (abs(vl) / (abs(vl) + abs(vr))) * (ar - al)
            slope = (vr - vl) / max(1e-12, ar - al)
            ci_sup = bool(
                lo is not None
                and hi is not None
                and ((hi[i] < 0.0 and lo[i + 1] > 0.0) or (lo[i] > 0.0 and hi[i + 1] < 0.0))
            )
            crossings.append(
                {
                    "alpha_star": float(a_star),
                    "slope": float(slope),
                    "kind": "upward_crossing" if slope > 0 else "downward_crossing",
                    "ci_supported": ci_sup,
                }
            )
    return crossings


def compute_nonuniform_derivatives(
    coords: Sequence[float],
    losses: Sequence[float],
    velocities: Sequence[float],
    segment_norm: float,
) -> dict[str, list[float | None]]:
    a = np.asarray(coords, dtype=np.float64)
    L = np.asarray(losses, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    order = np.argsort(a)
    s, L, v = a[order] * float(segment_norm), L[order], v[order]
    n = len(s)
    neg_dv_ds: list[float | None] = []
    d2L_ds2: list[float | None] = []
    for i in range(n):
        if 0 < i < n - 1:
            h1, h2 = float(s[i] - s[i - 1]), float(s[i + 1] - s[i])
            if h1 <= 1e-12 or h2 <= 1e-12:
                neg_dv_ds.append(None)
                d2L_ds2.append(None)
                continue
            dv = (
                (-h2 / (h1 * (h1 + h2))) * v[i - 1]
                + ((h2 - h1) / (h1 * h2)) * v[i]
                + (h1 / (h2 * (h1 + h2))) * v[i + 1]
            )
            d2L = 2.0 * (((L[i + 1] - L[i]) / h2) - ((L[i] - L[i - 1]) / h1)) / (h1 + h2)
            neg_dv_ds.append(float(-dv))
            d2L_ds2.append(float(d2L))
        elif i == 0 and n >= 2:
            ds = float(s[1] - s[0])
            neg_dv_ds.append(float(-(v[1] - v[0]) / ds) if ds > 1e-12 else None)
            d2L_ds2.append(None)
        elif i == n - 1 and n >= 2:
            ds = float(s[-1] - s[-2])
            neg_dv_ds.append(float(-(v[-1] - v[-2]) / ds) if ds > 1e-12 else None)
            d2L_ds2.append(None)
        else:
            neg_dv_ds.append(None)
            d2L_ds2.append(None)
    return {"projected_field_negative_slope": neg_dv_ds, "loss_second_difference": d2L_ds2}


def paired_barrier_bootstrap_ci(
    pts_sorted: Sequence[dict[str, Any]],
    bank: str,
    mode: str,
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Paired prompt-cluster bootstrap 95% CI for max_{interior}(L_alpha) - max(L_0, L_1)."""
    if len(pts_sorted) < 3:
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    try:
        nums = [
            np.asarray([q[f"{mode}_sum"] for q in p["banks"][bank]["per_question"]], dtype=np.float64)
            for p in pts_sorted
        ]
        dens = [
            np.asarray([q["r_len"] for q in p["banks"][bank]["per_question"]], dtype=np.float64) for p in pts_sorted
        ]
    except KeyError:
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    n_q = len(nums[0])
    if n_q == 0 or any(len(x) != n_q for x in nums):
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    full_vals = [float(x.sum() / d.sum()) for x, d in zip(nums, dens, strict=True)]
    est = float(max(full_vals[1:-1]) - max(full_vals[0], full_vals[-1]))
    if n_q == 1:
        return {"estimate": est, "se": 0.0, "ci95_low": est, "ci95_high": est}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_q, size=(n_boot, n_q))
    mat = np.stack(
        [x[idx].sum(axis=1) / np.maximum(1e-12, d[idx].sum(axis=1)) for x, d in zip(nums, dens, strict=True)], axis=0
    )
    bar_boot = np.max(mat[1:-1], axis=0) - np.maximum(mat[0], mat[-1])
    return {
        "estimate": est,
        "se": float(np.std(bar_boot, ddof=1)),
        "ci95_low": float(np.percentile(bar_boot, 2.5)),
        "ci95_high": float(np.percentile(bar_boot, 97.5)),
    }


def compute_native_feedback_ratio(
    pts_sorted: Sequence[dict[str, Any]],
    mode: str = "rkl",
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Compute four-corner finite-chord secant feedback ratio r_u^sec = -D_beta / D_alpha.

    Reports BOTH token-weighted (`r_u`, `ci95_low`, `ci95_high`) and question-equal-weighted
    (`r_u_qeq`, `qeq_ci95_low`, `qeq_ci95_high`) paired bootstrap CIs side-by-side.
    """
    if len(pts_sorted) < 2:
        return {"r_u": None, "d_alpha_V": None, "d_beta_V": None}
    p0, p1 = pts_sorted[0], pts_sorted[-1]
    if "frozen_endA" not in p0["banks"] or "frozen_endB" not in p0["banks"]:
        return {"r_u": None, "d_alpha_V": None, "d_beta_V": None}
    k = f"v_{mode}_all"
    v00, v01 = float(p0["banks"]["frozen_endA"][k]), float(p0["banks"]["frozen_endB"][k])
    v10, v11 = float(p1["banks"]["frozen_endA"][k]), float(p1["banks"]["frozen_endB"][k])
    da_v = 0.5 * ((v10 - v00) + (v11 - v01))
    db_v = 0.5 * ((v01 - v00) + (v11 - v10))
    r_est = (-db_v / da_v) if abs(da_v) > 1e-12 else None

    out: dict[str, Any] = {
        "V_00": v00,
        "V_01": v01,
        "V_10": v10,
        "V_11": v11,
        "d_alpha_V": da_v,
        "d_beta_V": db_v,
        "r_u": r_est,
        "ci95_low": None,
        "ci95_high": None,
        "r_u_qeq": None,
        "qeq_ci95_low": None,
        "qeq_ci95_high": None,
    }
    try:
        q00_n = np.asarray([q[f"{k}_num"] for q in p0["banks"]["frozen_endA"]["per_question"]], dtype=np.float64)
        q00_d = np.asarray([q["r_len"] for q in p0["banks"]["frozen_endA"]["per_question"]], dtype=np.float64)
        q01_n = np.asarray([q[f"{k}_num"] for q in p0["banks"]["frozen_endB"]["per_question"]], dtype=np.float64)
        q01_d = np.asarray([q["r_len"] for q in p0["banks"]["frozen_endB"]["per_question"]], dtype=np.float64)
        q10_n = np.asarray([q[f"{k}_num"] for q in p1["banks"]["frozen_endA"]["per_question"]], dtype=np.float64)
        q10_d = np.asarray([q["r_len"] for q in p1["banks"]["frozen_endA"]["per_question"]], dtype=np.float64)
        q11_n = np.asarray([q[f"{k}_num"] for q in p1["banks"]["frozen_endB"]["per_question"]], dtype=np.float64)
        q11_d = np.asarray([q["r_len"] for q in p1["banks"]["frozen_endB"]["per_question"]], dtype=np.float64)
        n_q = len(q00_n)
        if n_q > 0 and all(len(x) == n_q for x in (q01_n, q10_n, q11_n)):
            # Question-equal reduction
            r00, r01 = q00_n / np.maximum(1e-12, q00_d), q01_n / np.maximum(1e-12, q01_d)
            r10, r11 = q10_n / np.maximum(1e-12, q10_d), q11_n / np.maximum(1e-12, q11_d)
            da_qeq = float(0.5 * ((r10.mean() - r00.mean()) + (r11.mean() - r01.mean())))
            db_qeq = float(0.5 * ((r01.mean() - r00.mean()) + (r11.mean() - r10.mean())))
            out["r_u_qeq"] = (-db_qeq / da_qeq) if abs(da_qeq) > 1e-12 else None
            if n_q > 1:
                rng = np.random.default_rng(seed)
                idx = rng.integers(0, n_q, size=(n_boot, n_q))
                b00 = q00_n[idx].sum(axis=1) / np.maximum(1e-12, q00_d[idx].sum(axis=1))
                b01 = q01_n[idx].sum(axis=1) / np.maximum(1e-12, q01_d[idx].sum(axis=1))
                b10 = q10_n[idx].sum(axis=1) / np.maximum(1e-12, q10_d[idx].sum(axis=1))
                b11 = q11_n[idx].sum(axis=1) / np.maximum(1e-12, q11_d[idx].sum(axis=1))
                b_da = 0.5 * ((b10 - b00) + (b11 - b01))
                b_db = 0.5 * ((b01 - b00) + (b11 - b10))
                valid = np.abs(b_da) > 1e-12
                if np.any(valid):
                    br = -b_db[valid] / b_da[valid]
                    out["ci95_low"] = float(np.percentile(br, 2.5))
                    out["ci95_high"] = float(np.percentile(br, 97.5))
                q_da = 0.5 * (
                    (r10[idx].mean(axis=1) - r00[idx].mean(axis=1)) + (r11[idx].mean(axis=1) - r01[idx].mean(axis=1))
                )
                q_db = 0.5 * (
                    (r01[idx].mean(axis=1) - r00[idx].mean(axis=1)) + (r11[idx].mean(axis=1) - r10[idx].mean(axis=1))
                )
                q_val = np.abs(q_da) > 1e-12
                if np.any(q_val):
                    qr = -q_db[q_val] / q_da[q_val]
                    out["qeq_ci95_low"] = float(np.percentile(qr, 2.5))
                    out["qeq_ci95_high"] = float(np.percentile(qr, 97.5))
    except KeyError:
        pass
    return out


def summarize_pair_geometry(pair_name: str, segment_norm: float, points: list[dict[str, Any]]) -> dict[str, Any]:
    pts = sorted(points, key=lambda x: x["alpha"])
    nom_alphas = [float(p["alpha"]) for p in pts]
    real_alphas = [float(p["interpolation"]["realized_alpha"]) for p in pts]
    bank_names = sorted(set.intersection(*(set(p["banks"].keys()) for p in pts)))

    barriers, barrier_bootstrap, zeros, derivatives = {}, {}, {}, {}
    for bank in bank_names:
        for mode in ("rkl", "fkl"):
            losses = [float(p["banks"][bank][mode]) for p in pts]
            vels = [float(p["banks"][bank][f"v_{mode}_all"]) for p in pts]
            ci_lo = [p["banks"][bank]["bootstrap"][f"v_{mode}_all"]["ci95_low"] for p in pts]
            ci_hi = [p["banks"][bank]["bootstrap"][f"v_{mode}_all"]["ci95_high"] for p in pts]
            use_ci = all(x is not None for x in ci_lo) and all(x is not None for x in ci_hi)
            barriers[f"{bank}_{mode}"] = compute_loss_barrier(real_alphas, losses)
            barrier_bootstrap[f"{bank}_{mode}"] = paired_barrier_bootstrap_ci(pts, bank, mode)
            zeros[f"{bank}_{mode}"] = detect_phase_portrait_zeros(
                real_alphas, vels, ci_lo if use_ci else None, ci_hi if use_ci else None
            )
            derivatives[f"{bank}_{mode}"] = compute_nonuniform_derivatives(real_alphas, losses, vels, segment_norm)
        e45_v = [
            float(p["banks"][bank]["v_rkl_e45_head_local"])
            for p in pts
            if p["banks"][bank]["v_rkl_e45_head_local"] is not None
        ]
        if len(e45_v) == len(pts):
            elo = [p["banks"][bank]["bootstrap"]["v_rkl_e45_head_local"]["ci95_low"] for p in pts]
            ehi = [p["banks"][bank]["bootstrap"]["v_rkl_e45_head_local"]["ci95_high"] for p in pts]
            use_e = all(x is not None for x in elo) and all(x is not None for x in ehi)
            zeros[f"{bank}_rkl_e45_head"] = detect_phase_portrait_zeros(
                real_alphas, e45_v, elo if use_e else None, ehi if use_e else None
            )

    on_zeros = zeros.get("on_policy_rkl", [])
    robust_up = [z for z in on_zeros if z["kind"] == "upward_crossing" and z["ci_supported"]]
    robust_down = [z for z in on_zeros if z["kind"] == "downward_crossing" and z["ci_supported"]]
    any_up = [z for z in on_zeros if z["kind"] == "upward_crossing"]
    any_down = [z for z in on_zeros if z["kind"] == "downward_crossing"]
    static_barrier = any(
        (barrier_bootstrap.get(f"{sb}_rkl", {}).get("ci95_low") or 0.0) > 0.0
        for sb in ("frozen_endA", "frozen_endB", "frozen_panel_tch")
    )
    if robust_up:
        outcome = "ROBUST_UPWARD_PROJECTED_CROSSING"
    elif robust_down:
        outcome = "ROBUST_DOWNWARD_PROJECTED_CROSSING"
    elif static_barrier:
        outcome = "STATIC_CHORD_BARRIER"
    elif any_up or any_down:
        outcome = "INCONCLUSIVE_UNRESOLVED_CROSSING"
    else:
        outcome = "NO_RESOLVED_CROSSING"

    return {
        "pair": pair_name,
        "segment_l2_norm": float(segment_norm),
        "nominal_alphas": nom_alphas,
        "realized_alphas": real_alphas,
        "max_alpha_quantization_error": max(
            abs(float(p["interpolation"]["realized_alpha"]) - float(p["alpha"])) for p in pts
        ),
        "max_perp_quantization_ratio": max(float(p["interpolation"]["perp_error_over_segment"]) for p in pts),
        "descriptive_outcome": outcome,
        "native_feedback_ratio_rkl": compute_native_feedback_ratio(pts, "rkl"),
        "native_feedback_ratio_fkl": compute_native_feedback_ratio(pts, "fkl"),
        "note": "1D chord scan reports finite-chord secant ratios and projected crossings; global basin topology requires perturb-and-release.",  # noqa: E501
        "barriers": barriers,
        "barrier_bootstrap": barrier_bootstrap,
        "zero_crossings": zeros,
        "derivatives": derivatives,
    }


# ---------------------------------------------------------------------------
# Chord Manifest, Phase 2B Scoring Worker & Main Driver
# ---------------------------------------------------------------------------


def build_experiment_manifest(
    pairs: list[PairSpec],
    alphas: tuple[float, ...],
    panel_data: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    *,
    phase1_n_shards: int = 1,
    phase1_shards_sha256: str = "",
) -> tuple[dict[str, Any], str]:
    panel_sig = hashlib.sha256(
        json.dumps(
            {
                "initial": [[r["q"], r["prompt"], r["response"]] for r in panel_data["initial"]],
                "teacher": [[r["q"], r["prompt"], r["response"]] for r in panel_data["teacher"]],
            }
        ).encode("utf-8")
    ).hexdigest()
    rollout_tf32 = bool(getattr(args, "rollout_tf32", True) or getattr(args, "allow_tf32", False))
    score_tf32 = bool(getattr(args, "score_tf32", False) or getattr(args, "allow_tf32", False))
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "source_sha256": file_sha256(Path(__file__).resolve()),
        "core_sha256": file_sha256(Path(__file__).resolve().parent / "fp32_probe_core.py"),
        "dtype": args.dtype,
        "rollout_engine": args.rollout_engine,
        "rollout_tf32": rollout_tf32,
        "score_tf32": score_tf32,
        "allow_tf32": bool(getattr(args, "allow_tf32", False)),
        "max_num_seqs": int(getattr(args, "max_num_seqs", 64)),
        "phase1_n_shards": int(phase1_n_shards),
        "phase1_shards_sha256": phase1_shards_sha256,
        "n_prompts": len(panel_data["initial"]),
        "panel_banks_sha256": panel_sig,
        "max_bank_resp": args.max_bank_resp,
        "max_new_tokens": args.max_new_tokens,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "alphas": list(alphas),
        "stop_token_ids": list(STOP_TOKEN_IDS),
        "teacher": checkpoint_fingerprint(TEACHER_MODEL),
        "pairs": [
            {**asdict(p), "fp_a": checkpoint_fingerprint(p.path_a), "fp_b": checkpoint_fingerprint(p.path_b)}
            for p in pairs
        ],
    }
    sha = hashlib.sha256(
        json.dumps(_sanitize_json(manifest), sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    manifest["manifest_sha256"] = sha
    return manifest, sha


def _is_valid_bank_part(
    rec: dict[str, Any],
    *,
    manifest_sha: str,
    bank_dep_sha: str,
    pair_name: str,
    alpha: float,
    bank_name: str,
    expected_q_order: list[Any],
) -> bool:
    if (
        rec.get("manifest_sha256") != manifest_sha
        or rec.get("bank_dep_sha") != bank_dep_sha
        or rec.get("pair") != pair_name
        or rec.get("bank_name") != bank_name
        or abs(float(rec.get("alpha", -999.0)) - float(alpha)) > 1e-9
    ):
        return False
    pq = rec.get("metrics", {}).get("per_question")
    return isinstance(pq, list) and [item.get("q") for item in pq] == expected_q_order


def _assemble_point_part(
    pair: PairSpec,
    alpha: float,
    on_rstats: dict[str, Any],
    dep_hashes: dict[str, str],
    banks_raw: dict[str, dict[str, Any]],
    manifest_sha: str,
    *,
    expected_q_order: list[Any] | None = None,
    expected_bank_dep_shas: dict[str, str] | None = None,
) -> dict[str, Any]:
    banks_out: dict[str, Any] = {}
    for bname, rec in banks_raw.items():
        if rec.get("manifest_sha256") != manifest_sha or rec.get("pair") != pair.name or rec.get("bank_name") != bname:
            raise ValueError(f"Bank part identity mismatch for {pair.name} a={alpha} {bname}")
        if abs(float(rec.get("alpha", -999.0)) - float(alpha)) > 1e-9:
            raise ValueError(f"Bank part alpha mismatch for {pair.name} a={alpha} {bname}")
        if expected_bank_dep_shas is not None and rec.get("bank_dep_sha") != expected_bank_dep_shas.get(bname):
            raise ValueError(f"Bank part dep SHA mismatch for {pair.name} a={alpha} {bname}")
        m = dict(rec["metrics"])
        if expected_q_order is not None and [q.get("q") for q in m.get("per_question", [])] != expected_q_order:
            raise ValueError(f"Bank part question order mismatch for {pair.name} a={alpha} {bname}")
        if bname == "on_policy":
            m["rollout_stats"] = on_rstats
        banks_out[bname] = m
    if "frozen_endA" not in banks_out and abs(alpha - 0.0) <= 1e-9:
        banks_out["frozen_endA"] = {k: v for k, v in banks_out["on_policy"].items() if k != "rollout_stats"}
    if "frozen_endB" not in banks_out and abs(alpha - 1.0) <= 1e-9:
        banks_out["frozen_endB"] = {k: v for k, v in banks_out["on_policy"].items() if k != "rollout_stats"}

    def _paired_diff(bx: str, by: str, key: str) -> dict[str, float | None]:
        pqx, pqy = banks_out[bx]["per_question"], banks_out[by]["per_question"]
        if [q["q"] for q in pqx] != [q["q"] for q in pqy]:
            raise ValueError(f"Paired bootstrap question order mismatch between {bx} and {by} on {pair.name} a={alpha}")
        return paired_ratio_diff_bootstrap_ci(
            [q[f"{key}_num"] for q in pqx],
            [q["r_len"] for q in pqx],
            [q[f"{key}_num"] for q in pqy],
            [q["r_len"] for q in pqy],
        )

    feedback = {
        "v_rkl_on_minus_endA": banks_out["on_policy"]["v_rkl_all"] - banks_out["frozen_endA"]["v_rkl_all"],
        "v_rkl_on_minus_endB": banks_out["on_policy"]["v_rkl_all"] - banks_out["frozen_endB"]["v_rkl_all"],
        "v_fkl_on_minus_endA": banks_out["on_policy"]["v_fkl_all"] - banks_out["frozen_endA"]["v_fkl_all"],
        "v_fkl_on_minus_endB": banks_out["on_policy"]["v_fkl_all"] - banks_out["frozen_endB"]["v_fkl_all"],
        "v_rkl_endB_minus_endA": banks_out["frozen_endB"]["v_rkl_all"] - banks_out["frozen_endA"]["v_rkl_all"],
        "bootstrap": {
            "v_rkl_on_minus_endA": _paired_diff("on_policy", "frozen_endA", "v_rkl_all"),
            "v_rkl_on_minus_endB": _paired_diff("on_policy", "frozen_endB", "v_rkl_all"),
            "v_fkl_on_minus_endA": _paired_diff("on_policy", "frozen_endA", "v_fkl_all"),
            "v_fkl_on_minus_endB": _paired_diff("on_policy", "frozen_endB", "v_fkl_all"),
            "v_rkl_endB_minus_endA": _paired_diff("frozen_endB", "frozen_endA", "v_rkl_all"),
        },
    }
    first = next(iter(banks_raw.values()))
    sum_gpu_s = round(sum(float(r["elapsed_s"]) for r in banks_raw.values()), 1)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "manifest_sha256": manifest_sha,
        "trajectory_sha256": dep_hashes,
        "pair": pair.name,
        "family": pair.family,
        "tier": pair.tier,
        "alpha": float(alpha),
        "segment_l2_norm": float(first["segment_l2_norm"]),
        "interpolation": first["interpolation"],
        "peak_score_allocated_gib": round(max(float(r["peak_score_allocated_gib"]) for r in banks_raw.values()), 2),
        "elapsed_s": sum_gpu_s,
        "sum_bank_gpu_s": sum_gpu_s,
        "banks": banks_out,
        "feedback": feedback,
    }


def _phase2b_chord_score_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    pairs: list[PairSpec],
    bank_trajs_map: dict[str, list[dict[str, Any]]],
    teacher_cache_dir: Path,
    bank_parts_dir: Path,
    manifest_sha: str,
    expected_q_order: list[Any],
    dtype_str: str,
    score_tf32: bool,
    chunk_size: int,
    overwrite: bool,
) -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[p2b-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    configure_cpu_worker_threads(8, max_threads=12)
    device = torch.device("cuda:0")
    target_dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
    teacher_head_w = load_lm_head_weight_bf16(TEACHER_MODEL, device)
    student = load_fp32_student_with_efficient_attn(pairs[0].path_a, device, dtype_str=dtype_str, score_tf32=score_tf32)

    loaded_pi: int | None = None
    loaded_a: float | None = None
    state_a: dict[str, torch.Tensor] = {}
    delta_f32: dict[str, torch.Tensor] = {}
    u_hat_gpu: dict[str, torch.Tensor] = {}
    seg_norm = 0.0
    interp_fid: dict[str, float] = {}

    while True:
        item = task_queue.get()
        if item is None:
            break
        pi, alpha, bname, bkey, dsha = item
        pair = pairs[pi]
        bp_file = bank_parts_dir / f"{pair.name}__{alpha_tag(alpha)}__{bname}.json"
        if not overwrite and bp_file.is_file():
            try:
                ex = json.loads(bp_file.read_text(encoding="utf-8"))
                if _is_valid_bank_part(
                    ex,
                    manifest_sha=manifest_sha,
                    bank_dep_sha=dsha,
                    pair_name=pair.name,
                    alpha=alpha,
                    bank_name=bname,
                    expected_q_order=expected_q_order,
                ):
                    continue
            except Exception:
                pass

        if loaded_pi != pi:
            u_hat_gpu.clear()
            gc.collect()
            torch.cuda.empty_cache()
            state_a = load_state_dict_f32_cpu(pair.path_a)
            state_b = load_state_dict_f32_cpu(pair.path_b)
            delta_f32 = {k: state_b[k] - state_a[k] for k in state_a}
            del state_b
            seg_norm = math.sqrt(sum(float((d * d).sum().item()) for d in delta_f32.values()))
            u_hat_gpu = {k: (d / seg_norm).to(device=device, dtype=torch.float32) for k, d in delta_f32.items()}
            loaded_pi, loaded_a = pi, None

        if loaded_a is None or abs(loaded_a - alpha) > 1e-12:
            apply_linear_weights_inplace(student, state_a, delta_f32, alpha, target_dtype)
            interp_fid = compute_linear_fidelity(student, state_a, delta_f32, alpha, seg_norm)
            loaded_a = alpha

        tb = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        ht_cpu = torch.load(teacher_cache_dir / f"{bkey}.pt", map_location="cpu", weights_only=True)
        res, _ht_ret = evaluate_bank_multi_dir(
            student,
            None,
            bank_trajs_map[bkey],
            {"chord": u_hat_gpu},
            modes=("rkl", "fkl"),
            chunk_size=chunk_size,
            device=device,
            teacher_hiddens_cache=ht_cpu,
            teacher_head_weight=teacher_head_w,
        )
        del _ht_ret, ht_cpu
        assert_finite_core(
            res, ("rkl", "fkl", "v_rkl_all", "v_fkl_all", "gnorm_rkl_all"), f"{pair.name}:{alpha}:{bname}"
        )
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        elapsed = round(time.monotonic() - tb, 1)
        atomic_write_json(
            bp_file,
            {
                "manifest_sha256": manifest_sha,
                "bank_dep_sha": dsha,
                "pair": pair.name,
                "alpha": float(alpha),
                "bank_name": bname,
                "segment_l2_norm": float(seg_norm),
                "interpolation": interp_fid,
                "peak_score_allocated_gib": round(peak_gib, 2),
                "elapsed_s": elapsed,
                "metrics": res,
            },
        )
        print(
            f"[p2b-gpu{rank}({gpu_token})] {pair.name} a={alpha:.2f} {bname:22s} "
            f"done in {elapsed}s ({res['n_tokens']}tok, {peak_gib:.1f}GiB, rkl={res['rkl']:.4f}, v_rkl={res['v_rkl_all']:+.4f})",  # noqa: E501
            flush=True,
        )


def run_probe(args: argparse.Namespace) -> Path:
    configure_cpu_worker_threads(1, max_threads=32)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = select_pair_specs(tier=args.tier, explicit_pairs=args.pairs)
    alphas = (
        validate_alpha_grid([float(x) for x in args.alphas.split(",")])
        if args.alphas
        else (validate_alpha_grid(STAGE1_ALPHAS if args.tier == "stage1" else COARSE_ALPHAS))
    )
    rollout_tf32 = bool(args.rollout_tf32 or args.allow_tf32)
    score_tf32 = bool(args.score_tf32 or args.allow_tf32)
    target_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    panel_data = load_frozen_panel(CANONICAL_PANEL, n_questions=args.n_prompts, max_resp=args.max_bank_resp)
    panel_prompts = [{"q": r["q"], "prompt": r["prompt"]} for r in panel_data["initial"]]
    expected_q_order = [r["q"] for r in panel_prompts]

    gpu_tokens = resolve_visible_gpu_tokens(args.gpus)
    all_tasks = [(pi, a) for pi in range(len(pairs)) for a in alphas]
    n_shards = compute_phase1_shard_count(len(all_tasks), len(gpu_tokens), len(panel_prompts), args.phase1_shards)
    prompt_shards = split_prompts_interleaved(panel_prompts, n_shards)
    shards_sha = hashlib.sha256(
        json.dumps([[item["q"] for item in sh] for sh in prompt_shards]).encode("utf-8")
    ).hexdigest()

    manifest, manifest_sha = build_experiment_manifest(
        pairs, alphas, panel_data, args, phase1_n_shards=len(prompt_shards), phase1_shards_sha256=shards_sha
    )
    atomic_write_json(out_dir / "manifest.json", manifest)
    run_shm_dir = Path(tempfile.mkdtemp(prefix=f"basin_v23_{manifest_sha[:10]}_", dir=args.shm_root))
    t_start = time.monotonic()
    ctx = mp.get_context("spawn")

    try:
        # Phase 1: Parallel /dev/shm staging + 8-GPU persistent vLLM rollouts
        pending_p1 = [
            (pi, a)
            for (pi, a) in all_tasks
            if args.overwrite
            or load_rollouts_gz(
                out_dir / "trajectories" / f"{pairs[pi].name}__{alpha_tag(a)}.json.gz",
                manifest_sha,
                expected_prompts=panel_prompts,
                base_seed=args.seed,
            )
            is None
        ]
        if pending_p1:
            est_bytes = (7 if args.dtype == "fp32" else 4) * (1024**3)
            max_batch = max(1, int((0.45 * shutil.disk_usage(args.shm_root).free) // est_bytes))
            for b_start in range(0, len(pending_p1), max_batch):
                ckpt_batch = pending_p1[b_start : b_start + max_batch]
                ckpt_root = run_shm_dir / f"ckpts_b{b_start}"
                by_pair: dict[int, list[float]] = {}
                for pi, a in ckpt_batch:
                    by_pair.setdefault(pi, []).append(a)
                specs: list[RolloutSpec] = []
                extra_stats: dict[str, dict[str, Any]] = {}
                for pi, p_alphas in by_pair.items():
                    pair = pairs[pi]
                    sa, sb = load_state_dict_f32_cpu(pair.path_a), load_state_dict_f32_cpu(pair.path_b)
                    delta = {k: sb[k] - sa[k] for k in sa}
                    del sb

                    def _stage(a_val: float) -> tuple[float, Path, dict[str, Any]]:
                        sdir = ckpt_root / f"{pair.name}__{alpha_tag(a_val)}"  # noqa: B023
                        return (
                            a_val,
                            sdir,
                            export_linear_checkpoint_to_shm(pair.path_a, sa, delta, a_val, target_dtype, sdir),  # noqa: B023
                        )

                    with ThreadPoolExecutor(max_workers=min(8, len(p_alphas))) as pool:
                        for a_val, sdir, fid in pool.map(_stage, p_alphas):
                            jid = f"{pair.name}__{alpha_tag(a_val)}"
                            specs.append(
                                RolloutSpec(
                                    job_id=jid,
                                    stage_dir=str(sdir),
                                    safetensors_path=str(sdir / "model.safetensors"),
                                    weight_samples=fid["weight_samples"],
                                    out_path=str(out_dir / "trajectories" / f"{jid}.json.gz"),
                                )
                            )
                            extra_stats[jid] = {"staging_fidelity": fid}
                    del sa, delta
                    gc.collect()
                run_sharded_vllm_rollouts(
                    ctx,
                    specs,
                    panel_prompts,
                    prompt_shards,
                    gpu_tokens,
                    run_shm_dir,
                    pairs[0].path_a,
                    manifest_sha,
                    dtype_str=args.dtype,
                    rollout_tf32=rollout_tf32,
                    max_new_tokens=args.max_new_tokens,
                    max_num_seqs=args.max_num_seqs,
                    seed=args.seed,
                    extra_stats_by_id=extra_stats,
                )
                shutil.rmtree(ckpt_root, ignore_errors=True)

        # Phase 2A + 2B: Shared teacher hidden cache + 8-GPU bank scoring
        bank_trajs_map: dict[str, list[dict[str, Any]]] = {
            "panel_teacher": [
                {
                    "q": r["q"],
                    "prompt_ids": r["prompt"],
                    "response_ids": r["response"],
                    "finish_reason": "panel_teacher",
                }
                for r in panel_data["teacher"]
            ],
            "panel_initial_inst": [
                {
                    "q": r["q"],
                    "prompt_ids": r["prompt"],
                    "response_ids": r["response"],
                    "finish_reason": "panel_initial_inst",
                }
                for r in panel_data["initial"]
            ],
        }
        on_rstats_map, dep_hashes_map, expected_bank_dep_map = {}, {}, {}
        pending_points, bank_tasks, needed_tkeys = [], [], set()
        bank_parts_dir = out_dir / "bank_parts"
        bank_parts_dir.mkdir(parents=True, exist_ok=True)

        for pi, a in all_tasks:
            pair = pairs[pi]
            on_p = out_dir / "trajectories" / f"{pair.name}__{alpha_tag(a)}.json.gz"
            eA_p = out_dir / "trajectories" / f"{pair.name}__{alpha_tag(0.0)}.json.gz"
            eB_p = out_dir / "trajectories" / f"{pair.name}__{alpha_tag(1.0)}.json.gz"
            deps = {"on_policy": file_sha256(on_p), "endA": file_sha256(eA_p), "endB": file_sha256(eB_p)}
            dep_hashes_map[(pi, a)] = deps
            pf = out_dir / "parts" / f"{pair.name}__{alpha_tag(a)}.json"
            if not args.overwrite and pf.is_file():
                try:
                    ex = json.loads(pf.read_text(encoding="utf-8"))
                    if (
                        ex.get("manifest_sha256") == manifest_sha
                        and ex.get("trajectory_sha256") == deps
                        and ex.get("pair") == pair.name
                        and abs(float(ex.get("alpha", -999.0)) - float(a)) <= 1e-9
                        and all(
                            [q.get("q") for q in ex.get("banks", {}).get(bn, {}).get("per_question", [])]
                            == expected_q_order
                            for bn in ("on_policy", "frozen_endA", "frozen_endB")
                        )
                    ):
                        continue
                except Exception:
                    pass
            pending_points.append((pi, a))
            for bkey, bpath in (
                (f"{pair.name}__{alpha_tag(a)}", on_p),
                (f"{pair.name}__{alpha_tag(0.0)}", eA_p),
                (f"{pair.name}__{alpha_tag(1.0)}", eB_p),
            ):
                if bkey not in bank_trajs_map:
                    loaded = load_rollouts_gz(bpath, manifest_sha, expected_prompts=panel_prompts, base_seed=args.seed)
                    if loaded is None:
                        raise RuntimeError(f"Missing or invalid Phase-1 rollout {bpath}")
                    bank_trajs_map[bkey] = loaded[0]
                    if bpath == on_p:
                        on_rstats_map[(pi, a)] = loaded[1]
            if (pi, a) not in on_rstats_map:
                loaded = load_rollouts_gz(on_p, manifest_sha, expected_prompts=panel_prompts, base_seed=args.seed)
                assert loaded is not None
                on_rstats_map[(pi, a)] = loaded[1]

            plan = [("on_policy", f"{pair.name}__{alpha_tag(a)}", deps["on_policy"])]
            if abs(a) > 1e-9:
                plan.append(("frozen_endA", f"{pair.name}__{alpha_tag(0.0)}", deps["endA"]))
            if abs(a - 1.0) > 1e-9:
                plan.append(("frozen_endB", f"{pair.name}__{alpha_tag(1.0)}", deps["endB"]))
            plan.append(("frozen_panel_tch", "panel_teacher", manifest["panel_banks_sha256"]))
            if pair.family == "inst":
                plan.append(("frozen_panel_init_inst", "panel_initial_inst", manifest["panel_banks_sha256"]))
            expected_bank_dep_map[(pi, a)] = {bn: ds for bn, _, ds in plan}
            for bn, bk, ds in plan:
                bp = bank_parts_dir / f"{pair.name}__{alpha_tag(a)}__{bn}.json"
                if not args.overwrite and bp.is_file():
                    try:
                        if _is_valid_bank_part(
                            json.loads(bp.read_text(encoding="utf-8")),
                            manifest_sha=manifest_sha,
                            bank_dep_sha=ds,
                            pair_name=pair.name,
                            alpha=a,
                            bank_name=bn,
                            expected_q_order=expected_q_order,
                        ):
                            continue
                    except Exception:
                        pass
                bank_tasks.append((pi, a, bn, bk, ds))
                needed_tkeys.add(bk)

        if pending_points:
            if bank_tasks:
                tcache = run_shm_dir / "teacher_banks"
                cache_teacher_hiddens_parallel(
                    ctx, sorted(needed_tkeys), bank_trajs_map, tcache, gpu_tokens, score_tf32=score_tf32
                )
                nw = min(len(gpu_tokens), len(bank_tasks))
                q2b = ctx.Queue()
                for bt in bank_tasks:
                    q2b.put(bt)
                for _ in range(nw):
                    q2b.put(None)
                p2b_args = [
                    (
                        r,
                        gpu_tokens[r],
                        q2b,
                        pairs,
                        bank_trajs_map,
                        tcache,
                        bank_parts_dir,
                        manifest_sha,
                        expected_q_order,
                        args.dtype,
                        score_tf32,
                        args.chunk_size,
                        args.overwrite,
                    )
                    for r in range(nw)
                ]
                run_pool_fail_fast(
                    ctx, _phase2b_chord_score_worker, p2b_args, gpu_tokens[:nw], cleanup_dir=tcache, task_queue=q2b
                )
            for pi, a in pending_points:
                pair = pairs[pi]
                exp_deps = expected_bank_dep_map[(pi, a)]
                banks_raw = {
                    bn: json.loads(
                        (bank_parts_dir / f"{pair.name}__{alpha_tag(a)}__{bn}.json").read_text(encoding="utf-8")
                    )
                    for bn in exp_deps
                }
                rec = _assemble_point_part(
                    pair,
                    a,
                    on_rstats_map[(pi, a)],
                    dep_hashes_map[(pi, a)],
                    banks_raw,
                    manifest_sha,
                    expected_q_order=expected_q_order,
                    expected_bank_dep_shas=exp_deps,
                )
                atomic_write_json(out_dir / "parts" / f"{pair.name}__{alpha_tag(a)}.json", rec)
    finally:
        shutil.rmtree(run_shm_dir, ignore_errors=True)

    summaries = {}
    for pair in pairs:
        pts = [
            json.loads((out_dir / "parts" / f"{pair.name}__{alpha_tag(a)}.json").read_text(encoding="utf-8"))
            for a in alphas
        ]
        summaries[pair.name] = {
            "meta": asdict(pair),
            "summary": summarize_pair_geometry(pair.name, pts[0]["segment_l2_norm"], pts),
            "points": pts,
        }
    out_json = out_dir / "summary.json"
    atomic_write_json(
        out_json,
        {
            "protocol_version": PROTOCOL_VERSION,
            "manifest_sha256": manifest_sha,
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "pairs": summaries,
        },
    )
    print(f"[basin-v2.3] Completed in {time.monotonic() - t_start:.1f}s -> {out_json}", flush=True)
    return out_json


def main() -> int:
    parser = argparse.ArgumentParser(description="v2.4 Full-8-GPU FP32 Cross-Policy Chord Probe")
    parser.add_argument(
        "--out-dir",
        default="/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/analyses/basin_phase_portrait_v24_run",
    )
    parser.add_argument("--tier", choices=("stage1", "core", "all"), default="stage1")
    parser.add_argument("--pairs", default=None)
    parser.add_argument("--alphas", default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--rollout-engine", choices=("vllm",), default="vllm")
    parser.add_argument("--shm-root", default="/dev/shm")
    parser.add_argument("--rollout-tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--score-tf32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--phase1-shards", type=int, default=0)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--n-prompts", type=int, default=64)
    parser.add_argument("--max-bank-resp", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    run_probe(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
