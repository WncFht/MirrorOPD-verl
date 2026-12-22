# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy 1D chord scan analysis: barriers, zero crossings, bisection, non-uniform d/ds, feedback ratio.

Design invariants:
  - ZERO ``torch`` or CUDA imports anywhere in this module (pure stdlib at top level).
  - Fail-closed ``compute_native_feedback_ratio``: sets top-level ``r_u = None`` and
    ``r_u_qeq = None`` whenever the corresponding signed bootstrap CI is unresolved.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from examples.mirroropd.research.studies.offline_fkl.stats import (
    make_shared_bootstrap_indices,
    signed_ratio_from_arrays,
)

__all__ = [
    "alpha_tag",
    "analyze_chord_scan",
    "compute_loss_barrier",
    "compute_native_feedback_ratio",
    "compute_nonuniform_derivatives",
    "detect_phase_portrait_zeros",
    "paired_barrier_bootstrap_ci",
    "propose_bisection_targets",
    "validate_alpha_grid",
]


def alpha_tag(alpha: float) -> str:
    return f"a{int(round(float(alpha) * 10000)):05d}"


def validate_alpha_grid(alphas: Sequence[float], *, require_endpoints: bool = True) -> tuple[float, ...]:
    vals = [float(a) for a in alphas]
    if len(vals) < 2:
        raise ValueError(f"Alpha grid needs at least 2 points, got {vals}")
    if any(not math.isfinite(a) or a < 0.0 or a > 1.0 for a in vals):
        raise ValueError(f"Alphas must be finite in [0, 1], got {vals}")
    if len({round(a, 8) for a in vals}) != len(vals):
        raise ValueError(f"Duplicate alpha values detected: {vals}")
    sorted_vals = tuple(sorted(vals))
    if len({alpha_tag(a) for a in sorted_vals}) != len(sorted_vals):
        raise ValueError(f"alpha_tag filename collision detected in alpha grid: {sorted_vals}")
    if require_endpoints and (abs(sorted_vals[0] - 0.0) > 1e-9 or abs(sorted_vals[-1] - 1.0) > 1e-9):
        raise ValueError(f"Alpha grid must include endpoints 0.0 and 1.0, got {sorted_vals}")
    return sorted_vals


def compute_loss_barrier(alphas: Sequence[float], values: Sequence[float]) -> dict[str, Any]:
    import numpy as np

    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or v.ndim != 1 or len(a) != len(v) or len(a) < 2:
        raise ValueError(f"Invalid alpha/value arrays for loss barrier: {a.shape}, {v.shape}")
    if not (np.isfinite(a).all() and np.isfinite(v).all()):
        raise FloatingPointError("Non-finite alpha or loss values in compute_loss_barrier")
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
    import numpy as np

    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    if a.ndim != 1 or v.ndim != 1 or len(a) != len(v):
        raise ValueError(f"Mismatched alphas/velocities shapes: {a.shape}, {v.shape}")
    if not (np.isfinite(a).all() and np.isfinite(v).all()):
        raise FloatingPointError("Non-finite alphas or velocities in detect_phase_portrait_zeros")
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
                bracket = [float(a[i - 1]), float(a[i + 1])]
            elif i == 0 and n >= 2:
                slope = float(v[1] - v[0]) / max(1e-12, float(a[1] - a[0]))
                kind, ci_sup, bracket = "endpoint_zero", False, [float(a[0]), float(a[1])]
            elif i == n - 1 and n >= 2:
                slope = float(v[-1] - v[-2]) / max(1e-12, float(a[-1] - a[-2]))
                kind, ci_sup, bracket = "endpoint_zero", False, [float(a[-2]), float(a[-1])]
            else:
                slope, kind, ci_sup, bracket = 0.0, "endpoint_zero", False, [float(a[i]), float(a[i])]
            crossings.append(
                {
                    "alpha_star": float(a[i]),
                    "bracket": bracket,
                    "slope": float(slope),
                    "kind": kind,
                    "ci_supported": ci_sup,
                }
            )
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
                    "bracket": [al, ar],
                    "slope": float(slope),
                    "kind": "upward_crossing" if slope > 0.0 else "downward_crossing",
                    "ci_supported": ci_sup,
                }
            )
    return crossings


def propose_bisection_targets(
    alphas: Sequence[float],
    velocities: Sequence[float],
    *,
    ci_lows: Sequence[float] | None = None,
    ci_highs: Sequence[float] | None = None,
    min_bracket_width: float = 1e-3,
) -> list[dict[str, Any]]:
    """Detect sign-change brackets and propose midpoint bisection targets for ``scan-chord``."""
    import numpy as np

    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    order = np.argsort(a)
    a, v = a[order], v[order]
    lo = np.asarray(ci_lows, dtype=np.float64)[order] if ci_lows is not None else None
    hi = np.asarray(ci_highs, dtype=np.float64)[order] if ci_highs is not None else None

    proposals: list[dict[str, Any]] = []
    for i in range(len(a) - 1):
        vl, vr = float(v[i]), float(v[i + 1])
        al, ar = float(a[i]), float(a[i + 1])
        width = ar - al
        if vl * vr < 0.0 and width > float(min_bracket_width):
            mid = 0.5 * (al + ar)
            secant = al + (abs(vl) / (abs(vl) + abs(vr))) * width
            ci_sup = bool(
                lo is not None
                and hi is not None
                and ((hi[i] < 0.0 and lo[i + 1] > 0.0) or (lo[i] > 0.0 and hi[i + 1] < 0.0))
            )
            proposals.append(
                {
                    "bracket": [al, ar],
                    "width": float(width),
                    "midpoint_alpha": float(mid),
                    "secant_alpha": float(secant),
                    "kind": "upward_crossing" if vr > vl else "downward_crossing",
                    "ci_supported": ci_sup,
                }
            )
    return proposals


def compute_nonuniform_derivatives(
    coords: Sequence[float],
    losses: Sequence[float],
    velocities: Sequence[float],
    segment_norm: float,
) -> dict[str, list[float | None]]:
    """Exact 3-point Lagrange non-uniform finite-difference derivatives along arc-length ``s``."""
    import numpy as np

    a = np.asarray(coords, dtype=np.float64)
    loss_a = np.asarray(losses, dtype=np.float64)
    vel_a = np.asarray(velocities, dtype=np.float64)
    order = np.argsort(a)
    s, loss_a, vel_a = a[order] * float(segment_norm), loss_a[order], vel_a[order]
    n = len(s)
    neg_dv_ds: list[float | None] = []
    d2l_ds2: list[float | None] = []
    for i in range(n):
        if 0 < i < n - 1:
            h1, h2 = float(s[i] - s[i - 1]), float(s[i + 1] - s[i])
            if h1 <= 1e-12 or h2 <= 1e-12:
                neg_dv_ds.append(None)
                d2l_ds2.append(None)
                continue
            dv = (
                (-h2 / (h1 * (h1 + h2))) * vel_a[i - 1]
                + ((h2 - h1) / (h1 * h2)) * vel_a[i]
                + (h1 / (h2 * (h1 + h2))) * vel_a[i + 1]
            )
            d2l = 2.0 * (((loss_a[i + 1] - loss_a[i]) / h2) - ((loss_a[i] - loss_a[i - 1]) / h1)) / (h1 + h2)
            neg_dv_ds.append(float(-dv))
            d2l_ds2.append(float(d2l))
        elif i == 0 and n >= 2:
            ds = float(s[1] - s[0])
            neg_dv_ds.append(float(-(vel_a[1] - vel_a[0]) / ds) if ds > 1e-12 else None)
            d2l_ds2.append(None)
        elif i == n - 1 and n >= 2:
            ds = float(s[-1] - s[-2])
            neg_dv_ds.append(float(-(vel_a[-1] - vel_a[-2]) / ds) if ds > 1e-12 else None)
            d2l_ds2.append(None)
        else:
            neg_dv_ds.append(None)
            d2l_ds2.append(None)
    return {"projected_field_negative_slope": neg_dv_ds, "loss_second_difference": d2l_ds2}


def paired_barrier_bootstrap_ci(
    pts_sorted: Sequence[Mapping[str, Any]],
    bank: str,
    mode: str,
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Paired prompt-cluster bootstrap 95% CI for ``max_{interior}(L_alpha) - max(L_0, L_1)``."""
    import numpy as np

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
    if n_q < 2:
        return {"estimate": est, "se": None, "ci95_low": None, "ci95_high": None}
    idx = make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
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
    pts_sorted: Sequence[Mapping[str, Any]],
    mode: str = "rkl",
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Four-corner finite-chord secant feedback ratio ``r_u^sec = -D_beta / D_alpha``.

    Fail-closed: sets ``r_u = None`` whenever ``tok_signed_ci["resolved"]`` is ``False``
    (and ``r_u_qeq = None`` whenever ``qeq_signed_ci["resolved"]`` is ``False``).
    """
    import numpy as np

    if len(pts_sorted) < 2:
        return {"r_u": None, "d_alpha_V": None, "d_beta_V": None}
    p0, p1 = pts_sorted[0], pts_sorted[-1]
    k = f"v_{mode}_all"
    if not all(b in p["banks"] and k in p["banks"][b] for p in (p0, p1) for b in ("frozen_endA", "frozen_endB")):
        return {"r_u": None, "d_alpha_V": None, "d_beta_V": None}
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
        "tok_signed_ci": None,
        "r_u_qeq": None,
        "qeq_ci95_low": None,
        "qeq_ci95_high": None,
        "qeq_signed_ci": None,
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
            r00, r01 = q00_n / np.maximum(1e-12, q00_d), q01_n / np.maximum(1e-12, q01_d)
            r10, r11 = q10_n / np.maximum(1e-12, q10_d), q11_n / np.maximum(1e-12, q11_d)
            da_qeq = float(0.5 * ((r10.mean() - r00.mean()) + (r11.mean() - r01.mean())))
            db_qeq = float(0.5 * ((r01.mean() - r00.mean()) + (r11.mean() - r10.mean())))
            out["r_u_qeq"] = (-db_qeq / da_qeq) if abs(da_qeq) > 1e-12 else None
            if n_q >= 2:
                idx = make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
                b00 = q00_n[idx].sum(axis=1) / np.maximum(1e-12, q00_d[idx].sum(axis=1))
                b01 = q01_n[idx].sum(axis=1) / np.maximum(1e-12, q01_d[idx].sum(axis=1))
                b10 = q10_n[idx].sum(axis=1) / np.maximum(1e-12, q10_d[idx].sum(axis=1))
                b11 = q11_n[idx].sum(axis=1) / np.maximum(1e-12, q11_d[idx].sum(axis=1))
                b_da = 0.5 * ((b10 - b00) + (b11 - b01))
                b_db = 0.5 * ((b01 - b00) + (b11 - b10))
                tok_ci = signed_ratio_from_arrays(-db_v, -b_db, da_v, b_da, n_questions=n_q, zero_tol=1e-12)
                out["tok_signed_ci"] = tok_ci
                out["r_u"] = tok_ci["estimate"] if tok_ci["resolved"] else None
                out["ci95_low"] = tok_ci["ci95_low"]
                out["ci95_high"] = tok_ci["ci95_high"]

                q_da = 0.5 * (
                    (r10[idx].mean(axis=1) - r00[idx].mean(axis=1)) + (r11[idx].mean(axis=1) - r01[idx].mean(axis=1))
                )
                q_db = 0.5 * (
                    (r01[idx].mean(axis=1) - r00[idx].mean(axis=1)) + (r11[idx].mean(axis=1) - r10[idx].mean(axis=1))
                )
                qeq_ci = signed_ratio_from_arrays(-db_qeq, -q_db, da_qeq, q_da, n_questions=n_q, zero_tol=1e-12)
                out["qeq_signed_ci"] = qeq_ci
                out["r_u_qeq"] = qeq_ci["estimate"] if qeq_ci["resolved"] else None
                out["qeq_ci95_low"] = qeq_ci["ci95_low"]
                out["qeq_ci95_high"] = qeq_ci["ci95_high"]
    except KeyError:
        pass
    return out


def analyze_chord_scan(
    pair_name: str,
    segment_norm: float,
    points: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str] = ("rkl", "fkl"),
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Summarize 1D chord scan: barriers, zeros, bisection proposals, non-uniform d/ds, fidelity, feedback."""
    pts = sorted(points, key=lambda x: float(x["alpha"]))
    if len(pts) < 2:
        raise ValueError(f"Chord analysis requires at least 2 points, got {len(pts)}")
    nom_alphas = [float(p["alpha"]) for p in pts]
    real_alphas = [float(p.get("interpolation", {}).get("realized_alpha", p["alpha"])) for p in pts]
    bank_names = sorted(set.intersection(*(set(p["banks"].keys()) for p in pts)))

    barriers: dict[str, Any] = {}
    barrier_bootstrap: dict[str, Any] = {}
    zeros: dict[str, Any] = {}
    bisection_targets: dict[str, Any] = {}
    derivatives: dict[str, Any] = {}

    for bank in bank_names:
        for mode in modes:
            if not all(mode in p["banks"][bank] and f"v_{mode}_all" in p["banks"][bank] for p in pts):
                continue
            losses = [float(p["banks"][bank][mode]) for p in pts]
            vels = [float(p["banks"][bank][f"v_{mode}_all"]) for p in pts]
            ci_lo = [p["banks"][bank].get("bootstrap", {}).get(f"v_{mode}_all", {}).get("ci95_low") for p in pts]
            ci_hi = [p["banks"][bank].get("bootstrap", {}).get(f"v_{mode}_all", {}).get("ci95_high") for p in pts]
            use_ci = all(x is not None for x in ci_lo) and all(x is not None for x in ci_hi)
            key = f"{bank}_{mode}"
            barriers[key] = compute_loss_barrier(real_alphas, losses)
            barrier_bootstrap[key] = paired_barrier_bootstrap_ci(pts, bank, mode, n_boot=n_boot, seed=seed)
            zeros[key] = detect_phase_portrait_zeros(
                real_alphas, vels, ci_lo if use_ci else None, ci_hi if use_ci else None
            )
            bisection_targets[key] = propose_bisection_targets(
                real_alphas,
                vels,
                ci_lows=ci_lo if use_ci else None,
                ci_highs=ci_hi if use_ci else None,
            )
            derivatives[key] = compute_nonuniform_derivatives(real_alphas, losses, vels, segment_norm)

        e45_v = [
            float(p["banks"][bank]["v_rkl_e45_head_local"])
            for p in pts
            if p["banks"][bank].get("v_rkl_e45_head_local") is not None
        ]
        if len(e45_v) == len(pts):
            elo = [p["banks"][bank].get("bootstrap", {}).get("v_rkl_e45_head_local", {}).get("ci95_low") for p in pts]
            ehi = [p["banks"][bank].get("bootstrap", {}).get("v_rkl_e45_head_local", {}).get("ci95_high") for p in pts]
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
        "max_alpha_quantization_error": max(abs(ra - na) for ra, na in zip(real_alphas, nom_alphas, strict=True)),
        "max_perp_quantization_ratio": max(
            float(p.get("interpolation", {}).get("perp_error_over_segment", 0.0)) for p in pts
        ),
        "descriptive_outcome": outcome,
        "native_feedback_ratio_rkl": compute_native_feedback_ratio(pts, "rkl", n_boot=n_boot, seed=seed),
        "native_feedback_ratio_fkl": compute_native_feedback_ratio(pts, "fkl", n_boot=n_boot, seed=seed),
        "barriers": barriers,
        "barrier_bootstrap": barrier_bootstrap,
        "zero_crossings": zeros,
        "bisection_targets": bisection_targets,
        "derivatives": derivatives,
    }
