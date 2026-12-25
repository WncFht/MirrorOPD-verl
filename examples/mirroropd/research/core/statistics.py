# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prompt-level bootstrap; callers aggregate repeated rollouts before sampling."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any


def _linear_quantile(sorted_draws: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_draws) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_draws[lo] * (1.0 - frac) + sorted_draws[hi] * frac


def _finite_floats(values: Sequence[Any], label: str) -> list[float]:
    vals = [float(x) for x in values]
    if not vals:
        raise ValueError(f"{label} requires nonempty observations")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{label} requires finite observations")
    return vals


def mean_ci(values, n=2000, *, seed=42):
    """Symmetric linear-interpolated 95% bootstrap percentile CI for the sample mean."""
    n = _validate_draw_count(n)
    vals = _finite_floats(values, "Bootstrap")
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return [_linear_quantile(draws, 0.025), _linear_quantile(draws, 0.975)]


def ratio_ci(before, after, n=2000, *, seed=42):
    """Symmetric linear-interpolated 95% bootstrap percentile CI for ``sum(after) / sum(before)``."""
    n = _validate_draw_count(n)
    b_vals = _finite_floats(before, "Ratio bootstrap")
    a_vals = _finite_floats(after, "Ratio bootstrap")
    if len(b_vals) != len(a_vals):
        raise ValueError("Ratio bootstrap requires paired observations of equal length")
    rng = random.Random(seed)
    k = len(b_vals)
    draws: list[float] = []
    for _ in range(n):
        ids = rng.choices(range(k), k=k)
        denominator = sum(b_vals[i] for i in ids)
        if denominator <= 0.0:
            raise ValueError("Ratio bootstrap denominator must be positive")
        ratio = sum(a_vals[i] for i in ids) / denominator
        if not math.isfinite(ratio):
            raise ValueError("Ratio bootstrap produced non-finite ratio")
        draws.append(ratio)
    draws.sort()
    return [_linear_quantile(draws, 0.025), _linear_quantile(draws, 0.975)]


def paired_mean_difference(before, after, n=5000, *, seed=42):
    """Percentile CI of paired sample differences; does not represent training-seed variation."""
    import numpy as np

    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if before.ndim != 1 or before.shape != after.shape or before.size == 0 or n < 40:
        raise ValueError("Paired bootstrap requires equal nonempty vectors and at least 40 draws")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Paired bootstrap requires finite observations")
    delta = after - before
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(len(delta), size=(n, len(delta)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        before=float(before.mean()),
        after=float(after.mean()),
        delta=float(delta.mean()),
        ci_low=float(low),
        ci_high=float(high),
        increased_prompts=int((delta > 0).sum()),
    )


def _validate_draw_count(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 40:
        raise ValueError(f"Bootstrap requires an integer n >= 40, got {n!r}")
    return n


def _align_vectors(values: Sequence[Any], np_module: Any) -> list[Any]:
    if isinstance(values[0], Mapping):
        if not all(isinstance(v, Mapping) for v in values):
            raise ValueError("All paired inputs must be mappings when the first input is a mapping")
        keys = list(values[0].keys())
        key_set = set(keys)
        for mapping in values[1:]:
            if len(mapping) != len(keys) or set(mapping.keys()) != key_set:
                raise ValueError("Paired mapping inputs must have identical prompt keys")
        arrays = [np_module.asarray([mapping[k] for k in keys], dtype=float) for mapping in values]
    else:
        arrays = [np_module.asarray(v, dtype=float) for v in values]

    ref_shape = arrays[0].shape
    for arr in arrays:
        if arr.ndim != 1 or arr.shape != ref_shape or arr.size == 0:
            raise ValueError("Paired bootstrap requires equal nonempty 1D vectors")
        if not np_module.isfinite(arr).all():
            raise ValueError("Paired bootstrap requires finite observations")
    return arrays


def gap_recovery(before, after, teacher, *, n: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Paired prompt-cluster bootstrap for unclipped task GapRecovery (after - before) / (teacher - before)."""
    import numpy as np

    n = _validate_draw_count(n)
    before_arr, after_arr, teacher_arr = _align_vectors((before, after, teacher), np)
    count = before_arr.size

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, count, size=(n, count))
    boot_before = before_arr[idx].mean(axis=1)
    boot_after = after_arr[idx].mean(axis=1)
    boot_teacher = teacher_arr[idx].mean(axis=1)

    b = float(before_arr.mean())
    a = float(after_arr.mean())
    t = float(teacher_arr.mean())
    gain = a - b
    den = t - b
    boot_gain = boot_after - boot_before
    boot_den = boot_teacher - boot_before

    den_low, den_high = [float(x) for x in np.quantile(boot_den, [0.025, 0.975])]
    gain_low, gain_high = [float(x) for x in np.quantile(boot_gain, [0.025, 0.975])]
    zero_separated = bool(den_low > 0.0 or den_high < 0.0)
    zero_fraction = float(np.mean(np.abs(boot_den) <= 1e-12))
    resolved = bool(zero_separated and zero_fraction == 0.0 and abs(den) > 1e-12)
    recovery = float(gain / den) if abs(den) > 1e-12 else None

    if resolved:
        ci_low, ci_high = [float(x) for x in np.quantile(boot_gain / boot_den, [0.025, 0.975])]
    else:
        ci_low, ci_high = None, None

    interpretation = (
        "positive_teacher_gap" if den > 1e-12 else ("teacher_below_student" if den < -1e-12 else "undefined_zero_gap")
    )
    return {
        "before": b,
        "after": a,
        "teacher": t,
        "gain": gain,
        "teacher_gap": den,
        "gap_recovery": recovery,
        "gap_recovery_percent": 100.0 * recovery if recovery is not None else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ratio_ci_low": 100.0 * ci_low if ci_low is not None else None,
        "ratio_ci_high": 100.0 * ci_high if ci_high is not None else None,
        "gain_ci_low": gain_low,
        "gain_ci_high": gain_high,
        "denominator_ci_low": den_low,
        "denominator_ci_high": den_high,
        "zero_separated": zero_separated,
        "resolved": resolved,
        "denominator_ci_crosses_zero": not zero_separated,
        "bootstrap_zero_denominator_fraction": zero_fraction,
        "interpretation": interpretation,
    }


def signed_ratio_ci(
    num_by_prompt,
    den_by_prompt,
    *,
    n: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Prompt-cluster bootstrap for signed ratios ``sum(num) / sum(den)`` supporting both signs.

    Resolves the ratio and its percentile CI only when the aggregate denominator's ``(1 - alpha)``
    bootstrap interval strictly excludes zero (``den_ci_low > 0`` or ``den_ci_high < 0``).
    """
    import numpy as np

    n = _validate_draw_count(n)
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}")

    num, den = _align_vectors((num_by_prompt, den_by_prompt), np)
    count = num.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, count, size=(n, count))

    num_sum = float(num.sum())
    den_sum = float(den.sum())
    num_draws = num[idx].sum(axis=1)
    den_draws = den[idx].sum(axis=1)

    q_low = alpha_f / 2.0
    q_high = 1.0 - q_low
    den_ci_low, den_ci_high = [float(x) for x in np.quantile(den_draws, [q_low, q_high])]
    zero_separated = bool(den_ci_low > 0.0 or den_ci_high < 0.0)

    den_sign = 1 if den_sum > 0.0 else (-1 if den_sum < 0.0 else 0)
    nonzero_mask = den_draws != 0.0
    tail_zero_draws = int(np.sum(~nonzero_mask))
    tail_sign_flip_draws = int(np.sum((den_draws * den_sign) <= 0.0)) if den_sign != 0 else int(n)

    resolved = False
    ratio: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None

    if zero_separated and abs(den_sum) > 0.0:
        if tail_zero_draws == 0:
            ratio_draws = num_draws / den_draws
        else:
            ratio_draws = num_draws[nonzero_mask] / den_draws[nonzero_mask]
        if ratio_draws.size > 0 and np.isfinite(ratio_draws).all():
            cand_ratio = float(num_sum / den_sum)
            if math.isfinite(cand_ratio):
                ci_low, ci_high = [float(x) for x in np.quantile(ratio_draws, [q_low, q_high])]
                ratio = cand_ratio
                resolved = True

    return {
        "resolved": resolved,
        "zero_separated": zero_separated,
        "ratio": ratio,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "num_sum": num_sum,
        "den_sum": den_sum,
        "den_ci_low": den_ci_low,
        "den_ci_high": den_ci_high,
        "den_sign": den_sign,
        "tail_zero_draws": tail_zero_draws,
        "tail_sign_flip_draws": tail_sign_flip_draws,
        "n_prompts": int(count),
        "n_draws": int(n),
        "alpha": alpha_f,
    }


def signed_ratio_from_arrays(
    num_est: float,
    num_boot: Any,
    den_est: float,
    den_boot: Any,
    *,
    n_questions: int | None = None,
    alpha: float = 0.05,
    zero_tol: float = 1e-12,
    rel_zero_tol: float = 1e-6,
) -> dict[str, Any]:
    """Fail-closed signed ratio summary supporting positive and negative denominators.

    Marks the ratio resolved iff:
      1. The denominator's ``(1 - alpha)`` bootstrap CI strictly excludes zero
         (``den_ci_low > zero_tol`` or ``den_ci_high < -zero_tol``), AND
      2. Zero bootstrap denominator draws flip sign or fall within
         ``max(zero_tol, rel_zero_tol * |den_est|)`` of zero (preventing tail
         singularities from exploding ``se``).
    """
    import numpy as np

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    if not (math.isfinite(float(num_est)) and math.isfinite(float(den_est))):
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": None,
            "den_ci_low": None,
            "den_ci_high": None,
            "tail_sign_flip_draws": 0,
            "status": "nonfinite_estimate",
        }
    nb = np.asarray(num_boot, dtype=np.float64)
    db = np.asarray(den_boot, dtype=np.float64)
    if nb.ndim != 1 or db.ndim != 1 or nb.shape != db.shape or len(nb) < 2:
        raise ValueError(f"Invalid bootstrap arrays in signed_ratio_from_arrays: {nb.shape} vs {db.shape}")
    if not (np.isfinite(nb).all() and np.isfinite(db).all()):
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": bool(den_est > 0.0),
            "den_ci_low": None,
            "den_ci_high": None,
            "tail_sign_flip_draws": 0,
            "status": "nonfinite_bootstrap_samples",
        }

    q_lo, q_hi = alpha_f / 2.0, 1.0 - alpha_f / 2.0
    den_lo, den_hi = [float(x) for x in np.quantile(db, [q_lo, q_hi])]
    tol = max(0.0, float(zero_tol))
    zero_sep = bool(den_lo > tol or den_hi < -tol)
    den_positive = bool(den_est > 0.0)
    eff_tol = max(tol, max(0.0, float(rel_zero_tol)) * abs(float(den_est)))
    same_sign_safe = (db > eff_tol) if den_positive else (db < -eff_tol)
    tail_flips = int(len(db) - int(np.sum(same_sign_safe)))

    if n_questions is not None and n_questions < 2:
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": den_positive,
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "tail_sign_flip_draws": tail_flips,
            "status": "insufficient_clusters",
        }
    if not zero_sep or abs(float(den_est)) <= tol:
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": den_positive,
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "tail_sign_flip_draws": tail_flips,
            "status": "unresolved_denominator_not_separated_from_zero",
        }

    ci_positive = bool(den_lo > tol)
    ci_consistent_safe = (db > eff_tol) if ci_positive else (db < -eff_tol)
    tail_flips_ci = int(len(db) - int(np.sum(ci_consistent_safe)))
    if tail_flips_ci > 0 or (den_positive != ci_positive):
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": ci_positive,
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "tail_sign_flip_draws": tail_flips_ci,
            "status": "unresolved_denominator_tail_sign_flip",
        }

    ratio_draws = nb / db
    se_val = float(np.std(ratio_draws, ddof=1))
    if ratio_draws.size < 2 or not np.isfinite(ratio_draws).all() or not math.isfinite(se_val):
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": ci_positive,
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "tail_sign_flip_draws": tail_flips_ci,
            "status": "unresolved_degenerate_ratio_draws",
        }
    ci_lo, ci_hi = [float(x) for x in np.quantile(ratio_draws, [q_lo, q_hi])]
    return {
        "estimate": float(num_est / den_est),
        "se": se_val,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "resolved": True,
        "zero_separated": True,
        "denom_positive": ci_positive,
        "den_ci_low": den_lo,
        "den_ci_high": den_hi,
        "tail_sign_flip_draws": 0,
        "status": "resolved",
        "n_boot_valid": int(ratio_draws.size),
        "n_boot_total": int(len(nb)),
    }
