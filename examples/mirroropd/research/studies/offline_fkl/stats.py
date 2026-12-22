# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy trajectory containers, streaming serialization, bootstrap CI, and causal weights.

Design invariants:
  - ZERO ``torch`` or CUDA imports anywhere in this module (pure stdlib at top level,
    lazy ``numpy`` inside functions so ``python3 -S`` imports cleanly).
  - Fail-closed signed-ratio guards: rejects denominator sign-flips or near-zero draws
    even in the 2.5% bootstrap tails (preventing Cauchy-like SE explosions).
"""

from __future__ import annotations

import gzip
import math
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from examples.mirroropd.research.core.artifacts import (
    StreamingHashReader,
    atomic_write_hashed,
)
from examples.mirroropd.research.core.statistics import signed_ratio_ci

DEFAULT_NESTED_HORIZONS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
DEFAULT_PEAK_EQUIV_TOL: float = 0.02

__all__ = [
    "DEFAULT_NESTED_HORIZONS",
    "DEFAULT_PEAK_EQUIV_TOL",
    "TrajectoryDirectionalRows",
    "audit_behavior_logprobs",
    "causal_weights_from_xi",
    "deserialize_rows",
    "make_shared_bootstrap_indices",
    "mean_boot",
    "ratio_boot",
    "serialize_rows",
    "signed_ratio_ci",
    "signed_ratio_from_arrays",
    "summarize_boot",
    "truncate_trajectory_horizon",
    "validate_bootstrap_indices",
    "validate_trajectory_rows",
]


# ---------------------------------------------------------------------------
# Trajectory Directional Data Container & Streaming Hashed Serialization
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryDirectionalRows:
    """Compact per-token primal and analytical directional quantities with provenance."""

    q: Any
    prompt_len: int
    response_len: int
    finish_reason: str
    stop_reason: Any
    dir_names: tuple[str, ...]
    dir_hashes: dict[str, str]
    response_ids: Any  # np.ndarray [L] int64
    behavior_lp: Any  # np.ndarray [L] float64 or None
    replay_lp: Any  # np.ndarray [L] float64
    xi: Any  # np.ndarray [L, K] float64
    centering_residual_per_token: Any  # np.ndarray [L, K] float64
    losses: dict[str, Any]  # mode -> np.ndarray [L] float64
    directional_losses: dict[str, Any]  # mode -> np.ndarray [L, K] float64
    eos_head_directional: dict[str, dict[str, Any]]  # mode -> {"e45": [L, K], "e43": [L, K]}
    student_entropy: Any  # np.ndarray [L] float64
    teacher_entropy: Any  # np.ndarray [L] float64
    term_mass_student: Any  # np.ndarray [L] float64
    term_mass_teacher: Any  # np.ndarray [L] float64
    logit_pullback_hessian: dict[str, Any] | None = None
    logit_pullback_by_horizon: dict[str, dict[str, Any]] | None = None
    bank_id: str | None = None
    replicate_id: int | None = None
    generation_max_new_tokens: int | None = None
    behavior_lp_status: str | None = None

    @property
    def centering_residual_max(self) -> Any:
        import numpy as np

        return np.max(self.centering_residual_per_token, axis=0)


def serialize_rows(
    rows: Sequence[TrajectoryDirectionalRows],
    path: str | Path,
    *,
    compresslevel: int = 1,
) -> dict[str, Any]:
    """Atomically serialize ``TrajectoryDirectionalRows`` with streaming SHA-256 (zero re-read)."""
    if not rows:
        raise ValueError("Cannot serialize an empty TrajectoryDirectionalRows sequence")
    payload = {
        "schema": "trajectory_directional_rows_v1",
        "rows": [asdict(row) for row in rows],
    }

    def _write(writer: Any) -> None:
        with gzip.GzipFile(fileobj=writer, mode="wb", compresslevel=compresslevel, mtime=0) as gz:
            pickle.dump(payload, gz, protocol=pickle.HIGHEST_PROTOCOL)

    target, digest = atomic_write_hashed(path, _write)
    return {"path": str(target), "sha256": digest, "n_rows": len(rows)}


def deserialize_rows(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> list[TrajectoryDirectionalRows]:
    """Deserialize ``TrajectoryDirectionalRows`` while streaming SHA-256 verification."""
    source = Path(path)
    with StreamingHashReader(source, expected_digest=expected_sha256) as reader:
        with gzip.GzipFile(fileobj=reader, mode="rb") as gz:
            payload = pickle.load(gz)
        # Drain any trailing gzip padding bytes so the streaming digest covers the entire file.
        while reader.read(65536):
            pass

    if isinstance(payload, dict) and payload.get("schema") == "trajectory_directional_rows_v1":
        raw_rows = payload.get("rows")
    elif isinstance(payload, list):
        raw_rows = payload
    else:
        raise ValueError(f"Unrecognized TrajectoryDirectionalRows payload in {source}")

    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"Empty or malformed rows payload in {source}")
    return [TrajectoryDirectionalRows(**item) if isinstance(item, Mapping) else item for item in raw_rows]


# ---------------------------------------------------------------------------
# Fail-Closed Bootstrap Helpers & Signed Ratios
# ---------------------------------------------------------------------------


def make_shared_bootstrap_indices(n_questions: int, *, n_boot: int = 2000, seed: int = 12345) -> Any:
    import numpy as np

    if type(n_questions) is not int or n_questions <= 0:
        raise ValueError(f"n_questions must be positive int, got {n_questions!r}")
    if type(n_boot) is not int or n_boot < 2:
        raise ValueError(f"n_boot must be int >= 2, got {n_boot!r}")
    return np.random.default_rng(int(seed)).integers(0, n_questions, size=(n_boot, n_questions))


def validate_bootstrap_indices(idx: Any, n_questions: int) -> Any:
    import numpy as np

    arr = np.asarray(idx)
    if arr.ndim != 2 or arr.shape[1] != n_questions or arr.shape[0] < 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Invalid bootstrap index matrix {arr.shape}/{arr.dtype} for n_questions={n_questions}")
    if int(arr.min()) < 0 or int(arr.max()) >= n_questions:
        raise ValueError(f"Bootstrap indices out of bounds [0, {n_questions})")
    return arr


def summarize_boot(
    estimate: float,
    boot_samples: Any,
    *,
    n_questions: int | None = None,
    allow_partial_finite: bool = False,
) -> dict[str, Any]:
    """Fail-closed bootstrap summary: never fabricates ``se=0.0`` on NaN or ``n_questions < 2``."""
    import numpy as np

    if isinstance(estimate, bool) or not (
        isinstance(estimate, int | float | np.floating) and math.isfinite(float(estimate))
    ):
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "status": "nonfinite_estimate",
            "n_boot_valid": 0,
        }
    est_f = float(estimate)
    if n_questions is not None and n_questions < 2:
        return {
            "estimate": est_f,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "status": "insufficient_clusters",
            "n_boot_valid": 0,
        }
    b = np.asarray(boot_samples, dtype=np.float64)
    if b.ndim != 1 or len(b) < 2:
        return {
            "estimate": est_f,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "status": "insufficient_bootstrap_samples",
            "n_boot_valid": 0,
        }
    fin_mask = np.isfinite(b)
    n_valid = int(fin_mask.sum())
    if (not allow_partial_finite and n_valid != len(b)) or n_valid < 2:
        return {
            "estimate": est_f,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "status": "nonfinite_bootstrap_samples" if n_valid != len(b) else "unresolved_insufficient_valid_boot",
            "n_boot_valid": n_valid,
            "n_boot_total": int(len(b)),
        }
    fin = b[fin_mask]
    return {
        "estimate": est_f,
        "se": float(np.std(fin, ddof=1)),
        "ci95_low": float(np.percentile(fin, 2.5)),
        "ci95_high": float(np.percentile(fin, 97.5)),
        "status": "resolved",
        "n_boot_valid": n_valid,
        "n_boot_total": int(len(b)),
    }


def ratio_boot(num: Any, den: Any, idx: Any) -> tuple[float, Any]:
    import numpy as np

    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    if num_a.ndim != 1 or den_a.ndim != 1 or len(num_a) != len(den_a) or len(num_a) != idx.shape[1]:
        raise ValueError(f"Mismatched shapes in ratio_boot: num={num_a.shape}, den={den_a.shape}, idx={idx.shape}")
    if not (np.isfinite(num_a).all() and np.isfinite(den_a).all()):
        raise FloatingPointError("Non-finite numerator or denominator in ratio_boot")
    if np.any(den_a <= 0.0):
        raise ValueError("ratio_boot requires strictly positive denominators")
    return float(num_a.sum() / den_a.sum()), num_a[idx].sum(axis=1) / den_a[idx].sum(axis=1)


def mean_boot(vals: Any, idx: Any) -> tuple[float, Any]:
    import numpy as np

    vals_a = np.asarray(vals, dtype=np.float64)
    if vals_a.ndim != 1 or len(vals_a) != idx.shape[1]:
        raise ValueError(f"Mismatched shapes in mean_boot: vals={vals_a.shape}, idx={idx.shape}")
    if not np.isfinite(vals_a).all():
        raise FloatingPointError("Non-finite values in mean_boot")
    return float(vals_a.mean()), vals_a[idx].mean(axis=1)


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
    """Signed ratio summary supporting both positive and negative denominators.

    Marks the ratio resolved iff:
      1. The denominator's ``(1 - alpha)`` bootstrap CI strictly excludes zero
         (``den_ci_low > zero_tol`` or ``den_ci_high < -zero_tol``), AND
      2. ZERO bootstrap denominator draws flip sign or fall within
         ``max(zero_tol, rel_zero_tol * |den_est|)`` of zero (preventing 2.5% tail
         singularities from exploding ``se`` to ``1e14``).
    Otherwise returns ``resolved=False``, ``estimate=None``, and explicit undecided status
    with ``tail_sign_flip_draws`` diagnostic count.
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

    # Guard against 2.5% bootstrap tail sign-flips or near-zero draws that cause SE explosion.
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


# ---------------------------------------------------------------------------
# Strict Boundary Validator for TrajectoryDirectionalRows
# ---------------------------------------------------------------------------


def validate_trajectory_rows(
    rows: Sequence[TrajectoryDirectionalRows],
    expected_dir_names: Sequence[str] | None = None,
    *,
    required_modes: Sequence[str] = (),
    require_behavior_lp: bool = False,
    expected_generation_cap: int | None = None,
) -> tuple[str, ...]:
    """Validate provenance, shapes, and finiteness across ALL rows ONCE at boundary."""
    import numpy as np

    if not rows:
        raise ValueError("rows sequence is empty")
    ref_dirs = tuple(rows[0].dir_names) if expected_dir_names is None else tuple(expected_dir_names)
    if not ref_dirs:
        raise ValueError("Direction names cannot be empty")
    ref_hashes = rows[0].dir_hashes
    if set(ref_hashes.keys()) != set(ref_dirs) or any(not str(ref_hashes[d]) for d in ref_dirs):
        raise ValueError(f"Incomplete dir_hashes {ref_hashes!r} for directions {ref_dirs}")
    ref_bank_id = rows[0].bank_id
    ref_rep_id = rows[0].replicate_id
    ref_cap = rows[0].generation_max_new_tokens
    if expected_generation_cap is not None and ref_cap is not None and int(ref_cap) != int(expected_generation_cap):
        raise ValueError(f"Row generation_max_new_tokens={ref_cap} != expected {expected_generation_cap}")

    seen_q: set[Any] = set()
    k = len(ref_dirs)
    for i, r in enumerate(rows):
        if r.q in seen_q:
            raise ValueError(f"Duplicate question ID {r.q!r} at row {i}")
        seen_q.add(r.q)
        length = int(r.response_len)
        if length <= 0:
            raise ValueError(f"Row {i} (q={r.q!r}) has non-positive response_len={length}")
        if tuple(r.dir_names) != ref_dirs or r.dir_hashes != ref_hashes:
            raise ValueError(f"Row {i} direction names/hashes mismatch against row 0")
        if r.bank_id != ref_bank_id or r.replicate_id != ref_rep_id or r.generation_max_new_tokens != ref_cap:
            raise ValueError(f"Row {i} provenance mismatch: bank_id/replicate_id/cap differ from row 0")
        if r.response_ids.shape != (length,) or r.replay_lp.shape != (length,) or not np.isfinite(r.replay_lp).all():
            raise ValueError(f"Row {i} response_ids or replay_lp invalid")
        if r.xi.shape != (length, k) or not np.isfinite(r.xi).all():
            raise ValueError(f"Row {i} xi invalid")
        if r.centering_residual_per_token.shape != (length, k) or not np.isfinite(r.centering_residual_per_token).all():
            raise ValueError(f"Row {i} centering_residual_per_token invalid")
        if require_behavior_lp:
            if r.behavior_lp is None:
                raise ValueError(f"Row {i} (q={r.q!r}) missing required behavior_lp")
            if r.behavior_lp.shape != (length,) or not np.isfinite(r.behavior_lp).all():
                raise ValueError(f"Row {i} (q={r.q!r}) behavior_lp invalid")
        elif r.behavior_lp is not None:
            beh = np.asarray(r.behavior_lp, dtype=np.float64)
            if beh.ndim != 1 or not np.isfinite(beh).all():
                raise ValueError(f"Row {i} (q={r.q!r}) behavior_lp contains non-finite or non-1D values")
        for m in required_modes:
            if m not in r.losses or m not in r.directional_losses:
                raise KeyError(f"Row {i} missing required objective {m!r}")
            if r.losses[m].shape != (length,) or not np.isfinite(r.losses[m]).all():
                raise ValueError(f"Row {i} losses[{m!r}] invalid")
            if r.directional_losses[m].shape != (length, k) or not np.isfinite(r.directional_losses[m]).all():
                raise ValueError(f"Row {i} directional_losses[{m!r}] invalid")
    return ref_dirs


# ---------------------------------------------------------------------------
# Causal Prefix Weights, Horizon Truncation & Behavior Logprob Audit (Bug #6)
# ---------------------------------------------------------------------------


def causal_weights_from_xi(xi: Any) -> tuple[Any, Any, float, float]:
    import numpy as np

    xi64 = np.asarray(xi, dtype=np.float64)
    length = len(xi64)
    if length == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, 0.0, 0.0
    if not np.isfinite(xi64).all():
        raise FloatingPointError("Non-finite xi in causal_weights_from_xi")
    csum = np.cumsum(xi64)
    p_tok = np.empty(length, dtype=np.float64)
    p_tok[0] = 0.0
    if length > 1:
        p_tok[1:] = csum[:-1]
    s_l = float(csum[-1])
    denom = np.arange(1, length + 1, dtype=np.float64)
    w_seq = (s_l / float(length)) - np.cumsum((xi64 / denom)[::-1])[::-1]
    return p_tok, w_seq, float(p_tok.sum()), s_l


def truncate_trajectory_horizon(row: TrajectoryDirectionalRows, horizon: int) -> tuple[int, str]:
    if type(horizon) is not int or horizon <= 0:
        raise ValueError(f"horizon must be a positive int, got {horizon!r}")
    length = int(row.response_len)
    if length <= horizon and row.finish_reason == "stop":
        return length, "stop"
    if length < horizon and row.finish_reason == "repetition":
        return length, "repetition"
    return min(length, horizon), "length"


def audit_behavior_logprobs(
    trajectories: Sequence[Mapping[str, Any]],
    replay_logprobs: Sequence[Any],
    *,
    require_exact: bool = False,
) -> dict[str, Any]:
    """Audit historical ``response_logprobs`` against replayed logprobs without silent skips (Bug #6 fix)."""
    import numpy as np

    if len(trajectories) != len(replay_logprobs):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs replay_logprobs ({len(replay_logprobs)})")

    expected_tokens = 0
    audited_tokens = 0
    missing_qs: list[Any] = []
    misaligned_qs: list[Any] = []
    nonfinite_qs: list[Any] = []
    diffs: list[Any] = []

    for idx, (tr, rep_raw) in enumerate(zip(trajectories, replay_logprobs, strict=True)):
        q_id = tr.get("q", idx)
        rep = np.asarray(rep_raw, dtype=np.float64)
        if rep.ndim != 1 or not np.isfinite(rep).all():
            raise ValueError(f"Non-finite or non-1D replay logprobs on q={q_id!r}")
        r_len = int(len(rep))
        expected_tokens += r_len

        beh_raw = tr.get("response_logprobs")
        if beh_raw is None:
            missing_qs.append(q_id)
            continue
        if isinstance(beh_raw, str | bytes) or not isinstance(beh_raw, Sequence | np.ndarray):
            misaligned_qs.append(q_id)
            continue
        try:
            beh = np.asarray(beh_raw, dtype=np.float64)
        except (TypeError, ValueError):
            misaligned_qs.append(q_id)
            continue
        if beh.ndim != 1 or len(beh) != r_len:
            misaligned_qs.append(q_id)
            continue
        if not np.isfinite(beh).all():
            nonfinite_qs.append(q_id)
            continue
        if r_len > 0:
            diffs.append(rep - beh)
            audited_tokens += r_len

    coverage_exact = bool(
        audited_tokens == expected_tokens and not missing_qs and not misaligned_qs and not nonfinite_qs
    )
    if require_exact and not coverage_exact:
        raise ValueError(
            "Incomplete or invalid behavior response_logprobs: "
            f"audited_tokens={audited_tokens}, expected_tokens={expected_tokens}, "
            f"missing={missing_qs[:5]}, misaligned={misaligned_qs[:5]}, nonfinite={nonfinite_qs[:5]}"
        )

    out: dict[str, Any] = {
        "n_questions": len(trajectories),
        "expected_tokens": int(expected_tokens),
        "audited_tokens": int(audited_tokens),
        "coverage_exact": coverage_exact,
        "missing_questions": missing_qs,
        "misaligned_questions": misaligned_qs,
        "nonfinite_questions": nonfinite_qs,
        "max_abs_lp_diff": None,
        "mean_abs_lp_diff": None,
        "p99_abs_lp_diff": None,
        "signed_mean_lp_diff": None,
    }
    if diffs:
        all_d = np.concatenate(diffs)
        abs_d = np.abs(all_d)
        out.update(
            {
                "signed_mean_lp_diff": float(np.mean(all_d)),
                "mean_abs_lp_diff": float(np.mean(abs_d)),
                "max_abs_lp_diff": float(np.max(abs_d)),
                "p99_abs_lp_diff": float(np.percentile(abs_d, 99)),
            }
        )
    return out
