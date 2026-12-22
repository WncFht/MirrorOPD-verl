# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy statistical estimators, operator accounting, cross-eval, and chord analysis.

Design invariants:
  - ZERO ``torch`` or CUDA imports anywhere in this module (pure stdlib at top level,
    lazy ``numpy`` inside functions so ``python3 -S`` imports cleanly).
  - Single-pass boundary validation via ``validate_trajectory_rows`` (validated ONCE
    at entry to ``compute_nested_horizon_bundle`` rather than 21 times across horizons).
  - Fail-closed nested-horizon Hessian aggregation (Bug #4 fix: NEVER drops ``None``
    rows from numerator while retaining their token length in denominator ``tot_l``).
  - Complete behavior logprob coverage accounting (Bug #6 fix: ALWAYS reports
    ``expected_tokens`` and ``coverage_exact``, never silently skipping missing or
    length-misaligned ``response_logprobs``).
  - Signed ratio bootstrap supporting negative denominators via
    ``research.core.statistics.signed_ratio_ci`` (valid iff denominator CI strictly
    excludes zero, else explicitly marked undecided).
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
    "_classify_path_law_semantics",
    "alpha_tag",
    "analyze_chord_scan",
    "audit_behavior_logprobs",
    "causal_weights_from_xi",
    "compute_behavior_replay_and_mismatch_diagnostics",
    "compute_hessian_symmetry_report",
    "compute_loss_barrier",
    "compute_native_feedback_ratio",
    "compute_nested_horizon_bundle",
    "compute_nonuniform_derivatives",
    "compute_operator_entry_joint_bootstrap",
    "compute_proposition7_cross_table",
    "compute_response_scalar_ratio_ci",
    "compute_single_bank_gamma_matrix_from_rows",
    "deserialize_rows",
    "detect_phase_portrait_zeros",
    "evaluate_finite_step_response_certificate",
    "make_shared_bootstrap_indices",
    "mean_boot",
    "paired_barrier_bootstrap_ci",
    "propose_bisection_targets",
    "ratio_boot",
    "score_residual_from_vectors",
    "serialize_rows",
    "signed_ratio_ci",
    "signed_ratio_from_arrays",
    "summarize_boot",
    "truncate_trajectory_horizon",
    "validate_alpha_grid",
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
) -> dict[str, Any]:
    """Signed ratio summary supporting both positive and negative denominators.

    Marks the ratio resolved iff the denominator's ``(1 - alpha)`` bootstrap CI
    strictly excludes zero (``den_ci_low > zero_tol`` or ``den_ci_high < -zero_tol``);
    otherwise returns ``resolved=False``, ``estimate=None``, and explicit undecided status.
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
            "status": "nonfinite_bootstrap_samples",
        }

    q_lo, q_hi = alpha_f / 2.0, 1.0 - alpha_f / 2.0
    den_lo, den_hi = [float(x) for x in np.quantile(db, [q_lo, q_hi])]
    tol = max(0.0, float(zero_tol))
    zero_sep = bool(den_lo > tol or den_hi < -tol)
    if n_questions is not None and n_questions < 2:
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": bool(den_est > 0.0),
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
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
            "denom_positive": bool(den_est > 0.0),
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "status": "unresolved_denominator_not_separated_from_zero",
        }

    nonzero = db != 0.0
    ratio_draws = nb[nonzero] / db[nonzero]
    if ratio_draws.size < 2 or not np.isfinite(ratio_draws).all():
        return {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "zero_separated": False,
            "denom_positive": bool(den_est > 0.0),
            "den_ci_low": den_lo,
            "den_ci_high": den_hi,
            "status": "unresolved_degenerate_ratio_draws",
        }
    ci_lo, ci_hi = [float(x) for x in np.quantile(ratio_draws, [q_lo, q_hi])]
    return {
        "estimate": float(num_est / den_est),
        "se": float(np.std(ratio_draws, ddof=1)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "resolved": True,
        "zero_separated": True,
        "denom_positive": bool(den_lo > 0.0),
        "den_ci_low": den_lo,
        "den_ci_high": den_hi,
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
    """Audit historical ``response_logprobs`` against replayed logprobs without silent skips (Bug #6 fix).

    ALWAYS reports ``expected_tokens``, ``audited_tokens``, and ``coverage_exact``
    alongside missing, length-misaligned, and non-finite question lists.
    """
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


def compute_behavior_replay_and_mismatch_diagnostics(
    rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    generation_max_new_tokens: int,
    horizon: int | None = None,
    require_behavior_lp: bool = False,
    boot_idx: Any = None,
    n_boot: int = 2000,
    seed: int = 12345,
    _validated: bool = False,
) -> dict[str, Any]:
    """Fixed-horizon martingale (``D1``, ``D2``, ``D1 - D2``) and policy mismatch (``M_T``).

    Always reports ``expected_tokens``, ``audited_tokens``, and ``coverage_exact`` (Bug #6 fix).
    """
    import numpy as np

    if type(generation_max_new_tokens) is not int or generation_max_new_tokens <= 0:
        raise ValueError(f"generation_max_new_tokens must be positive int, got {generation_max_new_tokens!r}")
    t_h = generation_max_new_tokens if horizon is None else horizon
    if type(t_h) is not int or not (1 <= t_h <= generation_max_new_tokens):
        raise ValueError(f"horizon must be int in [1, {generation_max_new_tokens}], got {t_h!r}")

    if not _validated:
        validate_trajectory_rows(
            rows, dir_names, require_behavior_lp=require_behavior_lp, expected_generation_cap=generation_max_new_tokens
        )
    if any(r.response_len > generation_max_new_tokens for r in rows):
        raise ValueError("Observed response length exceeds generation_max_new_tokens")

    n_q = len(rows)
    idx = (
        validate_bootstrap_indices(boot_idx, n_q)
        if boot_idx is not None
        else make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    )

    eff_lens = np.empty(n_q, dtype=np.float64)
    outcomes: list[str] = []
    lp_deltas: list[Any] = []
    missing_qs: list[Any] = []
    misaligned_qs: list[Any] = []

    for i, r in enumerate(rows):
        l_eff, oc = truncate_trajectory_horizon(r, t_h)
        eff_lens[i] = float(l_eff)
        outcomes.append(oc)
        if r.behavior_lp is None:
            missing_qs.append(r.q)
        else:
            beh = np.asarray(r.behavior_lp, dtype=np.float64)
            if beh.ndim != 1 or len(beh) != r.response_len or not np.isfinite(beh).all():
                if require_behavior_lp:
                    raise ValueError(f"Row {i} (q={r.q!r}) has misaligned or non-finite behavior_lp")
                misaligned_qs.append(r.q)
            else:
                lp_deltas.append(r.replay_lp[:l_eff] - beh[:l_eff])

    expected_tokens = int(eff_lens.sum())
    audited_tokens = int(sum(len(d) for d in lp_deltas))
    has_all_beh = bool(not missing_qs and not misaligned_qs and audited_tokens == expected_tokens)
    if require_behavior_lp and not has_all_beh:
        raise ValueError(
            f"Missing or misaligned behavior_lp (audited={audited_tokens}, expected={expected_tokens}, "
            f"missing={missing_qs[:5]}, misaligned={misaligned_qs[:5]})"
        )

    lp_replay: dict[str, Any] = {
        "n_questions": n_q,
        "horizon": t_h,
        "generation_max_new_tokens": generation_max_new_tokens,
        "expected_tokens": expected_tokens,
        "total_tokens": expected_tokens,
        "audited_tokens": audited_tokens,
        "coverage_exact": has_all_beh,
        "all_behavior_lp_present": has_all_beh,
        "missing_behavior_lp_questions": missing_qs,
        "misaligned_behavior_lp_questions": misaligned_qs,
    }
    ratio_overflow = False
    if lp_deltas:
        all_d = np.concatenate(lp_deltas)
        abs_d = np.abs(all_d)
        with np.errstate(over="ignore", invalid="ignore"):
            all_rho = np.exp(all_d)
        ratio_overflow = bool(not np.isfinite(all_rho).all())
        lp_replay.update(
            {
                "signed_mean_lp_diff": float(np.mean(all_d)),
                "min_lp_diff": float(np.min(all_d)),
                "max_lp_diff": float(np.max(all_d)),
                "mae_lp_diff": float(np.mean(abs_d)),
                "rms_lp_diff": float(np.sqrt(np.mean(all_d * all_d))),
                "p95_abs_lp_diff": float(np.percentile(abs_d, 95)),
                "p99_abs_lp_diff": float(np.percentile(abs_d, 99)),
                "max_abs_lp_diff": float(np.max(abs_d)),
                "max_importance_ratio": float(np.max(all_rho)) if not ratio_overflow else None,
                "importance_ratio_overflow": ratio_overflow,
                "token_ess_diagnostic": (
                    float((all_rho.sum() ** 2) / max(1e-30, float((all_rho * all_rho).sum())))
                    if not ratio_overflow
                    else None
                ),
            }
        )

    by_dir: dict[str, Any] = {}
    for d_idx, dn in enumerate(dir_names):
        xi_sums = np.empty(n_q, dtype=np.float64)
        rho_xi_sums = np.empty(n_q, dtype=np.float64)
        mis_sums = np.empty(n_q, dtype=np.float64)
        d1_v = np.empty(n_q, dtype=np.float64)
        d2_v = np.empty(n_q, dtype=np.float64)
        m_t_v = np.empty(n_q, dtype=np.float64)
        rem_t_v = np.empty(n_q, dtype=np.float64)
        c_res_list: list[Any] = []
        capped_d1 = 0.0
        max_w_term = 0.0

        for i, r in enumerate(rows):
            l_eff = int(eff_lens[i])
            xi_s = r.xi[:l_eff, d_idx]
            _, _, d1, s_l = causal_weights_from_xi(xi_s)
            d2 = float(l_eff - t_h) * s_l
            xi_sums[i], d1_v[i], d2_v[i] = s_l, d1, d2
            if outcomes[i] == "length":
                capped_d1 += d1
            c_res_list.append(r.centering_residual_per_token[:l_eff, d_idx])
            if has_all_beh and not ratio_overflow:
                assert r.behavior_lp is not None
                d_lp = r.replay_lp[:l_eff] - r.behavior_lp[:l_eff]
                rho = np.exp(d_lp)
                omr_xi = -np.expm1(d_lp) * xi_s
                r_xi = rho * xi_s
                w_h = float(t_h) - np.arange(1, l_eff + 1, dtype=np.float64)
                mt_vec = w_h * omr_xi
                rho_xi_sums[i], mis_sums[i] = float(r_xi.sum()), float(omr_xi.sum())
                m_t_v[i], rem_t_v[i] = float(mt_vec.sum()), float((w_h * r_xi).sum())
                max_w_term = max(max_w_term, float(np.max(np.abs(mt_vec))))
            else:
                rho_xi_sums[i] = mis_sums[i] = m_t_v[i] = rem_t_v[i] = float("nan")

        all_cres = np.concatenate(c_res_list)
        entry: dict[str, Any] = {
            "horizon": t_h,
            "horizon_centering_residual_max": float(np.max(all_cres)),
            "horizon_centering_residual_p99": float(np.percentile(all_cres, 99)),
            "xi_tok_mean": summarize_boot(*ratio_boot(xi_sums, eff_lens, idx), n_questions=n_q),
            "xi_traj_sum_mean": summarize_boot(*mean_boot(xi_sums, idx), n_questions=n_q),
            "D1_over_L": summarize_boot(*ratio_boot(d1_v, eff_lens, idx), n_questions=n_q),
            "D2_over_L": summarize_boot(*ratio_boot(d2_v, eff_lens, idx), n_questions=n_q),
            "martingale_D1_minus_D2_over_L": summarize_boot(*ratio_boot(d1_v - d2_v, eff_lens, idx), n_questions=n_q),
            "capped_D1_signed_share": float(capped_d1 / d1_v.sum()) if abs(float(d1_v.sum())) > 1e-12 else None,
        }
        if has_all_beh and not ratio_overflow:
            mt_est, mt_b = ratio_boot(m_t_v, eff_lens, idx)
            rem_est, rem_b = ratio_boot(rem_t_v, eff_lens, idx)
            mart_est = float(entry["martingale_D1_minus_D2_over_L"]["estimate"])
            entry.update(
                {
                    "rho_xi_tok_mean": summarize_boot(*ratio_boot(rho_xi_sums, eff_lens, idx), n_questions=n_q),
                    "mismatch_1_minus_rho_xi_tok_mean": summarize_boot(
                        *ratio_boot(mis_sums, eff_lens, idx), n_questions=n_q
                    ),
                    "predicted_policy_mismatch_over_L": summarize_boot(mt_est, mt_b, n_questions=n_q),
                    "martingale_after_mismatch_over_L": summarize_boot(rem_est, rem_b, n_questions=n_q),
                    "martingale_decomp_algebraic_gap": float(abs((mart_est - mt_est) - rem_est)),
                    "max_abs_weighted_mismatch_token": max_w_term,
                }
            )
        elif has_all_beh and ratio_overflow:
            entry["mismatch_status"] = "invalid_importance_ratio_overflow"
        elif not has_all_beh:
            entry["mismatch_status"] = "incomplete_behavior_logprobs"
        by_dir[dn] = entry

    return {"behavior_replay": lp_replay, "by_direction": by_dir}


# ---------------------------------------------------------------------------
# Cross-Replicate Single-Bank Gamma & Fail-Closed Nested Horizons (Bug #4 Fix)
# ---------------------------------------------------------------------------


def compute_single_bank_gamma_matrix_from_rows(
    rep0_rows: Sequence[TrajectoryDirectionalRows],
    rep1_rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    horizon: int | None = None,
    boot_idx: Any = None,
    n_boot: int = 2000,
    seed: int = 12345,
    return_boot_arrays: bool = False,
    _validated: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Cross-replicate ``[K, K]`` Report 01 single-bank Gamma matrix with LOO & EOS summaries."""
    import numpy as np

    if not _validated:
        validate_trajectory_rows(rep0_rows, dir_names, required_modes=modes)
        validate_trajectory_rows(rep1_rows, dir_names, required_modes=modes)
    n_q = len(rep0_rows)
    if len(rep1_rows) != n_q or [r.q for r in rep0_rows] != [r.q for r in rep1_rows]:
        raise ValueError("Question count or order mismatch between rep0_rows and rep1_rows")
    if rep0_rows[0].dir_hashes != rep1_rows[0].dir_hashes:
        raise ValueError("Direction hash mismatch between rep0_rows and rep1_rows")
    if rep0_rows is rep1_rows or any(a is b for a, b in zip(rep0_rows, rep1_rows, strict=True)):
        raise ValueError("Cross-replicate estimator requires two distinct independent replicates")
    if rep0_rows[0].bank_id is not None and rep0_rows[0].bank_id == rep1_rows[0].bank_id:
        raise ValueError(f"Duplicate bank_id {rep0_rows[0].bank_id!r} passed to cross-replicate estimator")
    if rep0_rows[0].replicate_id is not None and rep0_rows[0].replicate_id == rep1_rows[0].replicate_id:
        raise ValueError(f"Duplicate replicate_id {rep0_rows[0].replicate_id!r} passed to cross-replicate estimator")

    idx = (
        validate_bootstrap_indices(boot_idx, n_q)
        if boot_idx is not None
        else make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    )
    n_dirs = len(dir_names)

    def _extract(rep_rows: Sequence[TrajectoryDirectionalRows]) -> tuple[Any, Any, list[Any], list[Any]]:
        l_arr = np.empty(n_q, dtype=np.float64)
        d_arr = np.empty((n_q, n_dirs), dtype=np.float64)
        p_list: list[Any] = []
        w_list: list[Any] = []
        for qi, r in enumerate(rep_rows):
            l_eff = truncate_trajectory_horizon(r, horizon)[0] if horizon is not None else r.response_len
            l_arr[qi] = float(l_eff)
            pq = np.empty((l_eff, n_dirs), dtype=np.float64)
            wq = np.empty((l_eff, n_dirs), dtype=np.float64)
            for j in range(n_dirs):
                pq[:, j], wq[:, j], d_arr[qi, j], _ = causal_weights_from_xi(r.xi[:l_eff, j])
            p_list.append(pq)
            w_list.append(wq)
        return l_arr, d_arr, p_list, w_list

    l0, d0, p0, w0 = _extract(rep0_rows)
    l1, d1, p1, w1 = _extract(rep1_rows)
    l0_m, l1_m = float(l0.mean()), float(l1.mean())
    l0_b, l1_b = l0[idx].mean(axis=1), l1[idx].mean(axis=1)
    den_est, den_b = l0_m * l1_m, l0_b * l1_b
    l_pool = 0.5 * (l0 + l1)

    out_by_mode: dict[str, Any] = {}
    eos_head_summary: dict[str, Any] = {}
    boot_arrays: dict[str, Any] = {}

    for mode in modes:
        a0, a1 = np.empty((n_q, n_dirs)), np.empty((n_q, n_dirs))
        c0_mat, c1_mat = np.empty((n_q, n_dirs, n_dirs)), np.empty((n_q, n_dirs, n_dirs))
        s0_mat, s1_mat = np.empty((n_q, n_dirs, n_dirs)), np.empty((n_q, n_dirs, n_dirs))
        has_eos = all(
            mode in r.eos_head_directional
            and "e45" in r.eos_head_directional[mode]
            and "e43" in r.eos_head_directional[mode]
            for r in (*rep0_rows, *rep1_rows)
        )
        e45_0 = np.empty((n_q, n_dirs)) if has_eos else None
        e45_1 = np.empty((n_q, n_dirs)) if has_eos else None
        e43_0 = np.empty((n_q, n_dirs)) if has_eos else None
        e43_1 = np.empty((n_q, n_dirs)) if has_eos else None

        for qi in range(n_q):
            l0_i, l1_i = int(l0[qi]), int(l1[qi])
            a0q = rep0_rows[qi].directional_losses[mode][:l0_i]
            a1q = rep1_rows[qi].directional_losses[mode][:l1_i]
            a0[qi], a1[qi] = a0q.sum(axis=0), a1q.sum(axis=0)
            c0_mat[qi], c1_mat[qi] = a0q.T @ p0[qi], a1q.T @ p1[qi]
            s0_mat[qi], s1_mat[qi] = a0q.T @ w0[qi], a1q.T @ w1[qi]
            if has_eos and e45_0 is not None and e45_1 is not None and e43_0 is not None and e43_1 is not None:
                e45_0[qi] = rep0_rows[qi].eos_head_directional[mode]["e45"][:l0_i].sum(axis=0)
                e45_1[qi] = rep1_rows[qi].eos_head_directional[mode]["e45"][:l1_i].sum(axis=0)
                e43_0[qi] = rep0_rows[qi].eos_head_directional[mode]["e43"][:l0_i].sum(axis=0)
                e43_1[qi] = rep1_rows[qi].eos_head_directional[mode]["e43"][:l1_i].sum(axis=0)

        if has_eos and e45_0 is not None and e45_1 is not None and e43_0 is not None and e43_1 is not None:
            eos_head_summary[mode] = {}
            for i, ru in enumerate(dir_names):
                eos_head_summary[mode][ru] = {
                    "e45_tok": summarize_boot(
                        *ratio_boot(0.5 * (e45_0[:, i] + e45_1[:, i]), l_pool, idx), n_questions=n_q
                    ),
                    "e43_tok": summarize_boot(
                        *ratio_boot(0.5 * (e43_0[:, i] + e43_1[:, i]), l_pool, idx), n_questions=n_q
                    ),
                }

        mat_out: dict[str, dict[str, Any]] = {}
        boot_arrays[mode] = {}
        for i, ru in enumerate(dir_names):
            mat_out[ru], boot_arrays[mode][ru] = {}, {}
            for j, cv in enumerate(dir_names):
                c0, c1 = c0_mat[:, i, j], c1_mat[:, i, j]
                a0_i, a1_i = a0[:, i], a1[:, i]
                d0_j, d1_j = d0[:, j], d1[:, j]
                mu2_est = 0.5 * (
                    (c0.mean() * l1_m - a0_i.mean() * d1_j.mean()) + (c1.mean() * l0_m - a1_i.mean() * d0_j.mean())
                )
                tok_est = mu2_est / den_est
                c_part = 0.5 * (c0.mean() * l1_m + c1.mean() * l0_m) / den_est
                ad_part = -0.5 * (a0_i.mean() * d1_j.mean() + a1_i.mean() * d0_j.mean()) / den_est

                c0b, c1b = c0[idx].mean(1), c1[idx].mean(1)
                a0b, a1b = a0_i[idx].mean(1), a1_i[idx].mean(1)
                d0b, d1b = d0_j[idx].mean(1), d1_j[idx].mean(1)
                mu2_b = 0.5 * ((c0b * l1_b - a0b * d1b) + (c1b * l0_b - a1b * d0b))
                tok_b = mu2_b / den_b
                seq_est, seq_b = mean_boot(0.5 * (s0_mat[:, i, j] + s1_mat[:, i, j]), idx)

                loo = np.zeros(n_q, dtype=np.float64)
                if n_q > 1:
                    sl0, sl1 = l0.sum(), l1.sum()
                    sc0, sc1 = c0.sum(), c1.sum()
                    sa0, sa1 = a0_i.sum(), a1_i.sum()
                    sd0, sd1 = d0_j.sum(), d1_j.sum()
                    for qi in range(n_q):
                        gl = (
                            0.5
                            * (
                                ((sc0 - c0[qi]) * (sl1 - l1[qi]) - (sa0 - a0_i[qi]) * (sd1 - d1_j[qi]))
                                + ((sc1 - c1[qi]) * (sl0 - l0[qi]) - (sa1 - a1_i[qi]) * (sd0 - d0_j[qi]))
                            )
                            / ((sl0 - l0[qi]) * (sl1 - l1[qi]))
                        )
                        loo[qi] = tok_est - gl
                top_q = int(np.argmax(np.abs(loo)))
                mat_out[ru][cv] = {
                    "u_gamma_v_tok": summarize_boot(float(tok_est), tok_b, n_questions=n_q),
                    "mu2_u_gamma_v_tok_unbiased": summarize_boot(float(mu2_est), mu2_b, n_questions=n_q),
                    "u_gamma_v_seq_unbiased": summarize_boot(seq_est, seq_b, n_questions=n_q),
                    "decomp_C_over_L": summarize_boot(
                        float(c_part), 0.5 * (c0b * l1_b + c1b * l0_b) / den_b, n_questions=n_q
                    ),
                    "decomp_minus_AD_over_L2": summarize_boot(
                        float(ad_part), -0.5 * (a0b * d1b + a1b * d0b) / den_b, n_questions=n_q
                    ),
                    "loo_max_abs_delta": float(abs(loo[top_q])),
                    "loo_most_influential_q": rep0_rows[top_q].q,
                    "loo_delta_if_dropped": float(-loo[top_q]),
                }
                if return_boot_arrays:
                    boot_arrays[mode][ru][cv] = {
                        "tok_est": float(tok_est),
                        "tok_boot": tok_b,
                        "seq_est": seq_est,
                        "seq_boot": seq_b,
                    }
        out_by_mode[mode] = mat_out

    res: dict[str, Any] = {
        "horizon": horizon,
        "mean_len_rep0": l0_m,
        "mean_len_rep1": l1_m,
        "by_mode": out_by_mode,
        "eos_head_directional": eos_head_summary,
    }
    return (res, boot_arrays) if return_boot_arrays else res


def _aggregate_nested_logit_pullback_hessian(
    rep0_rows: Sequence[TrajectoryDirectionalRows],
    rep1_rows: Sequence[TrajectoryDirectionalRows],
    horizon: int,
    n_dirs: int,
) -> dict[str, list[list[float]]] | None:
    """Fail-closed nested logit-pullback Hessian aggregation (Bug #4 fix).

    Never skips ``None`` rows while retaining their token count in ``tot_l``:
    either ALL rows omit ``logit_pullback_by_horizon``, or EVERY row across both
    replicates must supply valid finite ``(K, K)`` matrices for identical modes.
    """
    import numpy as np

    all_rows = [*rep0_rows, *rep1_rows]
    has_any = any(r.logit_pullback_by_horizon is not None for r in all_rows)
    if not has_any:
        return None

    missing_idx = [i for i, r in enumerate(all_rows) if r.logit_pullback_by_horizon is None]
    if missing_idx:
        raise ValueError(
            f"Missing logit_pullback_by_horizon on row indices {missing_idx[:5]} "
            "(refusing to drop rows while keeping their tokens in denominator tot_l)"
        )

    hk = str(horizon)
    first_map = all_rows[0].logit_pullback_by_horizon
    assert first_map is not None
    if hk not in first_map:
        if any(r.logit_pullback_by_horizon is not None and hk in r.logit_pullback_by_horizon for r in all_rows):
            raise ValueError(f"Inconsistent horizon key {hk!r} across rows in logit_pullback_by_horizon")
        return None

    expected_modes = sorted(first_map[hk].keys())
    if not expected_modes:
        raise ValueError(f"Empty mode map for horizon {hk!r} in logit_pullback_by_horizon")

    tot_l = sum(truncate_trajectory_horizon(r, horizon)[0] for r in all_rows)
    if tot_l <= 0:
        raise ValueError(f"Non-positive total token denominator tot_l={tot_l} at horizon {hk!r}")

    gn_h: dict[str, list[list[float]]] = {}
    for m in expected_modes:
        acc = np.zeros((n_dirs, n_dirs), dtype=np.float64)
        for row_idx, r in enumerate(all_rows):
            h_map = r.logit_pullback_by_horizon
            if h_map is None or hk not in h_map:
                raise ValueError(f"Row {row_idx} (q={r.q!r}) missing horizon {hk!r} in logit_pullback_by_horizon")
            mode_map = h_map[hk]
            if sorted(mode_map.keys()) != expected_modes:
                raise ValueError(
                    f"Row {row_idx} (q={r.q!r}) mode mismatch at horizon {hk!r}: "
                    f"{sorted(mode_map.keys())} != {expected_modes}"
                )
            raw = mode_map[m]
            if raw is None:
                raise ValueError(f"Row {row_idx} (q={r.q!r}) has None Hessian for mode {m!r} at horizon {hk!r}")
            mat = np.asarray(raw, dtype=np.float64)
            if mat.shape != (n_dirs, n_dirs):
                raise ValueError(
                    f"Row {row_idx} (q={r.q!r}) Hessian shape {mat.shape} != {(n_dirs, n_dirs)} "
                    f"for mode {m!r} at horizon {hk!r}"
                )
            if not np.isfinite(mat).all():
                raise FloatingPointError(
                    f"Non-finite Hessian entry on row {row_idx} (q={r.q!r}) for mode {m!r} at horizon {hk!r}"
                )
            acc += mat
        gn_h[m] = (acc / float(tot_l)).tolist()
    return gn_h


def compute_nested_horizon_bundle(
    rep0_rows: Sequence[TrajectoryDirectionalRows],
    rep1_rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    generation_max_new_tokens: int,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    horizons: Sequence[int] = DEFAULT_NESTED_HORIZONS,
    require_behavior_lp: bool = False,
    boot_idx: Any = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Compute nested-horizon diagnostics & Gamma matrices, validating rows ONCE at boundary."""
    if type(generation_max_new_tokens) is not int or generation_max_new_tokens <= 0:
        raise ValueError(f"generation_max_new_tokens must be positive int, got {generation_max_new_tokens!r}")

    validate_trajectory_rows(
        rep0_rows,
        dir_names,
        required_modes=modes,
        require_behavior_lp=require_behavior_lp,
        expected_generation_cap=generation_max_new_tokens,
    )
    validate_trajectory_rows(
        rep1_rows,
        dir_names,
        required_modes=modes,
        require_behavior_lp=require_behavior_lp,
        expected_generation_cap=generation_max_new_tokens,
    )

    n_q = len(rep0_rows)
    idx = (
        validate_bootstrap_indices(boot_idx, n_q)
        if boot_idx is not None
        else make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    )
    n_dirs = len(dir_names)

    out: dict[str, Any] = {}
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, int) or h <= 0:
            raise ValueError(f"Horizon must be a positive integer, got {h!r}")
        if h > generation_max_new_tokens:
            continue
        hk = str(h)
        gn_h = _aggregate_nested_logit_pullback_hessian(rep0_rows, rep1_rows, h, n_dirs)
        out[hk] = {
            "rep0_diagnostics": compute_behavior_replay_and_mismatch_diagnostics(
                rep0_rows,
                dir_names,
                generation_max_new_tokens=generation_max_new_tokens,
                horizon=h,
                require_behavior_lp=require_behavior_lp,
                boot_idx=idx,
                _validated=True,
            ),
            "rep1_diagnostics": compute_behavior_replay_and_mismatch_diagnostics(
                rep1_rows,
                dir_names,
                generation_max_new_tokens=generation_max_new_tokens,
                horizon=h,
                require_behavior_lp=require_behavior_lp,
                boot_idx=idx,
                _validated=True,
            ),
            "single_bank_gamma": compute_single_bank_gamma_matrix_from_rows(
                rep0_rows,
                rep1_rows,
                dir_names,
                modes=modes,
                horizon=h,
                boot_idx=idx,
                _validated=True,
            ),
            "logit_pullback_hessian_tok": gn_h,
        }
    return out


# ---------------------------------------------------------------------------
# Unified Proposition 5 Operator Accounting & Hessian Symmetry
# ---------------------------------------------------------------------------


def compute_operator_entry_joint_bootstrap(
    *,
    gp_h: Any,
    lp_h: Any,
    gm_h: Any,
    lm_h: Any,
    gp_g: Any,
    lp_g: Any,
    gm_g: Any,
    lm_g: Any,
    delta: float,
    boot_idx: Any,
    is_diagonal: bool = True,
    gp_j: Any = None,
    lp_j: Any = None,
    gm_j: Any = None,
    lm_j: Any = None,
    sb_gamma_est: float | None = None,
    sb_gamma_boot: Any = None,
    d1_over_l_est: float | None = None,
    d1_over_l_boot: Any = None,
    d2_over_l_est: float | None = None,
    d2_over_l_boot: Any = None,
    h_logit_pullback_q: Any = None,
    l0_center: Any = None,
    length_center: Any = None,
    g_rep0: Any = None,
    l_rep0: Any = None,
    g_rep1: Any = None,
    l_rep1: Any = None,
    return_boot_arrays: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    if isinstance(delta, bool) or not (isinstance(delta, int | float) and math.isfinite(float(delta)) and delta > 0.0):
        raise ValueError(f"delta must be finite positive, got {delta!r}")
    gp_h_a = np.asarray(gp_h, dtype=np.float64)
    n_q = len(gp_h_a)
    idx = validate_bootstrap_indices(boot_idx, n_q)
    scale = 1.0 / (2.0 * float(delta))

    hp_e, hp_b = ratio_boot(gp_h_a, lp_h, idx)
    hm_e, hm_b = ratio_boot(gm_h, lm_h, idx)
    h_est, h_b = (hp_e - hm_e) * scale, (hp_b - hm_b) * scale

    lp_g_a = np.asarray(lp_g, dtype=np.float64)
    lm_g_a = np.asarray(lm_g, dtype=np.float64)
    gp_e, gp_b = ratio_boot(gp_g, lp_g_a, idx)
    gm_e, gm_b = ratio_boot(gm_g, lm_g_a, idx)
    g_est, g_b = (gp_e - gm_e) * scale, (gp_b - gm_b) * scale

    j_sum_est, j_sum_b = h_est + g_est, h_b + g_b
    out: dict[str, Any] = {
        "delta": float(delta),
        "is_diagonal": bool(is_diagonal),
        "H_native": summarize_boot(h_est, h_b, n_questions=n_q),
        "Gamma_FD": summarize_boot(g_est, g_b, n_questions=n_q),
        "H_plus_Gamma": summarize_boot(j_sum_est, j_sum_b, n_questions=n_q),
    }

    if h_logit_pullback_q is not None and l0_center is not None:
        hl_est, hl_b = ratio_boot(h_logit_pullback_q, l0_center, idx)
        out["H_logit_pullback"] = summarize_boot(hl_est, hl_b, n_questions=n_q)
        out["H_model_curvature"] = summarize_boot(h_est - hl_est, h_b - hl_b, n_questions=n_q)

    if gp_j is not None and lp_j is not None and gm_j is not None and lm_j is not None:
        jp_e, jp_b = ratio_boot(gp_j, lp_j, idx)
        jm_e, jm_b = ratio_boot(gm_j, lm_j, idx)
        j_dir_est, j_dir_b = (jp_e - jm_e) * scale, (jp_b - jm_b) * scale
        out["J_direct_FD"] = summarize_boot(j_dir_est, j_dir_b, n_questions=n_q)
        out["closure_J_minus_H_minus_Gamma"] = summarize_boot(j_dir_est - j_sum_est, j_dir_b - j_sum_b, n_questions=n_q)

    if sb_gamma_est is not None and sb_gamma_boot is not None:
        sb_b = np.asarray(sb_gamma_boot, dtype=np.float64)
        out["Gamma_SB"] = summarize_boot(sb_gamma_est, sb_b, n_questions=n_q)
        out["Gamma_SB_minus_FD"] = summarize_boot(sb_gamma_est - g_est, sb_b - g_b, n_questions=n_q)

    len_den_raw = length_center if length_center is not None else l0_center
    if len_den_raw is not None:
        len_den = np.asarray(len_den_raw, dtype=np.float64)
        if len(len_den) != n_q or np.any(len_den <= 0.0) or not np.isfinite(len_den).all():
            raise ValueError(f"Invalid length_center array of shape {len_den.shape} for n_questions={n_q}")
        fd_l_est = float((lp_g_a.sum() - lm_g_a.sum()) / (2.0 * float(delta) * len_den.sum()))
        fd_l_b = (lp_g_a[idx].sum(axis=1) - lm_g_a[idx].sum(axis=1)) / (2.0 * float(delta) * len_den[idx].sum(axis=1))
        out["FD_L_over_L"] = summarize_boot(fd_l_est, fd_l_b, n_questions=n_q)
        if d1_over_l_est is not None and d1_over_l_boot is not None:
            d1_b = np.asarray(d1_over_l_boot, dtype=np.float64)
            out["D1_minus_FD_length"] = summarize_boot(d1_over_l_est - fd_l_est, d1_b - fd_l_b, n_questions=n_q)
        if d2_over_l_est is not None and d2_over_l_boot is not None:
            d2_b = np.asarray(d2_over_l_boot, dtype=np.float64)
            out["D2_minus_FD_length"] = summarize_boot(d2_over_l_est - fd_l_est, d2_b - fd_l_b, n_questions=n_q)

    if g_rep0 is not None and l_rep0 is not None and g_rep1 is not None and l_rep1 is not None:
        r0_e, r0_b = ratio_boot(g_rep0, l_rep0, idx)
        r1_e, r1_b = ratio_boot(g_rep1, l_rep1, idx)
        out["independent_null_scaled"] = summarize_boot((r1_e - r0_e) * scale, (r1_b - r0_b) * scale, n_questions=n_q)

    if not is_diagonal:
        out["r_v"] = {
            "estimate": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "resolved": False,
            "status": "off_diagonal_omitted",
        }
    else:
        out["r_v"] = signed_ratio_from_arrays(-g_est, -g_b, h_est, h_b, n_questions=n_q, zero_tol=1e-12)

    return (out, {"h_boot": h_b, "g_boot": g_b}) if return_boot_arrays else out


def compute_hessian_symmetry_report(
    h_matrix: Any,
    dir_names: Sequence[str],
    *,
    h_boot: Any = None,
) -> dict[str, Any]:
    import numpy as np

    h = np.asarray(h_matrix, dtype=np.float64)
    n = len(dir_names)
    if h.ndim != 2 or h.shape != (n, n) or not np.isfinite(h).all():
        raise FloatingPointError(f"Invalid or non-finite Hessian matrix {h.shape}")
    hb = None
    if h_boot is not None:
        hb = np.asarray(h_boot, dtype=np.float64)
        if hb.ndim != 3 or hb.shape[1:] != (n, n) or hb.shape[0] < 2 or not np.isfinite(hb).all():
            raise ValueError(f"Invalid h_boot shape/finiteness: {hb.shape}")
    skew = h - h.T
    frob_h, frob_s = float(np.linalg.norm(h, "fro")), float(np.linalg.norm(skew, "fro"))
    pairs: dict[str, Any] = {}
    for i in range(n):
        for j in range(i + 1, n):
            diff = float(h[i, j] - h[j, i])
            pairs[f"{dir_names[i]}_vs_{dir_names[j]}"] = (
                summarize_boot(diff, hb[:, i, j] - hb[:, j, i]) if hb is not None else {"estimate": diff}
            )
    return {
        "directions": list(dir_names),
        "frobenius_norm_H": frob_h,
        "frobenius_norm_skew": frob_s,
        "relative_frobenius_skew": float(frob_s / frob_h) if frob_h > 0.0 else None,
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Proposition 7 Cross-Table & Path-Law Semantics
# ---------------------------------------------------------------------------


def _classify_path_law_semantics(
    mode: str,
    reduction: str,
    generator_role: str,
    *,
    stationary_bank: bool = False,
) -> dict[str, str]:
    """Scientifically accurate path-KL classification by generator/scorer/support/reduction role."""
    if reduction != "path_cum":
        return {
            "diagonal": f"{reduction}_normalized_conditional_risk",
            "off_diagonal": f"{reduction}_normalized_cross_conditional_risk",
        }
    if mode == "rkl_policy_matched" and generator_role == "student" and not stationary_bank:
        return {
            "diagonal": "student_to_teacher_policy_matched_path_rkl",
            "off_diagonal": "cross_policy_cumulative_conditional_rkl",
        }
    if mode == "fkl_policy_matched" and generator_role == "teacher":
        return {
            "diagonal": "teacher_to_student_policy_matched_path_fkl",
            "off_diagonal": "teacher_to_student_policy_matched_path_fkl",
        }
    return {
        "diagonal": f"cumulative_conditional_{mode}_on_{generator_role}_visitation",
        "off_diagonal": f"cross_cumulative_conditional_{mode}",
    }


def compute_proposition7_cross_table(
    budgets: Sequence[float],
    cell_per_question: Mapping[tuple[int, int], Sequence[Mapping[str, Any]]],
    *,
    mode: str = "rkl",
    reduction: str = "tok",
    equiv_tol: float = DEFAULT_PEAK_EQUIV_TOL,
    cell_provenance: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    require_stationary_bank_identity: bool = False,
    generator_role: str = "student",
    boot_idx: Any = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Fail-closed Proposition 7 N x N cross-table with stationary controls and accurate path semantics."""
    import numpy as np

    t_arr = np.asarray([float(b) for b in budgets], dtype=np.float64)
    n_pts = len(t_arr)
    if n_pts < 2 or not np.isfinite(t_arr).all() or np.any(t_arr <= 0.0) or np.any(np.diff(t_arr) <= 0.0):
        raise ValueError(f"Proposition 7 requires strictly increasing finite positive budgets (N>=2), got {budgets!r}")
    if reduction not in ("tok", "path_cum", "qeq") or not (math.isfinite(float(equiv_tol)) and float(equiv_tol) > 0.0):
        raise ValueError(f"Invalid reduction={reduction!r} or equiv_tol={equiv_tol!r}")

    if require_stationary_bank_identity and cell_provenance is None:
        raise ValueError("require_stationary_bank_identity=True requires non-empty cell_provenance")

    if cell_provenance is not None:
        ref_bank = cell_provenance[(0, 0)].get("bank_id")
        ref_tmodel = cell_provenance[(0, 0)].get("teacher_model_id")
        if require_stationary_bank_identity and not ref_bank:
            raise ValueError("Stationary control requires non-empty bank_id provenance")
        for i in range(n_pts):
            rb = cell_provenance[(i, 0)].get("bank_id")
            rtc = cell_provenance[(i, 0)].get("teacher_cache_id")
            if require_stationary_bank_identity and rb != ref_bank:
                raise ValueError(f"Stationary bank_id mismatch: row 0={ref_bank!r} vs row {i}={rb!r}")
            for j in range(n_pts):
                pr = cell_provenance[(i, j)]
                if (
                    pr.get("bank_id") != rb
                    or pr.get("teacher_cache_id") != rtc
                    or pr.get("teacher_model_id") != ref_tmodel
                ):
                    raise ValueError(f"Row {i} provenance mismatch at col {j}: {pr}")
        for j in range(n_pts):
            sc = cell_provenance[(0, j)].get("scorer_id")
            if any(cell_provenance[(i, j)].get("scorer_id") != sc for i in range(n_pts)):
                raise ValueError(f"Col {j} scorer_id mismatch across rows")

    ref_q = [r["q"] for r in cell_per_question[(0, 0)]]
    n_q = len(ref_q)
    if n_q == 0:
        raise ValueError("Empty per_question list in cell (0, 0)")
    idx = (
        validate_bootstrap_indices(boot_idx, n_q)
        if boot_idx is not None
        else make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    )

    l_est = np.empty((n_pts, n_pts), dtype=np.float64)
    l_boot = np.empty((idx.shape[0], n_pts, n_pts), dtype=np.float64)
    mean_len_by_row = np.empty(n_pts, dtype=np.float64)
    val_key = f"{mode}_sum"

    for i in range(n_pts):
        row_lens_ref: Any = None
        for j in range(n_pts):
            pq = cell_per_question[(i, j)]
            if [r["q"] for r in pq] != ref_q:
                raise ValueError(f"Question order mismatch in cell ({i}, {j})")
            if require_stationary_bank_identity and i > 0:
                pq0 = cell_per_question[(0, j)]
                if any(
                    abs(float(a[val_key]) - float(b[val_key])) > 1e-12 or int(a["r_len"]) != int(b["r_len"])
                    for a, b in zip(pq, pq0, strict=True)
                ):
                    raise ValueError(f"Stationary invariant violated: cell ({i}, {j}) differs from cell (0, {j})")
            sums = np.asarray([float(r[val_key]) for r in pq], dtype=np.float64)
            lens = np.asarray([float(r["r_len"]) for r in pq], dtype=np.float64)
            if not (np.isfinite(sums).all() and np.isfinite(lens).all()) or np.any(lens <= 0.0):
                raise FloatingPointError(f"Invalid/non-finite loss or length in cell ({i}, {j})")
            if row_lens_ref is None:
                row_lens_ref = lens
                mean_len_by_row[i] = float(lens.mean())
            elif not np.array_equal(lens, row_lens_ref):
                raise ValueError(f"Row {i} generator length mismatch at col {j}")
            if reduction == "tok":
                l_est[i, j], l_boot[:, i, j] = float(sums.sum() / lens.sum()), sums[idx].sum(1) / lens[idx].sum(1)
            elif reduction == "path_cum":
                l_est[i, j], l_boot[:, i, j] = float(sums.mean()), sums[idx].mean(1)
            else:
                qeq = sums / lens
                l_est[i, j], l_boot[:, i, j] = float(qeq.mean()), qeq[idx].mean(1)

    if not (np.isfinite(l_est).all() and np.isfinite(l_boot).all()):
        raise FloatingPointError("Non-finite loss matrix in Proposition 7")
    if np.any(l_est <= 0.0) or np.any(l_boot <= 0.0):
        raise ValueError(f"Non-positive loss encountered (min={float(l_est.min()):.3e}); log-slope undefined")

    log_l, log_lb = np.log(l_est), np.log(l_boot)
    windows: dict[str, Any] = {}
    adj_on: list[float] = []
    adj_fix: list[float] = []
    adj_rte: list[float] = []
    adj_on_b: list[Any] = []
    adj_fix_b: list[Any] = []
    adj_rte_b: list[Any] = []
    max_clos = 0.0

    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            d_ij = float(math.log(t_arr[j] / t_arr[i]))
            a_on = float((log_l[i, i] - log_l[j, j]) / d_ij)
            a_fix = float(((log_l[i, i] - log_l[i, j]) + (log_l[j, i] - log_l[j, j])) / (2.0 * d_ij))
            a_rte = float(((log_l[i, i] - log_l[j, i]) + (log_l[i, j] - log_l[j, j])) / (2.0 * d_ij))
            if require_stationary_bank_identity and abs(a_rte) > 1e-12:
                raise RuntimeError(f"Stationary alpha_route non-zero ({a_rte}) on window ({i}, {j})")
            clos = abs(a_on - (a_fix + a_rte))
            max_clos = max(max_clos, clos)

            b_on = (log_lb[:, i, i] - log_lb[:, j, j]) / d_ij
            b_fix = ((log_lb[:, i, i] - log_lb[:, i, j]) + (log_lb[:, j, i] - log_lb[:, j, j])) / (2.0 * d_ij)
            b_rte = ((log_lb[:, i, i] - log_lb[:, j, i]) + (log_lb[:, i, j] - log_lb[:, j, j])) / (2.0 * d_ij)
            b_int = (log_lb[:, i, i] - log_lb[:, i, j] - log_lb[:, j, i] + log_lb[:, j, j]) / d_ij

            windows[f"w_{i}_{j}"] = {
                "i": i,
                "j": j,
                "t_i": float(t_arr[i]),
                "t_j": float(t_arr[j]),
                "label": f"{t_arr[i]:g}_to_{t_arr[j]:g}",
                "is_adjacent": bool(j == i + 1),
                "alpha_on": summarize_boot(a_on, b_on, n_questions=n_q),
                "alpha_fixed": summarize_boot(a_fix, b_fix, n_questions=n_q),
                "alpha_route": summarize_boot(a_rte, b_rte, n_questions=n_q),
                "order_interaction": summarize_boot(
                    float((log_l[i, i] - log_l[i, j] - log_l[j, i] + log_l[j, j]) / d_ij), b_int, n_questions=n_q
                ),
                "algebraic_closure_abs_err": float(clos),
            }
            if j == i + 1:
                adj_on.append(a_on)
                adj_fix.append(a_fix)
                adj_rte.append(a_rte)
                adj_on_b.append(b_on)
                adj_fix_b.append(b_fix)
                adj_rte_b.append(b_rte)

    peak_c = None
    if len(adj_on) == 4:
        c_on, c_fix, c_rte = (0.5 * (x[1] + x[2] - x[0] - x[3]) for x in (adj_on, adj_fix, adj_rte))
        s_on = summarize_boot(c_on, 0.5 * (adj_on_b[1] + adj_on_b[2] - adj_on_b[0] - adj_on_b[3]), n_questions=n_q)
        s_fix = summarize_boot(
            c_fix, 0.5 * (adj_fix_b[1] + adj_fix_b[2] - adj_fix_b[0] - adj_fix_b[3]), n_questions=n_q
        )
        s_rte = summarize_boot(
            c_rte, 0.5 * (adj_rte_b[1] + adj_rte_b[2] - adj_rte_b[0] - adj_rte_b[3]), n_questions=n_q
        )

        def _within_equiv(ci: Mapping[str, Any]) -> bool | None:
            if ci.get("status") != "resolved":
                return None
            return bool(ci["ci95_low"] >= -equiv_tol and ci["ci95_high"] <= equiv_tol)

        peak_c = {
            "equiv_tol": float(equiv_tol),
            "C_on": s_on,
            "C_fixed": s_fix,
            "C_route": s_rte,
            "C_closure_abs_err": float(abs(c_on - (c_fix + c_rte))),
            "C_fixed_within_equiv": _within_equiv(s_fix),
            "C_route_within_equiv": _within_equiv(s_rte),
        }

    return {
        "mode": mode,
        "reduction": reduction,
        "generator_role": generator_role,
        "path_law_semantics": _classify_path_law_semantics(
            mode, reduction, generator_role, stationary_bank=require_stationary_bank_identity
        ),
        "budgets": [float(x) for x in t_arr],
        "n_questions": n_q,
        "mean_len_by_generator": [float(x) for x in mean_len_by_row],
        "loss_matrix": [[float(l_est[i, j]) for j in range(n_pts)] for i in range(n_pts)],
        "diagonal_losses": [float(l_est[i, i]) for i in range(n_pts)],
        "max_algebraic_closure_err": float(max_clos),
        "windows": windows,
        "peak_contrast_4win": peak_c,
    }


# ---------------------------------------------------------------------------
# 1D Chord Scan Utilities (scan-chord: Zero-Finding, Bisection, Non-Uniform d/ds)
# ---------------------------------------------------------------------------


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

    Uses signed-denominator zero-separation for both token-weighted and question-equal CIs.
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


# ---------------------------------------------------------------------------
# Stage 4B Pure-NumPy Response Certificates, Residuals & Scalar Ratio CI
# ---------------------------------------------------------------------------


def compute_response_scalar_ratio_ci(
    *,
    gp_h_by_prompt: Sequence[float] | None = None,
    gm_h_by_prompt: Sequence[float] | None = None,
    l0_by_prompt: Sequence[float] | None = None,
    delta_h: float | None = None,
    gp_g_by_prompt: Sequence[float] | None = None,
    lp_g_by_prompt: Sequence[float] | None = None,
    gm_g_by_prompt: Sequence[float] | None = None,
    lm_g_by_prompt: Sequence[float] | None = None,
    eps: float | None = None,
    num_by_prompt: Sequence[float] | None = None,
    den_by_prompt: Sequence[float] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Prompt-cluster bootstrap CI zero-separation for Stage 4B ``r_v_fit`` / ``a_confirm``.

    Supports two call modes:
      1. Direct paired per-question arrays ``(num_by_prompt, den_by_prompt)`` delegated
         strictly to ``research.core.statistics.signed_ratio_ci``.
      2. Full per-question ``<g_q, v>`` and ``L_q`` arrays from ``B0`` (+/- ``delta_h``)
         and ``B_+/B_-`` (+/- ``eps``), returning prompt-cluster CIs for ``a_v``, ``b_v``,
         and signed ``r_v = -b_v / a_v`` (resolved iff ``a_v`` CI strictly excludes 0).
    """
    import numpy as np

    if num_by_prompt is not None and den_by_prompt is not None:
        return signed_ratio_ci(num_by_prompt, den_by_prompt, n=n_boot, seed=seed, alpha=alpha)

    required = (
        gp_h_by_prompt,
        gm_h_by_prompt,
        l0_by_prompt,
        gp_g_by_prompt,
        lp_g_by_prompt,
        gm_g_by_prompt,
        lm_g_by_prompt,
    )
    if any(x is None for x in required) or delta_h is None or eps is None:
        raise ValueError(
            "Provide either (num_by_prompt, den_by_prompt) or full per-question "
            "(gp_h, gm_h, l0, delta_h, gp_g, lp_g, gm_g, lm_g, eps)"
        )
    if not (math.isfinite(float(delta_h)) and float(delta_h) > 0.0 and math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError(f"delta_h={delta_h!r} and eps={eps!r} must be finite positive")

    gp_h = np.asarray(gp_h_by_prompt, dtype=np.float64)
    gm_h = np.asarray(gm_h_by_prompt, dtype=np.float64)
    l0 = np.asarray(l0_by_prompt, dtype=np.float64)
    gp_g = np.asarray(gp_g_by_prompt, dtype=np.float64)
    lp_g = np.asarray(lp_g_by_prompt, dtype=np.float64)
    gm_g = np.asarray(gm_g_by_prompt, dtype=np.float64)
    lm_g = np.asarray(lm_g_by_prompt, dtype=np.float64)

    n_q = len(gp_h)
    if n_q == 0 or any(arr.ndim != 1 or len(arr) != n_q for arr in (gm_h, l0, gp_g, lp_g, gm_g, lm_g)):
        raise ValueError("All per-question arrays must be non-empty 1D vectors of identical length")

    idx = make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    a_num = (gp_h - gm_h) / (2.0 * float(delta_h))
    a_est, a_boot = ratio_boot(a_num, l0, idx)
    gp_e, gp_b = ratio_boot(gp_g, lp_g, idx)
    gm_e, gm_b = ratio_boot(gm_g, lm_g, idx)
    b_est = (gp_e - gm_e) / (2.0 * float(eps))
    b_boot = (gp_b - gm_b) / (2.0 * float(eps))

    a_direct_ci = signed_ratio_ci(a_num, l0, n=n_boot, seed=seed, alpha=alpha)
    r_v_ci = signed_ratio_from_arrays(-b_est, -b_boot, a_est, a_boot, n_questions=n_q, alpha=alpha, zero_tol=1e-12)
    return {
        "a_v": summarize_boot(a_est, a_boot, n_questions=n_q),
        "a_v_signed_ci": a_direct_ci,
        "b_v": summarize_boot(b_est, b_boot, n_questions=n_q),
        "r_v": r_v_ci,
        "resolved": bool(r_v_ci["resolved"]),
        "zero_separated": bool(r_v_ci["zero_separated"]),
        "n_questions": int(n_q),
    }


def _np_validate_pair(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    import numpy as np

    if not a or set(a.keys()) != set(b.keys()):
        raise KeyError("Empty or mismatched vector mapping keys")
    keys = sorted(a.keys())
    for k in keys:
        if np.asarray(a[k]).shape != np.asarray(b[k]).shape:
            raise ValueError(f"Shape mismatch on {k!r}")
    return keys


def _np_dot(a: Mapping[str, Any], b: Mapping[str, Any], weight: Mapping[str, Any] | None = None) -> float:
    import numpy as np

    keys = _np_validate_pair(a, b)
    if weight is not None and set(weight.keys()) != set(keys):
        raise KeyError("Metric diagonal key mismatch")
    acc = 0.0
    for k in keys:
        ta = np.asarray(a[k], dtype=np.float64)
        tb = np.asarray(b[k], dtype=np.float64)
        if not (np.isfinite(ta).all() and np.isfinite(tb).all()):
            raise FloatingPointError(f"Non-finite entries on {k!r}")
        prod = ta * tb
        if weight is not None:
            tw = np.asarray(weight[k], dtype=np.float64)
            if tw.shape != ta.shape or not np.isfinite(tw).all() or float(tw.min()) <= 0.0:
                raise ValueError(f"Metric diagonal must be strictly positive finite on {k!r}")
            prod = prod * tw
        acc += float(prod.sum())
    if not math.isfinite(acc):
        raise FloatingPointError(f"Non-finite dot product: {acc}")
    return acc


def _np_norm(a: Mapping[str, Any], weight: Mapping[str, Any] | None = None) -> float:
    val = _np_dot(a, a, weight=weight)
    if val < 0.0:
        raise ArithmeticError(f"Negative squared norm: {val}")
    return math.sqrt(val)


def _np_linear_comb(a: Mapping[str, Any], b: Mapping[str, Any], alpha: float, beta: float) -> dict[str, Any]:
    import numpy as np

    keys = _np_validate_pair(a, b)
    out: dict[str, Any] = {}
    for k in keys:
        ta = np.asarray(a[k], dtype=np.float64)
        tb = np.asarray(b[k], dtype=np.float64)
        res = float(alpha) * ta + float(beta) * tb
        if not np.isfinite(res).all():
            raise FloatingPointError(f"Non-finite linear combination on {k!r}")
        out[k] = res
    return out


def _np_summarize_vector(
    z: Mapping[str, Any],
    v: Mapping[str, Any],
    *,
    inv_d: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    v_n2 = _np_dot(v, v)
    if v_n2 <= 1e-30:
        raise ValueError("Reference direction v has zero norm")
    v_n, z_n2 = math.sqrt(v_n2), _np_dot(z, z)
    z_n, par = math.sqrt(z_n2), _np_dot(z, v) / v_n2
    p2 = z_n2 - par * par * v_n2
    if p2 < -1e-10 * max(1.0, z_n2):
        raise ArithmeticError(f"Large negative transverse norm^2: {p2}")
    out = {
        "parallel_a_v_euclid": float(par),
        "norm_ratio_b_v_euclid": float(z_n / v_n),
        "transverse_ratio_euclid": float(math.sqrt(max(0.0, p2)) / v_n),
        "cos_z_v_euclid": float((par * v_n) / z_n) if z_n > 1e-18 else 0.0,
    }
    if inv_d is not None:
        vd2, zd2 = _np_dot(v, v, inv_d), _np_dot(z, z, inv_d)
        vdn, zdn, pd = math.sqrt(vd2), math.sqrt(zd2), _np_dot(z, v, inv_d) / vd2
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


def evaluate_finite_step_response_certificate(
    *,
    z_candidate: Mapping[str, Any],
    w_k_source: Mapping[str, Any],
    c_k_of_z: Mapping[str, Any] | None,
    v_dir: Mapping[str, Any],
    r_v_scalar: float | None = None,
    c_k_of_v: Mapping[str, Any] | None = None,
    m_k_combined: Mapping[str, Any] | None = None,
    d_diag: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-NumPy Corollary 6.1 finite-step certificate (marks unavailable if ``c_k_of_z is None``)."""
    import numpy as np

    inv_d: dict[str, Any] | None = None
    if d_diag is not None:
        inv_d = {}
        for k in sorted(v_dir.keys()):
            d64 = np.asarray(d_diag[k], dtype=np.float64)
            if not np.isfinite(d64).all() or float(d64.min()) <= 0.0:
                raise ValueError(f"SPD preconditioner d_diag must be strictly positive finite on {k!r}")
            inv_d[k] = 1.0 / d64

    w_norm_e = _np_norm(w_k_source)
    out: dict[str, Any] = {
        "w_k_norm_euclid": w_norm_e,
        "z_summary": _np_summarize_vector(z_candidate, v_dir, inv_d=inv_d),
        "w_k_summary": _np_summarize_vector(w_k_source, v_dir, inv_d=inv_d),
    }
    if c_k_of_z is not None:
        e_k = _np_linear_comb(z_candidate, _np_linear_comb(w_k_source, c_k_of_z, 1.0, 1.0), 1.0, -1.0)
        ek_e = _np_norm(e_k)
        out["finite_step_status"] = "evaluated"
        out["finite_step_residual_euclid"] = ek_e
        out["finite_step_relative_to_W_euclid"] = (ek_e / w_norm_e) if w_norm_e > 1e-18 else None
        if inv_d is not None:
            ek_d, wd = _np_norm(e_k, inv_d), _np_norm(w_k_source, inv_d)
            out["finite_step_residual_Dinv"] = ek_d
            out["finite_step_relative_to_W_Dinv"] = (ek_d / wd) if wd > 1e-18 else None
    else:
        out["finite_step_status"] = "unavailable_requires_C_K_of_z"

    if m_k_combined is not None and c_k_of_v is not None:
        add_err = _np_linear_comb(m_k_combined, _np_linear_comb(c_k_of_v, w_k_source, 1.0, 1.0), 1.0, -1.0)
        mn, an = _np_norm(m_k_combined), _np_norm(add_err)
        out["additivity_error_euclid"] = an
        out["additivity_relative_euclid"] = (an / mn) if mn > 1e-18 else None

    if r_v_scalar is not None and math.isfinite(float(r_v_scalar)) and c_k_of_v is not None:
        w_pred = _np_linear_comb(v_dir, c_k_of_v, float(r_v_scalar), -float(r_v_scalar))
        gap = _np_linear_comb(w_k_source, w_pred, 1.0, -1.0)
        ge = _np_norm(gap)
        out["scalar_finite_step_gap_euclid"] = ge
        out["scalar_finite_step_rel_gap_euclid"] = (ge / w_norm_e) if w_norm_e > 1e-18 else None
        if inv_d is not None:
            gd, wd = _np_norm(gap, inv_d), _np_norm(w_k_source, inv_d)
            out["scalar_finite_step_gap_Dinv"] = gd
            out["scalar_finite_step_rel_gap_Dinv"] = (gd / wd) if wd > 1e-18 else None
    return out


def score_residual_from_vectors(
    h0_z: Mapping[str, Any],
    gamma0_v: Mapping[str, Any],
    *,
    z_norm: float,
    d_diag: Mapping[str, Any] | None = None,
    denom_min_tol: float = 1e-12,
) -> dict[str, Any]:
    """Pure-NumPy Euclidean and dual-``D`` residual norms from precomputed ``H_0 z`` and ``Gamma_0 v``."""
    gv_e = _np_norm(gamma0_v)
    hz_e = _np_norm(h0_z)
    resid = _np_linear_comb(h0_z, gamma0_v, 1.0, 1.0)
    res_e = _np_norm(resid)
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
        res_d = _np_norm(resid, d_diag)
        gv_d = _np_norm(gamma0_v, d_diag)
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
