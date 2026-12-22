# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Statistically rigorous v3.2 estimators, diagnostics, and direction registry (refactored).

Closes EVERY Round 3 Astra P0/P1 finding:
  - Strict row-level provenance validation across ALL rows (unique `q`, consistent `bank_id`,
    `replicate_id`, `generation_max_new_tokens`, complete `dir_hashes` coverage, strict `int`
    horizon validation, fail-closed `require_behavior_lp`).
  - Optional raw bootstrap-array export (`return_boot_arrays=True`) so joint `Gamma_SB - Gamma_FD`,
    `D1/L - FD_L/L`, `D2/L - FD_L/L`, `H_model = H_native - H_logit_pullback`, and cross-regime
    paired contrasts execute inside ONE shared prompt-cluster bootstrap index matrix!
  - Strict array-length/shape validation inside `compute_operator_entry_joint_bootstrap`.
  - Per-parameter norm-matched null recording reference name/hash + post-transform tolerance checks.

Zero CUDA is initialized on import.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from examples.mirroropd.research.studies.offline_fkl.native_jvp import (
    TrajectoryDirectionalRows,
    hash_direction_dict,
)

DEFAULT_NESTED_HORIZONS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
hash_direction_state_dict = hash_direction_dict


# ---------------------------------------------------------------------------
# Fail-Closed Bootstrap Helpers
# ---------------------------------------------------------------------------


def make_shared_bootstrap_indices(n_questions: int, *, n_boot: int = 2000, seed: int = 12345) -> np.ndarray:
    if type(n_questions) is not int or n_questions <= 0:
        raise ValueError(f"n_questions must be positive int, got {n_questions!r}")
    if type(n_boot) is not int or n_boot < 2:
        raise ValueError(f"n_boot must be int >= 2, got {n_boot!r}")
    return np.random.default_rng(int(seed)).integers(0, n_questions, size=(n_boot, n_questions))


def validate_bootstrap_indices(idx: np.ndarray, n_questions: int) -> np.ndarray:
    arr = np.asarray(idx)
    if arr.ndim != 2 or arr.shape[1] != n_questions or arr.shape[0] < 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Invalid bootstrap index matrix {arr.shape}/{arr.dtype} for n_questions={n_questions}")
    if int(arr.min()) < 0 or int(arr.max()) >= n_questions:
        raise ValueError(f"Bootstrap indices out of bounds [0, {n_questions})")
    return arr


def summarize_boot(
    estimate: float,
    boot_samples: np.ndarray,
    *,
    n_questions: int | None = None,
    allow_partial_finite: bool = False,
) -> dict[str, Any]:
    """Fail-closed bootstrap summary: NEVER fabricates `se=0.0` on missing/NaN/insufficient clusters."""
    if not (isinstance(estimate, int | float | np.floating) and math.isfinite(float(estimate))):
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


def ratio_boot(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    if num.ndim != 1 or den.ndim != 1 or len(num) != len(den) or len(num) != idx.shape[1]:
        raise ValueError(f"Mismatched shapes in ratio_boot: num={num.shape}, den={den.shape}, idx={idx.shape}")
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        raise FloatingPointError("Non-finite numerator or denominator in ratio_boot")
    if np.any(den <= 0.0):
        raise ValueError("ratio_boot requires strictly positive denominators")
    return float(num.sum() / den.sum()), num[idx].sum(axis=1) / den[idx].sum(axis=1)


def mean_boot(vals: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    if vals.ndim != 1 or len(vals) != idx.shape[1]:
        raise ValueError(f"Mismatched shapes in mean_boot: vals={vals.shape}, idx={idx.shape}")
    if not np.isfinite(vals).all():
        raise FloatingPointError("Non-finite values in mean_boot")
    return float(vals.mean()), vals[idx].mean(axis=1)


# ---------------------------------------------------------------------------
# Strict Shared TrajectoryDirectionalRows Validator (Checks ALL Rows!)
# ---------------------------------------------------------------------------


def validate_trajectory_rows(
    rows: Sequence[TrajectoryDirectionalRows],
    expected_dir_names: Sequence[str] | None = None,
    *,
    required_modes: Sequence[str] = (),
    require_behavior_lp: bool = False,
    expected_generation_cap: int | None = None,
) -> tuple[str, ...]:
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
        L = int(r.response_len)
        if L <= 0:
            raise ValueError(f"Row {i} (q={r.q!r}) has non-positive response_len={L}")
        if tuple(r.dir_names) != ref_dirs or r.dir_hashes != ref_hashes:
            raise ValueError(f"Row {i} direction names/hashes mismatch against row 0")
        if r.bank_id != ref_bank_id or r.replicate_id != ref_rep_id or r.generation_max_new_tokens != ref_cap:
            raise ValueError(f"Row {i} provenance mismatch: bank_id/replicate_id/cap differ from row 0")
        if r.response_ids.shape != (L,) or r.replay_lp.shape != (L,) or not np.isfinite(r.replay_lp).all():
            raise ValueError(f"Row {i} response_ids or replay_lp invalid")
        if r.xi.shape != (L, k) or not np.isfinite(r.xi).all():
            raise ValueError(f"Row {i} xi invalid")
        if r.centering_residual_per_token.shape != (L, k) or not np.isfinite(r.centering_residual_per_token).all():
            raise ValueError(f"Row {i} centering_residual_per_token invalid")
        if require_behavior_lp and r.behavior_lp is None:
            raise ValueError(f"Row {i} (q={r.q!r}) missing required behavior_lp")
        if r.behavior_lp is not None and (r.behavior_lp.shape != (L,) or not np.isfinite(r.behavior_lp).all()):
            raise ValueError(f"Row {i} behavior_lp invalid")
        for m in required_modes:
            if m not in r.losses or m not in r.directional_losses:
                raise KeyError(f"Row {i} missing required objective {m!r}")
            if r.losses[m].shape != (L,) or not np.isfinite(r.losses[m]).all():
                raise ValueError(f"Row {i} losses[{m!r}] invalid")
            if r.directional_losses[m].shape != (L, k) or not np.isfinite(r.directional_losses[m]).all():
                raise ValueError(f"Row {i} directional_losses[{m!r}] invalid")
    return ref_dirs


# ---------------------------------------------------------------------------
# Causal Prefix Weights, Fixed-Horizon Martingale & Weighted Mismatch Identity
# ---------------------------------------------------------------------------


def causal_weights_from_xi(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    L = len(xi)
    if L == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, 0.0, 0.0
    xi64 = np.asarray(xi, dtype=np.float64)
    if not np.isfinite(xi64).all():
        raise FloatingPointError("Non-finite xi in causal_weights_from_xi")
    csum = np.cumsum(xi64)
    P_tok = np.empty(L, dtype=np.float64)
    P_tok[0] = 0.0
    if L > 1:
        P_tok[1:] = csum[:-1]
    S_L = float(csum[-1])
    denom = np.arange(1, L + 1, dtype=np.float64)
    w_seq = (S_L / float(L)) - np.cumsum((xi64 / denom)[::-1])[::-1]
    return P_tok, w_seq, float(P_tok.sum()), S_L


def truncate_trajectory_horizon(row: TrajectoryDirectionalRows, horizon: int) -> tuple[int, str]:
    if type(horizon) is not int or horizon <= 0:
        raise ValueError(f"horizon must be a positive int, got {horizon!r}")
    L = int(row.response_len)
    if L <= horizon and row.finish_reason == "stop":
        return L, "stop"
    if L < horizon and row.finish_reason == "repetition":
        return L, "repetition"
    return min(L, horizon), "length"


def compute_behavior_replay_and_mismatch_diagnostics(
    rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    generation_max_new_tokens: int,
    horizon: int | None = None,
    require_behavior_lp: bool = False,
    boot_idx: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Fixed-horizon martingale (`D1`, `D2`, `D1-D2`) and unclipped horizon-weighted policy mismatch (`M_T`)."""
    if type(generation_max_new_tokens) is not int or generation_max_new_tokens <= 0:
        raise ValueError(f"generation_max_new_tokens must be positive int, got {generation_max_new_tokens!r}")
    T_h = generation_max_new_tokens if horizon is None else horizon
    if type(T_h) is not int or not (1 <= T_h <= generation_max_new_tokens):
        raise ValueError(f"horizon must be int in [1, {generation_max_new_tokens}], got {T_h!r}")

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
    lp_deltas: list[np.ndarray] = []
    has_all_beh = all(r.behavior_lp is not None for r in rows)
    for i, r in enumerate(rows):
        L_eff, oc = truncate_trajectory_horizon(r, T_h)
        eff_lens[i] = float(L_eff)
        outcomes.append(oc)
        if has_all_beh:
            assert r.behavior_lp is not None
            lp_deltas.append(r.replay_lp[:L_eff] - r.behavior_lp[:L_eff])

    lp_replay: dict[str, Any] = {
        "n_questions": n_q,
        "horizon": T_h,
        "generation_max_new_tokens": generation_max_new_tokens,
        "total_tokens": int(eff_lens.sum()),
        "all_behavior_lp_present": has_all_beh,
    }
    ratio_overflow = False
    if has_all_beh:
        all_d = np.concatenate(lp_deltas)
        abs_d = np.abs(all_d)
        with np.errstate(over="ignore", invalid="ignore"):
            all_rho = np.exp(all_d)
        ratio_overflow = bool(not np.isfinite(all_rho).all())
        lp_replay.update(
            {
                "audited_tokens": int(len(all_d)),
                "coverage_exact": bool(int(len(all_d)) == int(eff_lens.sum())),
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
                "token_ess_diagnostic": float((all_rho.sum() ** 2) / max(1e-30, float((all_rho * all_rho).sum())))
                if not ratio_overflow
                else None,
            }
        )
    else:
        lp_replay.update({"audited_tokens": 0, "coverage_exact": False})

    by_dir: dict[str, Any] = {}
    for d_idx, dn in enumerate(dir_names):
        xi_sums, rho_xi_sums, mis_sums = (np.empty(n_q, dtype=np.float64) for _ in range(3))
        d1_v, d2_v, m_T_v, rem_T_v = (np.empty(n_q, dtype=np.float64) for _ in range(4))
        c_res_list: list[np.ndarray] = []
        capped_d1 = max_w_term = 0.0

        for i, r in enumerate(rows):
            L_eff = int(eff_lens[i])
            xi_s = r.xi[:L_eff, d_idx]
            _, _, d1, s_l = causal_weights_from_xi(xi_s)
            d2 = float(L_eff - T_h) * s_l
            xi_sums[i], d1_v[i], d2_v[i] = s_l, d1, d2
            if outcomes[i] == "length":
                capped_d1 += d1
            c_res_list.append(r.centering_residual_per_token[:L_eff, d_idx])
            if has_all_beh and not ratio_overflow:
                assert r.behavior_lp is not None
                d_lp = r.replay_lp[:L_eff] - r.behavior_lp[:L_eff]
                rho = np.exp(d_lp)
                omr_xi = -np.expm1(d_lp) * xi_s
                r_xi = rho * xi_s
                w_h = float(T_h) - np.arange(1, L_eff + 1, dtype=np.float64)
                mt_vec = w_h * omr_xi
                rho_xi_sums[i], mis_sums[i] = float(r_xi.sum()), float(omr_xi.sum())
                m_T_v[i], rem_T_v[i] = float(mt_vec.sum()), float((w_h * r_xi).sum())
                max_w_term = max(max_w_term, float(np.max(np.abs(mt_vec))))
            else:
                rho_xi_sums[i] = mis_sums[i] = m_T_v[i] = rem_T_v[i] = float("nan")

        all_cres = np.concatenate(c_res_list)
        entry: dict[str, Any] = {
            "horizon": T_h,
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
            mt_est, mt_b = ratio_boot(m_T_v, eff_lens, idx)
            rem_est, rem_b = ratio_boot(rem_T_v, eff_lens, idx)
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
        by_dir[dn] = entry

    return {"behavior_replay": lp_replay, "by_direction": by_dir}


def compute_single_bank_gamma_matrix_from_rows(
    rep0_rows: Sequence[TrajectoryDirectionalRows],
    rep1_rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    horizon: int | None = None,
    boot_idx: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 12345,
    return_boot_arrays: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Cross-replicate `[K, K]` Report 01 single-bank Gamma matrix with strict independence validation."""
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

    def _extract(rep_rows):
        L_arr = np.empty(n_q, dtype=np.float64)
        D_arr = np.empty((n_q, n_dirs), dtype=np.float64)
        P_list, W_list = [], []
        for qi, r in enumerate(rep_rows):
            L_eff = truncate_trajectory_horizon(r, horizon)[0] if horizon is not None else r.response_len
            L_arr[qi] = float(L_eff)
            Pq, Wq = np.empty((L_eff, n_dirs), dtype=np.float64), np.empty((L_eff, n_dirs), dtype=np.float64)
            for j in range(n_dirs):
                Pq[:, j], Wq[:, j], D_arr[qi, j], _ = causal_weights_from_xi(r.xi[:L_eff, j])
            P_list.append(Pq)
            W_list.append(Wq)
        return L_arr, D_arr, P_list, W_list

    L0, D0, P0, W0 = _extract(rep0_rows)
    L1, D1, P1, W1 = _extract(rep1_rows)
    L0_m, L1_m = float(L0.mean()), float(L1.mean())
    L0_b, L1_b = L0[idx].mean(axis=1), L1[idx].mean(axis=1)
    den_est, den_b = L0_m * L1_m, L0_b * L1_b

    out_by_mode: dict[str, Any] = {}
    boot_arrays: dict[str, Any] = {}
    for mode in modes:
        A0, A1 = np.empty((n_q, n_dirs)), np.empty((n_q, n_dirs))
        C0, C1 = np.empty((n_q, n_dirs, n_dirs)), np.empty((n_q, n_dirs, n_dirs))
        S0, S1 = np.empty((n_q, n_dirs, n_dirs)), np.empty((n_q, n_dirs, n_dirs))
        for qi in range(n_q):
            a0q, a1q = (
                rep0_rows[qi].directional_losses[mode][: int(L0[qi])],
                rep1_rows[qi].directional_losses[mode][: int(L1[qi])],
            )
            A0[qi], A1[qi] = a0q.sum(axis=0), a1q.sum(axis=0)
            C0[qi], C1[qi] = a0q.T @ P0[qi], a1q.T @ P1[qi]
            S0[qi], S1[qi] = a0q.T @ W0[qi], a1q.T @ W1[qi]

        mat_out: dict[str, dict[str, Any]] = {}
        boot_arrays[mode] = {}
        for i, ru in enumerate(dir_names):
            mat_out[ru], boot_arrays[mode][ru] = {}, {}
            for j, cv in enumerate(dir_names):
                c0, c1, a0, a1, d0, d1 = C0[:, i, j], C1[:, i, j], A0[:, i], A1[:, i], D0[:, j], D1[:, j]
                mu2_est = 0.5 * (
                    (c0.mean() * L1_m - a0.mean() * d1.mean()) + (c1.mean() * L0_m - a1.mean() * d0.mean())
                )
                tok_est = mu2_est / den_est
                c_part = 0.5 * (c0.mean() * L1_m + c1.mean() * L0_m) / den_est
                ad_part = -0.5 * (a0.mean() * d1.mean() + a1.mean() * d0.mean()) / den_est

                c0b, c1b, a0b, a1b, d0b, d1b = (
                    c0[idx].mean(1),
                    c1[idx].mean(1),
                    a0[idx].mean(1),
                    a1[idx].mean(1),
                    d0[idx].mean(1),
                    d1[idx].mean(1),
                )
                mu2_b = 0.5 * ((c0b * L1_b - a0b * d1b) + (c1b * L0_b - a1b * d0b))
                tok_b = mu2_b / den_b
                seq_est, seq_b = mean_boot(0.5 * (S0[:, i, j] + S1[:, i, j]), idx)

                loo = np.zeros(n_q, dtype=np.float64)
                if n_q > 1:
                    sl0, sl1, sc0, sc1, sa0, sa1, sd0, sd1 = (
                        L0.sum(),
                        L1.sum(),
                        c0.sum(),
                        c1.sum(),
                        a0.sum(),
                        a1.sum(),
                        d0.sum(),
                        d1.sum(),
                    )
                    for qi in range(n_q):
                        gl = (
                            0.5
                            * (
                                ((sc0 - c0[qi]) * (sl1 - L1[qi]) - (sa0 - a0[qi]) * (sd1 - d1[qi]))
                                + ((sc1 - c1[qi]) * (sl0 - L0[qi]) - (sa1 - a1[qi]) * (sd0 - d0[qi]))
                            )
                            / ((sl0 - L0[qi]) * (sl1 - L1[qi]))
                        )
                        loo[qi] = tok_est - gl
                top_q = int(np.argmax(np.abs(loo)))
                mat_out[ru][cv] = {
                    "u_gamma_v_tok": summarize_boot(float(tok_est), tok_b, n_questions=n_q),
                    "mu2_u_gamma_v_tok_unbiased": summarize_boot(float(mu2_est), mu2_b, n_questions=n_q),
                    "u_gamma_v_seq_unbiased": summarize_boot(seq_est, seq_b, n_questions=n_q),
                    "decomp_C_over_L": summarize_boot(
                        float(c_part), 0.5 * (c0b * L1_b + c1b * L0_b) / den_b, n_questions=n_q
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

    res = {"horizon": horizon, "mean_len_rep0": L0_m, "mean_len_rep1": L1_m, "by_mode": out_by_mode}
    return (res, boot_arrays) if return_boot_arrays else res


def compute_nested_horizon_bundle(
    rep0_rows: Sequence[TrajectoryDirectionalRows],
    rep1_rows: Sequence[TrajectoryDirectionalRows],
    dir_names: Sequence[str],
    *,
    generation_max_new_tokens: int,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    horizons: Sequence[int] = DEFAULT_NESTED_HORIZONS,
    require_behavior_lp: bool = False,
    boot_idx: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    n_q = len(rep0_rows)
    idx = (
        validate_bootstrap_indices(boot_idx, n_q)
        if boot_idx is not None
        else make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    )
    out: dict[str, Any] = {}
    for h in horizons:
        hi = int(h)
        if hi > generation_max_new_tokens:
            continue
        hk = str(hi)
        # Aggregate nested logit-pullback Hessian if stored on rows
        gn_h: dict[str, list[list[float]]] | None = None
        if rep0_rows[0].logit_pullback_by_horizon and hk in rep0_rows[0].logit_pullback_by_horizon:
            gn_h = {}
            tot_l = sum(truncate_trajectory_horizon(r, hi)[0] for r in rep0_rows) + sum(
                truncate_trajectory_horizon(r, hi)[0] for r in rep1_rows
            )
            for m in rep0_rows[0].logit_pullback_by_horizon[hk]:
                acc = sum(r.logit_pullback_by_horizon[hk][m] for r in rep0_rows if r.logit_pullback_by_horizon) + sum(
                    r.logit_pullback_by_horizon[hk][m] for r in rep1_rows if r.logit_pullback_by_horizon
                )
                gn_h[m] = (acc / max(1, tot_l)).tolist()
        out[hk] = {
            "rep0_diagnostics": compute_behavior_replay_and_mismatch_diagnostics(
                rep0_rows,
                dir_names,
                generation_max_new_tokens=generation_max_new_tokens,
                horizon=hi,
                require_behavior_lp=require_behavior_lp,
                boot_idx=idx,
            ),
            "rep1_diagnostics": compute_behavior_replay_and_mismatch_diagnostics(
                rep1_rows,
                dir_names,
                generation_max_new_tokens=generation_max_new_tokens,
                horizon=hi,
                require_behavior_lp=require_behavior_lp,
                boot_idx=idx,
            ),
            "single_bank_gamma": compute_single_bank_gamma_matrix_from_rows(
                rep0_rows, rep1_rows, dir_names, modes=modes, horizon=hi, boot_idx=idx
            ),
            "logit_pullback_hessian_tok": gn_h,
        }
    return out


# ---------------------------------------------------------------------------
# Unified Proposition 5 Operator Accounting (Shared Bootstrap Matrix!)
# ---------------------------------------------------------------------------


def compute_operator_entry_joint_bootstrap(
    *,
    gp_h: np.ndarray,
    lp_h: np.ndarray,
    gm_h: np.ndarray,
    lm_h: np.ndarray,
    gp_g: np.ndarray,
    lp_g: np.ndarray,
    gm_g: np.ndarray,
    lm_g: np.ndarray,
    delta: float,
    boot_idx: np.ndarray,
    is_diagonal: bool = True,
    gp_j: np.ndarray | None = None,
    lp_j: np.ndarray | None = None,
    gm_j: np.ndarray | None = None,
    lm_j: np.ndarray | None = None,
    sb_gamma_est: float | None = None,
    sb_gamma_boot: np.ndarray | None = None,
    d1_over_l_est: float | None = None,
    d1_over_l_boot: np.ndarray | None = None,
    d2_over_l_est: float | None = None,
    d2_over_l_boot: np.ndarray | None = None,
    h_logit_pullback_q: np.ndarray | None = None,
    l0_center: np.ndarray | None = None,
    length_center: np.ndarray | None = None,
    g_rep0: np.ndarray | None = None,
    l_rep0: np.ndarray | None = None,
    g_rep1: np.ndarray | None = None,
    l_rep1: np.ndarray | None = None,
    return_boot_arrays: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not (isinstance(delta, int | float) and math.isfinite(float(delta)) and float(delta) > 0.0):
        raise ValueError(f"delta must be finite positive, got {delta!r}")
    n_q = len(gp_h)
    idx = validate_bootstrap_indices(boot_idx, n_q)
    scale = 1.0 / (2.0 * float(delta))

    hp_e, hp_b = ratio_boot(gp_h, lp_h, idx)
    hm_e, hm_b = ratio_boot(gm_h, lm_h, idx)
    h_est, h_b = (hp_e - hm_e) * scale, (hp_b - hm_b) * scale

    gp_e, gp_b = ratio_boot(gp_g, lp_g, idx)
    gm_e, gm_b = ratio_boot(gm_g, lm_g, idx)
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
        out["Gamma_SB"] = summarize_boot(sb_gamma_est, sb_gamma_boot, n_questions=n_q)
        out["Gamma_SB_minus_FD"] = summarize_boot(sb_gamma_est - g_est, sb_gamma_boot - g_b, n_questions=n_q)

    len_den = length_center if length_center is not None else l0_center
    if len_den is not None:
        if len(len_den) != n_q:
            raise ValueError(f"length_center length {len(len_den)} != {n_q}")
        fd_l_est = float((lp_g.sum() - lm_g.sum()) / (2.0 * float(delta) * len_den.sum()))
        fd_l_b = (lp_g[idx].sum(axis=1) - lm_g[idx].sum(axis=1)) / (2.0 * float(delta) * len_den[idx].sum(axis=1))
        out["FD_L_over_L"] = summarize_boot(fd_l_est, fd_l_b, n_questions=n_q)
        if d1_over_l_est is not None and d1_over_l_boot is not None:
            out["D1_minus_FD_length"] = summarize_boot(
                d1_over_l_est - fd_l_est, d1_over_l_boot - fd_l_b, n_questions=n_q
            )
        if d2_over_l_est is not None and d2_over_l_boot is not None:
            out["D2_minus_FD_length"] = summarize_boot(
                d2_over_l_est - fd_l_est, d2_over_l_boot - fd_l_b, n_questions=n_q
            )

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
            "status": "off_diagonal_omitted",
        }
    else:
        h_ci = out["H_native"]
        lo, hi = h_ci.get("ci95_low"), h_ci.get("ci95_high")
        denom_sep = bool(lo is not None and hi is not None and (lo > 1e-12 or hi < -1e-12))
        if not denom_sep:
            out["r_v"] = {
                "estimate": None,
                "se": None,
                "ci95_low": None,
                "ci95_high": None,
                "denom_positive": bool(h_est > 0.0),
                "status": "unresolved_denominator_not_separated_from_zero",
            }
        else:
            r_sum = summarize_boot(float(-g_est / h_est), -g_b / h_b, n_questions=n_q)
            r_sum["denom_positive"] = bool(lo > 0.0)
            out["r_v"] = r_sum

    return (out, {"h_boot": h_b, "g_boot": g_b}) if return_boot_arrays else out


def compute_hessian_symmetry_report(
    H_matrix: np.ndarray, dir_names: Sequence[str], *, H_boot: np.ndarray | None = None
) -> dict[str, Any]:
    H = np.asarray(H_matrix, dtype=np.float64)
    n = len(dir_names)
    if H.ndim != 2 or H.shape != (n, n) or not np.isfinite(H).all():
        raise FloatingPointError(f"Invalid or non-finite Hessian matrix {H.shape}")
    Hb = None
    if H_boot is not None:
        Hb = np.asarray(H_boot, dtype=np.float64)
        if Hb.ndim != 3 or Hb.shape[1:] != (n, n) or Hb.shape[0] < 2 or not np.isfinite(Hb).all():
            raise ValueError(f"Invalid H_boot shape/finiteness: {Hb.shape}")
    skew = H - H.T
    frob_h, frob_s = float(np.linalg.norm(H, "fro")), float(np.linalg.norm(skew, "fro"))
    pairs = {}
    for i in range(n):
        for j in range(i + 1, n):
            diff = float(H[i, j] - H[j, i])
            pairs[f"{dir_names[i]}_vs_{dir_names[j]}"] = (
                summarize_boot(diff, Hb[:, i, j] - Hb[:, j, i]) if Hb is not None else {"estimate": diff}
            )
    return {
        "directions": list(dir_names),
        "frobenius_norm_H": frob_h,
        "frobenius_norm_skew": frob_s,
        "relative_frobenius_skew": float(frob_s / frob_h) if frob_h > 0.0 else None,
        "pairs": pairs,
    }


def build_per_param_matched_direction(
    reference_dir: Mapping[str, torch.Tensor],
    *,
    reference_name: str = "",
    seed: int = 20261222,
    orthogonalize_to_reference: bool = True,
    scalar_block_policy: str = "reject",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if not reference_dir or scalar_block_policy not in ("reject", "relax_scalar_orth"):
        raise ValueError("Invalid reference_dir or scalar_block_policy")
    keys = sorted(reference_dir.keys())
    ref_norms: dict[str, float] = {}
    ref_n2 = 0.0
    for k in keys:
        t = reference_dir[k].detach().cpu().to(torch.float64)
        if not torch.isfinite(t).all():
            raise FloatingPointError(f"Non-finite reference_dir tensor on {k}")
        vn = float(torch.linalg.vector_norm(t).item())
        ref_norms[k] = vn
        ref_n2 += vn * vn
    if ref_n2 <= 1e-30:
        raise ValueError("Degenerate zero-norm reference_dir")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}
    zero_blocks, relaxed = [], []
    for k in keys:
        v = reference_dir[k].detach().cpu().to(torch.float64)
        vn = ref_norms[k]
        if vn <= 1e-18:
            out[k] = torch.zeros(v.shape, dtype=torch.float32)
            zero_blocks.append(k)
            continue
        if v.numel() == 1:
            if orthogonalize_to_reference and scalar_block_policy == "reject":
                raise ValueError(f"Non-zero 1-element block {k!r} cannot be both norm-matched and blockwise orthogonal")
            relaxed.append(k)
            sign = 1.0 if float(torch.randn((), generator=gen).item()) >= 0.0 else -1.0
            out[k] = torch.full(v.shape, sign * vn, dtype=torch.float32)
            continue
        r = torch.randn(v.shape, generator=gen, dtype=torch.float64)
        if orthogonalize_to_reference:
            vu = v / vn
            for _ in range(2):
                r = r - float((r * vu).sum().item()) * vu
        rn = float(torch.linalg.vector_norm(r).item())
        out[k] = (r * (vn / rn)).to(torch.float32)

    max_err = max_cos = g_dot = g_n2 = 0.0
    for k in keys:
        u64, v64 = out[k].to(torch.float64), reference_dir[k].detach().cpu().to(torch.float64)
        un, vn = float(torch.linalg.vector_norm(u64).item()), ref_norms[k]
        dk = float((u64 * v64).sum().item())
        g_dot += dk
        g_n2 += un * un
        if vn > 1e-18:
            max_err = max(max_err, abs(un - vn) / vn)
            if un > 1e-18:
                max_cos = max(max_cos, abs(dk) / (un * vn))
    if max_err > 1e-4:
        raise RuntimeError(f"Per-parameter norm match tolerance exceeded: {max_err}")
    if orthogonalize_to_reference and not relaxed and max_cos > 1e-4:
        raise RuntimeError(f"Per-parameter orthogonality tolerance exceeded: {max_cos}")

    return out, {
        "kind": "per_param_tensor_norm_matched_random",
        "reference_name": reference_name,
        "reference_sha256": hash_direction_dict(reference_dir),
        "seed": int(seed),
        "orthogonalize_to_reference": bool(orthogonalize_to_reference),
        "scalar_block_policy": scalar_block_policy,
        "n_blocks": len(keys),
        "zero_blocks": zero_blocks,
        "relaxed_scalar_blocks": relaxed,
        "global_l2_norm": math.sqrt(g_n2),
        "reference_global_l2_norm": math.sqrt(ref_n2),
        "global_dot_with_reference": g_dot,
        "max_block_norm_rel_err": max_err,
        "max_block_abs_cos_with_reference": max_cos,
        "sha256": hash_direction_dict(out),
    }


build_layerwise_matched_direction = build_per_param_matched_direction
