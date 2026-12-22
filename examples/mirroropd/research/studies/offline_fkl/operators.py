# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy statistical estimators, operator accounting, cross-eval, and chord analysis facade.

Design invariants:
  - ZERO ``torch`` or CUDA imports anywhere in this module (pure stdlib at top level).
  - Re-exports trajectory/bootstrap primitives from ``stats.py``, chord analysis from
    ``chord_analysis.py``, and the single-source-of-truth finite-step certificate / residual
    functions from ``response_engine.py`` (zero duplicated certificate math).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from examples.mirroropd.research.studies.offline_fkl.chord_analysis import (
    alpha_tag,
    analyze_chord_scan,
    compute_loss_barrier,
    compute_native_feedback_ratio,
    compute_nonuniform_derivatives,
    detect_phase_portrait_zeros,
    paired_barrier_bootstrap_ci,
    propose_bisection_targets,
    validate_alpha_grid,
)
from examples.mirroropd.research.studies.offline_fkl.response_engine import (
    evaluate_finite_step_response_certificate,
    score_residual_from_vectors,
)
from examples.mirroropd.research.studies.offline_fkl.stats import (
    DEFAULT_NESTED_HORIZONS,
    DEFAULT_PEAK_EQUIV_TOL,
    TrajectoryDirectionalRows,
    audit_behavior_logprobs,
    causal_weights_from_xi,
    deserialize_rows,
    make_shared_bootstrap_indices,
    mean_boot,
    ratio_boot,
    serialize_rows,
    signed_ratio_ci,
    signed_ratio_from_arrays,
    summarize_boot,
    truncate_trajectory_horizon,
    validate_bootstrap_indices,
    validate_trajectory_rows,
)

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
    """Fixed-horizon martingale (``D1``, ``D2``, ``D1 - D2``) and policy mismatch (``M_T``)."""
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
            a0q, a1q = rep0_rows[qi].directional_losses[mode][:l0_i], rep1_rows[qi].directional_losses[mode][:l1_i]
            a0[qi], a1[qi] = a0q.sum(axis=0), a1q.sum(axis=0)
            c0_mat[qi], c1_mat[qi] = a0q.T @ p0[qi], a1q.T @ p1[qi]
            s0_mat[qi], s1_mat[qi] = a0q.T @ w0[qi], a1q.T @ w1[qi]
            if has_eos and e45_0 is not None and e45_1 is not None and e43_0 is not None and e43_1 is not None:
                e45_0[qi] = rep0_rows[qi].eos_head_directional[mode]["e45"][:l0_i].sum(axis=0)
                e45_1[qi] = rep1_rows[qi].eos_head_directional[mode]["e45"][:l1_i].sum(axis=0)
                e43_0[qi] = rep0_rows[qi].eos_head_directional[mode]["e43"][:l0_i].sum(axis=0)
                e43_1[qi] = rep1_rows[qi].eos_head_directional[mode]["e43"][:l1_i].sum(axis=0)

        if has_eos and e45_0 is not None and e45_1 is not None and e43_0 is not None and e43_1 is not None:
            eos_head_summary[mode] = {
                ru: {
                    "e45_tok": summarize_boot(
                        *ratio_boot(0.5 * (e45_0[:, i] + e45_1[:, i]), l_pool, idx), n_questions=n_q
                    ),
                    "e43_tok": summarize_boot(
                        *ratio_boot(0.5 * (e43_0[:, i] + e43_1[:, i]), l_pool, idx), n_questions=n_q
                    ),
                }
                for i, ru in enumerate(dir_names)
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
    """Fail-closed nested logit-pullback Hessian aggregation (Bug #4 fix)."""
    import numpy as np

    all_rows = [*rep0_rows, *rep1_rows]
    if not any(r.logit_pullback_by_horizon is not None for r in all_rows):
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
                raise ValueError(f"Row {row_idx} mode mismatch at horizon {hk!r}")
            raw = mode_map[m]
            if raw is None:
                raise ValueError(f"Row {row_idx} (q={r.q!r}) has None Hessian for mode {m!r} at horizon {hk!r}")
            mat = np.asarray(raw, dtype=np.float64)
            if mat.shape != (n_dirs, n_dirs):
                raise ValueError(f"Invalid Hessian shape {mat.shape} on row {row_idx} for mode {m!r} at horizon {hk!r}")
            if not np.isfinite(mat).all():
                raise FloatingPointError(f"Non-finite Hessian on row {row_idx} for mode {m!r} at horizon {hk!r}")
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
        if type(h) is not int or h <= 0:
            raise ValueError(f"Horizon must be a positive integer, got {h!r}")
        if h > generation_max_new_tokens:
            continue
        out[str(h)] = {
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
                rep0_rows, rep1_rows, dir_names, modes=modes, horizon=h, boot_idx=idx, _validated=True
            ),
            "logit_pullback_hessian_tok": _aggregate_nested_logit_pullback_hessian(rep0_rows, rep1_rows, h, n_dirs),
        }
    return out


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

    if not math.isfinite(float(delta)) or float(delta) <= 0.0:
        raise ValueError(f"delta must be finite positive, got {delta!r}")
    gp_h_a = np.asarray(gp_h, dtype=np.float64)
    n_q = len(gp_h_a)
    idx = validate_bootstrap_indices(boot_idx, n_q)
    scale = 1.0 / (2.0 * float(delta))

    hp_e, hp_b = ratio_boot(gp_h_a, lp_h, idx)
    hm_e, hm_b = ratio_boot(gm_h, lm_h, idx)
    h_est, h_b = (hp_e - hm_e) * scale, (hp_b - hm_b) * scale

    lp_g_a, lm_g_a = np.asarray(lp_g, dtype=np.float64), np.asarray(lm_g, dtype=np.float64)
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
    pairs = {
        f"{dir_names[i]}_vs_{dir_names[j]}": (
            summarize_boot(float(h[i, j] - h[j, i]), hb[:, i, j] - hb[:, j, i])
            if hb is not None
            else {"estimate": float(h[i, j] - h[j, i])}
        )
        for i in range(n)
        for j in range(i + 1, n)
    }
    return {
        "directions": list(dir_names),
        "frobenius_norm_H": frob_h,
        "frobenius_norm_skew": frob_s,
        "relative_frobenius_skew": float(frob_s / frob_h) if frob_h > 0.0 else None,
        "pairs": pairs,
    }


def _classify_path_law_semantics(
    mode: str,
    reduction: str,
    generator_role: str,
    *,
    stationary_bank: bool = False,
) -> dict[str, str]:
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
    """Fail-closed Proposition 7 N x N cross-table with stationary controls and path semantics."""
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
    adj_on, adj_fix, adj_rte = [], [], []
    adj_on_b, adj_fix_b, adj_rte_b = [], [], []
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
            return (
                None
                if ci.get("status") != "resolved"
                else bool(ci["ci95_low"] >= -equiv_tol and ci["ci95_high"] <= equiv_tol)
            )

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
    """Prompt-cluster bootstrap CI zero-separation for Stage 4B ``r_v_fit`` / ``a_confirm``."""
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
        raise ValueError("Provide either (num_by_prompt, den_by_prompt) or full per-question arrays")
    if not (math.isfinite(float(delta_h)) and float(delta_h) > 0.0 and math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError(f"delta_h={delta_h!r} and eps={eps!r} must be finite positive")

    gp_h, gm_h, l0 = (np.asarray(x, dtype=np.float64) for x in (gp_h_by_prompt, gm_h_by_prompt, l0_by_prompt))
    gp_g, lp_g, gm_g, lm_g = (
        np.asarray(x, dtype=np.float64) for x in (gp_g_by_prompt, lp_g_by_prompt, gm_g_by_prompt, lm_g_by_prompt)
    )
    n_q = len(gp_h)
    if n_q == 0 or any(arr.ndim != 1 or len(arr) != n_q for arr in (gm_h, l0, gp_g, lp_g, gm_g, lm_g)):
        raise ValueError("All per-question arrays must be non-empty 1D vectors of identical length")

    idx = make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=seed)
    a_num = (gp_h - gm_h) / (2.0 * float(delta_h))
    a_est, a_boot = ratio_boot(a_num, l0, idx)
    gp_e, gp_b = ratio_boot(gp_g, lp_g, idx)
    gm_e, gm_b = ratio_boot(gm_g, lm_g, idx)
    b_est, b_boot = (gp_e - gm_e) / (2.0 * float(eps)), (gp_b - gm_b) / (2.0 * float(eps))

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
