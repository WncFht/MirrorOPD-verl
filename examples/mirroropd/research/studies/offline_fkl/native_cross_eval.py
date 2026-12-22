# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Proposition 7 forward-only N x N cross-evaluation & Proposition 5.5 path-vs-token risk engine (v3.2).

Refactored atop single-source `vocab_eval.py` (zero duplicated KL code!):
  - Uses `stable_rkl_rows / stable_fkl_rows / stable_term_rkl_rows(..., need_gradient=False)`
    and direct two-action FP64 `direct_conditional_stop_disagreement` (single shared normalizer,
    zero gradient allocation, single packed scalar transfer per trajectory).
  - Strictly enforces provenance consistency, identical stationary cell data, and zero stationary
    route tolerance (`<= 1e-12`) when `require_stationary_bank_identity=True`.
  - Labels path-KL vs conditional risk accurately by generator/scorer/support/reduction role
    (NEVER mislabels off-diagonal or student-generated FKL as path KL!).

Zero CUDA is initialized on import.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from examples.mirroropd.research.studies.offline_fkl.native_estimators import (
    make_shared_bootstrap_indices,
    summarize_boot,
    validate_bootstrap_indices,
)
from examples.mirroropd.research.studies.offline_fkl.vocab_eval import (
    DEFAULT_STOP_TOKEN_IDS,
    direct_conditional_stop_disagreement,
    project_pair_logits,
    stable_fkl_rows,
    stable_rkl_rows,
    stable_term_rkl_rows,
    validate_positive_int,
    validate_teacher_and_trajectory,
)
from verl.trainer.distillation.numerics import kl_values as verl_kl_values
from verl.trainer.distillation.termination import TerminationActionMap

DEFAULT_PEAK_EQUIV_TOL: float = 0.02


def _score_forward_chunk(
    *,
    hs_c: torch.Tensor,
    ht_c: torch.Tensor,
    s_head: torch.Tensor,
    t_head: torch.Tensor,
    modes: tuple[str, ...],
    stop_ids_t: torch.Tensor | None,
    actions: TerminationActionMap | None,
    illegal_t: torch.Tensor | None,
    vocab_precision: str,
) -> dict[str, torch.Tensor]:
    use_fast = (vocab_precision == "fp32_fast") and (s_head.dtype != torch.float64)
    s_logits, t_logits = project_pair_logits(hs_c, s_head, ht_c, t_head)

    log_z_s = s_logits.double().logsumexp(dim=-1)
    log_z_t = t_logits.double().logsumexp(dim=-1)
    if use_fast:
        lp, lq = s_logits - log_z_s.float().unsqueeze(-1), t_logits - log_z_t.float().unsqueeze(-1)
    else:
        lp, lq = s_logits.double() - log_z_s.unsqueeze(-1), t_logits.double() - log_z_t.unsqueeze(-1)
    p, q = lp.exp(), lq.exp()

    out: dict[str, torch.Tensor] = {
        "hs_ent": (-torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(dtype=torch.float64)),
        "ht_ent": (-torch.where(q > 0, q * lq, torch.zeros_like(q)).sum(dtype=torch.float64)),
    }
    del lp, lq, p, q

    if "rkl" in modes:
        out["rkl"] = stable_rkl_rows(s_logits, t_logits, need_gradient=False, use_fast_triton=use_fast)[0].sum()
    if "fkl" in modes:
        out["fkl"] = stable_fkl_rows(s_logits, t_logits, need_gradient=False, use_fast_triton=use_fast)[0].sum()
    if "term_rkl" in modes:
        assert actions is not None
        out["term_rkl"] = stable_term_rkl_rows(
            s_logits, t_logits, actions, need_gradient=False, use_fast_triton=use_fast
        )[0].sum()

    if stop_ids_t is not None:
        d_stop, _, p_s, q_s = direct_conditional_stop_disagreement(
            s_logits, t_logits, stop_ids_t, log_z_s=log_z_s, log_z_t=log_z_t
        )
        out["p_stop"], out["q_stop"] = p_s.sum(), q_s.sum()
        if "disagreement" in modes:
            out["disagreement"] = d_stop.sum()
    else:
        z0 = torch.zeros((), dtype=torch.float64, device=hs_c.device)
        out["p_stop"] = out["q_stop"] = z0

    if "rkl_policy_matched" in modes or "fkl_policy_matched" in modes:
        if illegal_t is not None:
            s_m, t_m = s_logits.double().clone(), t_logits.double().clone()
            s_m.index_fill_(-1, illegal_t, float("-inf"))
            t_m.index_fill_(-1, illegal_t, float("-inf"))
            lpm, lqm = F.log_softmax(s_m, dim=-1), F.log_softmax(t_m, dim=-1)
            pm, qm = lpm.exp(), lqm.exp()
            if "rkl_policy_matched" in modes:
                out["rkl_policy_matched"] = torch.where(pm > 0, pm * (lpm - lqm), torch.zeros_like(pm)).sum()
            if "fkl_policy_matched" in modes:
                out["fkl_policy_matched"] = torch.where(qm > 0, qm * (lqm - lpm), torch.zeros_like(qm)).sum()
        else:
            if "rkl_policy_matched" in modes:
                out["rkl_policy_matched"] = (
                    out["rkl"] if "rkl" in out else verl_kl_values(s_logits.double(), t_logits.double()).sum()
                )
            if "fkl_policy_matched" in modes:
                out["fkl_policy_matched"] = (
                    out["fkl"] if "fkl" in out else verl_kl_values(t_logits.double(), s_logits.double()).sum()
                )
    return out


@torch.no_grad()
def score_bank_forward_only(
    student: torch.nn.Module,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head_weight: torch.Tensor,
    *,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    illegal_token_ids: Sequence[int] = (),
    chunk_size: int = 1024,
    vocab_precision: str = "fp64_ref",
    device: torch.device | None = None,
    bank_id: str | None = None,
    teacher_model_id: str | None = None,
    teacher_cache_id: str | None = None,
    scorer_id: str | None = None,
    generator_role: str = "student",
) -> dict[str, Any]:
    """Forward-only multi-objective bank scoring (zero gradients, single packed scalar transfer)."""
    validate_positive_int(chunk_size, "chunk_size")
    if vocab_precision not in ("fp64_ref", "fp32_fast"):
        raise ValueError(f"Unknown vocab_precision={vocab_precision!r}")
    if len(trajectories) == 0 or len(trajectories) != len(teacher_hiddens):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs teacher_hiddens ({len(teacher_hiddens)})")

    valid_modes = {"rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched"}
    modes_t = tuple(modes)
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}")

    dev = device if device is not None else next(student.parameters()).device
    student.eval()
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    stop_sorted = sorted(set(int(i) for i in stop_token_ids))
    if (("term_rkl" in modes_t) or ("disagreement" in modes_t)) and (
        len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)
    ):
        raise ValueError(f"term_rkl/disagreement requires >=2 valid stop_token_ids inside vocab {vocab_size}")
    valid_stop = [i for i in stop_sorted if 0 <= i < vocab_size]
    stop_ids_t = torch.tensor(valid_stop, dtype=torch.long, device=dev) if len(valid_stop) >= 2 else None
    actions = TerminationActionMap.create(vocab_size, valid_stop, dev) if ("term_rkl" in modes_t) else None
    illegal_t = torch.tensor(list(illegal_token_ids), dtype=torch.long, device=dev) if illegal_token_ids else None

    scalar_keys = list(modes_t) + ["hs_ent", "ht_ent", "p_stop", "q_stop"]
    per_question: list[dict[str, Any]] = []

    for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
        prompt, resp = validate_teacher_and_trajectory(tr, ht_cpu, teacher_head_weight, vocab_size)
        p_len, r_len = len(prompt), len(resp)
        seq = torch.tensor([prompt + resp], dtype=torch.long, device=dev)
        hs = student.model(input_ids=seq, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
        ht = ht_cpu.to(device=dev)
        del seq

        acc = torch.zeros(len(scalar_keys), dtype=torch.float64, device=dev)
        for start in range(0, r_len, chunk_size):
            end = min(r_len, start + chunk_size)
            out_c = _score_forward_chunk(
                hs_c=hs[start:end],
                ht_c=ht[start:end],
                s_head=s_head,
                t_head=teacher_head_weight,
                modes=modes_t,
                stop_ids_t=stop_ids_t,
                actions=actions,
                illegal_t=illegal_t,
                vocab_precision=vocab_precision,
            )
            for k_i, sk in enumerate(scalar_keys):
                acc[k_i].add_(out_c[sk])
            del out_c

        vals = acc.cpu().tolist()
        if not all(math.isfinite(v) for v in vals):
            raise FloatingPointError(f"Non-finite forward-only loss on q={tr.get('q')!r}")
        rec: dict[str, Any] = {
            "q": tr.get("q"),
            "r_len": r_len,
            "finish_reason": str(tr.get("finish_reason", "unknown")),
            "stop_reason": tr.get("stop_reason"),
            "student_entropy_sum": vals[len(modes_t)],
            "teacher_entropy_sum": vals[len(modes_t) + 1],
            "term_mass_student_sum": vals[len(modes_t) + 2],
            "term_mass_teacher_sum": vals[len(modes_t) + 3],
        }
        for m_i, m in enumerate(modes_t):
            rec[f"{m}_sum"] = vals[m_i]
        per_question.append(rec)
        del hs, ht

    total_tokens = sum(r["r_len"] for r in per_question)
    summary: dict[str, Any] = {
        "provenance": {
            "bank_id": bank_id,
            "teacher_model_id": teacher_model_id,
            "teacher_cache_id": teacher_cache_id,
            "scorer_id": scorer_id,
            "generator_role": generator_role,
        },
        "n_questions": len(per_question),
        "total_tokens": total_tokens,
        "mean_len": float(total_tokens / len(per_question)),
        "per_question": per_question,
    }
    for m in modes_t:
        v = np.asarray([r[f"{m}_sum"] for r in per_question], dtype=np.float64)
        l = np.asarray([float(r["r_len"]) for r in per_question], dtype=np.float64)  # noqa: E741
        summary[f"{m}_tok"], summary[f"{m}_path_cum"], summary[f"{m}_qeq"] = (
            float(v.sum() / l.sum()),
            float(v.mean()),
            float((v / l).mean()),
        )
    return summary


def _classify_path_law_semantics(
    mode: str, reduction: str, generator_role: str, *, stationary_bank: bool = False
) -> dict[str, str]:
    """Scientifically accurate path-KL classification (requires matching numerator policy + cumulative reduction)."""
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
    boot_idx: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Fail-closed Proposition 7 N x N cross-table with strict stationary invariants and accurate path semantics."""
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

    L_est = np.empty((n_pts, n_pts), dtype=np.float64)
    L_boot = np.empty((idx.shape[0], n_pts, n_pts), dtype=np.float64)
    mean_len_by_row = np.empty(n_pts, dtype=np.float64)
    val_key = f"{mode}_sum"

    for i in range(n_pts):
        row_lens_ref: np.ndarray | None = None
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
                L_est[i, j], L_boot[:, i, j] = float(sums.sum() / lens.sum()), sums[idx].sum(1) / lens[idx].sum(1)
            elif reduction == "path_cum":
                L_est[i, j], L_boot[:, i, j] = float(sums.mean()), sums[idx].mean(1)
            else:
                qeq = sums / lens
                L_est[i, j], L_boot[:, i, j] = float(qeq.mean()), qeq[idx].mean(1)

    if not (np.isfinite(L_est).all() and np.isfinite(L_boot).all()):
        raise FloatingPointError("Non-finite loss matrix in Proposition 7")
    if np.any(L_est <= 0.0) or np.any(L_boot <= 0.0):
        raise ValueError(f"Non-positive loss encountered (min={float(L_est.min()):.3e}); log-slope undefined")

    log_L, log_Lb = np.log(L_est), np.log(L_boot)
    windows: dict[str, Any] = {}
    adj_on, adj_fix, adj_rte, adj_on_b, adj_fix_b, adj_rte_b = [], [], [], [], [], []
    max_clos = 0.0

    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            d_ij = float(math.log(t_arr[j] / t_arr[i]))
            a_on = float((log_L[i, i] - log_L[j, j]) / d_ij)
            a_fix = float(((log_L[i, i] - log_L[i, j]) + (log_L[j, i] - log_L[j, j])) / (2.0 * d_ij))
            a_rte = float(((log_L[i, i] - log_L[j, i]) + (log_L[i, j] - log_L[j, j])) / (2.0 * d_ij))
            if require_stationary_bank_identity and abs(a_rte) > 1e-12:
                raise RuntimeError(f"Stationary alpha_route non-zero ({a_rte}) on window ({i}, {j})")
            clos = abs(a_on - (a_fix + a_rte))
            max_clos = max(max_clos, clos)

            b_on = (log_Lb[:, i, i] - log_Lb[:, j, j]) / d_ij
            b_fix = ((log_Lb[:, i, i] - log_Lb[:, i, j]) + (log_Lb[:, j, i] - log_Lb[:, j, j])) / (2.0 * d_ij)
            b_rte = ((log_Lb[:, i, i] - log_Lb[:, j, i]) + (log_Lb[:, i, j] - log_Lb[:, j, j])) / (2.0 * d_ij)
            b_int = (log_Lb[:, i, i] - log_Lb[:, i, j] - log_Lb[:, j, i] + log_Lb[:, j, j]) / d_ij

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
                    float((log_L[i, i] - log_L[i, j] - log_L[j, i] + log_L[j, j]) / d_ij), b_int, n_questions=n_q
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
        _eq = (
            lambda ci: None
            if ci.get("status") != "resolved"
            else bool(ci["ci95_low"] >= -equiv_tol and ci["ci95_high"] <= equiv_tol)
        )
        peak_c = {
            "equiv_tol": float(equiv_tol),
            "C_on": s_on,
            "C_fixed": s_fix,
            "C_route": s_rte,
            "C_closure_abs_err": float(abs(c_on - (c_fix + c_rte))),
            "C_fixed_within_equiv": _eq(s_fix),
            "C_route_within_equiv": _eq(s_rte),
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
        "loss_matrix": [[float(L_est[i, j]) for j in range(n_pts)] for i in range(n_pts)],
        "diagonal_losses": [float(L_est[i, i]) for i in range(n_pts)],
        "max_algebraic_closure_err": float(max_clos),
        "windows": windows,
        "peak_contrast_4win": peak_c,
    }
