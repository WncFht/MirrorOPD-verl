# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantitative cohort and token-level case-study motivation audit across trained checkpoints.

Loads the frozen held-out math panel (qwen4bi-heldout-256-64.json + bootstrap parquet banks),
evaluates exact full-vocabulary next-token distributions (FP32 softmax in sequence chunks) for
the teacher, initial student, and any list of trained HF checkpoints, and produces:

1. Exact cohort quantification across all methods:
   - Overall: mean RKL, mean FKL, mean TV, mean Bhatt, off-support tail mass (q < 1e-4), dual-KL harm %
   - Already-aligned cohort (init TV < 0.01): RKL/FKL/TV inflation, % broken (TV > 0.05 / 0.10), dual-KL harm %
   - Missed-mode cohort (p0(v*) < 0.01 & q(v*) > 0.30): % still < 0.01, mean/median p(v*), Top-1/Top-3 lift
   - Near-aligned overshoot cohort (0.005 <= init TV <= 0.05): % overshooting past q(v*), % worsened TV
   - High-discrepancy / outlier cohort (init TV >= 0.40): mean RKL/FKL/TV, off-support tail mass
2. Concrete problem- and token-level case studies (exact prompt + reasoning prefix + top-6 candidate
   token probabilities across Teacher, Init, and every compared method) for:
   - Case A: Already-aligned reasoning step broken by FKL / BinaryOPD, protected by RProx-Bhatt
   - Case B: Missed-mode reasoning fork stalled by RKL / Prox-RKL / TOP-D, recovered by RProx-Bhatt
   - Case C: Near-aligned / boundary token overshooting under BinaryOPD (Full-TV), smooth under RProx-Bhatt
   - Case D: Honest counter-cases where RProx-Bhatt trails a rival on TV or missed-mode lift
"""

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PANEL = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "runs/prefix-budget-longrun-sweep-20261130/shared/qwen4bi-heldout-256-64.json"
)
DEFAULT_BOOTSTRAP = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "runs/reuse-compare-20261124/shared/bootstrap"
)


@dataclass
class Trajectory:
    source_id: str
    dataset: str
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[bool]


def load_heldout_trajectories(
    panel_path: Path,
    bootstrap_dir: Path,
    *,
    bank: str = "public_initial",
    max_trajectories: int = 64,
    max_response_tokens: int = 2048,
) -> list[Trajectory]:
    """Load exact held-out trajectories matching panel source IDs in deterministic panel order."""
    panel = json.loads(panel_path.read_text())
    wanted_ids: list[str] = panel["banks"][bank]
    wanted_set = set(wanted_ids)
    subdir = "initial" if "initial" in bank else "teacher"
    gen_dir = bootstrap_dir / subdir / "generations"

    by_source: dict[str, Trajectory] = {}
    for part in sorted(gen_dir.glob("part-*.parquet")):
        table = pq.read_table(part, columns=["source_id", "dataset", "prompt_ids", "response_ids", "response_mask"])
        for row in table.to_pylist():
            sid = row["source_id"]
            if sid in wanted_set and sid not in by_source:
                resp = row["response_ids"][:max_response_tokens]
                mask = row["response_mask"][:max_response_tokens]
                if any(mask):
                    by_source[sid] = Trajectory(
                        source_id=sid,
                        dataset=row["dataset"],
                        prompt_ids=row["prompt_ids"],
                        response_ids=resp,
                        response_mask=mask,
                    )

    ordered = [by_source[sid] for sid in wanted_ids if sid in by_source]
    return ordered[:max_trajectories]


def compute_exact_metrics_chunk(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    q_top_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact full-vocabulary metrics in FP32 for a chunk of shape [K, V]."""
    p = log_p.exp()
    q = log_q.exp()
    rkl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    fkl = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    bc = torch.exp(0.5 * (log_p + log_q)).sum(dim=-1).clamp(1e-30, 1.0)
    bhatt = (-4.0 * bc.log()).clamp_min(0.0)
    off_support = torch.where(q < 1e-4, p, torch.zeros_like(p)).sum(dim=-1)
    p_on_qtop = p.gather(-1, q_top_ids)
    top1_id = p.argmax(dim=-1)
    top3_ids = p.topk(3, dim=-1).indices
    return dict(
        rkl=rkl,
        fkl=fkl,
        tv=tv,
        bhatt=bhatt,
        bc=bc,
        off_support=off_support,
        p_on_qtop=p_on_qtop,
        top1_id=top1_id,
        top3_ids=top3_ids,
    )


@torch.no_grad()
def forward_hidden_states(
    model: AutoModelForCausalLM,
    input_ids: list[int],
    resp_start: int,
    resp_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return last hidden states aligned with response next-token predictions [resp_len, D]."""
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    out = model.model(input_ids=ids, use_cache=False)
    hidden = out.last_hidden_state[0]
    # Position (resp_start - 1 + j) predicts response token j.
    return hidden[resp_start - 1 : resp_start - 1 + resp_len]


@torch.no_grad()
def evaluate_checkpoint_against_teacher(
    teacher: AutoModelForCausalLM,
    student: AutoModelForCausalLM,
    trajectories: list[Trajectory],
    *,
    device: torch.device,
    chunk_size: int = 256,
    topk_save: int = 6,
    teacher_cache: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, torch.Tensor]]]:
    """Stream exact full-vocab metrics across all valid positions of trajectories."""
    t_head = teacher.lm_head.weight.float()
    s_head = student.lm_head.weight.float()

    build_cache = teacher_cache is None
    if build_cache:
        teacher_cache = []

    rkl_all, fkl_all, tv_all, bhatt_all, bc_all, tail_all = [], [], [], [], [], []
    p_qtop_all, q_top_ids_all, q_top_probs_all = [], [], []
    top1_hit_all, top3_hit_all = [], []
    traj_idx_all, pos_idx_all = [], []

    for tidx, traj in enumerate(trajectories):
        full_ids = traj.prompt_ids + traj.response_ids
        resp_start = len(traj.prompt_ids)
        resp_len = len(traj.response_ids)
        valid_pos = [i for i, m in enumerate(traj.response_mask) if m]
        if not valid_pos:
            if build_cache:
                teacher_cache.append({})
            continue
        valid_t = torch.tensor(valid_pos, dtype=torch.long, device=device)

        s_hidden = forward_hidden_states(student, full_ids, resp_start, resp_len, device)[valid_t]
        if build_cache:
            t_hidden = forward_hidden_states(teacher, full_ids, resp_start, resp_len, device)[valid_t]
            teacher_cache.append({"hidden": t_hidden.to(torch.bfloat16).cpu()})
        else:
            t_hidden = teacher_cache[tidx]["hidden"].to(device=device, dtype=torch.bfloat16)

        n_valid = s_hidden.shape[0]
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            t_logits = torch.matmul(t_hidden[start:end].float(), t_head.t())
            s_logits = torch.matmul(s_hidden[start:end].float(), s_head.t())
            log_q = torch.log_softmax(t_logits, dim=-1)
            log_p = torch.log_softmax(s_logits, dim=-1)
            q_top_vals, q_top_ids = log_q.exp().topk(topk_save, dim=-1)

            m = compute_exact_metrics_chunk(log_p, log_q, q_top_ids)
            q_top1 = q_top_ids[:, 0]
            top1_hit = m["top1_id"] == q_top1
            top3_hit = (m["top3_ids"] == q_top1.unsqueeze(-1)).any(dim=-1)

            rkl_all.append(m["rkl"].cpu().numpy())
            fkl_all.append(m["fkl"].cpu().numpy())
            tv_all.append(m["tv"].cpu().numpy())
            bhatt_all.append(m["bhatt"].cpu().numpy())
            bc_all.append(m["bc"].cpu().numpy())
            tail_all.append(m["off_support"].cpu().numpy())
            p_qtop_all.append(m["p_on_qtop"].cpu().numpy())
            q_top_ids_all.append(q_top_ids.cpu().numpy())
            q_top_probs_all.append(q_top_vals.cpu().numpy())
            top1_hit_all.append(top1_hit.cpu().numpy())
            top3_hit_all.append(top3_hit.cpu().numpy())
            traj_idx_all.append(np.full(end - start, tidx, dtype=np.int32))
            pos_idx_all.append(np.asarray(valid_pos[start:end], dtype=np.int32))

    result = dict(
        rkl=np.concatenate(rkl_all),
        fkl=np.concatenate(fkl_all),
        tv=np.concatenate(tv_all),
        bhatt=np.concatenate(bhatt_all),
        bc=np.concatenate(bc_all),
        off_support=np.concatenate(tail_all),
        p_on_qtop=np.concatenate(p_qtop_all),
        q_top_ids=np.concatenate(q_top_ids_all),
        q_top_probs=np.concatenate(q_top_probs_all),
        top1_hit=np.concatenate(top1_hit_all),
        top3_hit=np.concatenate(top3_hit_all),
        traj_idx=np.concatenate(traj_idx_all),
        pos_idx=np.concatenate(pos_idx_all),
    )
    return result, teacher_cache


def summarize_cohorts(init_m: dict[str, np.ndarray], cur_m: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute exact cohort metrics comparing a trained checkpoint against the initial student."""
    init_tv = init_m["tv"]
    init_rkl = init_m["rkl"]
    init_fkl = init_m["fkl"]
    q_top1 = init_m["q_top_probs"][:, 0]
    p0_top1 = init_m["p_on_qtop"][:, 0]
    p_top1 = cur_m["p_on_qtop"][:, 0]

    aligned = init_tv < 0.01
    missed = (p0_top1 < 0.01) & (q_top1 > 0.30)
    near_aligned = (init_tv >= 0.005) & (init_tv <= 0.05)
    high_disc = init_tv >= 0.40
    dual_harm = (cur_m["rkl"] > init_rkl) & (cur_m["fkl"] > init_fkl)

    # Overshoot on near-aligned positions: sign of (p - q) flips relative to (p0 - q) by > 0.01.
    d0 = p0_top1 - q_top1
    d1 = p_top1 - q_top1
    overshoot = (d0 * d1 < 0.0) & (np.abs(d1) > 0.01)

    def safe_mean(arr: np.ndarray, mask: np.ndarray) -> float:
        return float(arr[mask].mean()) if mask.any() else float("nan")

    def safe_median(arr: np.ndarray, mask: np.ndarray) -> float:
        return float(np.median(arr[mask])) if mask.any() else float("nan")

    bc = cur_m["bc"]
    w_q = 1.0 / np.sqrt(2.0 * cur_m["bhatt"] + 0.01)

    def quantiles(arr: np.ndarray) -> dict[str, float]:
        qs = np.percentile(arr, [0, 1, 5, 25, 50, 75, 95, 99, 100])
        keys = ("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max")
        return {k: float(v) for k, v in zip(keys, qs, strict=True)}

    return {
        "n_positions": int(init_tv.size),
        "distributions": {
            "C": quantiles(bc),
            "inv_C": quantiles(1.0 / np.maximum(bc, 1e-12)),
            "B": quantiles(cur_m["bhatt"]),
            "w_q_eps01": quantiles(w_q),
        },
        "overall": {
            "mean_rkl": float(cur_m["rkl"].mean()),
            "mean_fkl": float(cur_m["fkl"].mean()),
            "mean_tv": float(cur_m["tv"].mean()),
            "mean_bhatt": float(cur_m["bhatt"].mean()),
            "off_support_tail_mass": float(cur_m["off_support"].mean()),
            "dual_kl_harm_pct": float(100.0 * dual_harm.mean()),
        },
        "aligned_tv_lt_001": {
            "count": int(aligned.sum()),
            "share_pct": float(100.0 * aligned.mean()),
            "mean_rkl": safe_mean(cur_m["rkl"], aligned),
            "rkl_ratio_vs_init": safe_mean(cur_m["rkl"], aligned) / max(safe_mean(init_rkl, aligned), 1e-12),
            "mean_fkl": safe_mean(cur_m["fkl"], aligned),
            "mean_tv": safe_mean(cur_m["tv"], aligned),
            "broken_tv_gt_005_pct": float(100.0 * (cur_m["tv"][aligned] > 0.05).mean()) if aligned.any() else 0.0,
            "broken_tv_gt_010_pct": float(100.0 * (cur_m["tv"][aligned] > 0.10).mean()) if aligned.any() else 0.0,
            "dual_kl_harm_pct": float(100.0 * dual_harm[aligned].mean()) if aligned.any() else 0.0,
        },
        "missed_mode_p0_lt_001_q_gt_030": {
            "count": int(missed.sum()),
            "share_pct": float(100.0 * missed.mean()),
            "still_below_001_pct": float(100.0 * (p_top1[missed] < 0.01).mean()) if missed.any() else 0.0,
            "mean_p_qtop1": safe_mean(p_top1, missed),
            "median_p_qtop1": safe_median(p_top1, missed),
            "top1_hit_pct": float(100.0 * cur_m["top1_hit"][missed].mean()) if missed.any() else 0.0,
            "top3_hit_pct": float(100.0 * cur_m["top3_hit"][missed].mean()) if missed.any() else 0.0,
        },
        "near_aligned_tv_0005_to_005": {
            "count": int(near_aligned.sum()),
            "mean_tv": safe_mean(cur_m["tv"], near_aligned),
            "worsened_tv_pct": float(100.0 * (cur_m["tv"][near_aligned] > init_tv[near_aligned]).mean())
            if near_aligned.any()
            else 0.0,
            "overshoot_pct": float(100.0 * overshoot[near_aligned].mean()) if near_aligned.any() else 0.0,
        },
        "high_discrepancy_tv_ge_040": {
            "count": int(high_disc.sum()),
            "share_pct": float(100.0 * high_disc.mean()),
            "mean_rkl": safe_mean(cur_m["rkl"], high_disc),
            "mean_fkl": safe_mean(cur_m["fkl"], high_disc),
            "mean_tv": safe_mean(cur_m["tv"], high_disc),
            "off_support_tail_mass": safe_mean(cur_m["off_support"], high_disc),
        },
    }


def format_case_record(
    idx: int,
    trajectories: list[Trajectory],
    tokenizer: AutoTokenizer,
    init_m: dict[str, np.ndarray],
    all_metrics: dict[str, dict[str, np.ndarray]],
    category: str,
) -> dict[str, Any]:
    """Decode exact problem excerpt, preceding prefix, and top-6 token probabilities across all methods."""
    tidx = int(init_m["traj_idx"][idx])
    pidx = int(init_m["pos_idx"][idx])
    traj = trajectories[tidx]
    prompt_text = tokenizer.decode(traj.prompt_ids, skip_special_tokens=True).strip()
    prefix_ids = traj.response_ids[max(0, pidx - 45) : pidx]
    prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    actual_next = tokenizer.decode([traj.response_ids[pidx]], skip_special_tokens=False)

    q_ids = init_m["q_top_ids"][idx].tolist()
    q_probs = init_m["q_top_probs"][idx].tolist()
    cand_tokens = [tokenizer.decode([tid], skip_special_tokens=False) for tid in q_ids]

    methods_table = {
        "teacher": {"probs": [round(float(x), 5) for x in q_probs]},
        "init_u0": {
            "tv": round(float(init_m["tv"][idx]), 5),
            "rkl": round(float(init_m["rkl"][idx]), 5),
            "fkl": round(float(init_m["fkl"][idx]), 5),
            "probs": [round(float(x), 5) for x in init_m["p_on_qtop"][idx].tolist()],
        },
    }
    for name, m in all_metrics.items():
        methods_table[name] = {
            "tv": round(float(m["tv"][idx]), 5),
            "rkl": round(float(m["rkl"][idx]), 5),
            "fkl": round(float(m["fkl"][idx]), 5),
            "off_support": round(float(m["off_support"][idx]), 5),
            "probs": [round(float(x), 5) for x in m["p_on_qtop"][idx].tolist()],
        }

    return {
        "category": category,
        "dataset": traj.dataset,
        "source_id": traj.source_id,
        "position_index": pidx,
        "prompt_excerpt": prompt_text[:320],
        "prefix_tail": prefix_text,
        "sampled_next_token": actual_next,
        "teacher_top_tokens": cand_tokens,
        "teacher_top_ids": q_ids,
        "methods": methods_table,
    }


def mine_representative_cases(
    trajectories: list[Trajectory],
    tokenizer: AutoTokenizer,
    init_m: dict[str, np.ndarray],
    all_metrics: dict[str, dict[str, np.ndarray]],
    *,
    ours: str = "rprox-bhatt",
    per_category: int = 4,
) -> list[dict[str, Any]]:
    """Mine non-duplicate concrete token cases covering all motivation mechanisms + honest counter-cases."""
    if ours not in all_metrics:
        return []
    m_ours = all_metrics[ours]
    init_tv = init_m["tv"]
    q_top1 = init_m["q_top_probs"][:, 0]
    p0_top1 = init_m["p_on_qtop"][:, 0]

    def pick_unique_trajs(scores: np.ndarray, mask: np.ndarray, limit: int) -> list[int]:
        valid_idx = np.flatnonzero(mask)
        if valid_idx.size == 0:
            return []
        order = valid_idx[np.argsort(-scores[valid_idx])]
        chosen, seen_traj = [], set()
        for idx in order:
            tidx = int(init_m["traj_idx"][idx])
            if tidx in seen_traj:
                continue
            seen_traj.add(tidx)
            chosen.append(int(idx))
            if len(chosen) >= limit:
                break
        return chosen

    cases: list[dict[str, Any]] = []

    # Case A: Already-aligned reasoning step broken by FKL or Full-TV, protected by RProx-Bhatt
    for rival_name, cat in (("full-fkl", "aligned_broken_by_fkl"), ("full-tv", "aligned_broken_by_binaryopd")):
        if rival_name in all_metrics:
            mr = all_metrics[rival_name]
            mask = (init_tv < 0.01) & (m_ours["tv"] < 0.03) & (mr["tv"] > 0.08)
            score = mr["tv"] - m_ours["tv"]
            for idx in pick_unique_trajs(score, mask, per_category):
                cases.append(format_case_record(idx, trajectories, tokenizer, init_m, all_metrics, cat))

    # Case B: Missed-mode reasoning fork stalled by RKL / Prox-RKL, recovered by RProx-Bhatt
    missed_rivals = (
        ("full-rkl", "missed_mode_stalled_by_rkl"),
        ("prox-rkl", "missed_mode_stalled_by_prox_rkl"),
        ("top-d", "missed_mode_stalled_by_topd"),
    )
    for rival_name, cat in missed_rivals:
        if rival_name in all_metrics:
            mr = all_metrics[rival_name]
            p_ours = m_ours["p_on_qtop"][:, 0]
            p_riv = mr["p_on_qtop"][:, 0]
            mask = (p0_top1 < 0.01) & (q_top1 > 0.35) & (p_riv < 0.03) & (p_ours > 0.15)
            score = p_ours - p_riv
            for idx in pick_unique_trajs(score, mask, per_category):
                cases.append(format_case_record(idx, trajectories, tokenizer, init_m, all_metrics, cat))

    # Case C: Near-aligned token overshooting past q under Full-TV (BinaryOPD), smooth under RProx-Bhatt
    if "full-tv" in all_metrics:
        mr = all_metrics["full-tv"]
        d0 = p0_top1 - q_top1
        d_tv = mr["p_on_qtop"][:, 0] - q_top1
        mask = (
            (init_tv >= 0.005) & (init_tv <= 0.08) & (d0 * d_tv < 0.0) & (np.abs(d_tv) > 0.05) & (m_ours["tv"] < 0.04)
        )
        score = np.abs(d_tv) - m_ours["tv"]
        for idx in pick_unique_trajs(score, mask, per_category):
            cases.append(format_case_record(idx, trajectories, tokenizer, init_m, all_metrics, "binaryopd_overshoot"))

    # Case D: Honest counter-cases where RProx-Bhatt trails a rival on TV
    rival_keys = [k for k in all_metrics if k != ours]
    if rival_keys:
        best_rival_tv = np.min(np.stack([all_metrics[k]["tv"] for k in rival_keys], axis=0), axis=0)
        mask = (m_ours["tv"] - best_rival_tv) > 0.10
        score = m_ours["tv"] - best_rival_tv
        for idx in pick_unique_trajs(score, mask, max(2, per_category // 2)):
            cases.append(format_case_record(idx, trajectories, tokenizer, init_m, all_metrics, "honest_counter_case"))

    return cases


def render_markdown_report(summary: dict[str, dict[str, Any]], cases: list[dict[str, Any]]) -> str:
    """Render concise human-readable Markdown with cohort tables and concrete token cases."""
    lines = ["# High-Reuse OPD Motivation Audit: Quantitative Cohorts & Concrete Token Cases", ""]
    lines.append("## 1. Quantitative Cohort Summary Across Checkpoints")
    lines.append("")
    lines.append(
        "| Method | Overall RKL / FKL / TV | Dual-KL Harm | Aligned RKL (×init) / Broken TV>0.05 | "
        "Missed-Mode Still<0.01 / Mean p(v*) | Near-Aligned Overshoot | High-Disc Tail Mass |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, s in summary.items():
        ov = s["overall"]
        al = s["aligned_tv_lt_001"]
        mm = s["missed_mode_p0_lt_001_q_gt_030"]
        na = s["near_aligned_tv_0005_to_005"]
        hd = s["high_discrepancy_tv_ge_040"]
        lines.append(
            f"| `{name}` | {ov['mean_rkl']:.4f} / {ov['mean_fkl']:.4f} / {ov['mean_tv']:.4f} | "
            f"{ov['dual_kl_harm_pct']:.2f}% | "
            f"{al['mean_rkl']:.5f} ({al['rkl_ratio_vs_init']:.1f}×) / {al['broken_tv_gt_005_pct']:.2f}% | "
            f"{mm['still_below_001_pct']:.2f}% / {mm['mean_p_qtop1']:.4f} | "
            f"{na['overshoot_pct']:.2f}% | {hd['off_support_tail_mass']:.4f} |"
        )
    lines.append("")
    lines.append("## 2. Concrete Problem- and Token-Level Case Studies")
    lines.append("")
    for i, c in enumerate(cases, 1):
        lines.append(f"### Case {i}: `{c['category']}` ({c['dataset']} | pos={c['position_index']})")
        lines.append(f"- **Problem excerpt**: `{c['prompt_excerpt']}`")
        lines.append(f"- **Reasoning prefix**: `{c['prefix_tail']}`")
        lines.append(f"- **Observed next token**: `{c['sampled_next_token']}`")
        tok_headers = " | ".join(f"`{t}`" for t in c["teacher_top_tokens"])
        lines.append(f"| Method | TV | RKL | FKL | {tok_headers} |")
        lines.append("| --- | ---: | ---: | ---: |" + " ---: |" * len(c["teacher_top_tokens"]))
        t_probs = " | ".join(f"{p:.4f}" for p in c["methods"]["teacher"]["probs"])
        lines.append(f"| **Teacher `q`** | 0.0000 | 0.0000 | 0.0000 | {t_probs} |")
        for mname, mv in c["methods"].items():
            if mname == "teacher":
                continue
            p_str = " | ".join(f"{p:.4f}" for p in mv["probs"])
            lines.append(f"| `{mname}` | {mv['tv']:.4f} | {mv['rkl']:.4f} | {mv['fkl']:.4f} | {p_str} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_model_specs(items: list[str]) -> list[tuple[str, Path]]:
    specs = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        specs.append((name.strip(), Path(path).resolve()))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact full-vocab motivation cohort & token-case audit.")
    parser.add_argument("--teacher", type=Path, required=True, help="HF directory of teacher model")
    parser.add_argument("--init", type=Path, required=True, help="HF directory of initial u0 student")
    parser.add_argument("--models", nargs="+", required=True, help="List of NAME=HF_DIR checkpoints to audit")
    parser.add_argument("--panel", type=Path, default=Path(DEFAULT_PANEL))
    parser.add_argument("--bootstrap", type=Path, default=Path(DEFAULT_BOOTSTRAP))
    parser.add_argument("--bank", default="public_initial", choices=["public_initial", "public_teacher"])
    parser.add_argument("--max-trajectories", type=int, default=64)
    parser.add_argument("--max-response-tokens", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--ours", default="rprox-bhatt")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.init, local_files_only=True)
    trajectories = load_heldout_trajectories(
        args.panel,
        args.bootstrap,
        bank=args.bank,
        max_trajectories=args.max_trajectories,
        max_response_tokens=args.max_response_tokens,
    )
    if not trajectories:
        raise RuntimeError("No held-out trajectories matched panel IDs")

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=dtype, local_files_only=True, attn_implementation="sdpa"
    ).to(device)
    teacher.eval()

    def run_student(model_path: Path, cache: list[dict[str, torch.Tensor]] | None):
        student = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, local_files_only=True, attn_implementation="sdpa"
        ).to(device)
        student.eval()
        metrics, updated_cache = evaluate_checkpoint_against_teacher(
            teacher,
            student,
            trajectories,
            device=device,
            chunk_size=args.chunk_size,
            teacher_cache=cache,
        )
        del student
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return metrics, updated_cache

    init_m, teacher_cache = run_student(args.init, None)
    all_metrics: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, dict[str, Any]] = {"init_u0": summarize_cohorts(init_m, init_m)}

    for name, path in parse_model_specs(args.models):
        cur_m, teacher_cache = run_student(path, teacher_cache)
        all_metrics[name] = cur_m
        summary[name] = summarize_cohorts(init_m, cur_m)

    cases = mine_representative_cases(trajectories, tokenizer, init_m, all_metrics, ours=args.ours)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "bank": args.bank,
        "n_trajectories": len(trajectories),
        "summary": summary,
        "cases": cases,
    }
    (args.output_dir / "motivation_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "motivation_audit.md").write_text(render_markdown_report(summary, cases))


if __name__ == "__main__":
    main()
