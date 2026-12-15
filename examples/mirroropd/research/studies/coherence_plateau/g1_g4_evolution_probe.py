# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Longitudinal G0-G4 token-distribution evolution & repetition-precursor probe across OPD losses."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model

G_NAMES = ("G0_aligned", "G1_sharp_miss", "G2_sharp_soft_cal", "G3_multimodal_fork", "G4_halluc_support")

RKL_DIR = "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
FKL_160_DIR = "runs/qwen-forward-kl-full-160u-evaluations-20261203/checkpoints"

CHECKPOINT_SPECS: list[tuple[str, str, int, str]] = [
    ("u0", "u0_base", 0, str(available_model("Qwen3-1.7B"))),
    ("rkl", "rkl_u80", 80, f"{RKL_DIR}/qwen4bi-rkl-full-b256-r16-u080/model"),
    ("rkl", "rkl_u160", 160, f"{RKL_DIR}/qwen4bi-rkl-full-b256-r16-u160/model"),
    ("fkl", "fkl_u80", 80, f"{FKL_160_DIR}/qwen4bi-forward-kl-full-u080/model"),
    ("fkl", "fkl_u160", 160, f"{FKL_160_DIR}/qwen4bi-forward-kl-full-u160/model"),
    ("fkl", "fkl_u240", 240, f"{RKL_DIR}/qwen4bi-fkl-full-b256-r16-u240/model"),
    ("eopd", "eopd_u80", 80, "runs/eval-math5-n32-20261210/exported_models/eopd-u80"),
    ("eopd", "eopd_u144", 144, "runs/eval-math5-n32-20261210/exported_models/eopd-u144"),
    ("eopd", "eopd_u240", 240, "runs/eval-math5-n32-20261210/exported_models/eopd-u240"),
    ("topq_rescue", "topq_rescue_u80", 80, "runs/eval-math5-n32-20261210/exported_models/topq-rescue-u80"),
    ("topq_rescue", "topq_rescue_u160", 160, "runs/eval-math5-n32-20261210/exported_models/topq-rescue-u160"),
    ("topq_rescue", "topq_rescue_u240", 240, "runs/eval-math5-n32-20261210/exported_models/topq-rescue-u240"),
    ("full_tv", "full_tv_u80", 80, "runs/eval-math5-n32-20261210/exported_models/full-tv-u80"),
    ("full_tv", "full_tv_u160", 160, "runs/eval-math5-n32-20261210/exported_models/full-tv-u160"),
    ("full_tv", "full_tv_u240", 240, "runs/eval-math5-n32-20261210/exported_models/full-tv-u240"),
    ("rkl_rstm_wu", "rkl_rstm_wu_u80", 80, "runs/qwen-full-rkl-arm1c-20261210/exported_models/p0b-warmup-u80"),
    ("rkl_rstm_wu", "rkl_rstm_wu_u160", 160, "runs/qwen-full-rkl-arm1c-20261210/exported_models/p0b-warmup-u160"),
    ("rkl_rstm_wu", "rkl_rstm_wu_u240", 240, "runs/qwen-full-rkl-arm1c-20261210/exported_models/p0b-warmup-u240"),
    ("topd_eta0p1", "topd_eta0p1_u80", 80, "runs/eval-math5-n32-20261210/exported_models/topd-eta0p1-u80"),
    ("topd_eta0p1", "topd_eta0p1_u160", 160, "runs/eval-math5-n32-20261210/exported_models/topd-eta0p1-u160"),
    ("fkl_rstm_wu", "fkl_rstm_wu_u80", 80, "runs/eval-math5-n32-20261210/exported_models/fkl-rstm-wu-u80"),
    ("fkl_rstm_wu", "fkl_rstm_wu_u160", 160, "runs/eval-math5-n32-20261210/exported_models/fkl-rstm-wu-u160"),
    (
        "fkl_to_rkl_sw80",
        "fkl_to_rkl_sw80_u160",
        160,
        "runs/eval-math5-n32-20261210/exported_models/fkl-to-rkl-sw80-u160",
    ),
]


def _resolve_model_dir(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = paths.REPO_ROOT / p
    return p.resolve()


def _load_prompt_map() -> dict[str, list[int]]:
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    return {str(q["id"]): list(q["prompt_ids"]) for q in qs}


def _load_trajectories(
    responses_path: Path,
    prompt_map: dict[str, list[int]],
    *,
    limit: int,
    max_resp_tokens: int,
    finish_filter: str | None = None,
    tail_window: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with responses_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if finish_filter is not None and rec.get("finish_reason") != finish_filter:
                continue
            sid = str(rec.get("source_id", rec.get("id", "")))
            if sid not in prompt_map:
                continue
            p_ids = prompt_map[sid]
            r_ids = list(rec.get("response_ids", []))[:max_resp_tokens]
            if len(r_ids) < 16:
                continue
            start_off = max(0, len(r_ids) - tail_window) if tail_window is not None else 0
            rows.append({"source_id": sid, "prompt_ids": p_ids, "response_ids": r_ids, "eval_start": start_off})
            if len(rows) >= limit:
                break
    return rows


@torch.no_grad()
def _forward_response_log_probs(
    model: AutoModelForCausalLM,
    prompt_ids: list[int],
    response_ids: list[int],
    eval_start: int,
    device: torch.device,
) -> torch.Tensor:
    """Return BF16 CPU tensor of shape [T_eval, V] for log p(· | prefix)."""
    full_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
    out = model(input_ids=full_ids, use_cache=False)
    p_len = len(prompt_ids)
    r_len = len(response_ids)
    # Position p_len - 1 + t predicts response_ids[t]
    logits = out.logits[0, p_len - 1 + eval_start : p_len - 1 + r_len, :]
    log_probs = F.log_softmax(logits.float(), dim=-1).to(torch.bfloat16).cpu()
    del full_ids, out, logits
    return log_probs


@torch.no_grad()
def _compute_token_stats(
    log_p_cpu: torch.Tensor,
    log_q_cpu: torch.Tensor,
    device: torch.device,
    chunk_tokens: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute exact G0-G4 geometry and full-vocab divergences in chunks on GPU."""
    n_tok = log_p_cpu.shape[0]
    g_code = torch.empty(n_tok, dtype=torch.int64)
    rkl_arr = torch.empty(n_tok, dtype=torch.float32)
    fkl_arr = torch.empty(n_tok, dtype=torch.float32)
    tv_arr = torch.empty(n_tok, dtype=torch.float32)
    h_p_arr = torch.empty(n_tok, dtype=torch.float32)
    top1_p_arr = torch.empty(n_tok, dtype=torch.float32)
    tail_mass_arr = torch.empty(n_tok, dtype=torch.float32)

    for s in range(0, n_tok, chunk_tokens):
        e = min(n_tok, s + chunk_tokens)
        lp = log_p_cpu[s:e].to(device=device, dtype=torch.float32)
        lq = log_q_cpu[s:e].to(device=device, dtype=torch.float32)
        p = lp.exp()
        q = lq.exp()
        diff_lp_lq = lp - lq

        rkl = (p * diff_lp_lq).sum(dim=-1).clamp_min(0.0)
        fkl = (q * (-diff_lp_lq)).sum(dim=-1).clamp_min(0.0)
        tv = 0.5 * (p - q).abs().sum(dim=-1)
        h_p = -(p * lp).sum(dim=-1).clamp_min(0.0)

        top1_p, argmax_p = p.max(dim=-1)
        q_max, argmax_q = q.max(dim=-1)
        p_at_qmax = p.gather(-1, argmax_q.unsqueeze(-1)).squeeze(-1)
        top16_p = p.topk(16, dim=-1).values.sum(dim=-1)
        tail_mass = (1.0 - top16_p).clamp(0.0, 1.0)

        max_kl = torch.maximum(rkl, fkl)
        g = torch.full((e - s,), 3, dtype=torch.int64, device=device)  # default G3_multimodal_fork
        g4_mask = (q_max < 0.85) & (rkl >= 0.5) & (fkl < 0.5)
        g[g4_mask] = 4
        sharp_q = q_max >= 0.85
        g1_mask = sharp_q & ((argmax_p != argmax_q) | (p_at_qmax < 0.2))
        g2_mask = sharp_q & (argmax_p == argmax_q) & (p_at_qmax >= 0.2)
        g[g1_mask] = 1
        g[g2_mask] = 2
        g[max_kl < 0.1] = 0  # G0_aligned overrides when max(RKL, FKL) < 0.1

        g_code[s:e] = g.cpu()
        rkl_arr[s:e] = rkl.cpu()
        fkl_arr[s:e] = fkl.cpu()
        tv_arr[s:e] = tv.cpu()
        h_p_arr[s:e] = h_p.cpu()
        top1_p_arr[s:e] = top1_p.cpu()
        tail_mass_arr[s:e] = tail_mass.cpu()
        del lp, lq, p, q, diff_lp_lq

    return {
        "g": g_code,
        "rkl": rkl_arr,
        "fkl": fkl_arr,
        "tv": tv_arr,
        "h_p": h_p_arr,
        "top1_p": top1_p_arr,
        "tail_mass": tail_mass_arr,
    }


def _summarize_stats(stats: dict[str, torch.Tensor], u0_g: torch.Tensor | None = None) -> dict[str, Any]:
    g = stats["g"]
    n_tok = int(g.numel())
    summary: dict[str, Any] = {
        "tokens": n_tok,
        "mean_rkl": float(stats["rkl"].mean()),
        "mean_fkl": float(stats["fkl"].mean()),
        "mean_tv": float(stats["tv"].mean()),
        "mean_h_p": float(stats["h_p"].mean()),
        "mean_top1_p": float(stats["top1_p"].mean()),
        "mean_tail150k_mass": float(stats["tail_mass"].mean()),
        "buckets": {},
    }
    for idx, name in enumerate(G_NAMES):
        mask = g == idx
        cnt = int(mask.sum())
        if cnt == 0:
            summary["buckets"][name] = {"frac_pct": 0.0, "count": 0, "rkl": 0.0, "fkl": 0.0, "tv": 0.0, "h_p": 0.0}
        else:
            summary["buckets"][name] = {
                "frac_pct": 100.0 * cnt / n_tok,
                "count": cnt,
                "rkl": float(stats["rkl"][mask].mean()),
                "fkl": float(stats["fkl"][mask].mean()),
                "tv": float(stats["tv"][mask].mean()),
                "h_p": float(stats["h_p"][mask].mean()),
                "rkl_contrib": float(stats["rkl"][mask].sum() / n_tok),
                "fkl_contrib": float(stats["fkl"][mask].sum() / n_tok),
            }
    if u0_g is not None:
        trans = [[0 for _ in range(5)] for _ in range(5)]
        for i in range(5):
            m_i = u0_g == i
            for j in range(5):
                trans[i][j] = int((m_i & (g == j)).sum())
        summary["transition_from_u0"] = trans
    return summary


def _score_teacher_cache(
    teacher_path: Path,
    trajs: list[dict[str, Any]],
    device: torch.device,
) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(teacher_path, torch_dtype=torch.bfloat16, local_files_only=True).to(
        device
    )
    model.eval()
    cache = [
        _forward_response_log_probs(model, t["prompt_ids"], t["response_ids"], t["eval_start"], device) for t in trajs
    ]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def _score_student_against_teacher(
    model_path: Path,
    trajs: list[dict[str, Any]],
    teacher_cache: list[torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True).to(
        device
    )
    model.eval()
    all_chunks: list[dict[str, torch.Tensor]] = []
    for t, lq in zip(trajs, teacher_cache, strict=True):
        lp = _forward_response_log_probs(model, t["prompt_ids"], t["response_ids"], t["eval_start"], device)
        all_chunks.append(_compute_token_stats(lp, lq, device))
        del lp
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {k: torch.cat([c[k] for c in all_chunks], dim=0) for k in all_chunks[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-trajs", type=int, default=48)
    parser.add_argument("--max-resp-tokens", type=int, default=1024)
    parser.add_argument("--rep-trajs", type=int, default=24)
    parser.add_argument("--out-name", default="g1_g4_loss_evolution")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_path = Path(available_model("Qwen3-4B-Instruct-2507"))
    prompt_map = _load_prompt_map()

    out_dir = paths.analysis_dir(args.out_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe A: Shared math trajectories longitudinal G0-G4 evolution
    shared_src = paths.REPO_ROOT / "runs/eval-math5-n32-20261210/baseline-u80/results/responses.jsonl"
    shared_trajs = _load_trajectories(
        shared_src, prompt_map, limit=args.max_trajs, max_resp_tokens=args.max_resp_tokens
    )
    print(f"[Probe A] Scoring teacher once on {len(shared_trajs)} shared trajectories...", flush=True)
    teacher_a = _score_teacher_cache(teacher_path, shared_trajs, device)

    probe_a_results: list[dict[str, Any]] = []
    u0_g: torch.Tensor | None = None
    for family, arm_name, step, raw_path in CHECKPOINT_SPECS:
        m_dir = _resolve_model_dir(raw_path)
        if not m_dir.is_dir():
            print(f"[Probe A] Skipping missing checkpoint: {arm_name} ({m_dir})", flush=True)
            continue
        print(f"[Probe A] Scoring {arm_name} @ u{step}...", flush=True)
        stats = _score_student_against_teacher(m_dir, shared_trajs, teacher_a, device)
        if arm_name == "u0_base":
            u0_g = stats["g"]
        summary = _summarize_stats(stats, u0_g=None if arm_name == "u0_base" else u0_g)
        summary.update({"family": family, "arm": arm_name, "step": step, "model_dir": str(m_dir)})
        probe_a_results.append(summary)

    del teacher_a
    gc.collect()

    # Probe B: Repetition precursor (last 64 tokens before onset) vs clean stop trajectories
    rep_specs = [
        (
            "topq_rescue_u160_rep",
            "runs/eval-math5-n32-20261210/exported_models/topq-rescue-u160",
            "runs/eval-math5-n32-20261210/topq-rescue-u160/results/responses.jsonl",
            "repetition",
        ),
        (
            "full_fkl_u160_rep",
            "runs/qwen-forward-kl-full-160u-evaluations-20261203/checkpoints/qwen4bi-forward-kl-full-u160/model",
            "runs/eval-math5-n32-20261210/full-fkl-u160/results/responses.jsonl",
            "repetition",
        ),
        (
            "full_tv_u160_clean",
            "runs/eval-math5-n32-20261210/exported_models/full-tv-u160",
            "runs/eval-math5-n32-20261210/full-tv-u160/results/responses.jsonl",
            "stop",
        ),
        (
            "rkl_rstm_wu_u160_clean",
            "runs/qwen-full-rkl-arm1c-20261210/exported_models/p0b-warmup-u160",
            "runs/eval-math5-n32-20261210/p0b-warmup-u160/results/responses.jsonl",
            "stop",
        ),
    ]
    probe_b_results: list[dict[str, Any]] = []
    for label, raw_model, raw_resp, finish_filter in rep_specs:
        m_dir = _resolve_model_dir(raw_model)
        resp_p = paths.REPO_ROOT / raw_resp
        if not m_dir.is_dir() or not resp_p.is_file():
            continue
        trajs = _load_trajectories(
            resp_p,
            prompt_map,
            limit=args.rep_trajs,
            max_resp_tokens=2048,
            finish_filter=finish_filter,
            tail_window=64,
        )
        if not trajs:
            continue
        print(f"[Probe B] Scoring {label} ({len(trajs)} trajectories, tail_window=64)...", flush=True)
        t_cache = _score_teacher_cache(teacher_path, trajs, device)
        stats = _score_student_against_teacher(m_dir, trajs, t_cache, device)
        summary = _summarize_stats(stats)
        summary.update({"label": label, "finish_filter": finish_filter, "trajectories": len(trajs)})
        probe_b_results.append(summary)
        del t_cache
        gc.collect()

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "probe_a_shared_trajectories": len(shared_trajs),
        "probe_a_max_resp_tokens": args.max_resp_tokens,
        "probe_a": probe_a_results,
        "probe_b": probe_b_results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "name": args.out_name,
                "created_at": payload["created_at"],
                "arms": [r["arm"] for r in probe_a_results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved G0-G4 longitudinal probe results to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
