# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Taste-test micro-experiment for V-Optimal Ridge Leverage-Score Rollout Selection."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pr = float(np.corrcoef(x, y)[0, 1])
    rx, ry = _rankdata(x), _rankdata(y)
    sr = float(np.corrcoef(rx, ry)[0, 1])
    return round(pr, 4), round(sr, 4)


def _load_candidates_and_eval(
    n_train_q: int,
    k_per_q: int,
    n_eval_q: int,
    max_resp_tokens: int,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    pmap = {str(q["id"]): list(q["prompt_ids"]) for q in qs}
    res_dir = paths.REPO_ROOT / "runs/eval-math5-n32-20261210/baseline-u160/results"

    scores: dict[tuple[str, int], float] = {}
    with (res_dir / "scores.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            scores[(str(r["source_id"]), int(r["sample_index"]))] = float(r["score"])

    by_sid: dict[str, list[dict[str, Any]]] = {}
    with (res_dir / "responses.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            sid = str(r.get("source_id", ""))
            sidx = int(r.get("sample_index", -1))
            rids = r.get("response_ids") or []
            if sid not in pmap or len(rids) < 16 or (sid, sidx) not in scores:
                continue
            pids = pmap[sid]
            fr = str(r.get("finish_reason", "unknown"))
            by_sid.setdefault(sid, []).append(
                {
                    "source_id": sid,
                    "sample_index": sidx,
                    "prompt_len": len(pids),
                    "full_ids": pids + list(rids[:max_resp_tokens]),
                    "resp_len_full": int(r.get("response_tokens", len(rids))),
                    "is_rep": 1.0 if fr == "repetition" else 0.0,
                    "is_cap": 1.0 if fr == "length" else 0.0,
                    "correct": scores[(sid, sidx)],
                }
            )

    train_groups: list[list[dict[str, Any]]] = []
    eval_rows: list[dict[str, Any]] = []
    for q in qs:
        sid = str(q["id"])
        cands = by_sid.get(sid, [])
        if len(train_groups) < n_train_q and len(cands) >= k_per_q:
            train_groups.append(cands[:k_per_q])
        elif len(train_groups) >= n_train_q and len(cands) >= 1:
            eval_rows.append(cands[0])
            if len(eval_rows) >= n_eval_q:
                break
    return train_groups, eval_rows


def _cache_teacher_and_u0_feats(
    all_rows: list[dict[str, Any]],
    device: str,
) -> tuple[list[torch.Tensor], torch.Tensor, list[float], list[float]]:
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    t_model = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    t_model.to(device).eval()
    t_lq: list[torch.Tensor] = []
    with torch.inference_mode():
        for row in all_rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = t_model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            t_lq.append(F.log_softmax(logits.float(), dim=-1).to(torch.float16).cpu())
    del t_model
    gc.collect()
    torch.cuda.empty_cache()

    u0_dir = available_model("Qwen3-1.7B")
    s_model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    s_model.to(device).eval()
    feats: list[torch.Tensor] = []
    rkl0: list[float] = []
    fkl0: list[float] = []
    with torch.inference_mode():
        for row, lq_cpu in zip(all_rows, t_lq, strict=True):
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = s_model(input_ids=ids, output_hidden_states=True)
            p0 = row["prompt_len"] - 1
            h_mean = out.hidden_states[-1][0, p0:-1, :].float().mean(dim=0).cpu()
            feats.append(h_mean)
            log_p = F.log_softmax(out.logits[0, p0:-1, :].float(), dim=-1)
            log_q = lq_cpu.to(device=device, dtype=torch.float32)
            rkl0.append(float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()))
            fkl0.append(float((log_q.exp() * (log_q - log_p)).sum(dim=-1).mean().item()))
    del s_model
    gc.collect()
    torch.cuda.empty_cache()
    return t_lq, torch.stack(feats, dim=0), rkl0, fkl0


def _run_16_steps(
    arm_name: str,
    selected_idx: list[int],
    cand_rows: list[dict[str, Any]],
    cand_lq: list[torch.Tensor],
    eval_rows: list[dict[str, Any]],
    eval_lq: list[torch.Tensor],
    device: str,
    lr: float = 3e-6,
    batch_size: int = 8,
    n_steps: int = 16,
) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n and "lm_head" not in n]
    u0_bb = [p.detach().float().cpu().clone() for p in bb_params]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    n_tr = len(selected_idx)
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        start = ((step - 1) * batch_size) % n_tr
        batch = [selected_idx[(start + j) % n_tr] for j in range(batch_size)]
        for idx in batch:
            row = cand_rows[idx]
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            log_p = F.log_softmax(logits.float(), dim=-1)
            log_q = cand_lq[idx].to(device=device, dtype=torch.float32)
            rkl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean() / batch_size
            rkl.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    rkls, fkls = [], []
    with torch.inference_mode():
        for row, lq_cpu in zip(eval_rows, eval_lq, strict=True):
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            log_p = F.log_softmax(logits.float(), dim=-1)
            log_q = lq_cpu.to(device=device, dtype=torch.float32)
            rkls.append(float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()))
            fkls.append(float((log_q.exp() * (log_q - log_p)).sum(dim=-1).mean().item()))

    dt_bb = (
        sum(float((p.detach().float().cpu() - p0).pow(2).sum().item()) for p, p0 in zip(bb_params, u0_bb, strict=True))
        ** 0.5
    )
    sel_corr = float(np.mean([cand_rows[i]["correct"] for i in selected_idx]))
    sel_len = float(np.mean([cand_rows[i]["resp_len_full"] for i in selected_idx]))
    sel_rep = float(np.mean([cand_rows[i]["is_rep"] for i in selected_idx]))

    del model, opt, u0_bb
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "arm": arm_name,
        "heldout_rkl": round(sum(rkls) / len(rkls), 6),
        "heldout_fkl": round(sum(fkls) / len(fkls), 6),
        "dt_bb": round(dt_bb, 4),
        "sel_correct_rate": round(sel_corr, 4),
        "sel_mean_len": round(sel_len, 1),
        "sel_rep_rate": round(sel_rep, 4),
    }
    print(
        f"[arm] {arm_name:22s} | rkl={res['heldout_rkl']:.5f} fkl={res['heldout_fkl']:.5f} | "
        f"dt={res['dt_bb']:.3f} | sel_acc={sel_corr:.2f} sel_len={sel_len:6.0f} sel_rep={sel_rep:.2f}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train-q", type=int, default=64)
    parser.add_argument("--k-per-q", type=int, default=4)
    parser.add_argument("--n-eval-q", type=int, default=32)
    parser.add_argument("--max-resp-tokens", type=int, default=192)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/leverage_rollout_taste_test/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_groups, eval_rows = _load_candidates_and_eval(
        args.n_train_q, args.k_per_q, args.n_eval_q, args.max_resp_tokens
    )
    cand_rows = [r for grp in train_groups for r in grp]
    all_rows = cand_rows + eval_rows
    print(f"[taste-test] caching teacher logprobs & u0 feats ({len(cand_rows)} cands + {len(eval_rows)} eval)...")
    all_lq, all_feats, all_rkl0, all_fkl0 = _cache_teacher_and_u0_feats(all_rows, device)

    n_c = len(cand_rows)
    cand_lq, eval_lq = all_lq[:n_c], all_lq[n_c:]
    phi_c = all_feats[:n_c]  # [256, 2048]
    phi_e = all_feats[n_c:]  # [32, 2048]
    rkl0_c = all_rkl0[:n_c]
    fkl0_c = all_fkl0[:n_c]

    # Ridge leverage scores
    g_tr = (phi_c.T @ phi_c) / n_c
    g_ev = (phi_e.T @ phi_e) / len(eval_rows)
    gamma = 0.05 * float(torch.trace(g_tr).item()) / g_tr.shape[0]
    inv_g = torch.linalg.inv(g_tr + gamma * torch.eye(g_tr.shape[0]))
    mid = inv_g @ g_ev @ inv_g

    raw_lev = (phi_c @ inv_g * phi_c).sum(dim=-1).numpy()
    vopt_lev = np.sqrt(np.maximum((phi_c @ mid * phi_c).sum(dim=-1).numpy(), 0.0))

    corrs = {
        "raw_lev_vs": {
            "correct": _corr(raw_lev, np.array([r["correct"] for r in cand_rows])),
            "resp_len": _corr(raw_lev, np.array([r["resp_len_full"] for r in cand_rows])),
            "is_rep": _corr(raw_lev, np.array([r["is_rep"] for r in cand_rows])),
            "is_cap": _corr(raw_lev, np.array([r["is_cap"] for r in cand_rows])),
            "rkl_u0": _corr(raw_lev, np.array(rkl0_c)),
            "fkl_u0": _corr(raw_lev, np.array(fkl0_c)),
        },
        "vopt_lev_vs": {
            "correct": _corr(vopt_lev, np.array([r["correct"] for r in cand_rows])),
            "resp_len": _corr(vopt_lev, np.array([r["resp_len_full"] for r in cand_rows])),
            "is_rep": _corr(vopt_lev, np.array([r["is_rep"] for r in cand_rows])),
            "is_cap": _corr(vopt_lev, np.array([r["is_cap"] for r in cand_rows])),
            "rkl_u0": _corr(vopt_lev, np.array(rkl0_c)),
            "fkl_u0": _corr(vopt_lev, np.array(fkl0_c)),
        },
    }
    print("[taste-audit] correlations (Pearson, Spearman):")
    for k, v in corrs.items():
        print(f"  {k}: {v}")

    k = args.k_per_q
    rng = np.random.default_rng(42)
    sel = {
        "random_S": [q * k + int(rng.integers(0, k)) for q in range(len(train_groups))],
        "raw_leverage_high": [q * k + int(np.argmax(raw_lev[q * k : (q + 1) * k])) for q in range(len(train_groups))],
        "vopt_leverage_high": [q * k + int(np.argmax(vopt_lev[q * k : (q + 1) * k])) for q in range(len(train_groups))],
        "vopt_leverage_low": [q * k + int(np.argmin(vopt_lev[q * k : (q + 1) * k])) for q in range(len(train_groups))],
        "min_rkl_intersection": [q * k + int(np.argmin(rkl0_c[q * k : (q + 1) * k])) for q in range(len(train_groups))],
        "max_rkl_hard": [q * k + int(np.argmax(rkl0_c[q * k : (q + 1) * k])) for q in range(len(train_groups))],
        "correct_oracle": [
            q * k + next((j for j, r in enumerate(train_groups[q]) if r["correct"] > 0.5), int(rng.integers(0, k)))
            for q in range(len(train_groups))
        ],
    }

    arm_results = [
        _run_16_steps(name, idxs, cand_rows, cand_lq, eval_rows, eval_lq, device) for name, idxs in sel.items()
    ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_q": len(train_groups),
        "k_per_q": k,
        "n_eval_q": len(eval_rows),
        "correlations_pearson_spearman": corrs,
        "arms": arm_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
