# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantitative rollout manifold projection probe comparing S0, S, and T onto student eval manifold."""

from __future__ import annotations

import argparse
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.coherence_plateau.coherence_and_sharpness_probe import (
    _backbone_params,
    _resolve,
)

RKL_U160_DIR = "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-rkl-full-b256-r16-u160/model"


def _load_paired_s0_s(n_questions: int, max_resp_tokens: int) -> dict[str, list[dict[str, Any]]]:
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    pmap = {str(q["id"]): list(q["prompt_ids"]) for q in qs}

    def read_by_sid(rel: str) -> dict[str, list[list[int]]]:
        by_sid: dict[str, list[list[int]]] = {}
        with (paths.REPO_ROOT / rel).open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                sid = str(rec.get("source_id", ""))
                rids = rec.get("response_ids") or []
                if sid in pmap and len(rids) >= 16:
                    by_sid.setdefault(sid, []).append(list(rids[:max_resp_tokens]))
        return by_sid

    s0_map = read_by_sid("runs/eval-math5-n32-20261210/u0-qwen3-1.7b/results/responses.jsonl")
    s_map = read_by_sid("runs/eval-math5-n32-20261210/baseline-u160/results/responses.jsonl")

    s0_rows, s_tr_rows, s_ev_rows, pids_for_t = [], [], [], []
    for q in qs:
        sid = str(q["id"])
        if sid in s0_map and sid in s_map and len(s_map[sid]) >= 2:
            pids = pmap[sid]
            s0_rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + s0_map[sid][0]})
            s_tr_rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + s_map[sid][0]})
            s_ev_rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + s_map[sid][1]})
            pids_for_t.append((sid, pids))
            if len(s0_rows) >= n_questions:
                break
    return {"S0": s0_rows, "S_train": s_tr_rows, "S_eval": s_ev_rows, "prompts": pids_for_t}  # type: ignore[dict-item]


def _generate_t_and_cache_logq(
    banks: dict[str, Any],
    max_resp_tokens: int,
    device: str,
) -> dict[str, list[torch.Tensor]]:
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    tok = AutoTokenizer.from_pretrained(t_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    t_model = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    t_model.to(device).eval()

    prompts: list[tuple[str, list[int]]] = banks.pop("prompts")
    max_p = max(len(p) for _, p in prompts)
    pad_id = tok.pad_token_id
    inp = torch.tensor([[pad_id] * (max_p - len(p)) + p for _, p in prompts], dtype=torch.long, device=device)
    attn = torch.tensor([[0] * (max_p - len(p)) + [1] * len(p) for _, p in prompts], dtype=torch.long, device=device)

    torch.manual_seed(42)
    with torch.inference_mode():
        gen_out = t_model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_resp_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            pad_token_id=pad_id,
        )
    t_rows: list[dict[str, Any]] = []
    for i, (sid, pids) in enumerate(prompts):
        rids = gen_out[i, max_p:].tolist()
        if tok.eos_token_id in rids:
            rids = rids[: rids.index(tok.eos_token_id) + 1]
        if len(rids) < 8:
            rids = gen_out[i, max_p : max_p + 16].tolist()
        t_rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + rids})
    banks["T"] = t_rows

    lq_cache: dict[str, list[torch.Tensor]] = {}
    with torch.inference_mode():
        for bname, rows in banks.items():
            lq_list = []
            for row in rows:
                ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
                logits = t_model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
                lq_list.append(F.log_softmax(logits.float(), dim=-1).to(torch.float16).cpu())
            lq_cache[bname] = lq_list

    del t_model
    gc.collect()
    torch.cuda.empty_cache()
    return lq_cache


def _bank_stats(
    model: torch.nn.Module,
    bb_params: list[torch.nn.Parameter],
    rows: list[dict[str, Any]],
    lq_list: list[torch.Tensor],
    device: str,
) -> tuple[dict[str, Any], torch.Tensor]:
    dim = sum(p.numel() for p in bb_params)
    sum_all = torch.zeros(dim, dtype=torch.float32, device="cpu")
    sum_sq = 0.0
    rkl_vals = []
    n = len(rows)
    for row, lq_cpu in zip(rows, lq_list, strict=True):
        model.zero_grad(set_to_none=True)
        ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
        log_p = F.log_softmax(logits.float(), dim=-1)
        log_q = lq_cpu.to(device=device, dtype=torch.float32)
        rkl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
        rkl_vals.append(float(rkl.item()))
        rkl.backward()
        g_cpu = torch.cat(
            [
                p.grad.detach().float().reshape(-1).cpu() if p.grad is not None else torch.zeros(p.numel())
                for p in bb_params
            ]
        )
        sum_all.add_(g_cpu)
        sum_sq += float(torch.dot(g_cpu, g_cpu).item())

    norm_sum_sq = float(torch.dot(sum_all, sum_all).item())
    d_q = (norm_sum_sq - sum_sq) / ((n - 1) * sum_sq) if sum_sq > 0 and n > 1 else 0.0
    b_noise = (1.0 - d_q) / max(d_q, 1e-9)
    sig2 = norm_sum_sq / (n * n)
    mean_g = sum_all / n
    stats = {
        "n_questions": n,
        "mean_rkl": round(sum(rkl_vals) / n, 6),
        "bb_D_Q": round(d_q, 6),
        "B_noise": round(b_noise, 2),
        "sig2": round(sig2, 4),
        "mean_grad_norm": round(math.sqrt(sum_sq / n), 4),
    }
    return stats, mean_g


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=32)
    parser.add_argument("--max-resp-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/rollout_manifold_projection/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    banks = _load_paired_s0_s(args.n_questions, args.max_resp_tokens)
    print(f"[manifold-probe] generating T rollouts & caching teacher logprobs (N={len(banks['S0'])})...")
    lq_cache = _generate_t_and_cache_logq(banks, args.max_resp_tokens, device)

    ckpts = [
        ("u0_base", available_model("Qwen3-1.7B")),
        ("rkl_u160", _resolve(RKL_U160_DIR)),
    ]
    out_ckpts: dict[str, Any] = {}
    for cname, mdir in ckpts:
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32, attn_implementation="sdpa")
        model.to(device).train()
        bb_params = _backbone_params(model)

        ev_stats, g_eval = _bank_stats(model, bb_params, banks["S_eval"], lq_cache["S_eval"], device)
        g_eval_norm = float(g_eval.norm().item())
        per_source: dict[str, Any] = {"S_eval": ev_stats}
        for sname in ("S0", "S_train", "T"):
            st, g_src = _bank_stats(model, bb_params, banks[sname], lq_cache[sname], device)
            cos_ev = float(torch.dot(g_eval, g_src).item() / max(g_eval_norm * float(g_src.norm().item()), 1e-12))
            proj_score = cos_ev * math.sqrt(max(st["bb_D_Q"], 0.0))
            st["cos_vs_S_eval"] = round(cos_ev, 4)
            st["manifold_proj_score"] = round(proj_score, 5)
            per_source[sname] = st
            print(
                f"[{cname}] {sname:8s} | D_Q={st['bb_D_Q']:+.5f} | cos(eval)={cos_ev:+.4f} | "
                f"proj_score={proj_score:+.5f} | RKL={st['mean_rkl']:.4f}"
            )
            del g_src
        out_ckpts[cname] = per_source
        del model, bb_params, g_eval
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_questions": args.n_questions,
        "max_resp_tokens": args.max_resp_tokens,
        "checkpoints": out_ckpts,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
