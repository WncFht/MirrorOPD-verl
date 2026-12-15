# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct test of subspace collapse (r_eff, Capture_k) and symmetric training-history control."""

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

FKL_U160_MODEL = "runs/qwen-forward-kl-full-160u-evaluations-20261203/checkpoints/qwen4bi-forward-kl-full-u160/model"
S0_4K_U160_MODEL = "runs/eval-math5-n32-20261210/exported_models/rkl-s0-4k-u160"

RESP_PATHS = {
    "S0": "runs/eval-math5-n32-20261210/u0-qwen3-1.7b/results/responses.jsonl",
    "S_rkl": "runs/eval-math5-n32-20261210/baseline-u160/results/responses.jsonl",
    "S_fkl": "runs/eval-math5-n32-20261210/full-fkl-u160/results/responses.jsonl",
    "S_tv": "runs/eval-math5-n32-20261210/full-tv-u160/results/responses.jsonl",
}


def _load_matched_banks(n_q: int, max_resp_tokens: int) -> dict[str, Any]:
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    pmap = {str(q["id"]): list(q["prompt_ids"]) for q in qs}

    maps: dict[str, dict[str, list[list[int]]]] = {}
    for name, rel in RESP_PATHS.items():
        by_sid: dict[str, list[list[int]]] = {}
        with (paths.REPO_ROOT / rel).open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                sid = str(r.get("source_id", ""))
                rids = r.get("response_ids") or []
                if sid in pmap and len(rids) >= 16:
                    by_sid.setdefault(sid, []).append(list(rids[:max_resp_tokens]))
        maps[name] = by_sid

    banks: dict[str, list[dict[str, Any]]] = {
        "S0": [],
        "S_rkl": [],
        "S_fkl": [],
        "S_tv": [],
        "S_rkl_eval": [],
        "S_fkl_eval": [],
    }
    prompts: list[tuple[str, list[int]]] = []
    for q in qs:
        sid = str(q["id"])
        if all(sid in maps[k] and len(maps[k][sid]) >= 2 for k in RESP_PATHS):
            pids = pmap[sid]
            banks["S0"].append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S0"][sid][0]})
            banks["S_rkl"].append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S_rkl"][sid][0]})
            banks["S_fkl"].append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S_fkl"][sid][0]})
            banks["S_tv"].append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S_tv"][sid][0]})
            banks["S_rkl_eval"].append(
                {"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S_rkl"][sid][1]}
            )
            banks["S_fkl_eval"].append(
                {"source_id": sid, "prompt_len": len(pids), "full_ids": pids + maps["S_fkl"][sid][1]}
            )
            prompts.append((sid, pids))
            if len(prompts) >= n_q:
                break
    return {"banks": banks, "prompts": prompts}


def _generate_teacher(prompts: list[tuple[str, list[int]]], max_resp_tokens: int, device: str) -> list[dict[str, Any]]:
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    tok = AutoTokenizer.from_pretrained(t_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    t_model = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    t_model.to(device).eval()
    max_p = max(len(p) for _, p in prompts)
    pad_id = tok.pad_token_id
    t_rows: list[dict[str, Any]] = []
    torch.manual_seed(42)
    with torch.inference_mode():
        for i0 in range(0, len(prompts), 32):
            chunk = prompts[i0 : i0 + 32]
            inp = torch.tensor([[pad_id] * (max_p - len(p)) + p for _, p in chunk], dtype=torch.long, device=device)
            attn = torch.tensor(
                [[0] * (max_p - len(p)) + [1] * len(p) for _, p in chunk], dtype=torch.long, device=device
            )
            gen_out = t_model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_resp_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=pad_id,
            )
            for j, (sid, pids) in enumerate(chunk):
                rids = gen_out[j, max_p:].tolist()
                if tok.eos_token_id in rids:
                    rids = rids[: rids.index(tok.eos_token_id) + 1]
                if len(rids) < 8:
                    rids = gen_out[j, max_p : max_p + 16].tolist()
                t_rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + rids})
    del t_model
    gc.collect()
    torch.cuda.empty_cache()
    return t_rows


def _subspace_metrics(banks: dict[str, list[dict[str, Any]]], device: str) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()

    grams_tok: dict[str, torch.Tensor] = {}
    grams_seq: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for bname, rows in banks.items():
            tok_chunks, seq_chunks = [], []
            for row in rows:
                ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
                hs = model(input_ids=ids, output_hidden_states=True).hidden_states[-1][0, row["prompt_len"] - 1 : -1, :]
                hf = hs.float().cpu()
                tok_chunks.append(hf)
                seq_chunks.append(hf.mean(dim=0, keepdim=True))
            xt = torch.cat(tok_chunks, dim=0)
            xs = torch.cat(seq_chunks, dim=0)
            xt = xt - xt.mean(dim=0, keepdim=True)
            xs = xs - xs.mean(dim=0, keepdim=True)
            grams_tok[bname] = (xt.T @ xt) / xt.shape[0]
            grams_seq[bname] = (xs.T @ xs) / xs.shape[0]

    del model
    gc.collect()
    torch.cuda.empty_cache()

    def stats_for(grams: dict[str, torch.Tensor]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        eval_rkl = grams["S_rkl_eval"]
        eval_fkl = grams["S_fkl_eval"]
        tr_rkl = float(torch.trace(eval_rkl).item())
        tr_fkl = float(torch.trace(eval_fkl).item())
        for bname in ("S0", "S_rkl", "S_fkl", "S_tv", "T"):
            g = grams[bname]
            tr = float(torch.trace(g).item())
            tr2 = float((g * g).sum().item())
            r_eff = (tr * tr) / max(tr2, 1e-12)
            _, vecs = torch.linalg.eigh(g)
            u16 = vecs[:, -16:]
            u64 = vecs[:, -64:]
            cap_rkl_16 = float(torch.trace(u16.T @ eval_rkl @ u16).item()) / max(tr_rkl, 1e-12)
            cap_rkl_64 = float(torch.trace(u64.T @ eval_rkl @ u64).item()) / max(tr_rkl, 1e-12)
            cap_fkl_16 = float(torch.trace(u16.T @ eval_fkl @ u16).item()) / max(tr_fkl, 1e-12)
            cap_fkl_64 = float(torch.trace(u64.T @ eval_fkl @ u64).item()) / max(tr_fkl, 1e-12)
            out[bname] = {
                "r_eff": round(r_eff, 2),
                "cap_S_rkl_16": round(cap_rkl_16, 4),
                "cap_S_rkl_64": round(cap_rkl_64, 4),
                "cap_S_fkl_16": round(cap_fkl_16, 4),
                "cap_S_fkl_64": round(cap_fkl_64, 4),
            }
        return out

    return {"token_level": stats_for(grams_tok), "sequence_level": stats_for(grams_seq)}


def _cache_lq(rows: list[dict[str, Any]], device: str) -> list[torch.Tensor]:
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    t_model = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    t_model.to(device).eval()
    out = []
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = t_model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            out.append(F.log_softmax(logits.float(), dim=-1).to(torch.float16).cpu())
    del t_model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _grad_coherence_set(
    model: torch.nn.Module,
    bb_params: list[torch.nn.Parameter],
    rows: list[dict[str, Any]],
    lq_list: list[torch.Tensor],
    loss_kind: str,
    device: str,
) -> tuple[dict[str, Any], torch.Tensor]:
    dim = sum(p.numel() for p in bb_params)
    sum_all = torch.zeros(dim, dtype=torch.float32, device="cpu")
    sum_sq = 0.0
    losses = []
    n = len(rows)
    for row, lq_cpu in zip(rows, lq_list, strict=True):
        model.zero_grad(set_to_none=True)
        ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
        log_p = F.log_softmax(logits.float(), dim=-1)
        log_q = lq_cpu.to(device=device, dtype=torch.float32)
        if loss_kind == "fkl":
            loss = (log_q.exp() * (log_q - log_p)).sum(dim=-1).mean()
        else:
            loss = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
        losses.append(float(loss.item()))
        loss.backward()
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
    return {"mean_loss": round(sum(losses) / n, 5), "bb_D_Q": round(d_q, 6)}, sum_all / n


def _symmetric_control(banks: dict[str, list[dict[str, Any]]], device: str) -> dict[str, Any]:
    sub_names = ("S0", "S_rkl", "T", "S_rkl_eval")
    sub_banks = {
        k: [dict(r, full_ids=r["full_ids"][: r["prompt_len"] + 256]) for r in banks[k][:32]] for k in sub_names
    }
    lq_map = {k: _cache_lq(sub_banks[k], device) for k in sub_names}

    configs = [
        ("rkl_s0_4k_u160__rkl", _resolve(S0_4K_U160_MODEL), "rkl"),
        ("fkl_u160__fkl", _resolve(FKL_U160_MODEL), "fkl"),
        ("fkl_u160__rkl", _resolve(FKL_U160_MODEL), "rkl"),
    ]
    out: dict[str, Any] = {}
    for label, mdir, lkind in configs:
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32, attn_implementation="sdpa")
        model.to(device).train()
        bb_params = _backbone_params(model)
        ev_st, g_ev = _grad_coherence_set(
            model, bb_params, sub_banks["S_rkl_eval"], lq_map["S_rkl_eval"], lkind, device
        )
        g_ev_n = float(g_ev.norm().item())
        per_src = {"S_rkl_eval": ev_st}
        for sname in ("S0", "S_rkl", "T"):
            st, g_s = _grad_coherence_set(model, bb_params, sub_banks[sname], lq_map[sname], lkind, device)
            cos_ev = float(torch.dot(g_ev, g_s).item() / max(g_ev_n * float(g_s.norm().item()), 1e-12))
            st["cos_vs_S_eval"] = round(cos_ev, 4)
            st["proj_score"] = round(cos_ev * math.sqrt(max(st["bb_D_Q"], 0.0)), 5)
            per_src[sname] = st
            print(
                f"[{label}] {sname:6s} | D_Q={st['bb_D_Q']:+.5f} | cos(eval)={cos_ev:+.4f} | "
                f"proj={st['proj_score']:+.5f}"
            )
            del g_s
        out[label] = per_src
        del model, bb_params, g_ev
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=64)
    parser.add_argument("--max-resp-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/subspace_collapse_and_symmetric_control/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loaded = _load_matched_banks(args.n_questions, args.max_resp_tokens)
    banks = loaded["banks"]
    print(f"[subspace] generating T rollouts (N={len(loaded['prompts'])})...")
    banks["T"] = _generate_teacher(loaded["prompts"], args.max_resp_tokens, device)

    print("[subspace] Part A: computing r_eff and Capture_k...")
    part_a = _subspace_metrics(banks, device)
    print("[Part A token_level]", json.dumps(part_a["token_level"], indent=2))
    print("[Part A sequence_level]", json.dumps(part_a["sequence_level"], indent=2))

    print("[subspace] Part B: symmetric training-history control...")
    part_b = _symmetric_control(banks, device)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_questions_part_a": args.n_questions,
        "max_resp_tokens_part_a": args.max_resp_tokens,
        "part_a_subspace": part_a,
        "part_b_symmetric_control": part_b,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
