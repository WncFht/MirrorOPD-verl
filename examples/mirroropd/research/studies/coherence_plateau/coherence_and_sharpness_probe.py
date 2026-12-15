# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Backbone cross-question coherence (D_Q, B_noise) & Hessian sharpness (lambda_max) probe."""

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
from transformers import AutoModelForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model

RKL_DIR = "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
FKL_160_DIR = "runs/qwen-forward-kl-full-160u-evaluations-20261203/checkpoints"
EXP_DIR = "runs/eval-math5-n32-20261210/exported_models"
ARM1C_DIR = "runs/qwen-full-rkl-arm1c-20261210/exported_models"

CHECKPOINT_SPECS: list[tuple[str, str, int, str]] = [
    ("u0", "u0_base", 0, str(available_model("Qwen3-1.7B"))),
    ("rkl", "rkl_u80", 80, f"{RKL_DIR}/qwen4bi-rkl-full-b256-r16-u080/model"),
    ("rkl", "rkl_u160", 160, f"{RKL_DIR}/qwen4bi-rkl-full-b256-r16-u160/model"),
    ("fkl", "fkl_u80", 80, f"{FKL_160_DIR}/qwen4bi-forward-kl-full-u080/model"),
    ("fkl", "fkl_u160", 160, f"{FKL_160_DIR}/qwen4bi-forward-kl-full-u160/model"),
    ("fkl", "fkl_u240", 240, f"{RKL_DIR}/qwen4bi-fkl-full-b256-r16-u240/model"),
    ("eopd", "eopd_u80", 80, f"{EXP_DIR}/eopd-u80"),
    ("eopd", "eopd_u144", 144, f"{EXP_DIR}/eopd-u144"),
    ("eopd", "eopd_u240", 240, f"{EXP_DIR}/eopd-u240"),
    ("topq_rescue", "topq_rescue_u80", 80, f"{EXP_DIR}/topq-rescue-u80"),
    ("topq_rescue", "topq_rescue_u160", 160, f"{EXP_DIR}/topq-rescue-u160"),
    ("topq_rescue", "topq_rescue_u240", 240, f"{EXP_DIR}/topq-rescue-u240"),
    ("full_tv", "full_tv_u80", 80, f"{EXP_DIR}/full-tv-u80"),
    ("full_tv", "full_tv_u160", 160, f"{EXP_DIR}/full-tv-u160"),
    ("full_tv", "full_tv_u240", 240, f"{EXP_DIR}/full-tv-u240"),
    ("fkl_rstm_wu", "fkl_rstm_wu_u80", 80, f"{EXP_DIR}/fkl-rstm-wu-u80"),
    ("fkl_rstm_wu", "fkl_rstm_wu_u160", 160, f"{EXP_DIR}/fkl-rstm-wu-u160"),
    ("fkl_to_rkl_sw80", "fkl_to_rkl_sw80_u160", 160, f"{EXP_DIR}/fkl-to-rkl-sw80-u160"),
    ("rkl_rstm_noWU", "rkl_rstm_noWU_u160", 160, f"{ARM1C_DIR}/p0a-local-bc-u160"),
    ("rkl_rstm_wu", "rkl_rstm_wu_u160", 160, f"{ARM1C_DIR}/p0b-warmup-u160"),
    ("rkl_rstm_wu", "rkl_rstm_wu_u240", 240, f"{ARM1C_DIR}/p0b-warmup-u240"),
    ("topd_eta0p1", "topd_eta0p1_u80", 80, f"{EXP_DIR}/topd-eta0p1-u80"),
    ("topd_eta0p1", "topd_eta0p1_u160", 160, f"{EXP_DIR}/topd-eta0p1-u160"),
    ("rkl_s0_4k", "rkl_s0_4k_u80", 80, f"{EXP_DIR}/rkl-s0-4k-u80"),
    ("rkl_s0_4k", "rkl_s0_4k_u160", 160, f"{EXP_DIR}/rkl-s0-4k-u160"),
]


def _resolve(raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (paths.REPO_ROOT / p).resolve()


def _load_trajectories(limit: int, max_resp_tokens: int) -> list[dict[str, Any]]:
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    pmap = {str(q["id"]): list(q["prompt_ids"]) for q in qs}
    resp_path = paths.REPO_ROOT / "runs/eval-math5-n32-20261210/u0-qwen3-1.7b/results/responses.jsonl"
    rows: list[dict[str, Any]] = []
    with resp_path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            sid = str(rec.get("source_id", ""))
            pids = pmap.get(sid)
            rids = rec.get("response_ids") or []
            if pids is None or len(rids) < 16:
                continue
            r_use = list(rids[:max_resp_tokens])
            rows.append({"source_id": sid, "prompt_len": len(pids), "full_ids": pids + r_use, "resp_len": len(r_use)})
            if len(rows) >= limit:
                break
    return rows


def _cache_teacher_logprobs(teacher_dir: Path, rows: list[dict[str, Any]], device: str) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(teacher_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()
    cached: list[torch.Tensor] = []
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            log_q = F.log_softmax(logits.float(), dim=-1).to(torch.float16).cpu()
            cached.append(log_q)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return cached


def _backbone_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n and "lm_head" not in n]


def _batch_rkl_grad(
    model: torch.nn.Module,
    bb_params: list[torch.nn.Parameter],
    rows: list[dict[str, Any]],
    teacher_log_q: list[torch.Tensor],
    device: str,
) -> torch.Tensor:
    model.zero_grad(set_to_none=True)
    n = len(rows)
    for row, lq_cpu in zip(rows, teacher_log_q, strict=True):
        ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp()
        log_q = lq_cpu.to(device=device, dtype=torch.float32)
        rkl = (p * (log_p - log_q)).sum(dim=-1).mean() / n
        rkl.backward()
    grads = [
        p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device)
        for p in bb_params
    ]
    flat = torch.cat(grads)
    model.zero_grad(set_to_none=True)
    return flat


def _hessian_lambda_max(
    model: torch.nn.Module,
    bb_params: list[torch.nn.Parameter],
    rows_sub: list[dict[str, Any]],
    lq_sub: list[torch.Tensor],
    device: str,
    power_iters: int,
    delta: float = 0.05,
) -> float:
    dim = sum(p.numel() for p in bb_params)
    gen = torch.Generator(device=device).manual_seed(42)
    v = torch.randn(dim, device=device, dtype=torch.float32, generator=gen)
    v /= v.norm()
    theta0 = [p.data.clone() for p in bb_params]
    eig = 0.0
    for _ in range(power_iters):
        offset = 0
        for p, p0 in zip(bb_params, theta0, strict=True):
            n = p.numel()
            p.data.copy_(p0 + delta * v[offset : offset + n].view_as(p))
            offset += n
        gp = _batch_rkl_grad(model, bb_params, rows_sub, lq_sub, device)

        offset = 0
        for p, p0 in zip(bb_params, theta0, strict=True):
            n = p.numel()
            p.data.copy_(p0 - delta * v[offset : offset + n].view_as(p))
            offset += n
        gm = _batch_rkl_grad(model, bb_params, rows_sub, lq_sub, device)

        hv = (gp - gm) / (2.0 * delta)
        eig = float(torch.dot(v, hv).item())
        hn = float(hv.norm().item())
        if hn > 1e-12:
            v = hv / hn
    for p, p0 in zip(bb_params, theta0, strict=True):
        p.data.copy_(p0)
    return eig


def evaluate_checkpoint(
    model_dir: Path,
    rows: list[dict[str, Any]],
    teacher_log_q: list[torch.Tensor],
    device: str,
    power_iters: int,
) -> dict[str, Any]:
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.to(device).train()
    bb_params = _backbone_params(model)
    dim = sum(p.numel() for p in bb_params)

    sum_all = torch.zeros(dim, dtype=torch.float32, device="cpu")
    sum_half0 = torch.zeros(dim, dtype=torch.float32, device="cpu")
    sum_sq = 0.0
    rkl_vals: list[float] = []
    fkl_vals: list[float] = []
    n = len(rows)

    for i, (row, lq_cpu) in enumerate(zip(rows, teacher_log_q, strict=True)):
        model.zero_grad(set_to_none=True)
        ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp()
        log_q = lq_cpu.to(device=device, dtype=torch.float32)
        rkl = (p * (log_p - log_q)).sum(dim=-1).mean()
        with torch.no_grad():
            fkl = (log_q.exp() * (log_q - log_p)).sum(dim=-1).mean()
            rkl_vals.append(float(rkl.item()))
            fkl_vals.append(float(fkl.item()))
        rkl.backward()

        g_cpu = torch.cat(
            [
                p.grad.detach().float().reshape(-1).cpu() if p.grad is not None else torch.zeros(p.numel())
                for p in bb_params
            ]
        )
        sum_all.add_(g_cpu)
        if i < n // 2:
            sum_half0.add_(g_cpu)
        sum_sq += float(torch.dot(g_cpu, g_cpu).item())

    sum_half1 = sum_all - sum_half0
    norm_sum_sq = float(torch.dot(sum_all, sum_all).item())
    d_q = (norm_sum_sq - sum_sq) / ((n - 1) * sum_sq) if sum_sq > 0 and n > 1 else 0.0
    b_noise = (1.0 - d_q) / max(d_q, 1e-9)
    sig2 = norm_sum_sq / (n * n)
    mean_gnorm = math.sqrt(sum_sq / n)
    cos_half = float(
        torch.dot(sum_half0, sum_half1).item()
        / (max(float(sum_half0.norm().item()) * float(sum_half1.norm().item()), 1e-12))
    )
    del sum_all, sum_half0, sum_half1

    lam_max = _hessian_lambda_max(model, bb_params, rows[:16], teacher_log_q[:16], device, power_iters=power_iters)

    del model, bb_params
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n_questions": n,
        "bb_dim": dim,
        "mean_rkl": round(sum(rkl_vals) / n, 6),
        "mean_fkl": round(sum(fkl_vals) / n, 6),
        "bb_D_Q": round(d_q, 6),
        "B_noise": round(b_noise, 2),
        "cos_32v32": round(cos_half, 4),
        "sig2": round(sig2, 4),
        "mean_grad_norm": round(mean_gnorm, 4),
        "hessian_lambda_max": round(lam_max, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-questions", type=int, default=64)
    parser.add_argument("--max-resp-tokens", type=int, default=256)
    parser.add_argument("--power-iters", type=int, default=12)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (
        paths.store_root() / "analyses/coherence_and_sharpness_probe" / f"results_shard{args.shard_idx}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = _load_trajectories(args.n_questions, args.max_resp_tokens)
    teacher_dir = available_model("Qwen3-4B-Instruct-2507")
    print(f"[coherence-sharpness] caching teacher logprobs for {len(rows)} trajectories...")
    teacher_log_q = _cache_teacher_logprobs(teacher_dir, rows, device)

    shard_specs = [spec for i, spec in enumerate(CHECKPOINT_SPECS) if i % args.num_shards == args.shard_idx]
    results: list[dict[str, Any]] = []
    for arm, label, step, raw_dir in shard_specs:
        mdir = _resolve(raw_dir)
        if not mdir.exists():
            print(f"[skip] missing {label}: {mdir}")
            continue
        metrics = evaluate_checkpoint(mdir, rows, teacher_log_q, device, args.power_iters)
        entry = {"arm": arm, "label": label, "step": step, **metrics}
        results.append(entry)
        print(
            f"[done] {label:22s} | D_Q={metrics['bb_D_Q']:+.5f} | B_noise={metrics['B_noise']:7.1f} | "
            f"32v32={metrics['cos_32v32']:+.3f} | lam_max={metrics['hessian_lambda_max']:7.2f}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_questions": len(rows),
        "max_resp_tokens": args.max_resp_tokens,
        "power_iters": args.power_iters,
        "checkpoints": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
