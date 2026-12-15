# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""32-step micro-experiment testing whether CKA hidden-state alignment + LR unlocks representation rotation."""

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
from examples.mirroropd.research.studies.coherence_plateau.coherence_and_sharpness_probe import _load_trajectories

STUDENT_ALIGN_LAYERS = (14, 20, 27)
TEACHER_ALIGN_LAYERS = (18, 27, 35)
EVAL_STUDENT_LAYERS = (0, 7, 14, 20, 27)
EVAL_TEACHER_LAYERS = (0, 9, 18, 27, 35)


def differentiable_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    cross = xc.T @ yc
    num = (cross * cross).sum()
    xx = xc.T @ xc
    yy = yc.T @ yc
    den = torch.clamp((xx * xx).sum().sqrt() * (yy * yy).sum().sqrt(), min=1e-12)
    return num / den


def _cache_teacher_and_u0(
    rows: list[dict[str, Any]],
    device: str,
) -> tuple[list[torch.Tensor], dict[int, list[torch.Tensor]], dict[int, list[torch.Tensor]]]:
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    t_model = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    t_model.to(device).eval()
    t_logq: list[torch.Tensor] = []
    t_feats: dict[int, list[torch.Tensor]] = {ly: [] for ly in EVAL_TEACHER_LAYERS}
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = t_model(input_ids=ids, output_hidden_states=True)
            p0 = row["prompt_len"] - 1
            logits = out.logits[0, p0:-1, :]
            t_logq.append(F.log_softmax(logits.float(), dim=-1).to(torch.float16).cpu())
            for ly in EVAL_TEACHER_LAYERS:
                t_feats[ly].append(out.hidden_states[ly + 1][0, p0:-1, :].to(torch.float16).cpu())
    del t_model
    gc.collect()
    torch.cuda.empty_cache()

    u0_dir = available_model("Qwen3-1.7B")
    s_model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    s_model.to(device).eval()
    u0_feats: dict[int, list[torch.Tensor]] = {ly: [] for ly in EVAL_STUDENT_LAYERS}
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = s_model(input_ids=ids, output_hidden_states=True)
            p0 = row["prompt_len"] - 1
            for ly in EVAL_STUDENT_LAYERS:
                u0_feats[ly].append(out.hidden_states[ly + 1][0, p0:-1, :].to(torch.float16).cpu())
    del s_model
    gc.collect()
    torch.cuda.empty_cache()
    return t_logq, t_feats, u0_feats


def _eval_heldout(
    model: torch.nn.Module,
    u0_bb: list[torch.Tensor],
    bb_params: list[torch.nn.Parameter],
    val_rows: list[dict[str, Any]],
    val_lq: list[torch.Tensor],
    val_t_feats: dict[int, list[torch.Tensor]],
    val_u0_feats: dict[int, list[torch.Tensor]],
    device: str,
) -> dict[str, Any]:
    model.eval()
    rkl_list, fkl_list = [], []
    s_feats: dict[int, list[torch.Tensor]] = {ly: [] for ly in EVAL_STUDENT_LAYERS}
    with torch.inference_mode():
        for row, lq_cpu in zip(val_rows, val_lq, strict=True):
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = model(input_ids=ids, output_hidden_states=True)
            p0 = row["prompt_len"] - 1
            logits = out.logits[0, p0:-1, :]
            log_p = F.log_softmax(logits.float(), dim=-1)
            log_q = lq_cpu.to(device=device, dtype=torch.float32)
            rkl_list.append(float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()))
            fkl_list.append(float((log_q.exp() * (log_q - log_p)).sum(dim=-1).mean().item()))
            for ly in EVAL_STUDENT_LAYERS:
                s_feats[ly].append(out.hidden_states[ly + 1][0, p0:-1, :].float().cpu())

    cka_u0: dict[str, float] = {}
    for ly in EVAL_STUDENT_LAYERS:
        x = torch.cat(s_feats[ly], dim=0)
        y = torch.cat(val_u0_feats[ly], dim=0).float()
        cka_u0[f"L{ly:02d}"] = round(float(differentiable_cka(x, y).item()), 6)

    cka_t: dict[str, float] = {}
    for s_ly, t_ly in zip(EVAL_STUDENT_LAYERS, EVAL_TEACHER_LAYERS, strict=True):
        x = torch.cat(s_feats[s_ly], dim=0)
        y = torch.cat(val_t_feats[t_ly], dim=0).float()
        cka_t[f"L{s_ly:02d}_T{t_ly:02d}"] = round(float(differentiable_cka(x, y).item()), 6)

    bb_sq = sum(
        float((p.detach().float().cpu() - p0).pow(2).sum().item()) for p, p0 in zip(bb_params, u0_bb, strict=True)
    )
    return {
        "heldout_rkl": round(sum(rkl_list) / len(rkl_list), 6),
        "heldout_fkl": round(sum(fkl_list) / len(fkl_list), 6),
        "dt_bb": round(bb_sq**0.5, 4),
        "mean_cka_u0": round(sum(cka_u0.values()) / len(cka_u0), 6),
        "mean_cka_teacher": round(sum(cka_t.values()) / len(cka_t), 6),
        "cka_vs_u0": cka_u0,
        "cka_vs_teacher": cka_t,
    }


def run_arm(
    arm_name: str,
    lr: float,
    cka_weight: float,
    n_steps: int,
    batch_size: int,
    train_rows: list[dict[str, Any]],
    train_lq: list[torch.Tensor],
    train_t_feats: dict[int, list[torch.Tensor]],
    val_rows: list[dict[str, Any]],
    val_lq: list[torch.Tensor],
    val_t_feats: dict[int, list[torch.Tensor]],
    val_u0_feats: dict[int, list[torch.Tensor]],
    device: str,
) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n and "lm_head" not in n]
    u0_bb = [p.detach().float().cpu().clone() for p in bb_params]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    eval_steps = {0, 8, 16, 32}
    history: list[dict[str, Any]] = []
    if 0 in eval_steps:
        m0 = _eval_heldout(model, u0_bb, bb_params, val_rows, val_lq, val_t_feats, val_u0_feats, device)
        history.append({"step": 0, **m0})
        print(
            f"[{arm_name}] step= 0 | rkl={m0['heldout_rkl']:.4f} fkl={m0['heldout_fkl']:.4f} | "
            f"cka_T={m0['mean_cka_teacher']:.5f}"
        )

    n_tr = len(train_rows)
    for step in range(1, n_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        start = ((step - 1) * batch_size) % n_tr
        idxs = [(start + j) % n_tr for j in range(batch_size)]

        # Collect hidden states across batch for stable CKA Gram matrices
        batch_s_feats: dict[int, list[torch.Tensor]] = {ly: [] for ly in STUDENT_ALIGN_LAYERS}
        rkl_sum = 0.0
        for idx in idxs:
            row = train_rows[idx]
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = model(input_ids=ids, output_hidden_states=(cka_weight > 0))
            p0 = row["prompt_len"] - 1
            logits = out.logits[0, p0:-1, :]
            log_p = F.log_softmax(logits.float(), dim=-1)
            log_q = train_lq[idx].to(device=device, dtype=torch.float32)
            rkl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean() / batch_size
            rkl_sum += float(rkl.item())
            if cka_weight > 0:
                # Backward RKL immediately to free logit graph, keeping hidden-state graph?
                # Simpler: accumulate hidden states for small batch=8 (seq=192 -> tiny memory!)
                for ly in STUDENT_ALIGN_LAYERS:
                    batch_s_feats[ly].append(out.hidden_states[ly + 1][0, p0:-1, :].float())
                rkl.backward(retain_graph=True)
            else:
                rkl.backward()

        if cka_weight > 0:
            cka_loss = torch.tensor(0.0, device=device)
            for s_ly, t_ly in zip(STUDENT_ALIGN_LAYERS, TEACHER_ALIGN_LAYERS, strict=True):
                x = torch.cat(batch_s_feats[s_ly], dim=0)
                y = torch.cat([train_t_feats[t_ly][idx] for idx in idxs], dim=0).to(device=device, dtype=torch.float32)
                cka_loss = cka_loss + (1.0 - differentiable_cka(x, y)) / len(STUDENT_ALIGN_LAYERS)
            (cka_weight * cka_loss).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in eval_steps:
            ms = _eval_heldout(model, u0_bb, bb_params, val_rows, val_lq, val_t_feats, val_u0_feats, device)
            history.append({"step": step, **ms})
            print(
                f"[{arm_name}] step={step:2d} | dt_bb={ms['dt_bb']:.3f} | rkl={ms['heldout_rkl']:.4f} "
                f"fkl={ms['heldout_fkl']:.4f} | cka_u0={ms['mean_cka_u0']:.5f} | cka_T={ms['mean_cka_teacher']:.5f} "
                f"(L27_T35={ms['cka_vs_teacher']['L27_T35']:.5f})"
            )

    del model, opt, u0_bb
    gc.collect()
    torch.cuda.empty_cache()
    return {"arm": arm_name, "lr": lr, "cka_weight": cka_weight, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=48)
    parser.add_argument("--n-val", type=int, default=32)
    parser.add_argument("--max-resp-tokens", type=int, default=192)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/cka_unlock_pilot/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = _load_trajectories(args.n_train + args.n_val, args.max_resp_tokens)
    train_rows, val_rows = rows[: args.n_train], rows[args.n_train :]
    print(f"[cka-pilot] caching teacher & u0 features (train={len(train_rows)}, val={len(val_rows)})...")
    t_lq, t_feats, u0_feats = _cache_teacher_and_u0(rows, device)

    train_lq = t_lq[: args.n_train]
    val_lq = t_lq[args.n_train :]
    train_t_feats = {ly: t_feats[ly][: args.n_train] for ly in EVAL_TEACHER_LAYERS}
    val_t_feats = {ly: t_feats[ly][args.n_train :] for ly in EVAL_TEACHER_LAYERS}
    val_u0_feats = {ly: u0_feats[ly][args.n_train :] for ly in EVAL_STUDENT_LAYERS}

    arms = [
        ("rkl_lr1e6", 1e-6, 0.0),
        ("rkl_cka_lr1e6", 1e-6, 0.5),
        ("rkl_lr3e6", 3e-6, 0.0),
        ("rkl_cka_lr3e6", 3e-6, 0.5),
    ]
    results = [
        run_arm(
            name,
            lr,
            w,
            args.n_steps,
            args.batch_size,
            train_rows,
            train_lq,
            train_t_feats,
            val_rows,
            val_lq,
            val_t_feats,
            val_u0_feats,
            device,
        )
        for name, lr, w in arms
    ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "max_resp_tokens": args.max_resp_tokens,
        "arms": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
