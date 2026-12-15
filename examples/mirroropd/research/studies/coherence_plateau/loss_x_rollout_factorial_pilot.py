# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""3x3 factorial pilot: (RKL, FKL, TV) x (S0, S, T) evaluated on S0_eval, S_eval, and T_eval."""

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
from examples.mirroropd.research.studies.coherence_plateau.subspace_collapse_and_symmetric_control import (
    _cache_lq,
    _generate_teacher,
    _load_matched_banks,
)


def _compute_loss(log_p: torch.Tensor, log_q: torch.Tensor, loss_kind: str) -> torch.Tensor:
    p = log_p.exp()
    if loss_kind == "rkl":
        return (p * (log_p - log_q)).sum(dim=-1).mean()
    if loss_kind == "fkl":
        q = log_q.exp()
        return (q * (log_q - log_p)).sum(dim=-1).mean()
    if loss_kind == "tv":
        q = log_q.exp()
        return 0.5 * (p - q).abs().sum(dim=-1).mean()
    raise ValueError(f"Unknown loss_kind: {loss_kind}")


def _run_factorial_arm(
    loss_kind: str,
    rollout_kind: str,
    tr_rows: list[dict[str, Any]],
    tr_lq: list[torch.Tensor],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lqs: dict[str, list[torch.Tensor]],
    device: str,
    lr: float = 3e-6,
    n_steps: int = 24,
    batch_size: int = 8,
) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n and "lm_head" not in n]
    u0_bb = [p.detach().float().cpu().clone() for p in bb_params]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    n_tr = len(tr_rows)
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        start = ((step - 1) * batch_size) % n_tr
        for j in range(batch_size):
            idx = (start + j) % n_tr
            row = tr_rows[idx]
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
            log_p = F.log_softmax(logits.float(), dim=-1)
            log_q = tr_lq[idx].to(device=device, dtype=torch.float32)
            loss = _compute_loss(log_p, log_q, loss_kind) / batch_size
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_res: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for bname, rows in eval_banks.items():
            rkls, fkls = [], []
            for row, lq_cpu in zip(rows, eval_lqs[bname], strict=True):
                ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
                logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
                log_p = F.log_softmax(logits.float(), dim=-1)
                log_q = lq_cpu.to(device=device, dtype=torch.float32)
                rkls.append(float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()))
                fkls.append(float((log_q.exp() * (log_q - log_p)).sum(dim=-1).mean().item()))
            eval_res[bname] = {
                "rkl": round(sum(rkls) / len(rkls), 5),
                "fkl": round(sum(fkls) / len(fkls), 5),
            }

    dt_bb = (
        sum(float((p.detach().float().cpu() - p0).pow(2).sum().item()) for p, p0 in zip(bb_params, u0_bb, strict=True))
        ** 0.5
    )
    del model, opt, u0_bb
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[{loss_kind.upper():3s} x {rollout_kind:2s}] dt={dt_bb:.3f} | "
        f"S0_ev(rkl={eval_res['S0_eval']['rkl']:.4f},fkl={eval_res['S0_eval']['fkl']:.4f}) | "
        f"S_ev(rkl={eval_res['S_eval']['rkl']:.4f},fkl={eval_res['S_eval']['fkl']:.4f}) | "
        f"T_ev(rkl={eval_res['T_eval']['rkl']:.4f},fkl={eval_res['T_eval']['fkl']:.4f})"
    )
    return {"loss": loss_kind, "rollout": rollout_kind, "dt_bb": round(dt_bb, 4), "eval": eval_res}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=48)
    parser.add_argument("--n-eval", type=int, default=32)
    parser.add_argument("--max-resp-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/loss_x_rollout_factorial_pilot/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loaded = _load_matched_banks(args.n_train + args.n_eval, args.max_resp_tokens)
    banks = loaded["banks"]
    print(f"[factorial] generating T rollouts (N={len(loaded['prompts'])})...")
    t_all = _generate_teacher(loaded["prompts"], args.max_resp_tokens, device)

    tr_banks = {
        "S0": banks["S0"][: args.n_train],
        "S": banks["S_rkl"][: args.n_train],
        "T": t_all[: args.n_train],
    }
    eval_banks = {
        "S0_eval": banks["S0"][args.n_train :],
        "S_eval": banks["S_rkl_eval"][args.n_train :],
        "T_eval": t_all[args.n_train :],
    }

    print("[factorial] caching teacher logprobs...")
    tr_lqs = {k: _cache_lq(v, device) for k, v in tr_banks.items()}
    eval_lqs = {k: _cache_lq(v, device) for k, v in eval_banks.items()}

    results = []
    for loss_kind in ("rkl", "fkl", "tv"):
        for rollout_kind in ("S0", "S", "T"):
            results.append(
                _run_factorial_arm(
                    loss_kind,
                    rollout_kind,
                    tr_banks[rollout_kind],
                    tr_lqs[rollout_kind],
                    eval_banks,
                    eval_lqs,
                    device,
                )
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": args.n_train,
        "n_eval": args.n_eval,
        "max_resp_tokens": args.max_resp_tokens,
        "arms": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
