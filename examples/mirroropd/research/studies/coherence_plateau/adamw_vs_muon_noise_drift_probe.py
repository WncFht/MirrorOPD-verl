# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Controlled 5-arm single-factor probe: AdamW (beta1, lm_head eps) vs Muon (mu=0.95 vs 0.80)."""

from __future__ import annotations

import argparse
import gc
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.coherence_plateau.performative_ema_rollout_pilot import (
    _eval_banks_batched,
)
from examples.mirroropd.research.studies.coherence_plateau.subspace_collapse_and_symmetric_control import (
    _cache_lq,
    _load_matched_banks,
)


def _param_bucket(name: str) -> str:
    if "embed_tokens" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        idx = int(m.group(1))
        stage = "early" if idx <= 8 else ("mid" if idx <= 18 else "late")
        if "self_attn" in name:
            return f"{stage}_attn"
        if "mlp" in name:
            return f"{stage}_mlp"
    return "other"


def _compute_group_displacements(
    model: AutoModelForCausalLM,
    u0_cpu: dict[str, torch.Tensor],
) -> dict[str, float]:
    sq_by_bucket: dict[str, float] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        diff_sq = float((p.detach().float().cpu() - u0_cpu[name]).pow(2).sum().item())
        b = _param_bucket(name)
        sq_by_bucket[b] = sq_by_bucket.get(b, 0.0) + diff_sq

    bb_sq = sum(v for k, v in sq_by_bucket.items() if k not in {"embed", "lm_head"})
    tot_sq = sum(sq_by_bucket.values())
    out = {k: round(v**0.5, 5) for k, v in sorted(sq_by_bucket.items())}
    out["bb"] = round(bb_sq**0.5, 5)
    out["tot"] = round(tot_sq**0.5, 5)
    return out


def _build_optimizers(model: AutoModelForCausalLM, arm: str) -> list[torch.optim.Optimizer]:
    if arm == "adamw_b1_0p90_e1e8":
        return [torch.optim.AdamW(model.parameters(), lr=3e-6, betas=(0.90, 0.999), eps=1e-8, weight_decay=0.0)]
    if arm == "adamw_b1_0p64_e1e8":
        return [torch.optim.AdamW(model.parameters(), lr=3e-6, betas=(0.64, 0.999), eps=1e-8, weight_decay=0.0)]
    if arm == "adamw_b1_0p90_lmhead_e1e4":
        bb, head = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "embed" in name or "lm_head" in name:
                head.append(p)
            else:
                bb.append(p)
        return [
            torch.optim.AdamW(
                [{"params": bb, "eps": 1e-8}, {"params": head, "eps": 1e-4}],
                lr=3e-6,
                betas=(0.90, 0.999),
                weight_decay=0.0,
            )
        ]
    if arm in {"muon_m0p95", "muon_m0p80"}:
        mu = 0.95 if arm == "muon_m0p95" else 0.80
        muon_params, aux_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(p)
            else:
                aux_params.append(p)
        return [
            torch.optim.Muon(muon_params, lr=1e-4, momentum=mu, nesterov=True, weight_decay=0.0),
            torch.optim.AdamW(aux_params, lr=3e-6, betas=(0.90, 0.999), eps=1e-8, weight_decay=0.0),
        ]
    raise ValueError(f"Unknown arm: {arm}")


def _run_arm(
    arm: str,
    tr_rows: list[dict[str, Any]],
    tr_lq: list[torch.Tensor],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lqs: dict[str, list[torch.Tensor]],
    pad_id: int,
    device: str,
    n_steps: int = 48,
    bsz: int = 8,
) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    u0_cpu = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    opts = _build_optimizers(model, arm)

    n_tr = len(tr_rows)
    traj: list[dict[str, Any]] = []
    for step in range(1, n_steps + 1):
        model.train()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        start = ((step - 1) * bsz) % n_tr
        chunk_idx = [(start + j) % n_tr for j in range(bsz)]
        chunk = [tr_rows[i] for i in chunk_idx]
        max_len = max(len(r["full_ids"]) for r in chunk)
        inp = torch.tensor(
            [r["full_ids"] + [pad_id] * (max_len - len(r["full_ids"])) for r in chunk],
            dtype=torch.long,
            device=device,
        )
        attn = torch.tensor(
            [[1] * len(r["full_ids"]) + [0] * (max_len - len(r["full_ids"])) for r in chunk],
            dtype=torch.long,
            device=device,
        )
        logits = model(input_ids=inp, attention_mask=attn).logits
        losses = []
        for j, idx in enumerate(chunk_idx):
            p_len = tr_rows[idx]["prompt_len"]
            r_len = len(tr_rows[idx]["full_ids"]) - p_len
            log_p = F.log_softmax(logits[j, p_len - 1 : p_len - 1 + r_len, :].float(), dim=-1)
            log_q = tr_lq[idx].to(device=device, dtype=torch.float32)
            losses.append((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()

        if step in {16, 32, 48}:
            ev = _eval_banks_batched(model, eval_banks, eval_lqs, pad_id, device, bsz=bsz)
            dt = _compute_group_displacements(model, u0_cpu)
            traj.append({"step": step, "train_rkl": round(float(loss.item()), 5), "dt": dt, "eval": ev})
            print(
                f"[{arm:26s}] step={step:2d} bb={dt['bb']:.4f} head={dt.get('lm_head', 0):.4f} "
                f"S0_ev={ev['S0_eval']['rkl']:.4f}/{ev['S0_eval']['fkl']:.4f} "
                f"S_ev={ev['S_eval']['rkl']:.4f}/{ev['S_eval']['fkl']:.4f}",
                flush=True,
            )

    del model, opts, u0_cpu
    gc.collect()
    torch.cuda.empty_cache()
    return {"arm": arm, "trajectory": traj}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/adamw_vs_muon_noise_drift_probe/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    u0_dir = available_model("Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(u0_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    loaded = _load_matched_banks(48, 256)
    tr_rows = loaded["banks"]["S_rkl"]
    eval_banks = {"S0_eval": loaded["banks"]["S0"][:32], "S_eval": loaded["banks"]["S_rkl_eval"][:32]}
    tr_lq = _cache_lq(tr_rows, device)
    eval_lqs = {
        "S0_eval": _cache_lq(eval_banks["S0_eval"], device),
        "S_eval": _cache_lq(eval_banks["S_eval"], device),
    }

    arms = [
        "adamw_b1_0p90_e1e8",
        "adamw_b1_0p64_e1e8",
        "adamw_b1_0p90_lmhead_e1e4",
        "muon_m0p95",
        "muon_m0p80",
    ]
    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_steps": 48,
        "bsz": 8,
        "arms": {},
    }
    for arm in arms:
        results["arms"][arm] = _run_arm(arm, tr_rows, tr_lq, eval_banks, eval_lqs, tok.pad_token_id, device)
        out_path.write_text(json.dumps(results, indent=2))

    # Compute Muon 0.80 / 0.95 layerwise displacement ratio at step 48
    dt_95 = results["arms"]["muon_m0p95"]["trajectory"][-1]["dt"]
    dt_80 = results["arms"]["muon_m0p80"]["trajectory"][-1]["dt"]
    results["muon_0p80_to_0p95_dt_ratio_step48"] = {
        k: round(dt_80[k] / max(dt_95[k], 1e-8), 4) for k in dt_95 if k in dt_80
    }
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[done] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
