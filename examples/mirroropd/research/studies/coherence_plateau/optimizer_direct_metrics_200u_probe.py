# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""192-step (12 outer x 16 reuse) direct physical-metric optimizer diagnosis probe."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.coherence_plateau.adamw_vs_muon_noise_drift_probe import (
    _build_optimizers,
    _compute_group_displacements,
    _param_bucket,
)
from examples.mirroropd.research.studies.coherence_plateau.performative_ema_rollout_pilot import (
    _eval_banks_batched,
)
from examples.mirroropd.research.studies.coherence_plateau.subspace_collapse_and_symmetric_control import (
    _cache_lq,
    _load_matched_banks,
)


def _cosine(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    dot = sum(float((x * y).sum().item()) for x, y in zip(a, b, strict=True))
    na = sum(float((x * x).sum().item()) for x in a) ** 0.5
    nb = sum(float((y * y).sum().item()) for y in b) ** 0.5
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def _vocab_drift_metrics(
    model: AutoModelForCausalLM,
    u0_emb: torch.Tensor,
    seen_mask: torch.Tensor,
) -> dict[str, float]:
    emb_p = next(p for n, p in model.named_parameters() if "embed_tokens" in n)
    diff = emb_p.detach().float().cpu() - u0_emb
    row_sq = diff.pow(2).sum(dim=-1)
    seen_sq = float(row_sq[seen_mask].sum().item())
    unseen_sq = float(row_sq[~seen_mask].sum().item())
    n_seen = int(seen_mask.sum().item())
    n_unseen = int((~seen_mask).sum().item())
    tot_sq = seen_sq + unseen_sq
    rms_seen = (seen_sq / max(n_seen, 1)) ** 0.5
    rms_unseen = (unseen_sq / max(n_unseen, 1)) ** 0.5
    return {
        "dt_emb_seen": round(seen_sq**0.5, 5),
        "dt_emb_unseen": round(unseen_sq**0.5, 5),
        "unseen_energy_share": round(unseen_sq / max(tot_sq, 1e-12), 5),
        "unseen_to_seen_rms_ratio": round(rms_unseen / max(rms_seen, 1e-12), 5),
    }


def _backbone_momentum_cos(
    bb_params: list[torch.nn.Parameter],
    opts: list[torch.optim.Optimizer],
) -> float:
    m_list: list[torch.Tensor] = []
    g_list: list[torch.Tensor] = []
    state_map: dict[torch.nn.Parameter, dict[str, Any]] = {}
    for opt in opts:
        for p, st in opt.state.items():
            state_map[p] = st
    for p in bb_params:
        if p.grad is None:
            continue
        st = state_map.get(p, {})
        buf = st.get("exp_avg", st.get("momentum_buffer"))
        if buf is None:
            continue
        m_list.append(buf.detach().float())
        g_list.append(p.grad.detach().float())
    if not m_list:
        return 0.0
    return _cosine(m_list, g_list)


def _run_arm(
    arm: str,
    tr_rows: list[dict[str, Any]],
    tr_lq: list[torch.Tensor],
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lqs: dict[str, list[torch.Tensor]],
    seen_mask: torch.Tensor,
    pad_id: int,
    device: str,
    reuse_per_outer: int = 16,
    bsz: int = 8,
) -> dict[str, Any]:
    u0_dir = available_model("Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)

    u0_cpu = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    u0_emb = next(v for n, v in u0_cpu.items() if "embed_tokens" in n)
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n and "lm_head" not in n]
    late_attn_params = [p for n, p in model.named_parameters() if p.requires_grad and _param_bucket(n) == "late_attn"]
    early_mlp_params = [p for n, p in model.named_parameters() if p.requires_grad and _param_bucket(n) == "early_mlp"]

    base_arm = "adamw_b1_0p90_e1e8" if arm == "adamw_rstm_e1e8" else arm
    opts = _build_optimizers(model, base_arm)
    n_outers = len(tr_rows) // bsz
    total_steps = n_outers * reuse_per_outer

    prev_la: list[torch.Tensor] | None = None
    prev_em: list[torch.Tensor] | None = None
    la_autocorr: list[float] = []
    em_autocorr: list[float] = []
    outer_cos_list: list[float] = []
    traj: list[dict[str, Any]] = []
    pending_outer_cos = False

    for step in range(1, total_steps + 1):
        outer_idx = (step - 1) // reuse_per_outer
        chunk_idx = list(range(outer_idx * bsz, (outer_idx + 1) * bsz))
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

        model.train()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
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

        if pending_outer_cos:
            outer_cos_list.append(_backbone_momentum_cos(bb_params, opts))
            pending_outer_cos = False

        if step >= 65:
            before_la = [p.detach().float().clone() for p in late_attn_params]
            before_em = [p.detach().float().clone() for p in early_mlp_params]

        for opt in opts:
            opt.step()

        if step >= 65:
            cur_la = [p.detach().float() - b for p, b in zip(late_attn_params, before_la, strict=True)]
            cur_em = [p.detach().float() - b for p, b in zip(early_mlp_params, before_em, strict=True)]
            if prev_la is not None:
                la_autocorr.append(_cosine(cur_la, prev_la))
                em_autocorr.append(_cosine(cur_em, prev_em))
            prev_la = cur_la
            prev_em = cur_em

        if step % reuse_per_outer == 0 and step < total_steps:
            if arm == "adamw_rstm_e1e8":
                for opt in opts:
                    for st in opt.state.values():
                        if isinstance(st, dict) and "exp_avg" in st and torch.is_tensor(st["exp_avg"]):
                            st["exp_avg"].zero_()
            pending_outer_cos = True

        if step in {64, 128, total_steps}:
            ev = _eval_banks_batched(model, eval_banks, eval_lqs, pad_id, device, bsz=bsz)
            dt = _compute_group_displacements(model, u0_cpu)
            vdrift = _vocab_drift_metrics(model, u0_emb, seen_mask)
            traj.append(
                {"step": step, "train_rkl": round(float(loss.item()), 5), "dt": dt, "vocab_drift": vdrift, "eval": ev}
            )
            print(
                f"[{arm:24s}] step={step:3d} bb={dt['bb']:.4f} "
                f"unseen_share={vdrift['unseen_energy_share']:.4f} rms_ratio={vdrift['unseen_to_seen_rms_ratio']:.4f}",
                flush=True,
            )

    summary = {
        "late_attn_step_autocorr": round(sum(la_autocorr) / max(len(la_autocorr), 1), 5),
        "early_mlp_step_autocorr": round(sum(em_autocorr) / max(len(em_autocorr), 1), 5),
        "outer_boundary_mom_cos_mean": round(sum(outer_cos_list) / max(len(outer_cos_list), 1), 5),
        "outer_boundary_mom_cos_neg_frac": round(
            sum(1 for c in outer_cos_list if c < 0) / max(len(outer_cos_list), 1), 4
        ),
        "outer_boundary_mom_cos_values": [round(c, 5) for c in outer_cos_list],
    }
    del model, opts, u0_cpu, u0_emb, prev_la, prev_em
    gc.collect()
    torch.cuda.empty_cache()
    return {"arm": arm, "summary": summary, "trajectory": traj}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/optimizer_direct_metrics_200u_probe/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    u0_dir = available_model("Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(u0_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    vocab_size = int(AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16).config.vocab_size)

    loaded = _load_matched_banks(128, 256)
    all_s_rkl = loaded["banks"]["S_rkl"]
    all_s0 = loaded["banks"]["S0"]
    all_s_eval = loaded["banks"]["S_rkl_eval"]
    n_train_outers = min(12, (len(all_s_rkl) - 32) // 8)
    n_tr = n_train_outers * 8
    tr_rows = all_s_rkl[:n_tr]
    eval_banks = {"S0_eval": all_s0[n_tr : n_tr + 32], "S_eval": all_s_eval[n_tr : n_tr + 32]}

    seen_mask = torch.zeros(vocab_size, dtype=torch.bool)
    for r in tr_rows:
        resp_ids = r["full_ids"][r["prompt_len"] :]
        seen_mask[torch.tensor(resp_ids, dtype=torch.long)] = True

    tr_lq = _cache_lq(tr_rows, device)
    eval_lqs = {
        "S0_eval": _cache_lq(eval_banks["S0_eval"], device),
        "S_eval": _cache_lq(eval_banks["S_eval"], device),
    }

    arms = [
        "adamw_b1_0p90_e1e8",
        "adamw_b1_0p64_e1e8",
        "adamw_rstm_e1e8",
        "adamw_b1_0p90_lmhead_e1e4",
        "muon_m0p95",
        "muon_m0p80",
    ]
    if out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_train_outers": n_train_outers,
            "reuse_per_outer": 16,
            "total_steps": n_train_outers * 16,
            "seen_vocab_count": int(seen_mask.sum().item()),
            "vocab_size": vocab_size,
            "arms": {},
        }
    for arm in arms:
        if arm in results["arms"]:
            continue
        results["arms"][arm] = _run_arm(arm, tr_rows, tr_lq, eval_banks, eval_lqs, seen_mask, tok.pad_token_id, device)
        out_path.write_text(json.dumps(results, indent=2))

    dt95 = results["arms"]["muon_m0p95"]["trajectory"][-1]["dt"]
    dt80 = results["arms"]["muon_m0p80"]["trajectory"][-1]["dt"]
    dt_a90 = results["arms"]["adamw_b1_0p90_e1e8"]["trajectory"][-1]["dt"]
    dt_a64 = results["arms"]["adamw_b1_0p64_e1e8"]["trajectory"][-1]["dt"]
    results["ratios_at_final_step"] = {
        "muon_0p80_to_0p95": {k: round(dt80[k] / max(dt95[k], 1e-8), 4) for k in dt95 if k in dt80},
        "adamw_0p64_to_0p90": {k: round(dt_a64[k] / max(dt_a90[k], 1e-8), 4) for k in dt_a90 if k in dt_a64},
    }
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[done] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
