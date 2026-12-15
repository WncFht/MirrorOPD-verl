# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-outer (reuse 0->16) gradient coherence, generalization-alignment, and TIM probe.

Evaluates how repeated reuse of a fixed rollout batch affects:
  1. In-batch cross-question coherence D_in(k) and signal energy sig2(k),
  2. Heldout cross-question coherence D_out(k) and generalization alignment cos(g_in, g_out),
  3. AdamW v_t-preconditioned D_in(M_k), cos_M(g_in, g_out), and momentum alignment cos(m_k, g_out),
  4. Prefix weight diagnostics (mean weight, weighted effective depth, q_ESS, token ESS),
  5. Fixed heldout initial-bank and teacher-bank RKL trajectories.

Supports HF checkpoints as well as 8-rank FSDP model+optimizer checkpoints, and compares:
  - unweighted_keep_m, unweighted_reset_m,
  - gspo_tim_on, power25_tim_on, rational3_tim_on, rational3_tim_off.
"""

from __future__ import annotations

import argparse
import gc
import glob
import gzip
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as activation_ckpt
from transformers import AutoModelForCausalLM

BRANCHES = (
    "unweighted_keep_m",
    "unweighted_reset_m",
    "gspo_tim_on",
    "power25_tim_on",
    "rational3_tim_on",
    "rational3_tim_off",
)


def is_backbone_param(name: str) -> bool:
    return name.startswith("model.layers.")


def load_rollout_dir(rollout_dir: pathlib.Path, max_resp: int, limit: int | None = None) -> list[dict]:
    files = sorted(rollout_dir.glob("*.json.gz"))
    if limit is not None:
        files = files[:limit]
    items: list[dict] = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        p_ids = list(d["prompt_ids"])
        r_ids = list(d["response_ids"])[:max_resp]
        mask = list(d.get("response_mask", [1] * len(r_ids)))[: len(r_ids)]
        lps = d.get("response_logprobs")
        if lps is not None:
            lps = [float(x) for x in lps[: len(r_ids)]]
        if len(r_ids) < 2 or sum(mask) < 2:
            continue
        items.append(
            {
                "uid": d.get("uid", f.stem),
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "response_mask": mask,
                "vllm_logprobs": lps,
            }
        )
    return items


def load_panel(panel_path: pathlib.Path, source: str, max_resp: int, limit: int = 64) -> list[dict]:
    with gzip.open(panel_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    rows = raw.get(source, raw.get("items", raw)) if isinstance(raw, dict) else raw
    items: list[dict] = []
    for idx, row in enumerate(rows):
        if "bank" in row and row["bank"] != source:
            continue
        if source in row and isinstance(row[source], dict):
            sub = row[source]
            p_ids = list(row.get("prompt_ids", sub.get("prompt_ids", [])))
            r_ids = list(sub["response_ids"])[:max_resp]
        elif "prompt" in row and "response" in row:
            p_ids = list(row["prompt"])
            r_ids = list(row["response"])[:max_resp]
        else:
            p_ids = list(row["prompt_ids"])
            r_ids = list(row["response_ids"])[:max_resp]
        if len(r_ids) < 2:
            continue
        items.append(
            {
                "uid": str(row.get("id", row.get("q", row.get("uid", idx)))),
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "response_mask": [1] * len(r_ids),
            }
        )
        if len(items) >= limit:
            break
    return items


def load_fsdp_state_dict(actor_dir: pathlib.Path) -> dict[str, torch.Tensor]:
    rank_files = sorted(glob.glob(str(actor_dir / "model_world_size_*_rank_*.pt")))
    if not rank_files:
        raise FileNotFoundError(f"No FSDP model files in {actor_dir}")
    shards = [torch.load(f, map_location="cpu", weights_only=False) for f in rank_files]
    merged: dict[str, torch.Tensor] = {}
    for key in shards[0]:
        vals = [s[key] for s in shards]
        v0 = vals[0]
        if hasattr(v0, "to_local"):
            vals = [v.to_local() for v in vals]
        if len(vals) == 1:
            merged[key] = vals[0]
        else:
            merged[key] = torch.cat(vals, dim=0)
    return merged


def load_fsdp_adamw_state(
    actor_dir: pathlib.Path,
    named_params: list[tuple[str, torch.nn.Parameter]],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    rank_files = sorted(glob.glob(str(actor_dir / "optim_world_size_*_rank_*.pt")))
    if not rank_files:
        raise FileNotFoundError(f"No FSDP optim files in {actor_dir}")
    shards = [torch.load(f, map_location="cpu", weights_only=False) for f in rank_files]
    exp_avg: dict[str, torch.Tensor] = {}
    exp_avg_sq: dict[str, torch.Tensor] = {}
    global_step = 0
    param_names = [n for n, _ in named_params]
    for s in shards:
        st = s.get("state", {})
        if not st:
            continue
        first_k = next(iter(st))
        if isinstance(first_k, str):
            for name in param_names:
                if name in st:
                    entry = st[name]
                    m = entry["exp_avg"]
                    v = entry["exp_avg_sq"]
                    m = m.to_local() if hasattr(m, "to_local") else m
                    v = v.to_local() if hasattr(v, "to_local") else v
                    exp_avg.setdefault(name, []).append(m.float())
                    exp_avg_sq.setdefault(name, []).append(v.float())
                    step_val = entry.get("step", 0)
                    global_step = max(global_step, int(step_val.item() if torch.is_tensor(step_val) else step_val))
        else:
            for idx, name in enumerate(param_names):
                if idx in st:
                    entry = st[idx]
                    m = entry["exp_avg"]
                    v = entry["exp_avg_sq"]
                    m = m.to_local() if hasattr(m, "to_local") else m
                    v = v.to_local() if hasattr(v, "to_local") else v
                    exp_avg.setdefault(name, []).append(m.float())
                    exp_avg_sq.setdefault(name, []).append(v.float())
                    step_val = entry.get("step", 0)
                    global_step = max(global_step, int(step_val.item() if torch.is_tensor(step_val) else step_val))
    p_shapes = {n: p.shape for n, p in named_params}
    out_m: dict[str, torch.Tensor] = {}
    out_v: dict[str, torch.Tensor] = {}
    for name in param_names:
        if name in exp_avg:
            out_m[name] = torch.cat(exp_avg[name], dim=0).reshape(p_shapes[name])
            out_v[name] = torch.cat(exp_avg_sq[name], dim=0).reshape(p_shapes[name])
    return out_m, out_v, global_step


@torch.no_grad()
def cache_teacher_hiddens(
    teacher_path: str,
    datasets: dict[str, list[dict]],
    device: torch.device,
    batch_size: int = 8,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    teacher.eval()
    t_head = teacher.lm_head.weight.detach().to(device=device, dtype=torch.bfloat16).clone()
    cached: dict[str, list[torch.Tensor]] = {}
    for key, items in datasets.items():
        # Length-sort into micro-batches for high GPU utilization (minimal padding)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]) + len(items[i]["response_ids"]))
        h_list: list[torch.Tensor | None] = [None] * len(items)
        i = 0
        while i < len(order):
            seq_len0 = len(items[order[i]]["prompt_ids"]) + len(items[order[i]]["response_ids"])
            bs = 1 if seq_len0 > 6144 else (4 if seq_len0 > 3072 else batch_size)
            batch_idx = order[i : i + bs]
            i += len(batch_idx)
            seqs = [items[j]["prompt_ids"] + items[j]["response_ids"] for j in batch_idx]
            max_l = max(len(s) for s in seqs)
            inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            attn = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[bi, : len(s)] = 1
            out = teacher.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
            for bi, j in enumerate(batch_idx):
                p_len = len(items[j]["prompt_ids"])
                r_len = len(items[j]["response_ids"])
                h_list[j] = out[bi, p_len - 1 : p_len + r_len - 1].detach().to("cpu", dtype=torch.bfloat16)
        cached[key] = [h for h in h_list if h is not None]
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[teacher] cached hidden states in {time.time() - t0:.1f}s (head shape={tuple(t_head.shape)})", flush=True)
    return t_head, cached


def _weighted_rkl_chunk_sum(
    sh: torch.Tensor,
    s_head_w: torch.Tensor,
    th: torch.Tensor,
    t_head_w: torch.Tensor,
    w_chunk: torch.Tensor | None,
) -> torch.Tensor:
    s_logits = F.linear(sh, s_head_w).float()
    with torch.no_grad():
        t_logp = F.log_softmax(F.linear(th, t_head_w).float(), dim=-1)
    s_logp = F.log_softmax(s_logits, dim=-1)
    rkl_tok = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)
    return (rkl_tok * w_chunk).sum() if w_chunk is not None else rkl_tok.sum()


def chunked_full_rkl_and_logprobs(
    s_hidden: torch.Tensor,
    s_head_w: torch.Tensor,
    t_hidden_gpu: torch.Tensor,
    t_head_w: torch.Tensor,
    resp_ids: torch.Tensor,
    token_weights: torch.Tensor | None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted full-vocab RKL sum, unweighted RKL sum, and sampled action logprobs."""
    n_tok = s_hidden.shape[0]
    weighted_sum = s_hidden.new_zeros((), dtype=torch.float32)
    unweighted_sum = s_hidden.new_zeros((), dtype=torch.float32)
    act_logprobs: list[torch.Tensor] = []
    need_grad = torch.is_grad_enabled() and (s_hidden.requires_grad or s_head_w.requires_grad)

    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        sh = s_hidden[start:end]
        th = t_hidden_gpu[start:end]
        w_chunk = token_weights[start:end] if token_weights is not None else None
        with torch.no_grad():
            s_logp_ng = F.log_softmax(F.linear(sh.detach(), s_head_w.detach()).float(), dim=-1)
            t_logp_ng = F.log_softmax(F.linear(th, t_head_w).float(), dim=-1)
            rkl_ng = (s_logp_ng.exp() * (s_logp_ng - t_logp_ng)).sum(dim=-1)
            unweighted_sum = unweighted_sum + rkl_ng.sum()
            tok_idx = resp_ids[start:end].unsqueeze(-1)
            act_logprobs.append(s_logp_ng.gather(-1, tok_idx).squeeze(-1))
            if not need_grad:
                w_val = (rkl_ng * w_chunk).sum() if w_chunk is not None else rkl_ng.sum()
                weighted_sum = weighted_sum + w_val
            del s_logp_ng, t_logp_ng, rkl_ng
        if need_grad:
            w_val = activation_ckpt.checkpoint(
                _weighted_rkl_chunk_sum,
                sh,
                s_head_w,
                th,
                t_head_w,
                w_chunk,
                use_reentrant=False,
            )
            weighted_sum = weighted_sum + w_val

    return weighted_sum, unweighted_sum, torch.cat(act_logprobs, dim=0)


@torch.no_grad()
def compute_student_action_logprobs(
    model: AutoModelForCausalLM,
    items: list[dict],
    device: torch.device,
    chunk_size: int = 2048,
    batch_size: int = 16,
) -> list[torch.Tensor]:
    s_head_w = model.lm_head.weight
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]) + len(items[i]["response_ids"]))
    out_lps: list[torch.Tensor | None] = [None] * len(items)
    i = 0
    while i < len(order):
        seq_len0 = len(items[order[i]]["prompt_ids"]) + len(items[order[i]]["response_ids"])
        bs = 2 if seq_len0 > 6144 else (4 if seq_len0 > 3072 else batch_size)
        b_idx = order[i : i + bs]
        i += len(b_idx)
        seqs = [items[j]["prompt_ids"] + items[j]["response_ids"] for j in b_idx]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        attn = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[bi, : len(s)] = 1
        h_batch = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
        # Flatten valid response positions across the batch for high-utilization GEMM
        flat_h = []
        flat_resp = []
        lens = []
        for bi, j in enumerate(b_idx):
            p_len = len(items[j]["prompt_ids"])
            r_len = len(items[j]["response_ids"])
            flat_h.append(h_batch[bi, p_len - 1 : p_len + r_len - 1])
            flat_resp.append(torch.tensor(items[j]["response_ids"], dtype=torch.long, device=device))
            lens.append(r_len)
        cat_h = torch.cat(flat_h, dim=0)
        cat_resp = torch.cat(flat_resp, dim=0)
        lps_chunks = []
        for start in range(0, cat_h.shape[0], chunk_size):
            end = min(start + chunk_size, cat_h.shape[0])
            s_logp = F.log_softmax(F.linear(cat_h[start:end], s_head_w).float(), dim=-1)
            lps_chunks.append(s_logp.gather(-1, cat_resp[start:end].unsqueeze(-1)).squeeze(-1))
        all_lps_cpu = torch.cat(lps_chunks, dim=0).cpu()
        offset = 0
        for j, r_len in zip(b_idx, lens, strict=True):
            out_lps[j] = all_lps_cpu[offset : offset + r_len]
            offset += r_len
    return [x for x in out_lps if x is not None]


def compute_prefix_weights(
    cur_lps: list[torch.Tensor],
    beh_lps: list[torch.Tensor],
    masks: list[torch.Tensor],
    branch: str,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    weights: list[torch.Tensor] = []
    w_sum = 0.0
    w_sq_sum = 0.0
    tok_count = 0
    depth_num = 0.0
    depth_den = 0.0
    q_weights: list[float] = []

    for cur, beh, m in zip(cur_lps, beh_lps, masks, strict=True):
        m_f = m.to(torch.float64)
        n_tok = len(cur)
        delta = (cur.to(torch.float64) - beh.to(torch.float64)) * m_f
        # Strict causal prefix log-ratio (excluding current token t): ell[0] = 0, ell[t] = sum_{s < t} delta[s]
        ell = torch.zeros(n_tok, dtype=torch.float64)
        if n_tok > 1:
            ell[1:] = torch.cumsum(delta[:-1], dim=0)

        if branch in ("unweighted_keep_m", "unweighted_reset_m"):
            w = torch.ones(n_tok, dtype=torch.float64)
        elif branch == "gspo_tim_on":
            denom = torch.arange(n_tok, dtype=torch.float64).clamp_min(1.0)
            w = torch.exp((ell / denom).clamp(-60.0, 60.0))
        elif branch == "power25_tim_on":
            w = torch.exp((0.25 * ell).clamp(-60.0, 60.0))
        elif branch in ("rational3_tim_on", "rational3_tim_off"):
            # 4*w / (1 + 3*w) = 4 / (exp(-ell) + 3), numerically stable for all ell
            neg_ell = (-ell).clamp(-60.0, 80.0)
            w = 4.0 / (torch.exp(neg_ell) + 3.0)
        else:
            raise ValueError(f"Unknown branch: {branch}")

        w = w * m_f
        weights.append(w.to(torch.float32))
        n_valid = int(m_f.sum().item())
        tok_count += n_valid
        ws = float(w.sum().item())
        w_sum += ws
        w_sq_sum += float((w * w).sum().item())
        depths = torch.arange(n_tok, dtype=torch.float64)
        depth_num += float((w * depths).sum().item())
        depth_den += ws
        q_weights.append(ws)

    tok_ess = (w_sum * w_sum) / max(w_sq_sum * max(tok_count, 1), 1e-30)
    qw = torch.tensor(q_weights, dtype=torch.float64)
    q_w_ess = float((qw.sum() ** 2) / max((qw * qw).sum().item() * max(len(q_weights), 1), 1e-30))
    diag = {
        "mean_weight": w_sum / max(tok_count, 1),
        "weighted_mean_depth": depth_num / max(depth_den, 1e-30),
        "tok_ess_frac": tok_ess,
        "q_weight_ess_frac": q_w_ess,
    }
    return weights, diag


def build_preconditioner(
    optimizer: torch.optim.AdamW,
    bb_params: list[torch.nn.Parameter],
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None]:
    m_inv_sqrt: list[torch.Tensor] = []
    mom_list: list[torch.Tensor] = []
    has_state = False
    for p in bb_params:
        st = optimizer.state.get(p)
        if not st or "exp_avg_sq" not in st:
            m_inv_sqrt.append(torch.ones_like(p, dtype=torch.float32))
            mom_list.append(torch.zeros_like(p, dtype=torch.float32))
            continue
        has_state = True
        step_val = st["step"]
        t = int(step_val.item() if torch.is_tensor(step_val) else step_val)
        v_hat = st["exp_avg_sq"].float() / max(1.0 - beta2 ** max(t, 1), 1e-12)
        m_hat = st["exp_avg"].float() / max(1.0 - beta1 ** max(t, 1), 1e-12)
        # M = (sqrt(v_hat) + eps)^(-1); store in bf16 to save 11+ GB VRAM
        m_inv_sqrt.append(torch.rsqrt(torch.sqrt(v_hat) + eps).to(torch.bfloat16))
        mom_list.append(m_hat.to(torch.bfloat16))
    if not has_state:
        return None, None
    return m_inv_sqrt, mom_list


def measure_coherence_pass(
    model: AutoModelForCausalLM,
    items: list[dict],
    t_hiddens: list[torch.Tensor],
    t_head_w: torch.Tensor,
    token_weights_list: list[torch.Tensor] | None,
    bb_params: list[torch.nn.Parameter],
    m_half: list[torch.Tensor] | None,
    device: torch.device,
    chunk_size: int = 1024,
) -> tuple[dict[str, float], list[torch.Tensor], list[torch.Tensor] | None]:
    """Compute per-question backbone gradients on items (no optimizer step)."""
    s_head_w = model.lm_head.weight
    sum_g = [torch.zeros_like(p, dtype=torch.float32) for p in bb_params]
    sum_gm = [torch.zeros_like(p, dtype=torch.float32) for p in bb_params] if m_half is not None else None
    sum_sq = 0.0
    sum_sq_m = 0.0
    q_norms_sq: list[float] = []
    total_rkl = 0.0
    total_toks = 0

    for idx, (it, th_cpu) in enumerate(zip(items, t_hiddens, strict=True)):
        model.zero_grad(set_to_none=True)
        ids = torch.tensor([it["prompt_ids"] + it["response_ids"]], dtype=torch.long, device=device)
        p_len = len(it["prompt_ids"])
        r_len = len(it["response_ids"])
        if r_len > 4096:
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()
        resp = torch.tensor(it["response_ids"], dtype=torch.long, device=device)
        th_gpu = th_cpu.to(device=device, dtype=torch.bfloat16)
        mask_gpu = torch.tensor(it["response_mask"], dtype=torch.float32, device=device)
        tw = token_weights_list[idx].to(device) if token_weights_list is not None else mask_gpu

        # Per-question gradient normalized by question valid tokens so D_Q is question-level
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
        w_sum, unw_sum, _ = chunked_full_rkl_and_logprobs(h, s_head_w, th_gpu, t_head_w, resp, tw, chunk_size)
        n_valid = max(int(mask_gpu.sum().item()), 1)
        loss_q = w_sum / float(n_valid)
        loss_q.backward()

        total_rkl += float(unw_sum.item())
        total_toks += n_valid

        q_sq_t = torch.zeros((), device=device, dtype=torch.float32)
        q_sq_m_t = torch.zeros((), device=device, dtype=torch.float32)
        with torch.no_grad():
            for pi, p in enumerate(bb_params):
                if p.grad is None:
                    continue
                g = p.grad.float()
                sum_g[pi].add_(g)
                q_sq_t.add_((g * g).sum())
                if m_half is not None and sum_gm is not None:
                    gm = g * m_half[pi].float()
                    sum_gm[pi].add_(gm)
                    q_sq_m_t.add_((gm * gm).sum())
        q_sq = float(q_sq_t.item())
        q_sq_m = float(q_sq_m_t.item())
        sum_sq += q_sq
        sum_sq_m += q_sq_m
        q_norms_sq.append(q_sq)

    model.zero_grad(set_to_none=True)
    n = len(items)
    norm_sum_sq = float(sum(v * v for v in torch._foreach_norm(sum_g)).item())
    d_raw = (norm_sum_sq - sum_sq) / max((n - 1) * sum_sq, 1e-30)
    sig2 = (norm_sum_sq - sum_sq) / max(n * (n - 1), 1)
    qn = torch.tensor(q_norms_sq, dtype=torch.float64)
    q_grad_ess = float((qn.sum() ** 2) / max((qn * qn).sum().item() * max(n, 1), 1e-30))

    metrics = {
        "rkl": total_rkl / max(total_toks, 1),
        "D_raw": d_raw,
        "sig2": sig2,
        "q_grad_ess_frac": q_grad_ess,
        "mean_q_gnorm2": sum_sq / max(n, 1),
    }
    if sum_gm is not None:
        norm_sum_sq_m = float(sum(v * v for v in torch._foreach_norm(sum_gm)).item())
        metrics["D_adam"] = (norm_sum_sq_m - sum_sq_m) / max((n - 1) * sum_sq_m, 1e-30)
    return metrics, sum_g, sum_gm


def cosine_lists(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    dot_t = torch.zeros((), device=a[0].device, dtype=torch.float64)
    na_t = torch.zeros((), device=a[0].device, dtype=torch.float64)
    nb_t = torch.zeros((), device=a[0].device, dtype=torch.float64)
    for xa, xb in zip(a, b, strict=True):
        fa = xa.float()
        fb = xb.to(device=fa.device, dtype=torch.float32)
        dot_t.add_((fa * fb).sum(dtype=torch.float64))
        na_t.add_((fa * fa).sum(dtype=torch.float64))
        nb_t.add_((fb * fb).sum(dtype=torch.float64))
    return float(dot_t.item()) / max(math.sqrt(float(na_t.item()) * float(nb_t.item())), 1e-30)


@torch.no_grad()
def eval_bank_rkl(
    model: AutoModelForCausalLM,
    items: list[dict],
    t_hiddens: list[torch.Tensor],
    t_head_w: torch.Tensor,
    device: torch.device,
    chunk_size: int = 512,
) -> float:
    s_head_w = model.lm_head.weight
    total_rkl = 0.0
    total_toks = 0
    for it, th_cpu in zip(items, t_hiddens, strict=True):
        ids = torch.tensor([it["prompt_ids"] + it["response_ids"]], dtype=torch.long, device=device)
        p_len = len(it["prompt_ids"])
        r_len = len(it["response_ids"])
        resp = torch.tensor(it["response_ids"], dtype=torch.long, device=device)
        th_gpu = th_cpu.to(device=device, dtype=torch.bfloat16)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
        _, unw_sum, _ = chunked_full_rkl_and_logprobs(h, s_head_w, th_gpu, t_head_w, resp, None, chunk_size)
        total_rkl += float(unw_sum.item())
        total_toks += r_len
    return total_rkl / max(total_toks, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-outer (reuse 0->16) coherence & TIM probe")
    parser.add_argument("--student", required=True, help="HF model dir OR FSDP actor dir")
    parser.add_argument("--base-hf-model", default=None, help="Base HF model dir when --student is FSDP actor dir")
    parser.add_argument("--optim-dir", default=None, help="Optional FSDP actor dir with saved optim_*.pt")
    parser.add_argument("--teacher", required=True, help="Teacher HF model dir")
    parser.add_argument("--teacher-cache", default=None, help="Optional .pt path to load/save cached teacher hiddens")
    parser.add_argument("--train-rollout-dir", required=True, help="Archived outer-XXXXX .json.gz rollout dir")
    parser.add_argument("--heldout-panel", required=True, help="Frozen panel.json.gz with initial & teacher banks")
    parser.add_argument("--branch", required=True, choices=BRANCHES)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--eval-steps", default="0,1,2,4,8,12,16")
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-probe-in", type=int, default=128, help="Questions used for in-batch coherence D_in")
    parser.add_argument("--n-heldout", type=int, default=64)
    parser.add_argument("--max-resp", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    eval_steps = {int(s.strip()) for s in args.eval_steps.split(",") if s.strip()}
    device = torch.device("cuda:0")
    t_start = time.time()

    train_items = load_rollout_dir(pathlib.Path(args.train_rollout_dir), args.max_resp, args.n_train)
    heldout_init = load_panel(pathlib.Path(args.heldout_panel), "initial", 1024, args.n_heldout)
    heldout_teach = load_panel(pathlib.Path(args.heldout_panel), "teacher", 1024, args.n_heldout)
    print(
        f"[data] branch={args.branch} train={len(train_items)} (probe_in={min(args.n_probe_in, len(train_items))}) "
        f"heldout_init={len(heldout_init)} heldout_teach={len(heldout_teach)}",
        flush=True,
    )

    cache_p = pathlib.Path(args.teacher_cache) if args.teacher_cache else None
    if cache_p is not None and cache_p.exists():
        t_c = time.time()
        blob = torch.load(cache_p, map_location="cpu", weights_only=False)
        t_head_w = blob["t_head_w"].to(device=device, dtype=torch.bfloat16)
        t_hiddens = blob["t_hiddens"]
        print(f"[teacher] loaded cached hiddens from {cache_p} in {time.time() - t_c:.1f}s", flush=True)
    else:
        t_head_w, t_hiddens = cache_teacher_hiddens(
            args.teacher,
            {"train": train_items, "init": heldout_init, "teach": heldout_teach},
            device,
        )
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = cache_p.with_suffix(".tmp")
            torch.save({"t_head_w": t_head_w.cpu(), "t_hiddens": t_hiddens}, tmp_p)
            tmp_p.replace(cache_p)
            print(f"[teacher] saved hidden cache to {cache_p}", flush=True)

    # Load student in BF16 for native FlashAttention-2 / TensorCore speed (zero FP32->BF16 cast overhead),
    # and keep exact FP32 master weights for AdamW updates (copied back once per optimizer.step()).
    student_path = pathlib.Path(args.student)
    if args.base_hf_model is not None:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_hf_model,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        sd = load_fsdp_state_dict(student_path)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[student] loaded FSDP weights (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.student,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
    model.gradient_checkpointing_disable()
    model.to(device)
    model.train()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    bb_params = [p for n, p in named_params if is_backbone_param(n)]
    master_params = [p.detach().float().clone().requires_grad_(True) for _, p in named_params]
    bb_indices = [idx for idx, (n, _) in enumerate(named_params) if is_backbone_param(n)]
    optimizer = torch.optim.AdamW(
        master_params,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.wd,
    )

    if args.optim_dir is not None:
        saved_m, saved_v, gstep = load_fsdp_adamw_state(pathlib.Path(args.optim_dir), named_params)
        for (n, _), mp in zip(named_params, master_params, strict=True):
            if n in saved_m:
                m_t = torch.zeros_like(mp) if args.branch != "unweighted_keep_m" else saved_m[n].to(device)
                optimizer.state[mp] = {
                    "step": torch.tensor(float(gstep)),
                    "exp_avg": m_t,
                    "exp_avg_sq": saved_v[n].to(device),
                }
        print(f"[optim] restored FSDP optim step={gstep} (reset_m={args.branch != 'unweighted_keep_m'})", flush=True)
        del saved_m, saved_v
        gc.collect()
        torch.cuda.empty_cache()

    # Behavior logprobs at inner=0: TIM-on uses exact train-engine inner=0 logprobs; TIM-off uses vLLM logprobs
    t_lp = time.time()
    inner0_lps = compute_student_action_logprobs(model, train_items, device)
    print(f"[timer] inner0_lps took {time.time() - t_lp:.1f}s", flush=True)
    masks = [torch.tensor(it["response_mask"], dtype=torch.float32) for it in train_items]
    if args.branch == "rational3_tim_off":
        beh_lps = []
        for it, fallback in zip(train_items, inner0_lps, strict=True):
            if it["vllm_logprobs"] is None:
                raise ValueError("TIM-off requires archived response_logprobs in train_rollout_dir")
            beh_lps.append(torch.tensor(it["vllm_logprobs"], dtype=torch.float32))
    else:
        beh_lps = inner0_lps

    # Measure inner=0 TIM mismatch diagnostic
    if all(it["vllm_logprobs"] is not None for it in train_items):
        diffs = [
            (a - torch.tensor(it["vllm_logprobs"], dtype=torch.float32)).abs().mean().item()
            for a, it in zip(inner0_lps, train_items, strict=True)
        ]
        tim_l1 = sum(diffs) / len(diffs)
    else:
        tim_l1 = None

    total_train_tokens = sum(int(m.sum().item()) for m in masks)
    n_probe = min(args.n_probe_in, len(train_items))
    snapshots: list[dict] = []

    bb_master_params = [master_params[idx] for idx in bb_indices]
    for step in range(args.steps + 1):
        t_step = time.time()
        if step == 0:
            cur_lps = inner0_lps
        elif args.branch in ("unweighted_keep_m", "unweighted_reset_m"):
            cur_lps = inner0_lps
        else:
            cur_lps = compute_student_action_logprobs(model, train_items, device)
        w_list, w_diag = compute_prefix_weights(cur_lps, beh_lps, masks, args.branch)

        if step in eval_steps:
            t_ev = time.time()
            m_half, mom_list = build_preconditioner(optimizer, bb_master_params, args.beta1, args.beta2, args.eps)
            in_metrics, sum_g_in, sum_gm_in = measure_coherence_pass(
                model,
                train_items[:n_probe],
                t_hiddens["train"][:n_probe],
                t_head_w,
                w_list[:n_probe],
                bb_params,
                m_half,
                device,
            )
            # Offload sum_g_in / sum_gm_in to CPU before heldout pass (saves 11.4 GB VRAM)
            sum_g_in = [g.cpu() for g in sum_g_in]
            sum_gm_in = [g.cpu() for g in sum_gm_in] if sum_gm_in is not None else None
            out_metrics, sum_g_out, sum_gm_out = measure_coherence_pass(
                model,
                heldout_init,
                t_hiddens["init"],
                t_head_w,
                None,
                bb_params,
                m_half,
                device,
            )
            teach_rkl = eval_bank_rkl(model, heldout_teach, t_hiddens["teach"], t_head_w, device)

            cos_in_out = cosine_lists(sum_g_out, sum_g_in)
            cos_in_out_adam = (
                cosine_lists(sum_gm_out, sum_gm_in) if (sum_gm_in is not None and sum_gm_out is not None) else None
            )
            mom_cos_out = cosine_lists(sum_g_out, mom_list) if mom_list is not None else None
            del sum_g_in, sum_gm_in, sum_g_out, sum_gm_out, m_half, mom_list
            torch.cuda.empty_cache()
            snap = {
                "inner": step,
                "train_rkl_unweighted": in_metrics["rkl"],
                "heldout_init_rkl": out_metrics["rkl"],
                "heldout_teach_rkl": teach_rkl,
                "D_in_raw": in_metrics["D_raw"],
                "D_in_adam": in_metrics.get("D_adam"),
                "D_out_raw": out_metrics["D_raw"],
                "cos_in_out_raw": cos_in_out,
                "cos_in_out_adam": cos_in_out_adam,
                "mom_cos_out": mom_cos_out,
                "sig2_in": in_metrics["sig2"],
                "q_grad_ess_frac": in_metrics["q_grad_ess_frac"],
                **w_diag,
            }
            snapshots.append(snap)
            print(
                f"[inner={step:2d} ({time.time() - t_ev:.1f}s)] "
                f"D_in={snap['D_in_raw']:+.4f} D_out={snap['D_out_raw']:+.4f} "
                f"cos(in,out)={cos_in_out:+.3f} init_rkl={snap['heldout_init_rkl']:.4f} "
                f"teach_rkl={teach_rkl:.4f} depth={w_diag['weighted_mean_depth']:.0f} "
                f"w_mean={w_diag['mean_weight']:.3f} q_ess={w_diag['q_weight_ess_frac']:.2f}",
                flush=True,
            )

        if step == args.steps:
            break

        # Perform exact full-batch token-mean AdamW update over all N_train=256 rollouts (length-sorted micro-batches)
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        s_head_w = model.lm_head.weight
        train_order = sorted(
            range(len(train_items)),
            key=lambda i: len(train_items[i]["prompt_ids"]) + len(train_items[i]["response_ids"]),
        )
        ti = 0
        while ti < len(train_order):
            seq_len0 = len(train_items[train_order[ti]]["prompt_ids"]) + len(
                train_items[train_order[ti]]["response_ids"]
            )
            bs = 1 if seq_len0 > 4096 else (2 if seq_len0 > 2048 else 4)
            b_idx = train_order[ti : ti + bs]
            ti += len(b_idx)
            if seq_len0 > 3072:
                model.gradient_checkpointing_enable()
            else:
                model.gradient_checkpointing_disable()
            seqs = [train_items[j]["prompt_ids"] + train_items[j]["response_ids"] for j in b_idx]
            max_l = max(len(s) for s in seqs)
            inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            attn = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[bi, : len(s)] = 1
            h_batch = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
            loss_b = h_batch.new_zeros((), dtype=torch.float32)
            for bi, j in enumerate(b_idx):
                it = train_items[j]
                p_len = len(it["prompt_ids"])
                r_len = len(it["response_ids"])
                resp = torch.tensor(it["response_ids"], dtype=torch.long, device=device)
                th_gpu = t_hiddens["train"][j].to(device=device, dtype=torch.bfloat16)
                w_gpu = w_list[j].to(device=device)
                w_sum, _, _ = chunked_full_rkl_and_logprobs(
                    h_batch[bi, p_len - 1 : p_len + r_len - 1], s_head_w, th_gpu, t_head_w, resp, w_gpu
                )
                loss_b = loss_b + w_sum
            (loss_b / float(total_train_tokens)).backward()
        for (_, p), mp in zip(named_params, master_params, strict=True):
            if p.grad is not None:
                mp.grad = p.grad.float()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(master_params, args.clip).item())
        optimizer.step()
        with torch.no_grad():
            for (_, p), mp in zip(named_params, master_params, strict=True):
                p.copy_(mp.to(p.dtype))
        if step in (0, 1, 15):
            print(
                f"[step {step}->{step + 1}] preclip_grad_norm={grad_norm:.4f} ({time.time() - t_step:.1f}s)", flush=True
            )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "branch": args.branch,
        "student": args.student,
        "optim_dir": args.optim_dir,
        "n_train": len(train_items),
        "n_probe_in": n_probe,
        "n_heldout": len(heldout_init),
        "tim_inner0_l1": tim_l1,
        "elapsed_seconds": time.time() - t_start,
        "snapshots": snapshots,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
