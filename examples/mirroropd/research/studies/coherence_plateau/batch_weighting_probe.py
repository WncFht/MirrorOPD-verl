# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-internal microscopy & causal prefix/inverse-variance weighting probe for pure Full-RKL OPD.

Compares on real unfiltered `current` trajectories of pure Full-RKL checkpoints:
  1. Batch-internal heavy-tail & correlation anatomy (token-level ||delta||_2 ESS/N,
     question-level ||g_i||^2 ESS/N, leave-one-out signal alignment alpha_i vs observables).
  2. Three strictly causal prefix drift signals (s < t only, never touching current step t):
       - native_R:  sum_{s<t} max(H(p_s, q_s) - H(q_s), 0)   [expected teacher excess surprisal]
       - cum_rkl:   sum_{s<t} RKL(p_s || q_s)
       - cum_ratio: sum_{s<t} max(log p(y_s) - log q(y_s), 0) [tempered prefix density ratio]
     each tested in both soft exponential decay exp(-C_{<t}/B) and hard truncation C_{<t} <= B.
  3. Logit-space heavy-tail variance suppression (zero extra backward cost):
       - inv_delta_tok:      1 / sqrt(||delta_t||_2^2 + tau^2)
       - inv_delta_chunk128: chunk-128 smoothed inverse logit-grad norm
       - combined:           exp(-C_{<t}/B) * inv_delta_tok
  4. Five-dimensional anti-gaming dashboard + 8-fold jackknife SE / 95% CI:
       - D_Q (backbone_28L & per-layer groups), B_noise, cos_32v32, jackknife 95% CI
       - ||mu||^2 (effective signal energy)
       - ESS/N (effective question sample share) & retained_tok_frac
       - cos(mu_w, mu_unweighted) & cos(mu_w, mu_initial_bank) [anti-spurious-coherence check]

Console + local JSON only (NEVER uploads to SwanLab).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from examples.mirroropd.research.studies.coherence_plateau.coherence_probe import (
    GROUP_NAMES,
    LOGIT_CHUNK,
    classify_param,
    finalize_metrics,
    load_sequences_from_disk,
    load_student_model,
)

SCHEMES = (
    "uniform",
    "globalnorm",
    "fixed_cap_1790",
    "R_soft",
    "R_hard",
    "RKL_soft",
    "RKL_hard",
    "ratio_soft",
    "inv_delta_tok",
)

# 80 GB H800 easily fits Qwen3-1.7B activations up to 12k tokens without gradient checkpointing!
FAST_CKPT_THRESHOLD = 12288


@torch.no_grad()
def compute_forward_primitives(
    s_hidden: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    t_hidden: torch.Tensor,
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
    targets: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact per-token forward observables in 512-token chunks (zero extra VRAM)."""
    t_len = s_hidden.shape[0]
    rkl = torch.empty(t_len, dtype=torch.float32)
    excess_r = torch.empty(t_len, dtype=torch.float32)
    pos_ratio = torch.empty(t_len, dtype=torch.float32)
    delta_norm = torch.empty(t_len, dtype=torch.float32)
    ent_s = torch.empty(t_len, dtype=torch.float32)
    d_hidden = torch.empty((t_len, s_hidden.shape[1]), dtype=torch.bfloat16)

    for st in range(0, t_len, LOGIT_CHUNK):
        ed = min(st + LOGIT_CHUNK, t_len)
        sl = F.linear(s_hidden[st:ed], s_w, s_b).float()
        tl = F.linear(t_hidden[st:ed].to(s_hidden.device), t_w, t_b).float()
        lp = F.log_softmax(sl, dim=-1)
        lq = F.log_softmax(tl, dim=-1)
        p = lp.exp()
        q = lq.exp()

        rkl_c = (p * (lp - lq)).sum(dim=-1)
        h_s = -(p * lp).sum(dim=-1)
        h_q = -(q * lq).sum(dim=-1)
        h_pq = -(p * lq).sum(dim=-1)
        ex_r_c = (h_pq - h_q).clamp_min(0.0)

        idx = targets[st:ed].unsqueeze(-1)
        lp_y = lp.gather(-1, idx).squeeze(-1)
        lq_y = lq.gather(-1, idx).squeeze(-1)
        pr_c = (lp_y - lq_y).clamp_min(0.0)

        # Full-vocab RKL logit gradient: g_z = p * (lp - lq - rkl)
        g_z = p * ((lp - lq) - rkl_c.unsqueeze(-1))
        dn_c = g_z.norm(dim=-1)
        # Exact d(RKL_t)/d(s_hidden_t) = g_z @ s_w, cached once and reused across all 14 schemes!
        dh_c = torch.matmul(g_z.to(s_w.dtype), s_w)

        rkl[st:ed] = rkl_c.cpu()
        excess_r[st:ed] = ex_r_c.cpu()
        pos_ratio[st:ed] = pr_c.cpu()
        delta_norm[st:ed] = dn_c.cpu()
        ent_s[st:ed] = h_s.cpu()
        d_hidden[st:ed] = dh_c.cpu()
        del sl, tl, lp, lq, p, q, g_z, dh_c

    return {
        "rkl": rkl,
        "excess_r": excess_r,
        "pos_ratio": pos_ratio,
        "delta_norm": delta_norm,
        "ent_s": ent_s,
        "d_hidden": d_hidden,
    }


def strict_prefix_cumsum(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal cumulative sum C_{<t} = sum_{s < t} x_s (C_{<0} = 0)."""
    out = torch.zeros_like(x, dtype=torch.float64)
    if len(x) > 1:
        out[1:] = x[:-1].double().cumsum(0)
    return out


def build_token_weights(
    scheme: str,
    prim: dict[str, torch.Tensor],
    *,
    b_r: float,
    b_rkl: float,
    b_ratio: float,
    tau_delta: float,
    mean_len: float,
) -> torch.Tensor:
    """Return per-token weights w_t (summed as mean-normalized question loss unless globalnorm)."""
    t_len = len(prim["rkl"])
    ones = torch.ones(t_len, dtype=torch.float32)

    if scheme == "uniform":
        return ones / max(1, t_len)
    if scheme == "globalnorm":
        return ones / max(1.0, mean_len)
    if scheme == "fixed_cap_1790":
        w = torch.zeros(t_len, dtype=torch.float32)
        k = min(t_len, 1790)
        w[:k] = 1.0 / max(1, k)
        return w

    c_r = strict_prefix_cumsum(prim["excess_r"])
    c_rkl = strict_prefix_cumsum(prim["rkl"])
    c_rat = strict_prefix_cumsum(prim["pos_ratio"])

    dn = prim["delta_norm"].float()
    w_inv_tok = 1.0 / torch.sqrt(dn * dn + tau_delta * tau_delta)

    # Chunk-128 smoothed inverse logit-grad norm
    w_inv_chunk = torch.empty_like(dn)
    for st in range(0, t_len, 128):
        ed = min(st + 128, t_len)
        rms = float(torch.sqrt((dn[st:ed] * dn[st:ed]).mean() + tau_delta * tau_delta).item())
        w_inv_chunk[st:ed] = 1.0 / rms

    if scheme == "R_soft":
        raw_w = torch.exp(-c_r / max(b_r, 1e-6)).float()
    elif scheme == "R_hard":
        raw_w = (c_r <= b_r).float()
        if raw_w.sum() == 0:
            raw_w[0] = 1.0
    elif scheme == "RKL_soft":
        raw_w = torch.exp(-c_rkl / max(b_rkl, 1e-6)).float()
    elif scheme == "RKL_hard":
        raw_w = (c_rkl <= b_rkl).float()
        if raw_w.sum() == 0:
            raw_w[0] = 1.0
    elif scheme == "ratio_soft":
        raw_w = torch.exp(-c_rat / max(b_ratio, 1e-6)).float()
    elif scheme == "ratio_hard":
        raw_w = (c_rat <= b_ratio).float()
        if raw_w.sum() == 0:
            raw_w[0] = 1.0
    elif scheme == "inv_delta_tok":
        raw_w = w_inv_tok
    elif scheme == "inv_delta_chunk128":
        raw_w = w_inv_chunk
    elif scheme == "R_soft_x_inv_delta":
        raw_w = torch.exp(-c_r / max(b_r, 1e-6)).float() * w_inv_tok
    elif scheme == "RKL_soft_x_inv_delta":
        raw_w = torch.exp(-c_rkl / max(b_rkl, 1e-6)).float() * w_inv_tok
    elif scheme == "ratio_soft_x_inv_delta":
        raw_w = torch.exp(-c_rat / max(b_ratio, 1e-6)).float() * w_inv_tok
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    # Normalize per-question total weight to 1.0 so question-level scale is comparable
    return raw_w / raw_w.sum().clamp_min(1e-12)


def weighted_rkl_backward(
    s_hidden: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    t_hidden: torch.Tensor,
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
    weights: torch.Tensor,
) -> float:
    """Memory-constant chunked weighted Full-RKL backward."""
    t_len = s_hidden.shape[0]
    sh_det = s_hidden.detach().requires_grad_(True)
    w_dev = weights.to(s_hidden.device, dtype=torch.float32)
    total_loss = 0.0

    for st in range(0, t_len, LOGIT_CHUNK):
        ed = min(st + LOGIT_CHUNK, t_len)
        wc = w_dev[st:ed]
        if float(wc.abs().max().item()) == 0.0:
            continue
        sl = F.linear(sh_det[st:ed], s_w, s_b).float()
        with torch.no_grad():
            tl = F.linear(t_hidden[st:ed].to(s_hidden.device), t_w, t_b).float()
            lq = F.log_softmax(tl, dim=-1)
        lp = F.log_softmax(sl, dim=-1)
        rkl_c = (lp.exp() * (lp - lq)).sum(dim=-1)
        loss_c = (rkl_c * wc).sum()
        total_loss += float(loss_c.item())
        loss_c.backward()
        del sl, tl, lq, lp, rkl_c, loss_c

    if sh_det.grad is not None:
        s_hidden.backward(sh_det.grad)
    return total_loss


def jackknife_ci(fold_gram: list[list[float]], fold_sq: list[float], n_per_fold: int) -> dict:
    """Compute exact K-fold delete-one jackknife SE, 95% CI, and per-fold values for D_Q."""
    k = len(fold_sq)
    n_tot = k * n_per_fold
    vals = []
    for drop in range(k):
        keep = [i for i in range(k) if i != drop]
        s_sq = sum(fold_sq[i] for i in keep)
        s_all2 = sum(fold_gram[i][j] for i in keep for j in keep)
        m = n_tot - n_per_fold
        d_val = (s_all2 - s_sq) / ((m - 1) * s_sq + 1e-30)
        vals.append(d_val)
    mean_v = sum(vals) / k
    var_jk = ((k - 1) / k) * sum((v - mean_v) ** 2 for v in vals)
    se = math.sqrt(max(var_jk, 0.0))
    return {
        "jk_mean": mean_v,
        "jk_se": se,
        "ci95_lo": mean_v - 1.96 * se,
        "ci95_hi": mean_v + 1.96 * se,
        "fold_vals": vals,
    }


def paired_jackknife_diff(vals_a: list[float], vals_b: list[float], point_a: float, point_b: float) -> dict:
    """Paired K-fold delete-one jackknife CI for (D_a - D_b), canceling question-sampling variance."""
    k = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b, strict=True)]
    mean_d = sum(diffs) / k
    var_jk = ((k - 1) / k) * sum((v - mean_d) ** 2 for v in diffs)
    se = math.sqrt(max(var_jk, 0.0))
    delta = point_a - point_b
    lo = delta - 1.96 * se
    hi = delta + 1.96 * se
    return {"delta": delta, "se": se, "ci95": [lo, hi], "sig_95": bool(lo > 0.0 or hi < 0.0)}


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy + 1e-30)


def probe_node(
    spec: dict,
    teacher_model: AutoModelForCausalLM,
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict | None:
    t0 = time.time()
    n_q_req = int(spec.get("n_questions", 64))
    max_resp = int(spec.get("max_resp", 8192))
    seed = int(spec.get("seed", 42))

    seqs, seq_meta = load_sequences_from_disk(
        rollout_dir=spec.get("rollout_dir"),
        panel_path=spec.get("panel_path"),
        panel_bank=spec.get("panel_bank", "initial"),
        n_questions=n_q_req,
        min_resp=int(spec.get("min_resp", 1)),
        max_resp=max_resp,
        seed=seed,
        eval_results_dir=spec.get("eval_results_dir"),
    )
    n_q = len(seqs)
    half = n_q // 2
    indexed = [(qi, seqs[qi]) for qi in range(n_q)]
    indexed.sort(key=lambda x: x[1][2], reverse=True)
    local_items = indexed[rank::world_size]

    t_step = time.time()
    # Step 1: Cache teacher hiddens for local shard (teacher stays resident on GPU!)
    t_hiddens: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for qi, (full_ids, p_len, _) in local_items:
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            h = teacher_model.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
            t_hiddens[qi] = h.cpu()
            del inp, h
    if rank == 0:
        print(
            f"[batch_weighting] {spec['name']} Step 1 (teacher fwd, N={n_q}) done in {time.time() - t_step:.1f}s",
            flush=True,
        )
    t_step = time.time()

    # Keep teacher on GPU (8 GB bf16) — plenty of headroom on 80 GB H800!
    student = load_student_model(spec["student"], spec.get("base_hf_model"), device)
    student.eval()
    s_w = student.lm_head.weight
    s_b = student.lm_head.bias

    named_params = list(student.named_parameters())
    # Track all 28 backbone layers (exclude lm_head since Step 3 backprops via cached dRKL/dh)
    tracked = [
        (n, p, classify_param(n))
        for n, p in named_params
        if classify_param(n) is not None and classify_param(n) != "lm_head"
    ]
    n_tracked = len(tracked)
    group_to_idx = {g: i for i, g in enumerate(GROUP_NAMES)}
    param_gidx = [group_to_idx[g] for _, _, g in tracked]
    bb_idx = list(range(n_tracked))
    param_offsets: list[tuple[int, int]] = []
    tot_elems = 0
    for _, p, _ in tracked:
        n_el = p.numel()
        param_offsets.append((tot_elems, tot_elems + n_el))
        tot_elems += n_el

    # Step 2: Precompute forward primitives for local shard
    local_prims: dict[int, dict[str, torch.Tensor]] = {}
    local_token_stats = []
    with torch.no_grad():
        for qi, (full_ids, p_len, _) in local_items:
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            targets = inp[0, p_len:]
            sh = student.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
            prim = compute_forward_primitives(sh, s_w, s_b, t_hiddens[qi], t_w, t_b, targets)
            local_prims[qi] = prim
            dn = prim["delta_norm"]
            local_token_stats.append(
                {
                    "qi": qi,
                    "len": len(dn),
                    "mean_rkl": float(prim["rkl"].mean().item()),
                    "max_rkl": float(prim["rkl"].max().item()),
                    "sum_r": float(prim["excess_r"].sum().item()),
                    "sum_rkl": float(prim["rkl"].sum().item()),
                    "sum_ratio": float(prim["pos_ratio"].sum().item()),
                    "mean_ent": float(prim["ent_s"].mean().item()),
                    "mean_delta": float(dn.mean().item()),
                    "max_delta": float(dn.max().item()),
                    "delta_sum2": float((dn * dn).sum().item()),
                    "delta_sum4": float((dn**4).sum().item()),
                    "median_delta": float(dn.median().item()),
                }
            )
            del inp, targets, sh

    stat_keys = (
        "qi",
        "len",
        "mean_rkl",
        "max_rkl",
        "sum_r",
        "sum_rkl",
        "sum_ratio",
        "mean_ent",
        "mean_delta",
        "max_delta",
        "delta_sum2",
        "delta_sum4",
        "median_delta",
    )
    local_stat_mat = torch.tensor(
        [[float(r[k]) for k in stat_keys] for r in local_token_stats],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        gathered_mats = [torch.empty_like(local_stat_mat) for _ in range(world_size)]
        dist.all_gather(gathered_mats, local_stat_mat)
        all_mat = torch.cat(gathered_mats, dim=0).cpu().tolist()
    else:
        all_mat = local_stat_mat.cpu().tolist()
    all_stats = [
        {k: (int(row[i]) if k in ("qi", "len") else row[i]) for i, k in enumerate(stat_keys)} for row in all_mat
    ]
    all_stats.sort(key=lambda r: r["qi"])
    if rank == 0:
        print(
            f"[batch_weighting] {spec['name']} Step 2 (primitives + d_hidden) done in {time.time() - t_step:.1f}s",
            flush=True,
        )

    # Calibrate budgets B_R, B_RKL, B_ratio to match median ~1,790-token retention (same as R512!)
    mean_len = float(seq_meta["mean_resp_len"])
    b_r = 512.0
    med_r = sorted(r["sum_r"] for r in all_stats)[len(all_stats) // 2]
    med_rkl = sorted(r["sum_rkl"] for r in all_stats)[len(all_stats) // 2]
    med_rat = sorted(r["sum_ratio"] for r in all_stats)[len(all_stats) // 2]
    b_rkl = b_r * (med_rkl / max(med_r, 1e-6))
    b_ratio = b_r * (med_rat / max(med_r, 1e-6))
    tau_delta = sorted(r["median_delta"] for r in all_stats)[len(all_stats) // 2]

    # Token-level logit-grad ESS/N across the whole batch
    tot_toks = sum(r["len"] for r in all_stats)
    s2 = sum(r["delta_sum2"] for r in all_stats)
    s4 = sum(r["delta_sum4"] for r in all_stats)
    tok_ess_frac = (s2 * s2) / (max(1, tot_toks) * s4 + 1e-30)

    # Free teacher hiddens immediately — Step 3 uses cached dRKL/d(s_hidden) directly!
    del t_hiddens

    # Step 3: Evaluate every weighting scheme with flat-buffer NCCL & cached dRKL/dh
    scheme_results: dict[str, dict] = {}
    scheme_jk_vals: dict[str, list[float]] = {}
    base_mu_bb_cpu: torch.Tensor | None = None
    global_mu_bb_cpu: torch.Tensor | None = None
    unweighted_q_norms: dict[int, float] = {}
    unweighted_q_dots: dict[int, float] = {}

    # Allocate contiguous flat buffers ONCE and zero them per scheme (1 NCCL call instead of 309!)
    flat_fold = torch.empty(tot_elems, dtype=torch.float32, device=device)
    flat_a = torch.empty(tot_elems, dtype=torch.float32, device=device)
    flat_b = torch.empty(tot_elems, dtype=torch.float32, device=device)
    flat_bcast = torch.empty(tot_elems, dtype=torch.float32, device=device)
    fold_views = [flat_fold[s:e].view(tracked[i][1].shape) for i, (s, e) in enumerate(param_offsets)]
    a_views = [flat_a[s:e].view(tracked[i][1].shape) for i, (s, e) in enumerate(param_offsets)]
    b_views = [flat_b[s:e].view(tracked[i][1].shape) for i, (s, e) in enumerate(param_offsets)]

    ckpt_enabled = False
    for scheme in SCHEMES:
        flat_fold.zero_()
        flat_a.zero_()
        flat_b.zero_()
        raw_sq = torch.zeros(n_tracked, dtype=torch.float64, device=device)
        local_loss = torch.zeros((), dtype=torch.float64, device=device)
        local_q_wsum: list[tuple[int, float, float, float]] = []

        for qi, (full_ids, p_len, _) in local_items:
            need_ckpt = len(full_ids) > FAST_CKPT_THRESHOLD
            if need_ckpt and not ckpt_enabled:
                student.train()
                student.gradient_checkpointing_enable()
                ckpt_enabled = True
            elif not need_ckpt and ckpt_enabled:
                student.gradient_checkpointing_disable()
                student.eval()
                ckpt_enabled = False

            prim = local_prims[qi]
            w_tok = build_token_weights(
                scheme,
                prim,
                b_r=b_r,
                b_rkl=b_rkl,
                b_ratio=b_ratio,
                tau_delta=tau_delta,
                mean_len=mean_len,
            )
            loss_val = float((prim["rkl"] * w_tok).sum().item())
            local_loss = local_loss + loss_val

            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            student.zero_grad(set_to_none=True)
            sh = student.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
            grad_sh = prim["d_hidden"].to(device) * w_tok.to(device=device, dtype=sh.dtype).unsqueeze(-1)
            sh.backward(grad_sh)
            del inp, sh, grad_sh

            is_a = qi < half
            target_ab = a_views if is_a else b_views
            with torch.no_grad():
                grads = [p.grad.float() for _, p, _ in tracked]
                torch._foreach_add_(fold_views, grads)
                torch._foreach_add_(target_ab, grads)
                norms = torch._foreach_norm(grads)
                g_sq_vec = torch.stack([x.double() * x.double() for x in norms])
                raw_sq.add_(g_sq_vec)
                bb_gn2 = float(g_sq_vec.sum().item())
                ret_frac = float((w_tok > 0.01 * w_tok.max()).float().mean().item())
                local_q_wsum.append((qi, float(w_tok.sum().item()), bb_gn2, ret_frac))
                del grads, norms, g_sq_vec

        # Gather per-question stats via pure GPU tensor all_gather (no pickle/all_gather_object!)
        local_q_mat = torch.tensor(local_q_wsum, dtype=torch.float64, device=device)
        if world_size > 1:
            g_qmats = [torch.empty_like(local_q_mat) for _ in range(world_size)]
            dist.all_gather(g_qmats, local_q_mat)
            all_q_rows = torch.cat(g_qmats, dim=0).cpu().tolist()
        else:
            all_q_rows = local_q_mat.cpu().tolist()
        all_qinfo = [(int(r[0]), r[1], r[2], r[3]) for r in all_q_rows]

        # Exact 8-fold squared norm list
        fold_sq_bb = float(raw_sq.sum().item())
        all_fold_sq_t = torch.tensor([fold_sq_bb], dtype=torch.float64, device=device)
        if world_size > 1:
            fold_sq_list_t = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world_size)]
            dist.all_gather(fold_sq_list_t, all_fold_sq_t)
            fold_sq_list = [float(x.item()) for x in fold_sq_list_t]
        else:
            fold_sq_list = [fold_sq_bb]

        # Single-call flat-buffer all_reduce (2 NCCL calls instead of 620!)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(raw_sq, op=dist.ReduceOp.SUM)
            dist.all_reduce(flat_a, op=dist.ReduceOp.SUM)
            dist.all_reduce(flat_b, op=dist.ReduceOp.SUM)

        # Single-call flat-buffer 8x8 fold Gram matrix (8 NCCL calls instead of 2,472!)
        fold_gram = [[0.0] * world_size for _ in range(world_size)]
        for src in range(world_size):
            if rank == src:
                flat_bcast.copy_(flat_fold)
            if world_size > 1:
                dist.broadcast(flat_bcast, src=src)
            dot_local = float(torch.dot(flat_fold, flat_bcast).item())
            dt = torch.tensor([dot_local], dtype=torch.float64, device=device)
            if world_size > 1:
                dts = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world_size)]
                dist.all_gather(dts, dt)
                for dst in range(world_size):
                    fold_gram[src][dst] = float(dts[dst].item())
            else:
                fold_gram[0][0] = dot_local

        # Cache mean backbone gradient on CPU for uniform & globalnorm
        if scheme == "uniform":
            if rank == 0:
                base_mu_bb_cpu = (flat_a + flat_b).cpu()
            for qi, _, bb_gn2, _ in all_qinfo:
                unweighted_q_norms[qi] = bb_gn2
            for f_idx in range(world_size):
                unweighted_q_dots[f_idx] = sum(fold_gram[f_idx][j] for j in range(world_size) if j != f_idx)
        elif scheme == "globalnorm" and rank == 0:
            global_mu_bb_cpu = (flat_a + flat_b).cpu()

        if rank == 0:
            raw_sq_cpu = raw_sq.cpu().tolist()
            na2 = [float((a * a).sum().item()) for a in a_views]
            nb2 = [float((b * b).sum().item()) for b in b_views]
            dab = [float((a * b).sum().item()) for a, b in zip(a_views, b_views, strict=True)]
            nall2 = [na2[i] + nb2[i] + 2.0 * dab[i] for i in range(n_tracked)]

            def agg(
                indices: list[int],
                _sq: list[float] = raw_sq_cpu,
                _all2: list[float] = nall2,
                _a2: list[float] = na2,
                _b2: list[float] = nb2,
                _ab: list[float] = dab,
            ) -> dict:
                return finalize_metrics(
                    sum(_sq[i] for i in indices),
                    sum(_all2[i] for i in indices),
                    sum(_a2[i] for i in indices),
                    sum(_b2[i] for i in indices),
                    sum(_ab[i] for i in indices),
                    n_q,
                )

            bb_m = agg(bb_idx)
            jk = jackknife_ci(fold_gram, fold_sq_list, n_q // world_size)
            scheme_jk_vals[scheme] = jk["fold_vals"]

            cur_mu_flat = flat_a + flat_b
            cur_mu_norm = float(cur_mu_flat.norm().item())

            def _cos_against(
                ref_cpu: torch.Tensor | None,
                same_scheme: bool,
                _cur: torch.Tensor = cur_mu_flat,
                _cn: float = cur_mu_norm,
            ) -> float:
                if same_scheme or ref_cpu is None:
                    return 1.0
                ref_gpu = ref_cpu.to(device)
                val = float(torch.dot(_cur, ref_gpu).item()) / (_cn * float(ref_gpu.norm().item()) + 1e-30)
                del ref_gpu
                return val

            cos_vs_base = _cos_against(base_mu_bb_cpu, scheme == "uniform")
            cos_vs_global = _cos_against(global_mu_bb_cpu, scheme == "globalnorm")
            del cur_mu_flat

            gn2_vals = [x[2] for x in all_qinfo]
            q_ess = (sum(gn2_vals) ** 2) / (len(gn2_vals) * sum(v * v for v in gn2_vals) + 1e-30)
            ret_mean = sum(x[3] for x in all_qinfo) / len(all_qinfo)

            layers_d = {}
            for gname in GROUP_NAMES:
                g_idx = [i for i, gi in enumerate(param_gidx) if gi == group_to_idx[gname]]
                if g_idx:
                    layers_d[gname] = agg(g_idx)["D"]

            delta_vs_uniform = (
                paired_jackknife_diff(
                    jk["fold_vals"],
                    scheme_jk_vals["uniform"],
                    bb_m["D"],
                    scheme_results["uniform"]["bb_D"],
                )
                if "uniform" in scheme_jk_vals and scheme != "uniform"
                else {"delta": 0.0, "se": 0.0, "ci95": [0.0, 0.0], "sig_95": False}
            )
            delta_vs_globalnorm = (
                paired_jackknife_diff(
                    jk["fold_vals"],
                    scheme_jk_vals["globalnorm"],
                    bb_m["D"],
                    scheme_results["globalnorm"]["bb_D"],
                )
                if "globalnorm" in scheme_jk_vals and scheme != "globalnorm"
                else {"delta": 0.0, "se": 0.0, "ci95": [0.0, 0.0], "sig_95": False}
            )

            scheme_results[scheme] = {
                "loss": float(local_loss.item()) / n_q,
                "bb_D": bb_m["D"],
                "bb_B_noise": bb_m["B_noise"],
                "bb_32v32": bb_m["cos_32v32"],
                "bb_half_split_cos": bb_m["cos_32v32"],
                "half_split_size": half,
                "bb_signal_norm2": bb_m["signal_norm2"],
                "bb_E_g_norm2": bb_m["E_norm2"],
                "jk_se": jk["jk_se"],
                "ci95": [jk["ci95_lo"], jk["ci95_hi"]],
                "delta_vs_uniform": delta_vs_uniform,
                "delta_vs_globalnorm": delta_vs_globalnorm,
                "q_grad_ess_frac": q_ess,
                "retained_tok_frac": ret_mean,
                "cos_vs_uniform": cos_vs_base,
                "cos_vs_globalnorm": cos_vs_global,
                "layers_D": layers_d,
            }
            print(
                f"[batch_weighting] {spec['name']} (N={n_q}) | {scheme:22s} | "
                f"D={bb_m['D']:+.4f} ±{1.96 * jk['jk_se']:.4f} | "
                f"Δu={delta_vs_uniform['delta']:+.4f}±{1.96 * delta_vs_uniform['se']:.4f} | "
                f"{half}v{half}={bb_m['cos_32v32']:+.3f} | ESS={q_ess:.2f} | "
                f"ret={ret_mean * 100:4.1f}% | cos_u={cos_vs_base:+.3f}",
                flush=True,
            )

        del raw_sq

    del flat_fold, flat_a, flat_b, flat_bcast, fold_views, a_views, b_views

    out = None
    if rank == 0:
        # Backfill uniform's paired delta & cosine against globalnorm once globalnorm has run
        if "uniform" in scheme_results and "globalnorm" in scheme_results:
            scheme_results["uniform"]["delta_vs_globalnorm"] = paired_jackknife_diff(
                scheme_jk_vals["uniform"],
                scheme_jk_vals["globalnorm"],
                scheme_results["uniform"]["bb_D"],
                scheme_results["globalnorm"]["bb_D"],
            )
            scheme_results["uniform"]["cos_vs_globalnorm"] = scheme_results["globalnorm"]["cos_vs_uniform"]
        # Per-question anatomy correlations (vs ||g_i||^2)
        gn2_list = [unweighted_q_norms[r["qi"]] for r in all_stats]
        feat_keys = (
            "len",
            "mean_rkl",
            "max_rkl",
            "sum_r",
            "sum_rkl",
            "sum_ratio",
            "mean_ent",
            "mean_delta",
            "max_delta",
        )
        corrs = {feat: pearson_r([r[feat] for r in all_stats], gn2_list) for feat in feat_keys}
        out = {
            "meta": {**seq_meta, "name": spec["name"], "student": spec["student"], "elapsed_s": time.time() - t0},
            "calibration": {"b_r": b_r, "b_rkl": b_rkl, "b_ratio": b_ratio, "tau_delta": tau_delta},
            "anatomy": {
                "tok_delta_ess_frac": tok_ess_frac,
                "q_grad_ess_frac": scheme_results["uniform"]["q_grad_ess_frac"],
                "corr_with_q_grad_norm2": corrs,
            },
            "schemes": scheme_results,
        }

    del student, local_prims, base_mu_bb_cpu, global_mu_bb_cpu
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON list of node specs")
    parser.add_argument("--teacher", required=True, help="Shared teacher HF path")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    specs = json.loads(pathlib.Path(args.config).read_text())
    teacher = load_student_model(args.teacher, None, device)
    teacher.eval()
    t_w = teacher.lm_head.weight.detach().clone()
    t_b = teacher.lm_head.bias.detach().clone() if teacher.lm_head.bias is not None else None

    results: dict[str, dict] = {}
    out_path = pathlib.Path(args.out)
    if rank == 0 and out_path.exists():
        results = json.loads(out_path.read_text())

    for spec in specs:
        res = probe_node(spec, teacher, t_w, t_b, rank, world_size, device)
        if rank == 0 and res is not None:
            results[spec["name"]] = res
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        if world_size > 1:
            dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
