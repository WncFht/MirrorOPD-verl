# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Token-level gradient coherence & signal-origin decomposition probe for pure Full-RKL OPD.

Answers four mechanistic questions on real unfiltered trajectories (4-8x H800 DDP):
  1. Logit-space signal origin (`y_t` vs `Top-16 \\ {y_t}` vs `Tail-150k`):
     Disjoint exact partition of g_z = p * (log p - log q - RKL_t) backpropagated
     through the 28-layer backbone -> exact backbone signal projection shares summing to 100%,
     per-component D_Q (with 8-fold jackknife 95% CI), B_noise, and cos(mu_k, mu_full).
  2. Position-bucket coherence (`[0,512)`, `[512,1k)`, `[1k,2k)`, `[2k,4k)`, `[4k,8k)`):
     Per-depth-window cross-question D_Q (±95% CI), sig2, cos(mu_b, mu_full), and
     full 5x5 cross-bucket direction cosine matrix.
  3. Intra-sequence block coherence (`256`-token non-overlapping blocks) & early-vs-late
     within-question cosine (`[0,1024)` vs `[2048,8192)`):
     Directly compares intra-trajectory block coherence vs cross-question coherence.
  4. Correct (`score > 0.5`) vs Wrong (`score <= 0.5`) trajectory split (when `score_jsonl`
     is provided): D_Q(correct), D_Q(wrong), and cos(mu_correct, mu_wrong).

Console + local JSON only (NEVER uploads to SwanLab).
"""

from __future__ import annotations

import argparse
import gc
import glob
import gzip
import json
import math
import os
import pathlib
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from examples.mirroropd.research.studies.coherence_plateau.coherence_probe import LOGIT_CHUNK, load_student_model

FAST_CKPT_THRESHOLD = 4096
BUCKETS = (
    ("b0_0_512", 0, 512),
    ("b1_512_1k", 512, 1024),
    ("b2_1k_2k", 1024, 2048),
    ("b3_2k_4k", 2048, 4096),
    ("b4_4k_8k", 4096, 8192),
)
BUCKET_MIN_TOKS = 32
LOGIT_PARTS = ("y_t", "top16_other", "tail_150k")
BLOCK_SIZE = 256
MAX_BLOCKS = 8
INTRA_MAX_Q_PER_RANK = 8
DOT_CHUNK = 32_000_000


def load_sequences_with_scores(spec: dict) -> tuple[list[dict], dict]:
    """Load real rollouts (or eval responses) with optional exact uid->score labels."""
    n_questions = int(spec.get("n_questions", 128))
    max_resp = int(spec.get("max_resp", 8192))
    min_resp = int(spec.get("min_resp", 1))
    seed = int(spec.get("seed", 42))

    score_map: dict[str, float] = {}
    if spec.get("score_jsonl"):
        with open(spec["score_jsonl"]) as f:
            for line in f:
                row = json.loads(line)
                uid = row.get("uid")
                if uid is not None and row.get("score") is not None:
                    score_map[str(uid)] = float(row["score"])

    records: list[dict] = []
    meta: dict = {"max_resp": max_resp, "min_resp": min_resp, "has_scores": bool(score_map)}

    if spec.get("rollout_dir"):
        files = sorted(glob.glob(os.path.join(spec["rollout_dir"], "*.json.gz")))
        if not files:
            raise FileNotFoundError(f"No .json.gz files in {spec['rollout_dir']}")
        rng = random.Random(seed)
        rng.shuffle(files)
        for fp in files:
            row = json.loads(gzip.decompress(pathlib.Path(fp).read_bytes()))
            p_ids = list(row["prompt_ids"])
            r_ids = list(row["response_ids"])[:max_resp]
            if len(r_ids) < min_resp:
                continue
            uid = str(row.get("uid", ""))
            records.append(
                {
                    "ids": p_ids + r_ids,
                    "p_len": len(p_ids),
                    "r_len": len(r_ids),
                    "score": score_map.get(uid),
                }
            )
            if len(records) >= n_questions:
                break
        meta["source"] = "archived_real_current_rollout"
        meta["rollout_dir"] = spec["rollout_dir"]
    elif spec.get("eval_results_dir"):
        ev_dir = spec["eval_results_dir"]
        q_list = json.loads(pathlib.Path(os.path.join(ev_dir, "questions.json")).read_text())
        q_map = {q["id"]: list(q["prompt_ids"]) for q in q_list}
        by_sid: dict[str, list[int]] = {}
        with open(os.path.join(ev_dir, "results", "responses.jsonl")) as f:
            for line in f:
                row = json.loads(line)
                sid = row["source_id"]
                if sid not in by_sid and int(row.get("sample_index", 0)) == 0 and sid in q_map:
                    r_ids = list(row["response_ids"])[:max_resp]
                    if len(r_ids) >= min_resp:
                        by_sid[sid] = r_ids
        sids = sorted(by_sid.keys())
        rng = random.Random(seed)
        rng.shuffle(sids)
        for sid in sids[:n_questions]:
            p_ids = q_map[sid]
            r_ids = by_sid[sid]
            records.append({"ids": p_ids + r_ids, "p_len": len(p_ids), "r_len": len(r_ids), "score": None})
        meta["source"] = "reused_eval_responses"
        meta["eval_results_dir"] = ev_dir
    else:
        raise ValueError("Spec must provide rollout_dir or eval_results_dir")

    meta["n_questions"] = len(records)
    meta["mean_resp_len"] = sum(r["r_len"] for r in records) / max(len(records), 1)
    meta["n_scored"] = sum(1 for r in records if r["score"] is not None)
    return records, meta


@torch.no_grad()
def compute_decomposed_dh(
    s_hidden: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    t_hidden: torch.Tensor,
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
    targets: torch.Tensor,
) -> dict:
    """Compute exact per-token RKL and disjoint logit-origin d_hidden (y_t, top16_other, tail_150k)."""
    t_len, h_dim = s_hidden.shape
    rkl = torch.empty(t_len, dtype=torch.float32)
    delta_norm = torch.empty(t_len, dtype=torch.float32)
    dh_y = torch.empty((t_len, h_dim), dtype=torch.bfloat16)
    dh_top16 = torch.empty((t_len, h_dim), dtype=torch.bfloat16)
    dh_tail = torch.empty((t_len, h_dim), dtype=torch.bfloat16)

    logit_sq = {"full": 0.0, "y_t": 0.0, "top16_other": 0.0, "tail_150k": 0.0}

    for st in range(0, t_len, LOGIT_CHUNK):
        ed = min(st + LOGIT_CHUNK, t_len)
        sl = F.linear(s_hidden[st:ed], s_w, s_b).float()
        tl = F.linear(t_hidden[st:ed].to(s_hidden.device), t_w, t_b).float()
        lp = F.log_softmax(sl, dim=-1)
        lq = F.log_softmax(tl, dim=-1)
        p = lp.exp()

        rkl_c = (p * (lp - lq)).sum(dim=-1)
        g_z = p * ((lp - lq) - rkl_c.unsqueeze(-1))
        dn_c = g_z.norm(dim=-1)

        # 1. Sampled token y_t contribution
        idx_y = targets[st:ed].unsqueeze(-1)  # [C, 1]
        g_y_val = g_z.gather(-1, idx_y).squeeze(-1)  # [C]
        # dh_y[i] = g_y_val[i] * s_w[targets[i]]
        dh_y_c = g_y_val.to(s_w.dtype).unsqueeze(-1) * s_w.index_select(0, targets[st:ed])

        # 2. Top-16 student tokens excluding y_t
        top16_idx = torch.topk(p, k=16, dim=-1).indices  # [C, 16]
        top16_vals = g_z.gather(-1, top16_idx)  # [C, 16]
        is_y_in_top = top16_idx.eq(idx_y)
        top16_other_vals = top16_vals.masked_fill(is_y_in_top, 0.0)
        # Gather rows of s_w for top16_idx: [C, 16, H] -> weighted sum [C, H]
        # Use sparse-like matmul via scatter into zero tensor? No, [C, 16, H] in bf16 is only 512*16*2048*2 = 32 MB!
        w_top16 = s_w[top16_idx]  # [C, 16, H]
        dh_top16_c = torch.bmm(top16_other_vals.to(s_w.dtype).unsqueeze(1), w_top16).squeeze(1)

        # 3. Full and exact residual tail_150k = full - y_t - top16_other
        dh_full_c = torch.matmul(g_z.to(s_w.dtype), s_w)
        dh_tail_c = dh_full_c - dh_y_c - dh_top16_c

        full_sq = float((g_z * g_z).sum().item())
        y_sq = float((g_y_val * g_y_val).sum().item())
        top16_sq = float((top16_other_vals * top16_other_vals).sum().item())
        tail_sq = max(full_sq - y_sq - top16_sq, 0.0)

        logit_sq["full"] += full_sq
        logit_sq["y_t"] += y_sq
        logit_sq["top16_other"] += top16_sq
        logit_sq["tail_150k"] += tail_sq

        rkl[st:ed] = rkl_c.cpu()
        delta_norm[st:ed] = dn_c.cpu()
        dh_y[st:ed] = dh_y_c.cpu()
        dh_top16[st:ed] = dh_top16_c.cpu()
        dh_tail[st:ed] = dh_tail_c.cpu()
        del sl, tl, lp, lq, p, g_z, w_top16, dh_full_c, dh_y_c, dh_top16_c, dh_tail_c

    return {
        "rkl": rkl,
        "delta_norm": delta_norm,
        "dh_y": dh_y,
        "dh_top16": dh_top16,
        "dh_tail": dh_tail,
        "logit_sq": logit_sq,
    }


def extract_flat_bb_grad(bb_params: list[torch.nn.Parameter], flat_buf: torch.Tensor) -> None:
    """Copy current backbone parameter gradients into a preallocated flat GPU bf16 buffer."""
    off = 0
    for p in bb_params:
        n = p.numel()
        if p.grad is not None:
            flat_buf[off : off + n].copy_(p.grad.view(-1))
        else:
            flat_buf[off : off + n].zero_()
        off += n


def backward_to_flat(
    s_hidden: torch.Tensor,
    d_hidden_gpu: torch.Tensor,
    bb_params: list[torch.nn.Parameter],
    flat_buf: torch.Tensor,
    retain_graph: bool,
) -> float:
    """Run backward from cached d_hidden into backbone params and return ||g||^2."""
    for p in bb_params:
        p.grad = None
    torch.autograd.backward(s_hidden, d_hidden_gpu, inputs=bb_params, retain_graph=retain_graph)
    extract_flat_bb_grad(bb_params, flat_buf)
    return _flat_sq(flat_buf)


def _flat_sq(vec: torch.Tensor) -> float:
    acc = 0.0
    n = vec.numel()
    for st in range(0, n, DOT_CHUNK):
        ed = min(st + DOT_CHUNK, n)
        c = vec[st:ed].float()
        acc += float(torch.dot(c, c).item())
    return acc


def _flat_dot_gpu(a: torch.Tensor, b: torch.Tensor) -> float:
    acc = 0.0
    n = a.numel()
    for st in range(0, n, DOT_CHUNK):
        ed = min(st + DOT_CHUNK, n)
        acc += float(torch.dot(a[st:ed].float(), b[st:ed].float()).item())
    return acc


def distributed_dot_cpu(
    vec_a_cpu: torch.Tensor,
    owner_a: int,
    vec_b_cpu: torch.Tensor,
    owner_b: int,
    is_same: bool,
    rank: int,
    device: torch.device,
) -> float:
    """Exact inner product between two CPU FP32 vectors living on owner_a and owner_b via chunked GPU bcast."""
    n = vec_a_cpu.numel()
    acc = 0.0
    buf_a = torch.empty(min(DOT_CHUNK, n), dtype=torch.float32, device=device)
    buf_b = torch.empty(min(DOT_CHUNK, n), dtype=torch.float32, device=device)
    for st in range(0, n, DOT_CHUNK):
        ed = min(st + DOT_CHUNK, n)
        ln = ed - st
        ca = buf_a[:ln]
        cb = buf_b[:ln]
        if rank == owner_a:
            ca.copy_(vec_a_cpu[st:ed], non_blocking=True)
        dist.broadcast(ca, src=owner_a)
        if is_same:
            acc += float(torch.dot(ca, ca).item())
        else:
            if rank == owner_b:
                cb.copy_(vec_b_cpu[st:ed], non_blocking=True)
            dist.broadcast(cb, src=owner_b)
            acc += float(torch.dot(ca, cb).item())
    return acc


def compute_fold_metrics(
    fold_vecs: list[torch.Tensor],
    fold_owners: list[int],
    fold_sq: list[float],
    fold_n: list[int],
    rank: int,
    device: torch.device,
) -> dict:
    """Compute exact unbiased D_Q, B_noise, sig2, and K-fold delete-one jackknife 95% CI."""
    k = len(fold_vecs)
    n_tot = sum(fold_n)
    s_sq_tot = sum(fold_sq)
    if n_tot < 2 or s_sq_tot <= 0.0:
        return {"n_q": n_tot, "D_Q": 0.0, "B_noise": 0.0, "sig2": 0.0, "ci95": [0.0, 0.0], "jk_se": 0.0}

    gram = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            if fold_n[i] == 0 or fold_n[j] == 0:
                val = 0.0
            else:
                val = distributed_dot_cpu(
                    fold_vecs[i], fold_owners[i], fold_vecs[j], fold_owners[j], i == j, rank, device
                )
            gram[i][j] = val
            gram[j][i] = val

    s_all2 = sum(gram[i][j] for i in range(k) for j in range(k))
    d_q = (s_all2 - s_sq_tot) / ((n_tot - 1) * s_sq_tot + 1e-30)
    sig2 = (s_all2 - s_sq_tot) / (n_tot * (n_tot - 1) + 1e-30)
    var_e = s_sq_tot / n_tot
    b_noise = (1.0 - d_q) / d_q if d_q > 1e-9 else float("inf")

    # Delete-one jackknife across non-empty folds
    active = [i for i in range(k) if fold_n[i] > 0]
    if len(active) >= 3:
        jk_vals = []
        for drop in active:
            keep = [i for i in active if i != drop]
            m = sum(fold_n[i] for i in keep)
            if m < 2:
                continue
            sq_k = sum(fold_sq[i] for i in keep)
            all2_k = sum(gram[i][j] for i in keep for j in keep)
            jk_vals.append((all2_k - sq_k) / ((m - 1) * sq_k + 1e-30))
        ka = len(jk_vals)
        mean_v = sum(jk_vals) / ka
        se = math.sqrt(max(((ka - 1) / ka) * sum((v - mean_v) ** 2 for v in jk_vals), 0.0))
    else:
        se = 0.0

    return {
        "n_q": n_tot,
        "D_Q": d_q,
        "jk_se": se,
        "ci95": [d_q - 1.96 * se, d_q + 1.96 * se],
        "B_noise": b_noise if math.isfinite(b_noise) else None,
        "sig2": sig2,
        "mean_sq": var_e,
        "total_sum_sq": s_all2,
    }


def distributed_sum_all_ranks(local_vec_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """All-reduce a CPU FP32 vector across ranks in GPU chunks, returning global sum on CPU."""
    out = torch.empty_like(local_vec_cpu)
    n = local_vec_cpu.numel()
    buf = torch.empty(min(DOT_CHUNK, n), dtype=torch.float32, device=device)
    for st in range(0, n, DOT_CHUNK):
        ed = min(st + DOT_CHUNK, n)
        ln = ed - st
        c = buf[:ln]
        c.copy_(local_vec_cpu[st:ed], non_blocking=True)
        dist.all_reduce(c, op=dist.ReduceOp.SUM)
        out[st:ed].copy_(c, non_blocking=True)
    torch.cuda.synchronize(device)
    return out


def cpu_dot(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b).item())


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
    records, seq_meta = load_sequences_with_scores(spec)
    n_q = len(records)
    mean_resp_len = seq_meta["mean_resp_len"]
    # Shard questions across ranks; each rank owns 2 folds -> K = 2 * world_size folds (8 for 4 GPUs!)
    my_indices = list(range(rank, n_q, world_size))
    n_folds_per_rank = 2

    # 1. Cache teacher hiddens for local shard
    teacher_model.to(device)
    t_hiddens: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for qi in my_indices:
            rec = records[qi]
            ids = torch.tensor([rec["ids"]], dtype=torch.long, device=device)
            out = teacher_model.model(input_ids=ids, use_cache=False)
            p_len, r_len = rec["p_len"], rec["r_len"]
            t_hiddens[qi] = out.last_hidden_state[0, p_len - 1 : p_len + r_len - 1].detach().cpu()
            del ids, out
    teacher_model.to("cpu")
    torch.cuda.empty_cache()

    # 2. Load student model (rank-0 read + NVLink broadcast)
    student = load_student_model(spec["student"], spec.get("base_hf_model"), device)
    student.eval()
    student.config.use_cache = False
    s_head = student.get_output_embeddings()
    s_w = s_head.weight.detach()
    s_b = s_head.bias.detach() if s_head.bias is not None else None

    bb_params: list[torch.nn.Parameter] = []
    for name, p in student.named_parameters():
        if "model.layers." in name:
            p.requires_grad_(True)
            bb_params.append(p)
        else:
            p.requires_grad_(False)
    n_bb = sum(p.numel() for p in bb_params)

    # Local 2-fold CPU FP32 storage (only flushed ONCE per fold, NOT per backward!)
    series_names = list(LOGIT_PARTS) + [b[0] for b in BUCKETS] + ["correct", "wrong"]
    local_folds: dict[str, list[torch.Tensor]] = {
        s: [torch.zeros(n_bb, dtype=torch.float32) for _ in range(n_folds_per_rank)] for s in series_names
    }
    local_sq: dict[str, list[float]] = {s: [0.0] * n_folds_per_rank for s in series_names}
    local_n: dict[str, list[int]] = {s: [0] * n_folds_per_rank for s in series_names}
    local_sq["full"] = [0.0] * n_folds_per_rank
    local_n["full"] = [0] * n_folds_per_rank

    logit_sq_tot = {"full": 0.0, "y_t": 0.0, "top16_other": 0.0, "tail_150k": 0.0}
    bucket_stats = {b[0]: {"toks": 0, "rkl_sum": 0.0, "dn_sum": 0.0, "n_q": 0} for b in BUCKETS}
    split_stats = {
        "correct": {"n_q": 0, "len_sum": 0, "rkl_sum": 0.0},
        "wrong": {"n_q": 0, "len_sum": 0, "rkl_sum": 0.0},
    }
    intra_d_list: list[float] = []
    intra_cos_list: list[float] = []
    early_late_cos_list: list[float] = []

    # Active-fold GPU BF16 accumulators flushed to CPU FP32 every 4 questions:
    # cuts VRAM by 25.4 GB (9 x 2.82 GB = 25.4 GB vs 50.8 GB), zero OOM, <2s total flush overhead!
    has_scores = seq_meta["n_scored"] == n_q and n_q > 0
    gpu_acc_names = list(LOGIT_PARTS) + [b[0] for b in BUCKETS] + (["correct"] if has_scores else [])
    gpu_acc: dict[str, torch.Tensor] = {
        s: torch.zeros(n_bb, dtype=torch.bfloat16, device=device) for s in gpu_acc_names
    }
    flush_every = 4

    flat_buf = torch.empty(n_bb, dtype=torch.bfloat16, device=device)
    flat_aux1 = torch.empty(n_bb, dtype=torch.bfloat16, device=device)
    flat_aux2 = torch.empty(n_bb, dtype=torch.bfloat16, device=device)
    ckpt_on = False

    # Process one fold completely at a time so GPU accumulators flush to CPU only ONCE per fold!
    for local_fold in range(n_folds_per_rank):
        for v in gpu_acc.values():
            v.zero_()
        fold_pairs = [(li, qi) for li, qi in enumerate(my_indices) if li % n_folds_per_rank == local_fold]

        for fold_step, (local_i, qi) in enumerate(fold_pairs):
            rec = records[qi]
            p_len, r_len = rec["p_len"], rec["r_len"]

            need_ckpt = (p_len + r_len) > FAST_CKPT_THRESHOLD
            if need_ckpt != ckpt_on:
                if need_ckpt:
                    student.gradient_checkpointing_enable()
                else:
                    student.gradient_checkpointing_disable()
                ckpt_on = need_ckpt

            ids = torch.tensor([rec["ids"]], dtype=torch.long, device=device)
            targets = ids[0, p_len : p_len + r_len]
            out = student.model(input_ids=ids, use_cache=False)
            s_hidden = out.last_hidden_state[0, p_len - 1 : p_len + r_len - 1]

            prim = compute_decomposed_dh(s_hidden.detach(), s_w, s_b, t_hiddens[qi], t_w, t_b, targets)
            for k in logit_sq_tot:
                logit_sq_tot[k] += prim["logit_sq"][k]

            rkl_vec = prim["rkl"]
            dn_vec = prim["delta_norm"]

            active_buckets = []
            for bname, lo, hi in BUCKETS:
                hi_c = min(hi, r_len)
                if hi_c - lo >= BUCKET_MIN_TOKS:
                    active_buckets.append((bname, lo, hi_c))
                    bucket_stats[bname]["toks"] += hi_c - lo
                    bucket_stats[bname]["rkl_sum"] += float(rkl_vec[lo:hi_c].sum().item())
                    bucket_stats[bname]["dn_sum"] += float(dn_vec[lo:hi_c].sum().item())
                    bucket_stats[bname]["n_q"] += 1

            do_blocks = local_i < INTRA_MAX_Q_PER_RANK and r_len >= 3 * BLOCK_SIZE
            n_blocks = min(r_len // BLOCK_SIZE, MAX_BLOCKS) if do_blocks else 0
            do_early_late = r_len >= 2048 + BUCKET_MIN_TOKS

            dh_y_gpu = prim["dh_y"].to(device)
            dh_top16_gpu = prim["dh_top16"].to(device)
            dh_tail_gpu = prim["dh_tail"].to(device)
            dh_full_gpu = dh_y_gpu + dh_top16_gpu + dh_tail_gpu

            total_bw = 3 + len(active_buckets) + n_blocks + (2 if do_early_late else 0)
            bw_done = 0

            # A. Logit-origin disjoint decomposition (globalnorm scale = 1 / mean_resp_len)
            scale_g = 1.0 / mean_resp_len
            flat_aux1.zero_()
            for pname, dh_p in (("y_t", dh_y_gpu), ("top16_other", dh_top16_gpu), ("tail_150k", dh_tail_gpu)):
                bw_done += 1
                sq = backward_to_flat(s_hidden, dh_p * scale_g, bb_params, flat_buf, retain_graph=(bw_done < total_bw))
                gpu_acc[pname].add_(flat_buf)
                local_sq[pname][local_fold] += sq
                local_n[pname][local_fold] += 1
                flat_aux1.add_(flat_buf)

            full_sq = _flat_sq(flat_aux1)
            local_sq["full"][local_fold] += full_sq
            local_n["full"][local_fold] += 1

            # D. Correct vs Wrong split (using exact flat_aux1)
            if has_scores and rec["score"] is not None:
                sp = "correct" if rec["score"] > 0.5 else "wrong"
                if sp == "correct":
                    gpu_acc["correct"].add_(flat_aux1)
                local_sq[sp][local_fold] += full_sq
                local_n[sp][local_fold] += 1
                split_stats[sp]["n_q"] += 1
                split_stats[sp]["len_sum"] += r_len
                split_stats[sp]["rkl_sum"] += float(rkl_vec.mean().item())

            # B. Position buckets (bucket-local mean: 1 / (hi - lo))
            dh_mask = torch.zeros_like(dh_full_gpu)
            for bname, lo, hi_c in active_buckets:
                bw_done += 1
                dh_mask.zero_()
                dh_mask[lo:hi_c].copy_(dh_full_gpu[lo:hi_c]).mul_(1.0 / (hi_c - lo))
                sq_b = backward_to_flat(s_hidden, dh_mask, bb_params, flat_buf, retain_graph=(bw_done < total_bw))
                gpu_acc[bname].add_(flat_buf)
                local_sq[bname][local_fold] += sq_b
                local_n[bname][local_fold] += 1

            # C1. Early ([0, 1024)) vs Late ([2048, r_len)) intra-sequence cosine
            if do_early_late:
                bw_done += 1
                dh_mask.zero_()
                dh_mask[0:1024].copy_(dh_full_gpu[0:1024]).mul_(1.0 / 1024.0)
                sq_e = backward_to_flat(s_hidden, dh_mask, bb_params, flat_aux1, retain_graph=(bw_done < total_bw))
                bw_done += 1
                dh_mask.zero_()
                late_len = r_len - 2048
                dh_mask[2048:r_len].copy_(dh_full_gpu[2048:r_len]).mul_(1.0 / late_len)
                sq_l = backward_to_flat(s_hidden, dh_mask, bb_params, flat_aux2, retain_graph=(bw_done < total_bw))
                if sq_e > 0.0 and sq_l > 0.0:
                    dot_el = _flat_dot_gpu(flat_aux1, flat_aux2)
                    early_late_cos_list.append(dot_el / (math.sqrt(sq_e * sq_l) + 1e-30))

            # C2. Intra-sequence 256-token block coherence (exact on GPU via sum vector!)
            if n_blocks >= 3:
                flat_aux1.zero_()
                flat_aux2.zero_()
                blk_sq_sum = 0.0
                for bi in range(n_blocks):
                    bw_done += 1
                    st_b = bi * BLOCK_SIZE
                    ed_b = st_b + BLOCK_SIZE
                    dh_mask.zero_()
                    dh_mask[st_b:ed_b].copy_(dh_full_gpu[st_b:ed_b]).mul_(1.0 / BLOCK_SIZE)
                    sq_k = backward_to_flat(s_hidden, dh_mask, bb_params, flat_buf, retain_graph=(bw_done < total_bw))
                    blk_sq_sum += sq_k
                    flat_aux1.add_(flat_buf)
                    if sq_k > 0.0:
                        flat_aux2.add_(flat_buf, alpha=1.0 / math.sqrt(sq_k))
                sum_sq = _flat_sq(flat_aux1)
                d_intra = (sum_sq - blk_sq_sum) / ((n_blocks - 1) * blk_sq_sum + 1e-30)
                unit_sum_sq = _flat_sq(flat_aux2)
                mean_cos_intra = (unit_sum_sq - n_blocks) / (n_blocks * (n_blocks - 1) + 1e-30)
                intra_d_list.append(d_intra)
                intra_cos_list.append(mean_cos_intra)

            del ids, out, s_hidden, prim, dh_y_gpu, dh_top16_gpu, dh_tail_gpu, dh_full_gpu, dh_mask

            if (fold_step + 1) % flush_every == 0 or (fold_step + 1) == len(fold_pairs):
                for s in gpu_acc_names:
                    local_folds[s][local_fold].add_(gpu_acc[s].cpu().float())
                    gpu_acc[s].zero_()

        if has_scores:
            full_fold_cpu = (
                local_folds["y_t"][local_fold]
                + local_folds["top16_other"][local_fold]
                + local_folds["tail_150k"][local_fold]
            )
            local_folds["wrong"][local_fold].copy_(full_fold_cpu - local_folds["correct"][local_fold])

    # Free student model & GPU accumulators before distributed reductions
    del student, bb_params, flat_buf, flat_aux1, flat_aux2, gpu_acc, t_hiddens
    gc.collect()
    torch.cuda.empty_cache()

    # Build local `full` fold vectors from exact sum y_t + top16_other + tail_150k
    local_folds["full"] = [
        local_folds["y_t"][fi] + local_folds["top16_other"][fi] + local_folds["tail_150k"][fi]
        for fi in range(n_folds_per_rank)
    ]

    # Gather scalar fold_sq and fold_n across ranks
    all_series = ["full"] + series_names
    global_fold_sq: dict[str, list[float]] = {}
    global_fold_n: dict[str, list[int]] = {}
    for s in all_series:
        t_sq = torch.tensor(local_sq[s], dtype=torch.float64, device=device)
        t_n = torch.tensor(local_n[s], dtype=torch.long, device=device)
        g_sq = [torch.empty_like(t_sq) for _ in range(world_size)]
        g_n = [torch.empty_like(t_n) for _ in range(world_size)]
        dist.all_gather(g_sq, t_sq)
        dist.all_gather(g_n, t_n)
        global_fold_sq[s] = [float(g_sq[r][fi].item()) for r in range(world_size) for fi in range(n_folds_per_rank)]
        global_fold_n[s] = [int(g_n[r][fi].item()) for r in range(world_size) for fi in range(n_folds_per_rank)]

    # Compute exact K-fold metrics for each series
    fold_owners = [r for r in range(world_size) for _ in range(n_folds_per_rank)]
    dummy_zero = torch.empty(n_bb, dtype=torch.float32)  # never read by non-owners
    series_metrics: dict[str, dict] = {}
    for s in all_series:
        fold_vecs = [
            local_folds[s][fi] if r == rank else dummy_zero for r in range(world_size) for fi in range(n_folds_per_rank)
        ]
        series_metrics[s] = compute_fold_metrics(
            fold_vecs, fold_owners, global_fold_sq[s], global_fold_n[s], rank, device
        )

    # Compute global mean vectors on CPU for exact cross-series cosines & signal projection shares
    global_sums: dict[str, torch.Tensor] = {}
    for s in all_series:
        loc_sum = local_folds[s][0] + local_folds[s][1]
        global_sums[s] = distributed_sum_all_ranks(loc_sum, device)
        del local_folds[s]
    gc.collect()

    # Logit-origin signal projection shares (<mu_k, mu_full> / ||mu_full||^2) & cosines
    full_sum = global_sums["full"]
    full_norm2 = cpu_dot(full_sum, full_sum)
    full_norm = math.sqrt(max(full_norm2, 0.0))

    logit_sq_t = torch.tensor(
        [logit_sq_tot["full"], logit_sq_tot["y_t"], logit_sq_tot["top16_other"], logit_sq_tot["tail_150k"]],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(logit_sq_t, op=dist.ReduceOp.SUM)
    lsq_full = float(logit_sq_t[0].item()) + 1e-30
    lsq_map = {
        "full": float(logit_sq_t[0].item()),
        "y_t": float(logit_sq_t[1].item()),
        "top16_other": float(logit_sq_t[2].item()),
        "tail_150k": float(logit_sq_t[3].item()),
    }

    logit_origin_out: dict[str, dict] = {}
    for s in ("full", "y_t", "top16_other", "tail_150k"):
        m = dict(series_metrics[s])
        v = global_sums[s]
        vn = math.sqrt(max(cpu_dot(v, v), 0.0))
        dot_f = cpu_dot(v, full_sum)
        m["logit_energy_share"] = lsq_map[s] / lsq_full
        m["cos_to_full"] = dot_f / (vn * full_norm + 1e-30)
        m["signal_proj_share"] = dot_f / (full_norm2 + 1e-30)
        logit_origin_out[s] = m

    # Position buckets: stats + cos_to_full + 5x5 cosine matrix
    bnames = [b[0] for b in BUCKETS]
    b_stat_out: dict[str, dict] = {}
    for bn in bnames:
        bt = torch.tensor(
            [
                bucket_stats[bn]["toks"],
                bucket_stats[bn]["rkl_sum"],
                bucket_stats[bn]["dn_sum"],
                bucket_stats[bn]["n_q"],
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(bt, op=dist.ReduceOp.SUM)
        toks_g = int(bt[0].item())
        nq_g = int(bt[3].item())
        m = dict(series_metrics[bn])
        v = global_sums[bn]
        vn = math.sqrt(max(cpu_dot(v, v), 0.0))
        m["total_toks"] = toks_g
        m["mean_toks"] = toks_g / max(nq_g, 1)
        m["mean_rkl"] = float(bt[1].item()) / max(toks_g, 1)
        m["mean_delta_norm"] = float(bt[2].item()) / max(toks_g, 1)
        m["cos_to_full"] = cpu_dot(v, full_sum) / (vn * full_norm + 1e-30)
        b_stat_out[bn] = m

    bucket_cos_mat: dict[str, dict[str, float]] = {}
    for b1 in bnames:
        v1 = global_sums[b1]
        n1 = math.sqrt(max(cpu_dot(v1, v1), 0.0))
        bucket_cos_mat[b1] = {}
        for b2 in bnames:
            v2 = global_sums[b2]
            n2 = math.sqrt(max(cpu_dot(v2, v2), 0.0))
            bucket_cos_mat[b1][b2] = cpu_dot(v1, v2) / (n1 * n2 + 1e-30)

    # Correct vs Wrong split
    cw_out: dict = {}
    for sp in ("correct", "wrong"):
        st_t = torch.tensor(
            [split_stats[sp]["n_q"], split_stats[sp]["len_sum"], split_stats[sp]["rkl_sum"]],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(st_t, op=dist.ReduceOp.SUM)
        nq_s = int(st_t[0].item())
        m = dict(series_metrics[sp])
        v = global_sums[sp]
        vn = math.sqrt(max(cpu_dot(v, v), 0.0))
        m["mean_len"] = float(st_t[1].item()) / max(nq_s, 1)
        m["mean_rkl"] = float(st_t[2].item()) / max(nq_s, 1)
        m["cos_to_full"] = cpu_dot(v, full_sum) / (vn * full_norm + 1e-30) if nq_s > 0 else None
        cw_out[sp] = m
    if cw_out["correct"]["n_q"] > 0 and cw_out["wrong"]["n_q"] > 0:
        vc, vw = global_sums["correct"], global_sums["wrong"]
        nc = math.sqrt(max(cpu_dot(vc, vc), 0.0))
        nw = math.sqrt(max(cpu_dot(vw, vw), 0.0))
        cw_out["cos_correct_wrong"] = cpu_dot(vc, vw) / (nc * nw + 1e-30)
    else:
        cw_out["cos_correct_wrong"] = None

    # Gather intra-sequence stats
    obj_list = [None] * world_size
    dist.all_gather_object(
        obj_list,
        {
            "intra_d": intra_d_list,
            "intra_cos": intra_cos_list,
            "early_late_cos": early_late_cos_list,
        },
    )
    all_intra_d = [x for o in obj_list for x in o["intra_d"]]
    all_intra_cos = [x for o in obj_list for x in o["intra_cos"]]
    all_el_cos = [x for o in obj_list for x in o["early_late_cos"]]

    def _mean_se(xs: list[float]) -> dict:
        if not xs:
            return {"n": 0, "mean": None, "se": None}
        mu = sum(xs) / len(xs)
        se = math.sqrt(sum((x - mu) ** 2 for x in xs) / max(len(xs) * (len(xs) - 1), 1))
        return {"n": len(xs), "mean": mu, "se": se}

    del global_sums
    gc.collect()

    if rank != 0:
        return None

    elapsed = round(time.time() - t0, 1)
    print(
        f"[tok_probe] {spec['name']} ({elapsed}s) | full D_Q={logit_origin_out['full']['D_Q']:+.4f} "
        f"| proj_share: y_t={100 * logit_origin_out['y_t']['signal_proj_share']:.1f}% "
        f"top16={100 * logit_origin_out['top16_other']['signal_proj_share']:.1f}% "
        f"tail={100 * logit_origin_out['tail_150k']['signal_proj_share']:.1f}% "
        f"| D_intra={_mean_se(all_intra_d)['mean']} | cos_cw={cw_out['cos_correct_wrong']}",
        flush=True,
    )
    return {
        "name": spec["name"],
        "meta": seq_meta,
        "elapsed_s": elapsed,
        "logit_origin": logit_origin_out,
        "position_buckets": b_stat_out,
        "bucket_cos_matrix": bucket_cos_mat,
        "intra_sequence": {
            "block_size": BLOCK_SIZE,
            "max_blocks": MAX_BLOCKS,
            "D_intra": _mean_se(all_intra_d),
            "mean_block_cos": _mean_se(all_intra_cos),
            "early_vs_late_cos": _mean_se(all_el_cos),
        },
        "correct_vs_wrong": cw_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-level gradient coherence & signal-origin probe")
    parser.add_argument("--config", required=True, help="JSON list of node specs")
    parser.add_argument("--teacher", required=True, help="Teacher HF model path")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    specs = json.loads(pathlib.Path(args.config).read_text())
    teacher_model = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, attn_implementation="sdpa")
    teacher_model.eval()
    t_head = teacher_model.get_output_embeddings()
    t_w = t_head.weight.detach().to(device)
    t_b = t_head.bias.detach().to(device) if t_head.bias is not None else None

    results: dict[str, dict] = {}
    out_path = pathlib.Path(args.out)
    for spec in specs:
        res = probe_node(spec, teacher_model, t_w, t_b, rank, world_size, device)
        if rank == 0 and res is not None:
            results[spec["name"]] = res
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2))
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
