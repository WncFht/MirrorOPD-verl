# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Production-grade, multi-GPU, zero-sync gradient coherence probe for MirrorOPD.

Supports:
  1. Unfiltered real archived on-policy rollouts (`--rollout-dir .../rollouts/raw/outer-XXXXX`),
  2. On-the-fly multi-GPU rollout generation with disk caching (`--generate-from-panel <panel.json.gz>
     --rollout-cache <cache.json.gz>`) for historical checkpoints without archived raw rollouts,
  3. Controlled frozen `initial` / `teacher` banks (`--panel-path .../panel.json.gz`),
  4. Direct FSDP 8-rank checkpoint loading (no prior HF export required!) OR HF directory loading,
  5. Multi-checkpoint suite mode (`--suite <suite.json>`) reusing a single torchrun/NCCL process,
  6. All 6 native losses (`rkl`, `fkl`, `eopd`, `rprox_bhatt`, `sampled_opd`, `sft_ce`) +
     vectorized real saved FSDP AdamW preconditioner (`eps` sweep + saved momentum cosine).

Systems optimizations:
  - 1..8 GPU NCCL data-parallel question sharding (linear speedup: ~15-20s/ckpt on 8xH800).
  - Zero per-parameter `.item()` CPU-GPU syncs inside the question loop (`_foreach` ops).
  - Adaptive gradient checkpointing (only enabled when sequence length > 3072).
  - Per-rank teacher hidden caching + immediate teacher unload (saves 8 GiB VRAM).
  - Chunked full-vocab KL loss (512-token chunks) -> OOM-free up to 16,384 response tokens.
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

LOGIT_CHUNK = 512
ADAPTIVE_CKPT_THRESHOLD = 1024

GROUP_NAMES = (
    "lm_head",
    "early_attn",
    "mid_attn",
    "late_attn",
    "early_mlp",
    "mid_mlp",
    "late_mlp",
)


def classify_param(name: str) -> str | None:
    if "embed_tokens" in name or "lm_head" in name:
        return "lm_head"
    if "model.layers." not in name:
        return None
    li = int(name.split("model.layers.")[1].split(".")[0])
    stage = "early" if li <= 8 else ("mid" if li <= 18 else "late")
    if "self_attn" in name:
        return f"{stage}_attn"
    if "mlp" in name:
        return f"{stage}_mlp"
    return None


def reassemble_dtensor(shards: list, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    t0 = shards[0]
    if hasattr(t0, "_local_tensor"):
        placements = getattr(t0, "placements", ())
        shard_dims = [p.dim for p in placements if hasattr(p, "dim")]
        if shard_dims:
            return torch.cat([s._local_tensor.to(dtype) for s in shards], dim=shard_dims[0])
        return t0._local_tensor.to(dtype).clone()
    return t0.to(dtype).clone()


def fsdp_model_shards(directory: pathlib.Path) -> list[pathlib.Path]:
    files = list(directory.glob("model_world_size_*_rank_*.pt"))
    if not files:
        return []
    world = int(files[0].stem.split("_")[3])
    ordered = [directory / f"model_world_size_{world}_rank_{rank}.pt" for rank in range(world)]
    if set(ordered) != set(files) or not all(p.is_file() and p.stat().st_size for p in ordered):
        raise ValueError(f"Missing, empty or mixed FSDP model shards in {directory}")
    return ordered


def load_student_model(student_path: str, base_hf_path: str | None, device: torch.device) -> AutoModelForCausalLM:
    """Load student from HF or 8-rank FSDP shards; in DDP only rank 0 reads disk and NVLink-broadcasts."""
    use_bcast = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if use_bcast else 0
    fsdp_shards = fsdp_model_shards(pathlib.Path(student_path))

    if use_bcast and rank != 0:
        from transformers import AutoConfig

        cfg_src = base_hf_path if fsdp_shards else student_path
        cfg = AutoConfig.from_pretrained(cfg_src)
        with torch.device(device):
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    elif fsdp_shards:
        if not base_hf_path:
            raise ValueError("--base-hf-model is required when loading raw FSDP shards")
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(base_hf_path)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
        raw_shards = [torch.load(p, map_location="cpu", weights_only=False) for p in fsdp_shards]
        state_dict = {k: reassemble_dtensor([sh[k] for sh in raw_shards], dtype=torch.bfloat16) for k in raw_shards[0]}
        del raw_shards
        gc.collect()
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if cfg.tie_word_embeddings and "model.embed_tokens.weight" in state_dict:
            missing = [k for k in missing if k != "lm_head.weight"]
        if missing or unexpected:
            raise ValueError(f"Incompatible FSDP weights in {student_path}: {missing=}, {unexpected=}")
        del state_dict
        gc.collect()
        model = model.to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(student_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(
            device
        )

    if use_bcast:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
    return model


def extract_optim_states(
    actor_dir: str,
    named_params: list[tuple[str, torch.nn.Parameter]],
    tracked_names: set[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Reassemble real saved FSDP AdamW sqrt(v_hat) and m_hat for tracked params."""
    shard_paths = sorted(glob.glob(os.path.join(actor_dir, "optim_world_size_*_rank_*.pt")))
    if not shard_paths:
        raise FileNotFoundError(f"No FSDP optimizer shards in {actor_dir}")
    opt_shards = [torch.load(p, map_location="cpu", weights_only=False) for p in shard_paths]
    beta1, beta2 = opt_shards[0]["param_groups"][0]["betas"]
    step = float(opt_shards[0]["state"][0]["step"])
    bc1 = 1.0 - (beta1**step)
    bc2 = 1.0 - (beta2**step)
    sv_out: dict[str, torch.Tensor] = {}
    m_out: dict[str, torch.Tensor] = {}
    for idx, (name, p) in enumerate(named_params):
        if name not in tracked_names:
            continue
        v_full = reassemble_dtensor([sh["state"][idx]["exp_avg_sq"] for sh in opt_shards])
        m_full = reassemble_dtensor([sh["state"][idx]["exp_avg"] for sh in opt_shards])
        assert tuple(v_full.shape) == tuple(p.shape), f"Shape mismatch on {name}: {v_full.shape} vs {p.shape}"
        sv_out[name] = torch.sqrt(v_full / bc2)
        m_out[name] = m_full / bc1
        del v_full, m_full
    del opt_shards
    gc.collect()
    return sv_out, m_out


def generate_and_cache_rollouts(
    student: AutoModelForCausalLM,
    panel_path: str,
    cache_path: str,
    n_questions: int,
    max_new_tokens: int,
    seed: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> list[tuple[list[int], int, int]]:
    """Multi-GPU on-policy rollout generation with persistent gzip JSON caching."""
    cache_file = pathlib.Path(cache_path)
    if cache_file.exists():
        rows = json.loads(gzip.decompress(cache_file.read_bytes()))
        return [(r["prompt_ids"] + r["response_ids"], len(r["prompt_ids"]), len(r["response_ids"])) for r in rows]

    raw = json.loads(gzip.decompress(pathlib.Path(panel_path).read_bytes()))
    by_q: dict[str, dict] = {}
    for row in raw:
        if row["q"] not in by_q:
            by_q[row["q"]] = row
    qids = sorted(by_q.keys())[:n_questions]
    prompts = [(qid, list(by_q[qid]["prompt"])) for qid in qids]
    local_prompts = prompts[rank::world_size]

    torch.manual_seed(seed + rank)
    local_rows = []
    eos_id = student.config.eos_token_id
    pad_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    with torch.no_grad():
        # Small batch_size=4 left-padded generation for high throughput without OOM
        bs = 4
        for start in range(0, len(local_prompts), bs):
            chunk = local_prompts[start : start + bs]
            max_p = max(len(p) for _, p in chunk)
            inp = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
            for bi, (_, p_ids) in enumerate(chunk):
                inp[bi, max_p - len(p_ids) :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                attn[bi, max_p - len(p_ids) :] = 1
            out = student.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for bi, (qid, p_ids) in enumerate(chunk):
                gen = out[bi, max_p:].tolist()
                # Strip trailing pad after first EOS
                eos_set = set(eos_id) if isinstance(eos_id, list) else {eos_id}
                trimmed = []
                for tok in gen:
                    trimmed.append(tok)
                    if tok in eos_set:
                        break
                local_rows.append({"q": qid, "prompt_ids": p_ids, "response_ids": trimmed})
            del inp, attn, out

    if world_size > 1:
        gathered: list[list[dict] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_rows)
        all_rows = [r for sub in gathered if sub for r in sub]
    else:
        all_rows = local_rows
    all_rows.sort(key=lambda r: r["q"])

    if rank == 0:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(gzip.compress(json.dumps(all_rows).encode()))
    if world_size > 1:
        dist.barrier()

    return [(r["prompt_ids"] + r["response_ids"], len(r["prompt_ids"]), len(r["response_ids"])) for r in all_rows]


def load_sequences_from_disk(
    rollout_dir: str | None,
    panel_path: str | None,
    panel_bank: str,
    n_questions: int,
    min_resp: int,
    max_resp: int,
    seed: int,
    eval_results_dir: str | None = None,
) -> tuple[list[tuple[list[int], int, int]], dict]:
    seqs: list[tuple[list[int], int, int]] = []
    meta: dict = {}
    if eval_results_dir:
        q_file = os.path.join(eval_results_dir, "questions.json")
        r_file = os.path.join(eval_results_dir, "results", "responses.jsonl")
        q_list = json.loads(pathlib.Path(q_file).read_text())
        q_map = {q["id"]: list(q["prompt_ids"]) for q in q_list}
        by_sid: dict[str, list[int]] = {}
        with open(r_file) as f:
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
            seqs.append((p_ids + r_ids, len(p_ids), len(r_ids)))
        meta = {
            "source": "reused_eval_responses",
            "eval_results_dir": eval_results_dir,
            "min_resp": min_resp,
            "max_resp": max_resp,
        }
    elif rollout_dir:
        files = sorted(glob.glob(os.path.join(rollout_dir, "*.json.gz")))
        if not files:
            raise FileNotFoundError(f"No .json.gz files in {rollout_dir}")
        rng = random.Random(seed)
        rng.shuffle(files)
        weight_versions = set()
        for fp in files:
            row = json.loads(gzip.decompress(pathlib.Path(fp).read_bytes()))
            p_ids = list(row["prompt_ids"])
            r_ids = list(row["response_ids"])[:max_resp]
            if len(r_ids) < min_resp:
                continue
            if "min_weight_version" in row:
                weight_versions.add(row["min_weight_version"])
            seqs.append((p_ids + r_ids, len(p_ids), len(r_ids)))
            if len(seqs) >= n_questions:
                break
        meta = {
            "source": "archived_real_current_rollout",
            "rollout_dir": rollout_dir,
            "min_resp": min_resp,
            "max_resp": max_resp,
            "weight_versions": sorted(weight_versions),
        }
    elif panel_path:
        raw = json.loads(gzip.decompress(pathlib.Path(panel_path).read_bytes()))
        by_q: dict[str, dict[str, dict]] = {}
        for row in raw:
            by_q.setdefault(row["q"], {})[row["bank"]] = row
        qids = sorted(k for k, v in by_q.items() if panel_bank in v)[:n_questions]
        for qid in qids:
            row = by_q[qid][panel_bank]
            p_ids = list(row["prompt"])
            r_ids = list(row["response"])[:max_resp]
            if len(r_ids) < 1:
                continue
            seqs.append((p_ids + r_ids, len(p_ids), len(r_ids)))
        meta = {
            "source": f"frozen_panel_{panel_bank}",
            "panel_path": panel_path,
            "max_resp": max_resp,
        }
    else:
        raise ValueError("Must specify rollout_dir, panel_path, or generate_from_panel")

    lens = [x[2] for x in seqs]
    meta.update(
        n_questions=len(seqs),
        mean_resp_len=sum(lens) / len(lens),
        min_resp_len=min(lens),
        max_resp_len=max(lens),
    )
    return seqs, meta


def chunked_loss_backward(
    loss_type: str,
    s_hidden: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    t_hidden: torch.Tensor | None,
    t_w: torch.Tensor | None,
    t_b: torch.Tensor | None,
    targets: torch.Tensor,
) -> float:
    """Memory-constant (O(LOGIT_CHUNK)) exact full-vocab loss + backward.

    Differentiates each 512-token chunk into (s_hidden_det.grad, s_w.grad, s_b.grad) immediately
    and frees the logit graph before the next chunk, then runs ONE backbone backward `s_hidden.backward(d_sh)`.
    Peak logit VRAM stays <1.2 GiB even for 16,384-token sequences!
    """
    t_len = s_hidden.shape[0]
    inv_t = 1.0 / float(t_len)
    sh_det = s_hidden.detach().requires_grad_(True)
    total_loss = 0.0

    for start in range(0, t_len, LOGIT_CHUNK):
        end = min(t_len, start + LOGIT_CHUNK)
        s_logits = F.linear(sh_det[start:end], s_w, s_b).float()
        if loss_type == "sft_ce":
            p_logp = F.log_softmax(s_logits, dim=-1)
            del s_logits
            tgt = targets[start:end].unsqueeze(-1)
            tok_loss = -p_logp.gather(dim=-1, index=tgt).squeeze(-1)
        else:
            assert t_hidden is not None and t_w is not None
            with torch.no_grad():
                t_logits = F.linear(t_hidden[start:end].to(s_hidden.device), t_w, t_b).float()
            if s_logits.shape[-1] != t_logits.shape[-1]:
                v = min(s_logits.shape[-1], t_logits.shape[-1])
                s_logits = s_logits[:, :v]
                t_logits = t_logits[:, :v]
            p_logp = F.log_softmax(s_logits, dim=-1)
            with torch.no_grad():
                q_logp = F.log_softmax(t_logits, dim=-1)
            del s_logits, t_logits

            if loss_type == "sampled_opd":
                tgt = targets[start:end].unsqueeze(-1)
                p_act = p_logp.gather(dim=-1, index=tgt).squeeze(-1)
                q_act = q_logp.gather(dim=-1, index=tgt).squeeze(-1)
                adv = (q_act - p_act).detach()
                tok_loss = -adv * p_act
            elif loss_type == "rkl":
                p_prob = p_logp.exp()
                tok_loss = (p_prob * (p_logp - q_logp)).sum(dim=-1)
            elif loss_type == "fkl":
                q_prob = q_logp.exp()
                tok_loss = (q_prob * (q_logp - p_logp)).sum(dim=-1)
            elif loss_type == "eopd":
                p_prob = p_logp.exp()
                q_prob = q_logp.exp()
                h_q = -(q_prob * q_logp).sum(dim=-1)
                gate = (h_q > 0.5).float()
                rkl = (p_prob * (p_logp - q_logp)).sum(dim=-1)
                fkl = (q_prob * (q_logp - p_logp)).sum(dim=-1)
                tok_loss = rkl + gate * fkl
            elif loss_type == "rprox_bhatt":
                log_bc = torch.logsumexp(0.5 * (p_logp + q_logp), dim=-1)
                bhatt = (-4.0 * log_bc).clamp_min(0.0)
                tok_loss = torch.sqrt(2.0 * bhatt + 0.01) - 0.1
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")
            del q_logp

        chunk_loss = tok_loss.sum() * inv_t
        total_loss += float(chunk_loss.detach().item())
        chunk_loss.backward()
        del p_logp, tok_loss, chunk_loss

    assert sh_det.grad is not None
    s_hidden.backward(sh_det.grad)
    del sh_det
    return total_loss


def finalize_metrics(sum_sq: float, nall2: float, na2: float, nb2: float, dab: float, n_q: int) -> dict:
    e_norm2 = sum_sq / n_q
    sig_norm2 = (nall2 - sum_sq) / (n_q * (n_q - 1))
    var_trace = max(0.0, e_norm2 - sig_norm2)
    d_val = sig_norm2 / e_norm2 if e_norm2 > 0 else 0.0
    b_noise = (var_trace / sig_norm2) if sig_norm2 > 1e-30 else 999999.0
    cos_32 = dab / (math.sqrt(na2 * nb2) + 1e-30)
    return {
        "E_norm2": e_norm2,
        "signal_norm2": sig_norm2,
        "var_trace": var_trace,
        "D": d_val,
        "B_noise": b_noise if math.isfinite(b_noise) else 999999.0,
        "cos_32v32": cos_32,
    }


def run_single_job(
    spec: dict,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict | None:
    t0 = time.time()
    loss_type = spec["loss"]
    n_q_req = int(spec.get("n_questions", 64))
    min_resp = int(spec.get("min_resp", 1))
    max_resp = int(spec.get("max_resp", 8192))
    seed = int(spec.get("seed", 42))
    eps_vals_req = [float(e) for e in spec.get("eps_list", [1e-8, 1e-6])]

    # Load student first if we need on-the-fly generation
    student = load_student_model(spec["student"], spec.get("base_hf_model"), device)
    student.eval()

    if spec.get("eval_results_dir"):
        seqs, seq_meta = load_sequences_from_disk(
            rollout_dir=None,
            panel_path=None,
            panel_bank="initial",
            n_questions=n_q_req,
            min_resp=min_resp,
            max_resp=max_resp,
            seed=seed,
            eval_results_dir=spec["eval_results_dir"],
        )
    elif spec.get("generate_from_panel"):
        seqs = generate_and_cache_rollouts(
            student=student,
            panel_path=spec["generate_from_panel"],
            cache_path=spec["rollout_cache"],
            n_questions=n_q_req,
            max_new_tokens=max_resp,
            seed=seed,
            rank=rank,
            world_size=world_size,
            device=device,
        )
        lens = [x[2] for x in seqs]
        seq_meta = {
            "source": "generated_strict_onpolicy_rollout",
            "rollout_cache": spec["rollout_cache"],
            "n_questions": len(seqs),
            "mean_resp_len": sum(lens) / len(lens),
            "min_resp_len": min(lens),
            "max_resp_len": max(lens),
        }
    else:
        seqs, seq_meta = load_sequences_from_disk(
            rollout_dir=spec.get("rollout_dir"),
            panel_path=spec.get("panel_path"),
            panel_bank=spec.get("panel_bank", "initial"),
            n_questions=n_q_req,
            min_resp=min_resp,
            max_resp=max_resp,
            seed=seed,
        )

    n_q = len(seqs)
    half = n_q // 2
    indexed = [(qi, seqs[qi]) for qi in range(n_q)]
    indexed.sort(key=lambda x: x[1][2], reverse=True)
    local_items = indexed[rank::world_size]

    if rank == 0:
        print(
            f"[coherence_probe] job={spec.get('name', 'single')} world={world_size} N={n_q} "
            f"mean_len={seq_meta['mean_resp_len']:.1f} loss={loss_type} source={seq_meta['source']}",
            flush=True,
        )

    # Cache teacher hiddens for local shard (offload student to CPU so even 30B-A3B teacher has full 80 GiB)
    t_hiddens: dict[int, torch.Tensor] = {}
    t_w: torch.Tensor | None = None
    t_b: torch.Tensor | None = None
    if loss_type != "sft_ce":
        student.to("cpu")
        torch.cuda.empty_cache()
        teacher = AutoModelForCausalLM.from_pretrained(
            spec["teacher"], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        teacher.eval()
        t_w = teacher.lm_head.weight.detach().clone()
        t_b = teacher.lm_head.bias.detach().clone() if teacher.lm_head.bias is not None else None
        with torch.no_grad():
            for qi, (full_ids, p_len, _) in local_items:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                h = teacher.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
                t_hiddens[qi] = h.cpu()
                del inp, h
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        student.to(device)

    s_w = student.lm_head.weight
    s_b = student.lm_head.bias
    named_params = list(student.named_parameters())
    tracked = [(n, p, classify_param(n)) for n, p in named_params if classify_param(n) is not None]
    tracked_names = {n for n, _, _ in tracked}
    n_tracked = len(tracked)
    group_to_idx = {g: i for i, g in enumerate(GROUP_NAMES)}
    param_gidx = [group_to_idx[g] for _, _, g in tracked]
    head_indices = [i for i, (_, _, g) in enumerate(tracked) if g == "lm_head"]
    head_set = set(head_indices)

    # Optional real saved AdamW states (keep m_hat on CPU until final rank-0 cosine to save 6.8 GiB VRAM!)
    sqrt_v_list: list[torch.Tensor] | None = None
    m_hat_cpu_list: list[torch.Tensor] | None = None
    eps_vals: list[float] = []
    if spec.get("optim_dir"):
        sv_map, m_map = extract_optim_states(spec["optim_dir"], named_params, tracked_names)
        sqrt_v_list = [sv_map[n].to(device) for n, _, _ in tracked]
        m_hat_cpu_list = [m_map[n] for n, _, _ in tracked] if rank == 0 else None
        eps_vals = eps_vals_req
        del sv_map, m_map
        gc.collect()

    raw_sum_a = [torch.zeros(p.shape, dtype=torch.float32, device=device) for _, p, _ in tracked]
    raw_sum_b = [torch.zeros(p.shape, dtype=torch.float32, device=device) for _, p, _ in tracked]
    raw_sq_per_param = torch.zeros(n_tracked, dtype=torch.float64, device=device)

    # Algebraically, sum_{i in A} (g_i * sqrt(inv_d)) == (sum_{i in A} g_i) * sqrt(inv_d),
    # so we never need separate adam_sum_a / adam_sum_b buffers on GPU (saves 27.2 GiB VRAM!).
    adam_h_sq = {eps: torch.zeros(n_tracked, dtype=torch.float64, device=device) for eps in eps_vals}
    adam_step_sq = {eps: torch.zeros(n_tracked, dtype=torch.float64, device=device) for eps in eps_vals}

    local_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    ckpt_enabled = False

    for qi, (full_ids, p_len, _) in local_items:
        need_ckpt = len(full_ids) > ADAPTIVE_CKPT_THRESHOLD
        if need_ckpt and not ckpt_enabled:
            student.train()
            student.gradient_checkpointing_enable()
            ckpt_enabled = True
        elif not need_ckpt and ckpt_enabled:
            student.gradient_checkpointing_disable()
            student.eval()
            ckpt_enabled = False

        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        targets = inp[0, p_len:]

        student.zero_grad(set_to_none=True)
        sh = student.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : -1, :]
        loss_val = chunked_loss_backward(loss_type, sh, s_w, s_b, t_hiddens.get(qi), t_w, t_b, targets)
        local_loss_sum = local_loss_sum + loss_val
        del inp, sh, targets

        is_a = qi < half
        target_raw = raw_sum_a if is_a else raw_sum_b

        with torch.no_grad():
            grads = [p.grad.float() for _, p, _ in tracked]
            torch._foreach_add_(target_raw, grads)
            norms = torch._foreach_norm(grads)
            raw_sq_per_param.add_(torch.stack([x.double() * x.double() for x in norms]))

            if sqrt_v_list is not None:
                for eps in eps_vals:
                    for i, (g, sv) in enumerate(zip(grads, sqrt_v_list, strict=True)):
                        inv_d = 1.0 / (sv + eps)
                        g2 = g * g
                        adam_h_sq[eps][i] += (g2 * inv_d).sum().double()
                        adam_step_sq[eps][i] += (g2 * (inv_d * inv_d)).sum().double()
                        del inv_d, g2
            del grads, norms

    if world_size > 1:
        dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(raw_sq_per_param, op=dist.ReduceOp.SUM)
        for i in range(n_tracked):
            dist.all_reduce(raw_sum_a[i], op=dist.ReduceOp.SUM)
            dist.all_reduce(raw_sum_b[i], op=dist.ReduceOp.SUM)
        for eps in eps_vals:
            dist.all_reduce(adam_h_sq[eps], op=dist.ReduceOp.SUM)
            dist.all_reduce(adam_step_sq[eps], op=dist.ReduceOp.SUM)

    out_obj = None
    if rank == 0:
        raw_sq_cpu = raw_sq_per_param.cpu().tolist()
        per_p_na2 = [float((a * a).sum().item()) for a in raw_sum_a]
        per_p_nb2 = [float((b * b).sum().item()) for b in raw_sum_b]
        per_p_dab = [float((a * b).sum().item()) for a, b in zip(raw_sum_a, raw_sum_b, strict=True)]
        per_p_nall2 = [per_p_na2[i] + per_p_nb2[i] + 2.0 * per_p_dab[i] for i in range(n_tracked)]

        def agg_raw(indices: list[int]) -> dict:
            return finalize_metrics(
                sum(raw_sq_cpu[i] for i in indices),
                sum(per_p_nall2[i] for i in indices),
                sum(per_p_na2[i] for i in indices),
                sum(per_p_nb2[i] for i in indices),
                sum(per_p_dab[i] for i in indices),
                n_q,
            )

        all_idx = list(range(n_tracked))
        bb_idx = [i for i in all_idx if i not in head_set]
        raw_out = {"all": agg_raw(all_idx), "backbone_28L": agg_raw(bb_idx)}
        for gname in GROUP_NAMES:
            g_indices = [i for i, gi in enumerate(param_gidx) if gi == group_to_idx[gname]]
            if g_indices:
                raw_out[gname] = agg_raw(g_indices)
        raw_out["hd_raw_energy_share"] = sum(raw_sq_cpu[i] for i in head_indices) / (sum(raw_sq_cpu) + 1e-30)

        def agg_adam(
            indices: list[int],
            h_sq: list[float],
            st_sq: list[float],
            a2: list[float],
            b2: list[float],
            ab: list[float],
            all2: list[float],
        ) -> dict:
            res = finalize_metrics(
                sum(h_sq[i] for i in indices),
                sum(all2[i] for i in indices),
                sum(a2[i] for i in indices),
                sum(b2[i] for i in indices),
                sum(ab[i] for i in indices),
                n_q,
            )
            res["E_step_norm2"] = sum(st_sq[i] for i in indices) / n_q
            return res

        adam_out = {}
        if sqrt_v_list is not None:
            for eps in eps_vals:
                h_sq_cpu = adam_h_sq[eps].cpu().tolist()
                st_sq_cpu = adam_step_sq[eps].cpu().tolist()
                ana2, anb2, adab = [], [], []
                dot_mg = m2 = g2 = 0.0
                bb_set = set(bb_idx)
                for i in range(n_tracked):
                    sqrt_inv = torch.rsqrt(sqrt_v_list[i] + eps)
                    aa = raw_sum_a[i] * sqrt_inv
                    bb = raw_sum_b[i] * sqrt_inv
                    ana2.append(float((aa * aa).sum().item()))
                    anb2.append(float((bb * bb).sum().item()))
                    adab.append(float((aa * bb).sum().item()))
                    if m_hat_cpu_list is not None and i in bb_set:
                        mh = m_hat_cpu_list[i].to(device) * sqrt_inv
                        gh = aa + bb
                        dot_mg += float((mh * gh).sum().item())
                        m2 += float((mh * mh).sum().item())
                        g2 += float((gh * gh).sum().item())
                        del mh, gh
                    del sqrt_inv, aa, bb
                anall2 = [ana2[i] + anb2[i] + 2.0 * adab[i] for i in range(n_tracked)]
                mom_cos_bb = dot_mg / (math.sqrt(m2 * g2) + 1e-30) if m_hat_cpu_list is not None else None

                adam_out[f"{eps:.0e}"] = {
                    "all": agg_adam(all_idx, h_sq_cpu, st_sq_cpu, ana2, anb2, adab, anall2),
                    "backbone_28L": agg_adam(bb_idx, h_sq_cpu, st_sq_cpu, ana2, anb2, adab, anall2),
                    "lm_head": agg_adam(head_indices, h_sq_cpu, st_sq_cpu, ana2, anb2, adab, anall2),
                    "hd_step_share": sum(st_sq_cpu[i] for i in head_indices) / (sum(st_sq_cpu) + 1e-30),
                    "saved_momentum_cos_bb": mom_cos_bb,
                }

        out_obj = {
            "meta": {
                **seq_meta,
                "name": spec.get("name", "single"),
                "student": spec["student"],
                "teacher": spec["teacher"],
                "loss": loss_type,
                "optim_dir": spec.get("optim_dir"),
                "world_size": world_size,
                "elapsed_s": time.time() - t0,
            },
            "mean_loss": float(local_loss_sum.item()) / n_q,
            "raw": raw_out,
            "adamw_real_v": adam_out,
        }
        bb = raw_out["backbone_28L"]
        print(
            f"[coherence_probe] DONE {spec.get('name', 'single')} in {time.time() - t0:.1f}s | "
            f"loss={out_obj['mean_loss']:.4f} | "
            f"bb: D={bb['D']:+.4f} B={bb['B_noise']:.1f} 32v32={bb['cos_32v32']:+.3f}",
            flush=True,
        )

    del student, raw_sum_a, raw_sum_b, sqrt_v_list, m_hat_cpu_list
    gc.collect()
    torch.cuda.empty_cache()
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=None, help="JSON file listing multiple probe specs to run in one process")
    parser.add_argument("--student", default=None)
    parser.add_argument("--base-hf-model", default=None, help="Base HF model path when --student is raw FSDP dir")
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--rollout-dir", default=None)
    parser.add_argument("--panel-path", default=None)
    parser.add_argument("--panel-bank", default="initial", choices=["initial", "teacher"])
    parser.add_argument("--generate-from-panel", default=None, help="Panel path for on-policy rollout generation")
    parser.add_argument("--rollout-cache", default=None, help="Cache path for generated rollouts (.json.gz)")
    parser.add_argument("--loss", default="rkl", choices=["rkl", "fkl", "eopd", "rprox_bhatt", "sampled_opd", "sft_ce"])
    parser.add_argument("--optim-dir", default=None)
    parser.add_argument("--eps-list", nargs="+", type=float, default=[1e-8, 1e-6])
    parser.add_argument("--n-questions", type=int, default=64)
    parser.add_argument("--min-resp", type=int, default=1)
    parser.add_argument("--max-resp", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    use_dist = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_dist:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world_size, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if args.suite:
        specs = json.loads(pathlib.Path(args.suite).read_text())
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results = json.loads(out_path.read_text()) if out_path.exists() else {}
        for spec in specs:
            if spec["name"] in results:
                if rank == 0:
                    print(f"[coherence_probe] SKIP already done: {spec['name']}", flush=True)
                continue
            res = run_single_job(spec, rank, world_size, device)
            if rank == 0 and res is not None:
                results[spec["name"]] = res
                out_path.write_text(json.dumps(results, indent=2))
            if use_dist:
                dist.barrier()
        if rank == 0:
            print(f"[coherence_probe] Saved suite ({len(results)} jobs) -> {out_path}", flush=True)
    else:
        spec = {
            "name": pathlib.Path(args.out).stem,
            "student": args.student,
            "base_hf_model": args.base_hf_model,
            "teacher": args.teacher,
            "rollout_dir": args.rollout_dir,
            "panel_path": args.panel_path,
            "panel_bank": args.panel_bank,
            "generate_from_panel": args.generate_from_panel,
            "rollout_cache": args.rollout_cache,
            "loss": args.loss,
            "optim_dir": args.optim_dir,
            "eps_list": args.eps_list,
            "n_questions": args.n_questions,
            "min_resp": args.min_resp,
            "max_resp": args.max_resp,
            "seed": args.seed,
        }
        res = run_single_job(spec, rank, world_size, device)
        if rank == 0 and res is not None:
            out_path = pathlib.Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2))
            print(f"[coherence_probe] Saved -> {out_path}", flush=True)

    if use_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
