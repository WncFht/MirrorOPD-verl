# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Performative OPD pilot: Part 1 head/tail D_Q decomposition + Part 2 rollout-EMA (tau sweep)."""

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
from examples.mirroropd.research.studies.coherence_plateau.coherence_and_sharpness_probe import (
    RKL_DIR,
    _backbone_params,
    _resolve,
)
from examples.mirroropd.research.studies.coherence_plateau.subspace_collapse_and_symmetric_control import (
    S0_4K_U160_MODEL,
    _cache_lq,
    _load_matched_banks,
)


def _slice_bounds(r_len: int, slice_name: str) -> tuple[int, int]:
    q = max(1, r_len // 4)
    if slice_name == "all":
        return 0, r_len
    if slice_name == "head_25":
        return 0, q
    if slice_name == "tail_25":
        return r_len - q, r_len
    raise ValueError(f"Unknown slice: {slice_name}")


def _head_tail_dq(
    model_path: str,
    banks: dict[str, list[dict[str, Any]]],
    lq_map: dict[str, list[torch.Tensor]],
    device: str,
) -> dict[str, Any]:
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()
    bb_params = _backbone_params(model)
    dim = sum(p.numel() for p in bb_params)
    out: dict[str, Any] = {}

    for bname in ("S0", "S_rkl"):
        rows = banks[bname]
        lqs = lq_map[bname]
        n = len(rows)
        b_res: dict[str, Any] = {}
        for sname in ("all", "head_25", "tail_25"):
            sum_all = torch.zeros(dim, dtype=torch.float32, device=device)
            sum_sq = 0.0
            losses: list[float] = []
            for row, lq_cpu in zip(rows, lqs, strict=True):
                model.zero_grad(set_to_none=True)
                ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
                logits = model(input_ids=ids).logits[0, row["prompt_len"] - 1 : -1, :]
                r_len = logits.shape[0]
                lo, hi = _slice_bounds(r_len, sname)
                log_p = F.log_softmax(logits[lo:hi].float(), dim=-1)
                log_q = lq_cpu[lo:hi].to(device=device, dtype=torch.float32)
                loss = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
                losses.append(float(loss.item()))
                loss.backward()
                g = torch.cat(
                    [
                        p.grad.detach().float().reshape(-1)
                        if p.grad is not None
                        else torch.zeros(p.numel(), device=device)
                        for p in bb_params
                    ]
                )
                sum_all.add_(g)
                sum_sq += float(torch.dot(g, g).item())
                del g
            norm_sum_sq = float(torch.dot(sum_all, sum_all).item())
            d_q = (norm_sum_sq - sum_sq) / ((n - 1) * sum_sq) if sum_sq > 0 and n > 1 else 0.0
            b_noise = (1.0 - d_q) / max(d_q, 1e-6) if d_q > 0 else float("inf")
            b_res[sname] = {
                "mean_rkl": round(sum(losses) / n, 5),
                "bb_D_Q": round(d_q, 6),
                "B_noise": round(b_noise, 2) if b_noise < 1e6 else "inf",
                "mean_grad_norm": round((sum_sq / n) ** 0.5, 3),
            }
            del sum_all
        out[bname] = b_res

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _generate_batched(
    model: AutoModelForCausalLM,
    prompts: list[list[int]],
    pad_id: int,
    eos_id: int,
    max_new_tokens: int,
    device: str,
    seed: int,
    gen_bsz: int = 32,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    with torch.inference_mode():
        for i0 in range(0, len(prompts), gen_bsz):
            chunk = prompts[i0 : i0 + gen_bsz]
            max_p = max(len(p) for p in chunk)
            inp = torch.tensor([[pad_id] * (max_p - len(p)) + p for p in chunk], dtype=torch.long, device=device)
            attn = torch.tensor([[0] * (max_p - len(p)) + [1] * len(p) for p in chunk], dtype=torch.long, device=device)
            gen_out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=pad_id,
            )
            for j, pids in enumerate(chunk):
                rids = gen_out[j, max_p:].tolist()
                if eos_id in rids:
                    rids = rids[: rids.index(eos_id) + 1]
                if len(rids) < 8:
                    rids = gen_out[j, max_p : max_p + 16].tolist()
                rows.append({"prompt_len": len(pids), "resp_len": len(rids), "full_ids": pids + rids})
    return rows


def _batched_rkl_step(
    student: AutoModelForCausalLM,
    teacher: AutoModelForCausalLM,
    batch_rows: list[dict[str, Any]],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, float, float]:
    max_len = max(len(r["full_ids"]) for r in batch_rows)
    inp = torch.tensor(
        [r["full_ids"] + [pad_id] * (max_len - len(r["full_ids"])) for r in batch_rows],
        dtype=torch.long,
        device=device,
    )
    attn = torch.tensor(
        [[1] * len(r["full_ids"]) + [0] * (max_len - len(r["full_ids"])) for r in batch_rows],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        t_logits = teacher(input_ids=inp, attention_mask=attn).logits
    s_logits = student(input_ids=inp, attention_mask=attn).logits

    seq_losses: list[torch.Tensor] = []
    p00_vals: list[float] = []
    p90_vals: list[float] = []
    for i, r in enumerate(batch_rows):
        p_len = r["prompt_len"]
        r_len = r["resp_len"]
        s_sl = s_logits[i, p_len - 1 : p_len - 1 + r_len, :]
        t_sl = t_logits[i, p_len - 1 : p_len - 1 + r_len, :]
        log_p = F.log_softmax(s_sl.float(), dim=-1)
        log_q = F.log_softmax(t_sl.float(), dim=-1)
        tok_rkl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        seq_losses.append(tok_rkl.mean())
        k = max(1, r_len // 5)
        p00_vals.append(float(tok_rkl[:k].mean().item()))
        p90_vals.append(float(tok_rkl[-k:].mean().item()))

    loss = torch.stack(seq_losses).mean()
    return loss, sum(p00_vals) / len(p00_vals), sum(p90_vals) / len(p90_vals)


def _eval_banks_batched(
    student: AutoModelForCausalLM,
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lqs: dict[str, list[torch.Tensor]],
    pad_id: int,
    device: str,
    bsz: int = 8,
) -> dict[str, dict[str, float]]:
    student.eval()
    res: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for bname, rows in eval_banks.items():
            rkls, fkls = [], []
            lqs = eval_lqs[bname]
            for i0 in range(0, len(rows), bsz):
                chunk = rows[i0 : i0 + bsz]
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
                logits = student(input_ids=inp, attention_mask=attn).logits
                for j, r in enumerate(chunk):
                    p_len = r["prompt_len"]
                    r_len = len(r["full_ids"]) - p_len
                    log_p = F.log_softmax(logits[j, p_len - 1 : p_len - 1 + r_len, :].float(), dim=-1)
                    log_q = lqs[i0 + j].to(device=device, dtype=torch.float32)
                    rkls.append(float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()))
                    fkls.append(float((log_q.exp() * (log_q - log_p)).sum(dim=-1).mean().item()))
            res[bname] = {"rkl": round(sum(rkls) / len(rkls), 5), "fkl": round(sum(fkls) / len(fkls), 5)}
    return res


def _run_ema_pilot(
    eval_banks: dict[str, list[dict[str, Any]]],
    eval_lqs: dict[str, list[torch.Tensor]],
    train_prompts: list[list[int]],
    out_path: Path,
    results: dict[str, Any],
    device: str,
    n_outers: int = 6,
    n_prompts_per_outer: int = 32,
    epochs_per_outer: int = 2,
    bsz: int = 8,
    max_new_tokens: int = 512,
    lr: float = 3e-6,
) -> None:
    u0_dir = available_model("Qwen3-1.7B")
    t_dir = available_model("Qwen3-4B-Instruct-2507")
    tok = AutoTokenizer.from_pretrained(u0_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    teacher = AutoModelForCausalLM.from_pretrained(t_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    teacher.to(device).eval()

    taus = [0.0, 0.05, 0.20, 1.0]
    results["part2_ema_pilot"] = {"lr": lr, "n_outers": n_outers, "max_new_tokens": max_new_tokens, "arms": {}}

    for tau in taus:
        student = AutoModelForCausalLM.from_pretrained(u0_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        student.to(device)
        roll_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        opt = torch.optim.AdamW(student.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

        arm_log: list[dict[str, Any]] = []
        for outer in range(n_outers):
            if outer > 0 and tau > 0.0:
                with torch.no_grad():
                    cur_state = student.state_dict()
                    for k in roll_state:
                        if tau >= 1.0:
                            roll_state[k] = cur_state[k].detach().cpu().clone()
                        else:
                            roll_state[k].mul_(1.0 - tau).add_(cur_state[k].detach().cpu(), alpha=tau)

            # Generate from roll_state without allocating a second GPU model
            if tau >= 1.0 or outer == 0:
                cur_prompts = train_prompts[outer * n_prompts_per_outer : (outer + 1) * n_prompts_per_outer]
                batch_trajs = _generate_batched(
                    student, cur_prompts, pad_id, eos_id, max_new_tokens, device, seed=100 + outer
                )
            else:
                saved_stu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                student.load_state_dict({k: v.to(device) for k, v in roll_state.items()})
                cur_prompts = train_prompts[outer * n_prompts_per_outer : (outer + 1) * n_prompts_per_outer]
                batch_trajs = _generate_batched(
                    student, cur_prompts, pad_id, eos_id, max_new_tokens, device, seed=100 + outer
                )
                student.load_state_dict({k: v.to(device) for k, v in saved_stu.items()})
                del saved_stu

            mean_len = sum(r["resp_len"] for r in batch_trajs) / len(batch_trajs)

            student.train()
            first_rkl = first_p00 = first_p90 = 0.0
            last_rkl = last_p00 = last_p90 = 0.0
            step_idx = 0
            for _ep in range(epochs_per_outer):
                for i0 in range(0, len(batch_trajs), bsz):
                    opt.zero_grad(set_to_none=True)
                    loss, p00, p90 = _batched_rkl_step(student, teacher, batch_trajs[i0 : i0 + bsz], pad_id, device)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                    if step_idx == 0:
                        first_rkl, first_p00, first_p90 = float(loss.item()), p00, p90
                    last_rkl, last_p00, last_p90 = float(loss.item()), p00, p90
                    step_idx += 1

            ev = _eval_banks_batched(student, eval_banks, eval_lqs, pad_id, device, bsz=bsz)
            rec = {
                "outer": outer,
                "mean_len": round(mean_len, 1),
                "first_rkl": round(first_rkl, 5),
                "first_p00": round(first_p00, 5),
                "first_p90": round(first_p90, 5),
                "first_p90_p00": round(first_p90 / max(first_p00, 1e-6), 3),
                "last_rkl": round(last_rkl, 5),
                "last_p90_p00": round(last_p90 / max(last_p00, 1e-6), 3),
                "eval": ev,
            }
            arm_log.append(rec)
            print(
                f"[EMA tau={tau:.2f}] o={outer} len={mean_len:.1f} "
                f"rkl={first_rkl:.4f}->{last_rkl:.4f} p90/p00={rec['first_p90_p00']:.2f}x | "
                f"S0_ev={ev['S0_eval']['rkl']:.4f}/{ev['S0_eval']['fkl']:.4f} "
                f"S_ev={ev['S_eval']['rkl']:.4f}/{ev['S_eval']['fkl']:.4f}",
                flush=True,
            )

        results["part2_ema_pilot"]["arms"][f"tau_{tau:.2f}"] = arm_log
        out_path.write_text(json.dumps(results, indent=2))
        del student, opt, roll_state
        gc.collect()
        torch.cuda.empty_cache()

    del teacher
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/performative_ema_rollout_pilot/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Part 1: Head vs Tail D_Q decomposition on 48 matched S0 / S_rkl trajectories
    print("[Part 1] Loading 48 matched S0 / S_rkl trajectories (max 512 tokens)...", flush=True)
    loaded = _load_matched_banks(48, 512)
    banks_p1 = {k: loaded["banks"][k] for k in ("S0", "S_rkl")}
    lq_p1 = {k: _cache_lq(banks_p1[k], device) for k in ("S0", "S_rkl")}

    results["part1_head_tail_dq"] = {
        "rkl_u160": _head_tail_dq(_resolve(f"{RKL_DIR}/qwen4bi-rkl-full-b256-r16-u160/model"), banks_p1, lq_p1, device),
        "rkl_s0_4k_u160": _head_tail_dq(_resolve(S0_4K_U160_MODEL), banks_p1, lq_p1, device),
    }
    out_path.write_text(json.dumps(results, indent=2))
    print("[Part 1] Results:", json.dumps(results["part1_head_tail_dq"], indent=2), flush=True)

    # Part 2: 4-arm Rollout-EMA pilot on 192 prompts (6 outers x 32)
    qs = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text(encoding="utf-8"))
    eval_banks = {"S0_eval": loaded["banks"]["S0"][:32], "S_eval": loaded["banks"]["S_rkl"][:32]}
    eval_lqs = {"S0_eval": lq_p1["S0"][:32], "S_eval": lq_p1["S_rkl"][:32]}
    used_sids = {r["source_id"] for r in loaded["banks"]["S0"]}
    train_prompts = [list(q["prompt_ids"]) for q in qs if str(q["id"]) not in used_sids][:192]
    if len(train_prompts) < 192:
        train_prompts = [list(q["prompt_ids"]) for q in qs[48 : 48 + 192]]

    del banks_p1, lq_p1, loaded
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Part 2] Starting 4-arm Rollout-EMA pilot ({len(train_prompts)} train prompts)...", flush=True)
    _run_ema_pilot(eval_banks, eval_lqs, train_prompts, out_path, results, device)
    print(f"[done] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
