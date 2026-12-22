# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Empirical Distribution-Feedback (Gamma) vs. Curvature (H) Directional Probe.

Measures along a real online OPD parameter displacement Delta = theta_1 - theta_0:
  Gamma * Delta  ~=  E_{h ~ d_{theta_1}}[g(theta_0, h)] - E_{h ~ d_{theta_0}}[g(theta_0, h)]
  H * Delta      ~=  E_{h ~ d_{theta_0}}[g(theta_1, h)] - E_{h ~ d_{theta_0}}[g(theta_0, h)]
where g(theta, h) = grad_theta D_KL(p_theta(.|h) || q(.|h)) (full-vocabulary RKL)
or forward KL, with frozen teacher q.

Reports:
  - Feedback-to-curvature norm ratio ||Gamma Delta|| / ||H Delta||
  - Directional Rayleigh projections <Delta, Gamma Delta> / ||Delta||^2 vs <Delta, H Delta> / ||Delta||^2
  - Cosine similarity cos(Gamma Delta, H Delta)
Run on 1 free GPU (e.g. CUDA_VISIBLE_DEVICES=0 python3 scripts/probe_gamma_feedback.py).
"""

import argparse
import json
import math
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

HUB = "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub"
STORE = "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/models"
PARQUET = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/"
    "analyses/offline-fkl-qwen4b-4x/trajectories_shuffled.parquet"
)
TEACHER = f"{HUB}/Qwen--Qwen3-4B-Instruct-2507"
OUT_JSON = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "examples/mirroropd/docs/experiments/offline-fkl-warmup/data/gamma_feedback_probe_results.json"
)

PAIRS = [
    (
        "Inst_Cold_RKL_u0_to_u160",
        f"{HUB}/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        f"{STORE}/qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160/hf",
    ),
    (
        "Base_Cold_RKL_u0_to_u320",
        f"{HUB}/Qwen--Qwen3-1.7B-Base/ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        f"{STORE}/base-u0-to-opd-rkl-r16-u640/ckpts/global_step_20/hf",
    ),
]


def load_prompts(n_prompts: int = 16):
    tbl = pq.read_table(PARQUET, columns=["prompt_ids"]).slice(0, n_prompts * 4)
    seen = set()
    prompts = []
    for p_ids in tbl["prompt_ids"].to_pylist():
        key = tuple(p_ids)
        if key in seen or len(p_ids) > 512:
            continue
        seen.add(key)
        prompts.append(p_ids)
        if len(prompts) >= n_prompts:
            break
    return prompts


@torch.no_grad()
def sample_rollouts(model, prompts, device, max_new_tokens: int = 256, seed: int = 42):
    torch.manual_seed(seed)
    rollouts = []
    for p_ids in prompts:
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            use_cache=True,
        )
        full_ids = out[0].tolist()
        rollouts.append((len(p_ids), full_ids))
    return rollouts


@torch.no_grad()
def precompute_teacher_logprobs(teacher, rollouts, device):
    cached = []
    for p_len, full_ids in rollouts:
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        logits = teacher(input_ids=inp, use_cache=False).logits[0, p_len - 1 : -1, :].float()
        log_q = F.log_softmax(logits, dim=-1).to(torch.bfloat16).cpu()
        cached.append((p_len, full_ids, log_q))
    return cached


def mean_full_vocab_grad(student, cached_rollouts, device, loss_type: str = "rkl"):
    params = [p for p in student.parameters() if p.requires_grad]
    mean_g = [torch.zeros_like(p, dtype=torch.float32, device="cpu") for p in params]
    n = len(cached_rollouts)
    for p_len, full_ids, log_q_cpu in cached_rollouts:
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        log_q = log_q_cpu.to(device, dtype=torch.float32)
        logits = student(input_ids=inp, use_cache=False).logits[0, p_len - 1 : -1, :].float()
        log_p = F.log_softmax(logits, dim=-1)
        if loss_type == "rkl":
            p = log_p.exp()
            loss = (p * (log_p - log_q)).sum(dim=-1).mean()
        else:
            q = log_q.exp()
            loss = (q * (log_q - log_p)).sum(dim=-1).mean()
        grads = torch.autograd.grad(loss, params, create_graph=False)
        for mg, g in zip(mean_g, grads, strict=False):
            mg.add_(g.detach().float().cpu(), alpha=1.0 / n)
    return mean_g


def vec_dot(a, b):
    return sum(float((x * y).sum().item()) for x, y in zip(a, b, strict=False))


def vec_norm(a):
    return math.sqrt(max(vec_dot(a, a), 0.0))


def vec_sub(a, b):
    return [x - y for x, y in zip(a, b, strict=False)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-prompts", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--loss", choices=["rkl", "fkl"], default="rkl")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    prompts = load_prompts(args.n_prompts)
    teacher_dirs = sorted(Path(TEACHER).glob("*"))
    teacher_path = str(teacher_dirs[0]) if teacher_dirs and not (Path(TEACHER) / "config.json").exists() else TEACHER

    print(f"Loading teacher from {teacher_path}...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    teacher.eval()

    results = {}
    for name, p0_path, p1_path in PAIRS:
        t0 = time.time()
        print(f"\n=== Probing {name} ({args.loss}) ===", flush=True)
        m0 = AutoModelForCausalLM.from_pretrained(
            p0_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        m0.eval()
        r0 = sample_rollouts(m0, prompts, device, max_new_tokens=args.max_new_tokens, seed=42)
        c0 = precompute_teacher_logprobs(teacher, r0, device)
        g_00 = mean_full_vocab_grad(m0, c0, device, loss_type=args.loss)
        theta0 = [p.detach().float().cpu().clone() for p in m0.parameters() if p.requires_grad]
        m0.to("cpu")

        m1 = AutoModelForCausalLM.from_pretrained(
            p1_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)
        m1.eval()
        r1 = sample_rollouts(m1, prompts, device, max_new_tokens=args.max_new_tokens, seed=42)
        c1 = precompute_teacher_logprobs(teacher, r1, device)
        g_10 = mean_full_vocab_grad(m1, c0, device, loss_type=args.loss)  # grad at theta1 on d_{theta0}
        theta1 = [p.detach().float().cpu().clone() for p in m1.parameters() if p.requires_grad]
        del m1
        torch.cuda.empty_cache()

        m0.to(device)
        g_01 = mean_full_vocab_grad(m0, c1, device, loss_type=args.loss)  # grad at theta0 on d_{theta1}
        del m0
        torch.cuda.empty_cache()

        delta = vec_sub(theta1, theta0)
        gamma_delta = vec_sub(g_01, g_00)  # E_{d1}[g(theta0)] - E_{d0}[g(theta0)]
        h_delta = vec_sub(g_10, g_00)  # E_{d0}[g(theta1) - g(theta0)]

        d_norm = vec_norm(delta)
        g_norm = vec_norm(gamma_delta)
        h_norm = vec_norm(h_delta)
        rayleigh_gamma = vec_dot(delta, gamma_delta) / max(d_norm**2, 1e-12)
        rayleigh_h = vec_dot(delta, h_delta) / max(d_norm**2, 1e-12)
        cos_gh = vec_dot(gamma_delta, h_delta) / max(g_norm * h_norm, 1e-12)

        res = {
            "loss": args.loss,
            "n_prompts": len(prompts),
            "delta_norm": d_norm,
            "gamma_delta_norm": g_norm,
            "h_delta_norm": h_norm,
            "feedback_to_curvature_ratio": g_norm / max(h_norm, 1e-12),
            "rayleigh_gamma": rayleigh_gamma,
            "rayleigh_h": rayleigh_h,
            "rayleigh_ratio_gamma_over_h": rayleigh_gamma / (rayleigh_h if abs(rayleigh_h) > 1e-12 else 1e-12),
            "cos_gamma_h": cos_gh,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        results[name] = res
        print(json.dumps(res, indent=2), flush=True)

    Path(OUT_JSON).write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
