# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matrix-free Top Hessian Eigenvalue (Power Iteration + Pearlmutter HVP),
Empirical Fisher Trace, and SAM Sharpness probe across Base vs Instruct checkpoints."""

import json
import math
import time

import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

HUB = "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub"
STORE = "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/models"
PARQUET = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/"
    "analyses/offline-fkl-qwen4b-4x/trajectories_shuffled.parquet"
)
OUT_JSON = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "examples/mirroropd/docs/experiments/offline-fkl-warmup/data/hessian_sharpness_results.json"
)

MODELS = [
    ("Base_u0", f"{HUB}/Qwen--Qwen3-1.7B-Base/ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    ("Base FKL-1e5 u960", f"{STORE}/offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/ckpts/u960/hf"),
    ("Base Cold u0->RKL u320", f"{STORE}/base-u0-to-opd-rkl-r16-u640/ckpts/global_step_20/hf"),
    ("Base Warm u960->RKL u320", f"{STORE}/base-warmup-u960-to-opd-rkl-r16-u640/ckpts/global_step_20/hf"),
    ("Inst_u0", f"{HUB}/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    ("Inst Offline FKL u320", f"{STORE}/offline-full-fkl-qwen4b-4x-lr1e6/ckpts/u320/hf"),
    ("Inst Cold RKL u160", f"{STORE}/qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160/hf"),
]


def load_probe_batch(n_samples=16, max_resp=384):
    tbl = pq.read_table(PARQUET, columns=["prompt_ids", "response_ids"]).slice(0, n_samples * 4)
    samples = []
    for p_ids, r_ids in zip(tbl["prompt_ids"].to_pylist(), tbl["response_ids"].to_pylist(), strict=False):
        if len(r_ids) < 128:
            continue
        r_cut = r_ids[:max_resp]
        inp = p_ids + r_cut
        # labels: -100 on prompt, token id on response
        lbl = [-100] * len(p_ids) + r_cut
        samples.append((torch.tensor([inp], dtype=torch.long), torch.tensor([lbl], dtype=torch.long)))
        if len(samples) >= n_samples:
            break
    return samples


def response_ce_loss(model, inp, lbl):
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = lbl[:, 1:]
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
    )


def probe_model(name, path, samples, device, n_iters=18):
    t0 = time.time()
    print(f"\n=== Probing {name} ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]

    # 1. Per-sample loss, Empirical Fisher Trace, and mean gradient g
    per_losses = []
    fisher_traces = []
    mean_g = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    n = len(samples)
    with sdpa_kernel(SDPBackend.MATH):
        for inp, lbl in samples:
            inp, lbl = inp.to(device), lbl.to(device)
            loss = response_ce_loss(model, inp, lbl)
            grads = torch.autograd.grad(loss, params, create_graph=False)
            g2 = sum(float(g.float().pow(2).sum().item()) for g in grads)
            per_losses.append(float(loss.item()))
            fisher_traces.append(g2)
            for mg, g in zip(mean_g, grads, strict=False):
                mg.add_(g.float(), alpha=1.0 / n)

    mean_loss = sum(per_losses) / n
    emp_fisher_tr = sum(fisher_traces) / n
    g_norm = math.sqrt(sum(float(mg.pow(2).sum().item()) for mg in mean_g))

    # 2. SAM Sharpness: L(theta + rho * g/||g||) - L(theta) at rho=0.05
    rho = 0.05
    with torch.no_grad():
        for p, mg in zip(params, mean_g, strict=False):
            p.add_((mg * (rho / max(g_norm, 1e-12))).to(p.dtype))
        pert_losses = []
        for inp, lbl in samples:
            inp, lbl = inp.to(device), lbl.to(device)
            pert_losses.append(float(response_ce_loss(model, inp, lbl).item()))
        for p, mg in zip(params, mean_g, strict=False):
            p.sub_((mg * (rho / max(g_norm, 1e-12))).to(p.dtype))
    sam_sharp = (sum(pert_losses) / n) - mean_loss

    # 3. Directional curvature along g: g^T H g / ||g||^2 + Power Iteration for Top Hessian lambda_max
    def hvp(v_list):
        hv_acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        with sdpa_kernel(SDPBackend.MATH):
            for inp, lbl in samples:
                inp, lbl = inp.to(device), lbl.to(device)
                loss = response_ce_loss(model, inp, lbl)
                grads = torch.autograd.grad(loss, params, create_graph=True)
                dot = sum((g.float() * v).sum() for g, v in zip(grads, v_list, strict=False))
                hvs = torch.autograd.grad(dot, params, create_graph=False)
                for acc, h in zip(hv_acc, hvs, strict=False):
                    acc.add_(h.float(), alpha=1.0 / n)
        return hv_acc

    g_unit = [mg / max(g_norm, 1e-12) for mg in mean_g]
    hg = hvp(g_unit)
    grad_dir_curv = sum(float((u * h).sum().item()) for u, h in zip(g_unit, hg, strict=False))

    # Power Iteration (fixed seed for reproducibility across models)
    gen = torch.Generator(device=device).manual_seed(42)
    v = [torch.randn(p.shape, generator=gen, device=device, dtype=torch.float32) for p in params]
    v_norm = math.sqrt(sum(float(x.pow(2).sum().item()) for x in v))
    v = [x / v_norm for x in v]

    lam_hist = []
    for it in range(1, n_iters + 1):
        hv = hvp(v)
        lam = sum(float((vi * hvi).sum().item()) for vi, hvi in zip(v, hv, strict=False))
        hv_norm = math.sqrt(sum(float(hvi.pow(2).sum().item()) for hvi in hv))
        v = [hvi / max(hv_norm, 1e-12) for hvi in hv]
        lam_hist.append(lam)
        if it in (1, 5, 10, 15, n_iters):
            print(f"  iter {it:2d}: lambda={lam:10.3f}", flush=True)

    dt = time.time() - t0
    res = dict(
        name=name,
        nll_loss=mean_loss,
        grad_norm=g_norm,
        emp_fisher_trace=emp_fisher_tr,
        grad_dir_curvature=grad_dir_curv,
        sam_sharpness_0p05=sam_sharp,
        lambda_max=lam_hist[-1],
        lambda_history=lam_hist,
        elapsed_s=dt,
    )
    print(
        f"DONE {name} ({dt:.1f}s): NLL={mean_loss:.4f} |g|={g_norm:.3f} "
        f"FisherTr={emp_fisher_tr:.1f} gHg={grad_dir_curv:.2f} "
        f"SAM={sam_sharp:.4f} lambda_max={lam_hist[-1]:.2f}",
        flush=True,
    )
    del mean_g, g_unit, v
    torch.cuda.empty_cache()
    return res


def main():
    device = torch.device("cuda:0")
    samples = load_probe_batch(n_samples=16, max_resp=384)
    print(f"Loaded {len(samples)} fixed probe trajectories (response_len=384 each).", flush=True)
    results = []
    for name, path in MODELS:
        results.append(probe_model(name, path, samples, device, n_iters=18))
        with open(OUT_JSON, "w") as fh:
            json.dump(results, fh, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    for r in results:
        print(
            f"{r['name']:<26s} | NLL={r['nll_loss']:.4f} |g|={r['grad_norm']:5.2f} "
            f"| FisherTr={r['emp_fisher_trace']:7.1f} | gHg={r['grad_dir_curvature']:7.2f} "
            f"| SAM={r['sam_sharpness_0p05']:.4f} | lambda_max={r['lambda_max']:8.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
