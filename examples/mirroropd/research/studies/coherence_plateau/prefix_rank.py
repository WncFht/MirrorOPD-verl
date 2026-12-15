# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the output rank of two frozen models on identical, archived prefixes. CPU only."""

import gzip
import hashlib
import json
from pathlib import Path

import torch
from transformers import Qwen3Model

BANK = Path("runs/qwen-ema-sweep-u240-20261212/rkl-s0-7k-u240/rollouts/raw/outer-000001")
HUB = Path("../model/hub")
MODELS = {
    "teacher": "Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554",
    "student": "Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
WIDTH = 2048


def bank():
    rows = []
    for path in sorted(BANK.glob("*.json.gz")):
        with gzip.open(path) as handle:
            r = json.load(handle)
        if len(r["response_ids"]) >= 128 and len(r["prompt_ids"]) <= 256:
            rows.append((r["prompt_ids"], r["response_ids"][:127]))
        if len(rows) == 32:
            return rows
    raise ValueError("Incomplete prefix panel")


@torch.inference_mode()
def probe(path, rows):
    model = (
        Qwen3Model.from_pretrained(
            HUB / path, torch_dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
        )
        .cpu()
        .eval()
    )
    assert model.config.tie_word_embeddings
    states = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        size = max(len(p) + len(y) for p, y in batch)
        ids = torch.tensor([p + y + [0] * (size - len(p) - len(y)) for p, y in batch])
        # Causality makes right-padding invisible at selected receiver positions.
        h = model(input_ids=ids, use_cache=False).last_hidden_state
        states.extend(h[i, len(p) - 1 : len(p) + 127].clone() for i, (p, _) in enumerate(batch))
    h = torch.cat(states).double()
    w = model.embed_tokens.weight.double()
    w -= w.mean(0)
    h_mean = h.mean(0)
    # Double centering also removes any possible constant output bias.
    x = h - h_mean
    r = torch.linalg.qr(x, mode="r").R
    chol = torch.linalg.cholesky(w.T @ w)
    _, s, vh = torch.linalg.svd(r @ chol, full_matrices=False)
    # x W^T = (x L) (W L^{-T})^T. Project x L onto the leading right singular vectors.
    tail = vh[WIDTH:]
    error = ((x @ chol) @ tail.T) @ tail
    dh = torch.linalg.solve_triangular(chol.T, error.T, upper=True).T
    assert torch.allclose((dh @ chol).square().sum(), s[WIDTH:].square().sum(), rtol=1e-7, atol=1e-10)
    kls = []
    for a, b in zip(h.split(64), dh.split(64), strict=True):
        lp = (a @ w.T).log_softmax(1)
        approx = ((a - b) @ w.T).log_softmax(1)
        kls.append(torch.stack([(lp.exp() * (lp - approx)).sum(1), (approx.exp() * (approx - lp)).sum(1)]))
    kl = torch.cat(kls, 1)
    return dict(
        model=path,
        rows=len(h),
        vocab=len(w),
        width=h.shape[1],
        s1=s[0].item(),
        s2048=s[WIDTH - 1].item(),
        s2049=s[WIDTH].item() if len(s) > WIDTH else 0.0,
        s_last=s[-1].item(),
        tail_energy_ratio=(s[WIDTH:].square().sum() / s.square().sum()).item(),
        logit_rmse=(s[WIDTH:].norm() / (len(h) * len(w)) ** 0.5).item(),
        projection_mean_fkl=kl[0].mean().item(),
        projection_mean_rkl=kl[1].mean().item(),
    )


if __name__ == "__main__":
    data = bank()
    report = {"torch": torch.__version__, "bank_sha256": hashlib.sha256(json.dumps(data).encode()).hexdigest()}
    for name, checkpoint in MODELS.items():
        report[name] = probe(checkpoint, data)
    print(json.dumps(report, indent=2))
