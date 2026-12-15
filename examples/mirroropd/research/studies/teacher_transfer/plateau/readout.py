# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Spectrum of the centered, tied output matrix, computed using a float64 Gram matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .prefix_panel import MODELS_BY_NAME


def read_weight(directory):
    cfg = json.loads((directory / "config.json").read_text())
    name = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
    index = directory / "model.safetensors.index.json"
    filename = json.loads(index.read_text())["weight_map"][name] if index.is_file() else "model.safetensors"
    with safe_open(directory / filename, framework="pt", device="cpu") as stream:
        w = stream.get_tensor(name)
    if w.shape != (cfg["vocab_size"], cfg["hidden_size"]):
        raise ValueError(w.shape)
    return w


def spectrum(w):
    n, d = w.shape
    # A constant offset of every logit leaves the distribution invariant.
    x = w.to(torch.float64)
    x = x - x.mean(dim=0, keepdim=True)
    eig = torch.linalg.eigvalsh(x.T @ x)
    if eig.min() < -1e-11 * eig.max():
        raise ValueError("Non-positive semidefinite Gram")
    singular = eig.clamp_min(0).sqrt()
    return dict(
        rows=n,
        width=d,
        rank=int((singular > singular.max() * 1e-6).sum()),
        sigma_min=float(singular.min()),
        sigma_med=float(singular.median()),
        sigma_max=float(singular.max()),
        condition=float(singular.max() / singular.min()) if singular.min() > 0 else float("inf"),
        participation=float(eig.sum().square() / eig.square().sum()),
        stable_rank=float(eig.sum() / eig.max()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--codes", nargs="+", default=["S", "T", "C80", "C160", "I160", "T160", "TC160", "R960", "F960"])
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    rows = []
    for key in args.codes:
        row = dict(key=key, **spectrum(read_weight(MODELS_BY_NAME[key])))
        print(row, flush=True)
        rows.append(row)
        with args.out.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row.keys()))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
