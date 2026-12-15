# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen Qwen3 VJPs on paired training states and independently selected prompts.

Compute the exact full-vocabulary loss gradient (up to floating-point arithmetic)
at every retained prediction position. Backpropagate through the transformer, but
save only selected parameter blocks. The files are diagnostic derivatives; this
code never steps an optimizer or modifies a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import save_file

from .prefix_panel import model, seed_for
from .rollouts import ROOTS, digest, load_tokens

LAYERS = (2, 6, 9, 13, 16, 20, 23, 27)
DESIGNS = {
    "ci": ("C80", "C7", "I7", 6, 6),
    "fork": ("T80", "TC", "T", 6, 6),
    "unseen": ("C80", "EMA15", "I4R1", 11, 15),
}


def select(raw, panel, count):
    _, left, right, start, end = DESIGNS[panel]
    a, b = (pd.read_parquet(raw / f"{k}.parquet") for k in [left, right])
    a = a[a.outer.between(start, end)].copy()
    b = b[b.prompt.isin(a.prompt)]
    if len(a) != len(b) or len(a) < count or any(d.prompt.duplicated().any() for d in [a, b]):
        raise ValueError("Need one paired observation per prompt")
    if panel == "unseen":
        for tag in ["C7", "I7"]:
            if set(pd.read_parquet(raw / f"{tag}.parquet").prompt) & set(a.prompt):
                raise ValueError("Unseen population overlaps earlier training questions")
    a["rank"] = a.prompt.map(lambda k: seed_for(f"vjp-{k}"))
    a = a.sort_values("rank").head(count).reset_index(drop=True)
    b = b.set_index("prompt", drop=False).loc[a.prompt].reset_index(drop=True)
    if not a[["prompt", "target_hash", "input_hash"]].equals(b[["prompt", "target_hash", "input_hash"]]):
        raise ValueError("Mismatched inputs")
    return [(idx, row) for idx in range(count) for row in (a.iloc[idx], b.iloc[idx])]


def target_blocks(net):
    net.requires_grad_(False)
    groups = {}
    for layer in LAYERS:
        groups[f"o{layer:02}"] = [net.model.layers[layer].self_attn.o_proj.weight]
    for layer in (3, 14, 24):
        groups[f"down{layer:02}"] = [net.model.layers[layer].mlp.down_proj.weight]
    groups["norms"] = [p for name, p in net.model.named_parameters() if "norm" in name and p.ndim == 1]
    for params in groups.values():
        for param in params:
            param.requires_grad_(True)
    return groups


@torch.no_grad()
def derivatives(student, teacher, hs, ht, objective="rkl", chunk=128):
    """Analytic per-position logit VJP; both tied output matrices stay frozen."""
    results = []
    saved = []
    for left in range(0, len(hs), chunk):
        sl = slice(left, left + chunk)
        lp = student.lm_head(hs[sl]).float().log_softmax(-1)
        lq = teacher.lm_head(ht[sl]).float().log_softmax(-1)
        p, q = lp.exp(), lq.exp()
        hp = -(p * lp).sum(-1)
        hq = -(q * lq).sum(-1)
        ratio = lp - lq
        rkl = (p * ratio).sum(-1)
        fkl = -(q * ratio).sum(-1)
        rgrad = p * (ratio - rkl[:, None])
        g = rgrad if objective == "rkl" else p - q
        excess = (hp + rkl - hq).clamp_min(0)
        fisher = (rgrad * ratio).sum(-1).clamp_min(0)
        saved.append(torch.stack((rkl, fkl, excess, hp, hq, g.norm(dim=1), fisher), dim=1))
        w = student.lm_head.weight
        results.append(g.to(w.dtype) @ w)
    return torch.cat(results), torch.cat(saved)


def reductions(metrics, budget):
    excess = metrics[:, 2].double()
    before = torch.cat([excess.new_zeros(1), excess.cumsum(0)[:-1]])
    raw = torch.ones_like(before)
    binary = (before <= budget).double()
    soft = torch.exp(-before / budget)
    # A centered within-response rank modifies relative mass only, not question mass.
    ranks = metrics[:, 5].double().argsort(stable=True).argsort(stable=True).double()
    rank = (ranks - (len(ranks) - 1) / 2) / max(len(ranks) - 1, 1)
    return {"full": raw, "hard": binary, "soft": soft, "rank": 1 + rank}


def score_sample(row, s, t, groups, cap, modes, budget, objective):
    z = load_tokens(ROOTS[row.arm] / row.file)
    if row.response != digest(z["response_ids"]) or row.prompt != digest(z["prompt_ids"]):
        raise ValueError("Saved tokens changed")
    prompt = z["prompt_ids"]
    response = z["response_ids"][:cap]
    n = len(response)
    ids = torch.tensor([prompt + response[:-1]])
    sl = slice(len(prompt) - 1, None)
    t0 = time.monotonic()
    with torch.no_grad():
        ht = t.model(ids, use_cache=False).last_hidden_state[0, sl]
    t1 = time.monotonic()
    hs = s.model(ids, use_cache=False).last_hidden_state[0, sl]
    t2 = time.monotonic()
    if len(hs) != n or len(ht) != n:
        raise ValueError("Prefix indexing")
    dh, stats = derivatives(s, t, hs.detach(), ht, objective)
    t3 = time.monotonic()
    raw = reductions(stats, budget)
    packed = {}
    identical = []
    for j, mode in enumerate(modes):
        weight = raw[mode]
        if mode != "full" and "full" in modes[:j] and torch.equal(weight, raw["full"]):
            identical.append(mode)
            continue
        s.zero_grad(set_to_none=True)
        direction = (dh.float() * (weight / weight.sum()).float()[:, None]).to(hs.dtype)
        hs.backward(direction, retain_graph=j + 1 < len(modes))
        for group, params in groups.items():
            packed[f"{mode}/{group}"] = torch.cat([v.grad.detach().flatten() for v in params])
    if not torch.isfinite(stats).all() or not torch.isfinite(dh).all():
        raise ValueError("Numerical failure")
    meta = dict(
        arm=row.arm,
        prompt=row.prompt,
        source=row.file,
        original=int(row.n),
        n=n,
        outer=int(row.outer),
        stop=bool(row.stop),
        box=bool(row.box_match),
        identical=identical,
        times=[t1 - t0, t2 - t1, t3 - t2, time.monotonic() - t3],
        masses={k: float(w.sum()) for k, w in raw.items()},
        metrics=dict(
            zip(
                ["rkl", "fkl", "excess", "hp", "hq", "grad_norm", "fisher"],
                stats.double().mean(0).tolist(),
                strict=True,
            )
        ),
    )
    return packed, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--panel", choices=DESIGNS, required=True)
    p.add_argument("--cap", type=int, default=2048)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--modes", nargs="+", choices=["full", "hard", "soft", "rank"], default=["full", "hard"])
    p.add_argument("--budget", type=float, default=512)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    if not 0 <= args.index < args.shards or args.modes[0] != "full" or len(set(args.modes)) != len(args.modes):
        p.error("Use a valid shard number and an ordered list of reductions beginning with full.")
    torch.set_num_threads(args.threads)
    src = DESIGNS[args.panel][0]
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    cases = [(i, r) for i, r in select(args.raw, args.panel, args.count) if i % args.shards == args.index]
    out = args.out / args.panel
    out.mkdir(exist_ok=True, parents=True)
    objective = "fkl" if args.panel == "fork" else "rkl"
    settings = dict(
        checkpoint=src, objective=objective, dtype=str(dtype), budget=args.budget, modes=args.modes, cap=args.cap
    )
    student = model(src, dtype=dtype)
    teacher = model("T", dtype=dtype).requires_grad_(False)
    groups = target_blocks(student)
    t0 = time.monotonic()
    for seq, (idx, row) in enumerate(cases):
        dest = out / f"{idx:04d}-{row.arm}.safetensors"
        info = dest.with_suffix(".json")
        if info.exists() and dest.exists():
            previous = json.loads(info.read_text())
            if previous["settings"] != settings or previous["prompt"] != row.prompt:
                raise ValueError(f"Changed sample or settings at {info}")
            continue
        tensors, meta = score_sample(row, student, teacher, groups, args.cap, args.modes, args.budget, objective)
        save_file(tensors, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        info.write_text(json.dumps(dict(settings=settings, **meta)))
        del tensors
        print(seq + 1, len(cases), dest.name, meta["n"], meta["times"], time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    main()
