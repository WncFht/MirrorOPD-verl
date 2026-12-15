# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Held-out differential of a randomized, two-choice first-fork preference test.

These evaluation gradients are for diagnostics only. They must not choose the
weights, source or examples for training. Save the gradient of *negative* score
for sign compatibility with the other VJPs. Never modify model parameters.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import torch
from safetensors.torch import save_file

from .outcomes import MATH
from .prefix_panel import model, seed_for
from .vjp import target_blocks


def prepare(df, folds, outcome):
    identities = df[["task", "prompt"]].drop_duplicates().copy()
    identities["rank"] = identities.prompt.map(lambda s: seed_for(f"value-{s}"))
    identities = identities.sort_values(["task", "rank"], ignore_index=True)
    identities["fold"] = identities.groupby("task").cumcount() % folds
    d = df.merge(identities, on=["task", "prompt"], validate="many_to_one")
    pairs = d.groupby("prompt").ctx.transform("size")
    questions = identities.groupby(["task", "fold"]).prompt.transform("size")
    qsize = identities.set_index("prompt").assign(count=questions.to_numpy())["count"]
    # Negative score. At the reference model, either candidate is taken with probability 1/2.
    den = 4 * len(MATH) * pairs * d.prompt.map(qsize)
    d["wt"] = -d[outcome] / den
    d = d[(d.ctx >= 0) & d.wt.ne(0)]
    parts = []
    for k, sgn in [("x", 1), ("y", -1)]:
        parts.append(d[["ctx", "prompt", "fold", k, "wt"]].rename(columns={k: "token"}).assign(wt=sgn * d.wt))
    w = pd.concat(parts).groupby(["fold", "prompt", "ctx", "token"], as_index=False).wt.sum()
    np.testing.assert_allclose(w.groupby("ctx").wt.sum(), 0, atol=1e-12)
    if w.groupby("ctx").prompt.nunique().max() != 1:
        raise ValueError("Prompt collision")
    return identities, w[w.wt.abs() > 1e-15].copy()


def accumulate(nets, records, contexts, budget):
    net, groups = nets
    sums = {k: torch.zeros(sum(v.numel() for v in g), dtype=torch.float32) for k, g in groups.items()}
    batches = 0
    indexes = sorted(records.ctx.unique(), key=lambda i: len(contexts[i]))
    i = 0
    while i < len(indexes):
        j = i + 1
        while j < len(indexes) and (j - i + 1) * len(contexts[indexes[j]]) <= budget:
            j += 1
        ctx = indexes[i:j]
        subset = records[records.ctx.isin(ctx)]
        near = {k: position for position, k in enumerate(ctx)}
        ids = [torch.tensor(contexts[k]) for k in ctx]
        lengths = torch.tensor([len(x) for x in ids])
        inp = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
        net.zero_grad(set_to_none=True)
        h = net.model(inp, use_cache=False).last_hidden_state[torch.arange(len(ids)), lengths - 1]
        with torch.no_grad():
            weight = net.lm_head.weight[torch.as_tensor(subset.token.to_numpy())].float()
            vector = torch.zeros_like(h, dtype=torch.float32)
            vector.index_add_(
                0,
                torch.as_tensor(subset.ctx.map(near).to_numpy()),
                weight * torch.as_tensor(subset.wt.to_numpy(), dtype=torch.float32)[:, None],
            )
        h.backward(vector.to(h.dtype))
        for k, g in groups.items():
            sums[k].add_(torch.cat([p.grad.detach().flatten() for p in g]))
        batches += 1
        i = j
    if not batches or any(not v.isfinite().all() for v in sums.values()):
        raise ValueError("Missing or invalid gradient")
    return {f"full/{k}": v.bfloat16() for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", default="C80", choices=["C80", "T80"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--outcome", default="strict", choices=["strict", "score", "by8"])
    p.add_argument("--exclude", type=Path, help="Lexical overlap screen with a test_prompt column")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    net = model(args.key)
    groups = target_blocks(net)
    contexts = orjson.loads((args.root / f"{args.key}.contexts.json").read_bytes())
    data = pd.read_parquet(args.root / f"{args.key}.pairs.parquet")
    screened = args.exclude is not None
    if screened:
        excluded = set(pd.read_csv(args.exclude)["test_prompt"])
        data = data[~data.prompt.isin(excluded)]
    ids, w = prepare(data, args.folds, args.outcome)
    print("States", w.ctx.nunique(), "questions", len(ids), flush=True)
    label = "screened" if screened else "value"
    out = args.out / f"{label}-{args.key}-{args.outcome}"
    out.mkdir(parents=True, exist_ok=True)
    ids.to_csv(out / "folds.csv", index=False)
    start = time.monotonic()
    for index, rows in w.groupby("fold"):
        dest = out / f"{index:04}-value.safetensors"
        grad = accumulate((net, groups), rows, contexts, args.batch_tokens)
        save_file(grad, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        info = dict(
            arm=label,
            prompt=f"fold{index}",
            settings=dict(
                checkpoint=args.key, modes=["full"], outcome=args.outcome, folds=args.folds, screened=screened
            ),
            identical=[],
            n=1,
            source=args.key,
            masses=dict(full=1.0),
            observed=rows.ctx.nunique(),
        )
        dest.with_suffix(".json").write_text(json.dumps(info))
        print(index + 1, args.folds, rows.ctx.nunique(), time.monotonic() - start, flush=True)
        del grad


if __name__ == "__main__":
    main()
