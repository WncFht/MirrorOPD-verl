# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Full backbone R and F gradients at selected individual decisions, with measured checkpoint drift."""

import argparse
import time
from pathlib import Path

import orjson
import torch

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
from examples.mirroropd.research.studies.coherence_plateau.case_branches import CASES
from examples.mirroropd.research.studies.coherence_plateau.geometry_cases import POOL, load
from examples.mirroropd.research.studies.coherence_plateau.token_coherence_probe import extract_flat_bb_grad


def dot(a, b):
    return torch.dot(a.reshape(-1), b.reshape(-1)).double().item()


def products(a, b, d):
    aa = dot(a, a)
    bb = dot(b, b)
    ab = dot(a, b)
    return dict(
        r2=aa,
        f2=bb,
        rf=ab,
        cos=ab / max((aa * bb) ** 0.5, 1e-30),
        r_gain=-dot(a, d),
        f_gain=-dot(b, d),
        delta2=dot(d, d),
    )


def run(root, family, limit):
    torch.set_flush_denormal(True)
    torch.set_float32_matmul_precision("highest")
    plan = orjson.loads((POOL / "plan.json").read_bytes())
    loc = {s["name"]: s["model"]["path"] for s in plan["scorers"]}
    keys = [f"{family}-u{x}" for x in (400, 960)]
    checkpoints = [tr.load(loc[k], torch.device("cpu"), 1000000).float() for k in keys]
    for model in checkpoints:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("model.layers."))
    weights = list(checkpoints[0].model.layers.parameters())
    count = sum(p.numel() for p in weights)
    direction = torch.empty(count)
    groups = []
    offset = 0
    with torch.no_grad():
        for (name, p), (label, q) in zip(
            checkpoints[0].model.layers.named_parameters(), checkpoints[1].model.layers.named_parameters(), strict=True
        ):
            assert name == label
            region = slice(offset, offset + p.numel())
            torch.sub(q.flatten(), p.flatten(), out=direction[region])
            groups.append((int(name.split(".")[0]), name.split(".")[1], region))
            offset += p.numel()
    assert offset == count
    gr = torch.empty_like(direction)
    gf = torch.empty_like(direction)
    pool = orjson.loads((POOL / "pool.json").read_bytes())
    agg = []
    components = []
    for seq, pos in CASES[:limit]:
        row = pool[seq]
        idx = row["selected_positions"].index(pos)
        lq = load(POOL / "teacher" / f"{seq:04d}.pt")["selected_logq"][idx : idx + 1]
        y = torch.tensor([row["prompt_ids"] + row["response_ids"][:pos]])
        reference = []
        for key in keys:
            lp = load(POOL / key / "tokens" / f"{seq:04d}.pt")["logp"][idx : idx + 1]
            reference.append(tr.analytic(lp, lq))
        for j, (model, ckpt) in enumerate(zip(checkpoints, keys, strict=True)):
            params = list(model.model.layers.parameters())
            h = model.model(input_ids=y, use_cache=False).last_hidden_state[:, -1, :]
            with torch.no_grad():
                lp = tr.project(model, h)
                r, f, a, b = tr.analytic(lp, lq)
                diff = max(abs(r.item() - reference[j][0].item()), abs(f.item() - reference[j][1].item()))
                if diff > 0.005:
                    raise ValueError(f"Different FP32 logit loss: {seq} {pos} {diff}")
                vectors = [v @ model.lm_head.weight for v in (a, b)]
            for k, buf in enumerate([gr, gf]):
                model.zero_grad(set_to_none=True)
                torch.autograd.backward(h, vectors[k], inputs=params, retain_graph=k == 0)
                extract_flat_bb_grad(params, buf)
            model.zero_grad(set_to_none=True)
            base = dict(sequence=seq, position=pos, model=ckpt)
            rows = [
                dict(**base, layer=layer, part=kind, tensor=t, **products(gr[sl], gf[sl], direction[sl]))
                for t, (layer, kind, sl) in enumerate(groups)
            ]
            components.extend(rows)
            total = {key: sum(x[key] for x in rows) for key in ["r2", "f2", "rf", "r_gain", "f_gain", "delta2"]}
            cos = total["rf"] / max((total["r2"] * total["f2"]) ** 0.5, 1e-30)
            agg.append(
                dict(
                    **base,
                    rkl=r.item(),
                    fkl=f.item(),
                    error=diff,
                    logit_cos=torch.nn.functional.cosine_similarity(a, b).item(),
                    hidden_cos=torch.nn.functional.cosine_similarity(*vectors).item(),
                    backbone_cos=cos,
                    real_r=(reference[0][0] - reference[1][0]).item(),
                    real_f=(reference[0][1] - reference[1][1]).item(),
                    **total,
                )
            )
            print(ckpt, seq, pos, diff, round(cos, 5), time.strftime("%T"), flush=True)
        tr.save_csv(root / f"case_{family}.csv", agg)
        tr.save_csv(root / f"case_{family}_parts.csv", components)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--family", choices=["rkl", "fkl"], required=True)
    p.add_argument("--limit", type=int)
    c = p.parse_args()
    run(c.folder, c.family, c.limit)
