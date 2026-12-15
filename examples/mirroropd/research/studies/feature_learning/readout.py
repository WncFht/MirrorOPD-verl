# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Disentangle hidden-state and readout drift at fixed response positions."""

import argparse
import json

import torch

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model

from .qwen_probe import OUT, ROOT, T, kl, model, panel

LAYERS = (0, 7, 14, 20, 27)


def features(net, rows):
    reps = {k: [] for k in LAYERS}
    for row in rows:
        hs = net.model(torch.tensor([row]), use_cache=False, output_hidden_states=True).hidden_states
        for k in LAYERS:
            reps[k].append(hs[k + 1][0, -T:].clone())
    return {k: torch.cat(v) for k, v in reps.items()}


def cka(x, y):
    a, b = [v - v.mean(0) for v in (x, y)]
    ka, kb = a @ a.T, b @ b.T
    return float((ka * kb).sum() / (ka.norm() * kb.norm()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="Measure exported u40/u80/u160 models for one matrix arm")
    args = parser.parse_args()
    torch.set_num_threads(6)
    rows = list(panel().values())
    base = model(available_model("Qwen3-1.7B"))
    h0 = features(base, rows)
    z0 = base.lm_head(h0[27])
    runs = paths.REPO_ROOT / "runs"
    results = {}
    checkpoints = {
        "rkl-u320": runs
        / "qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-rkl-full-b256-r16-u320/model",
        "fkl-u160": runs
        / "qwen-forward-kl-full-160u-evaluations-20261203/checkpoints/qwen4bi-forward-kl-full-u160/model",
        "rkl-s0-4k-u160": ROOT / "exported_models/rkl-s0-4k-u160",
    }
    dest = OUT / "readout.json"
    if args.name:
        if args.name not in json.loads((OUT / "matrix.json").read_text()):
            raise ValueError("Unknown matrix arm")
        checkpoints = {f"u{step}": paths.ckpt_dir(args.name, step) / "hf" for step in (40, 80, 160)}
        dest = OUT / f"readout-{args.name}.json"
    for name, path in checkpoints.items():
        net = model(path)
        h = features(net, rows)
        z = net.lm_head(h[27])
        vals = [cka(h0[k], h[k]) for k in LAYERS]
        ranks = {}
        for k in LAYERS:
            param = f"model.layers.{k}.self_attn.o_proj.weight"
            dw = net.get_parameter(param) - base.get_parameter(param)
            gram = dw.T @ dw
            ranks[k] = dict(
                delta=float(dw.norm()), rank=float(gram.trace().square() / gram.square().sum().clamp_min(1e-30))
            )
        norm2 = {"backbone": 0.0, "tied": 0.0}
        for n, p in net.named_parameters():
            group = "tied" if "embed_tokens" in n or "lm_head" in n else "backbone"
            norm2[group] += float((p - base.get_parameter(n)).norm()) ** 2
        results[name] = dict(
            displacement={k: v**0.5 for k, v in norm2.items()},
            cka=vals,
            mean=sum(vals) / len(vals),
            kl_init=kl(z, z0),
            kl_reset_head=kl(z, base.lm_head(h[27])),
            kl_reset_hidden=kl(z, net.lm_head(h0[27])),
            projection=ranks,
        )
        print(name, results[name], flush=True)
        del net
    OUT.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
