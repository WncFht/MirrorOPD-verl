# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched real prefixes. Measure the leading direction and transfer of RMSNorm gradients."""

import gzip
import json

import torch

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model

from .qwen_probe import OUT, T, model


def features(net, rows):
    # Right padding is invisible to causal attention on selected tokens.
    result = []
    for i in range(0, len(rows), 8):
        batch = [torch.tensor(r["prompt"] + r["response"][: T - 1]) for r in rows[i : i + 8]]
        inp = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        h = net.model(inp, use_cache=False).last_hidden_state
        result.extend([s[len(v) - T : len(v)].clone() for s, v in zip(h, batch, strict=True)])
    return torch.stack(result)


def geom(x, ref):
    x = x.double()
    ref = ref.double()
    gram = x @ x.T
    energy = gram.trace()
    n = len(x)
    # Score descent of a shared RMSNorm scale on all *other* questions.
    cross = x @ ref.T
    return dict(
        D=float((gram.sum() - energy) / ((n - 1) * energy)),
        rank=float(energy.square() / gram.square().sum()),
        top1=float(torch.linalg.eigvalsh(gram)[-1] / energy),
        energy=float(energy / n),
        transfer=float((cross.sum() - cross.trace()) / ((n - 1) * energy.sqrt() * ref.norm())),
    )


def probe(net, rows, logq):
    h = features(net, rows)
    w = net.lm_head.weight
    grads = {}
    for i in range(0, len(rows), 8):
        hidden = h[i : i + 8]
        p = net.lm_head(hidden).log_softmax(-1)
        q = logq[i : i + 8]
        r = p - q
        p = p.exp()
        kl = (p * r).sum(-1, keepdim=True)
        y = torch.tensor([x["response"][:T] for x in rows[i : i + 8]])
        hard = p.scatter_add(-1, y[..., None], -torch.ones_like(kl))
        for mode, g in dict(
            observed=hard, soft=p - q.exp(), rkl=p * (r - kl), raw=p * r, gauge=p * (r - kl) + kl / p.size(-1)
        ).items():
            dh = g @ w
            grads.setdefault(mode, []).append((dh.mean(1), (dh * hidden / net.model.norm.weight).mean(1)))
    groups = {}
    for j, kind in enumerate(["hidden", "norm"]):
        groups[kind] = {}
        chunks = {k: torch.cat([x[j] for x in v]).chunk(2) for k, v in grads.items()}
        for b, bank in enumerate(["initial", "teacher"]):
            groups[kind][bank] = {k: geom(x[b], chunks["soft"][1]) for k, x in chunks.items()}
    return groups


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    with gzip.open(paths.REPO_ROOT / "runs/opd-feature-propagation-20261208/panel.json.gz") as f:
        records = json.load(f)
    banks = [{r["q"]: r for r in records if r["bank"] == b and len(r["response"]) >= T} for b in ("initial", "teacher")]
    ids = sorted(banks[0].keys() & banks[1].keys())[:32]
    rows = [b[q] for b in banks for q in ids]
    assert all(banks[0][k]["prompt"] == banks[1][k]["prompt"] for k in ids)
    teacher = model(available_model("Qwen3-4B-Instruct-2507"))
    h = features(teacher, rows)
    logq = torch.cat([teacher.lm_head(x).log_softmax(-1) for x in h.split(8)])
    del teacher
    out = {"ids": ids, "tokens": T}
    checkpoints = {
        "u0": available_model("Qwen3-1.7B"),
        "rkl-u320": paths.REPO_ROOT
        / "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-rkl-full-b256-r16-u320/model",
    }
    for name, path in checkpoints.items():
        net = model(path)
        out[name] = probe(net, rows, logq)
        del net
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / "paired.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
