# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Within-prompt Gram matrices for every parameter in an untied Qwen2 model."""

import argparse
import gzip
import json

import numpy as np
import torch
from full_score import gram
from grad import init, model, msg, score
from panel import ROOT


def rowsum_gram(v):
    v = v.flatten(1).float()
    return (v @ v.T).double()


def embed_gram(ids, grad):
    _, ix = ids.unique(return_inverse=True)
    table = torch.zeros(len(ids), int(ix.max()) + 1, grad.shape[-1])
    table.scatter_add_(1, ix[:, :, None].expand_as(grad), grad.float())
    return rowsum_gram(table)


class InclusiveTrack:
    def __init__(self, m):
        assert not m.config.tie_word_embeddings
        self.handles = []
        self.names = set()
        self.saved = {}
        for key, mod in m.model.named_modules():
            if not list(mod.parameters(recurse=False)):
                continue
            name = "model." + key
            if isinstance(mod, torch.nn.Embedding):
                self.names.add(name + ".weight")
            elif isinstance(mod, torch.nn.Linear):
                self.names.add(name + ".weight")
                if mod.bias is not None:
                    self.names.add(name + ".bias")
                self.handles.append(mod.register_forward_hook(self.linear(name)))
            elif mod.__class__.__name__ == "Qwen2RMSNorm":
                self.names.add(name + ".weight")
                self.handles.append(mod.register_forward_hook(self.norm(name)))
            else:
                raise ValueError(name)
        self.names.add("lm_head.weight")
        assert self.names == set(dict(m.named_parameters()))
        self.count = sum(p.numel() for p in m.parameters())

    def linear(self, name):
        def capture(mod, inputs, out):
            x = inputs[0].detach()

            def save(d):
                self.saved[name + ".weight"] = gram(x, d, self.prompt)
                if mod.bias is not None:
                    self.saved[name + ".bias"] = rowsum_gram(d.float().sum(1))

            out.register_hook(save)

        return capture

    def norm(self, name):
        def capture(mod, inputs, out):
            x = inputs[0].detach()

            def save(d):
                norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + mod.variance_epsilon)
                self.saved[name + ".weight"] = rowsum_gram((d.float() * norm.to(d.dtype).float()).sum(1))

            out.register_hook(save)

        return capture

    def close(self):
        for h in self.handles:
            h.remove()

    def measure(self, m, prompt, answers):
        self.saved.clear()
        self.prompt = len(prompt)
        ids = torch.tensor([prompt + y[:-1] for y in answers])
        ng, L = len(ids), len(answers[0])
        emb = m.model.embed_tokens(ids).detach().requires_grad_(True)
        h = m.model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -L:, :].contiguous()
        x = h.detach().flatten(0, 1)
        logits = (x @ m.lm_head.weight.T).float()
        d = score(logits.softmax(-1), torch.tensor(answers)).to(x.dtype)
        # Evaluate a single sequence score divided by the same fixed L for each answer.
        dh = (d @ m.lm_head.weight) / L
        del logits
        self.saved["lm_head.weight"] = gram(h.detach(), d.view(ng, L, -1), 0) / (L * L)
        del d
        h.backward(dh.view_as(h))
        self.saved["model.embed_tokens.weight"] = embed_gram(ids, emb.grad)
        assert set(self.saved) == self.names
        M = torch.stack([self.saved[k] for k in sorted(self.names)])
        H = M.sum(0)
        assert torch.isfinite(M).all()
        assert torch.linalg.eigvalsh((H + H.T) / 2).min() > -H.diag().mean() * 1.0e-5
        return M


def unit():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    conf = Qwen2Config(
        vocab_size=37,
        hidden_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=96,
        tie_word_embeddings=False,
    )
    m = Qwen2ForCausalLM(conf).eval().requires_grad_(False)
    a = [1, 2, 1, 2]
    b = [[3, 1, 6, 6], [1, 1, 2, 3], [3, 1, 6, 6], [5, 1, 6, 6]]
    track = InclusiveTrack(m)
    approx = track.measure(m, a, b)
    track.close()
    m.requires_grad_(True)
    direct = []
    for r in b:
        m.zero_grad(set_to_none=True)
        z = m(torch.tensor([a + r[:-1]]), use_cache=False).logits[0, -len(r) :]
        z.log_softmax(-1).gather(1, torch.tensor(r)[:, None]).mean().backward()
        direct.append({k: v.grad.detach().flatten().clone() for k, v in m.named_parameters()})
    for i, k in enumerate(sorted(track.names)):
        rebuilt = torch.stack([row[k] for row in direct]).double()
        expected = rebuilt @ rebuilt.T
        torch.testing.assert_close(approx[i], expected, rtol=4.0e-4, atol=1.0e-7, msg=lambda s, k=k: f"{k} {s}")
    msg("direct gradient verified", track.count, len(track.names))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--unit", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    init(args.threads)
    if args.unit:
        unit()
        return
    m = model("r1")
    track = InclusiveTrack(m)
    msg("parameters", track.count, "arrays", len(track.names))
    sources = sorted(ROOT.glob("r1-T*-n24-G16-L32-cdf.json.gz"), reverse=True)
    assert len(sources) == 2
    for src in sources:
        with gzip.open(src, "rt") as fp:
            data = json.load(fp)
        out = ROOT / ("all-" + src.name.split(".json.gz")[0])
        out.mkdir(exist_ok=True)
        for i, row in enumerate(data):
            if i % args.world != args.rank:
                continue
            dest = out / f"{i:03d}.npz"
            if dest.exists():
                with np.load(dest) as f:
                    assert str(f["id"]) == row["q"] and list(f["names"]) == sorted(track.names)
                continue
            val = track.measure(m, row["prompt"], row["y"]).numpy()
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp, grams=val, id=row["q"], domain=row["domain"], params=track.count, names=sorted(track.names)
            )
            tmp.replace(dest)
            H = val.sum(0)
            msg(src.stem, i, row["domain"], "residual", 1 - H.mean() / np.trace(H) * len(H))
    track.close()


if __name__ == "__main__":
    main()
