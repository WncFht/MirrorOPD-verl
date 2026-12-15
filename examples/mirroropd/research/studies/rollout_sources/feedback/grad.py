# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only per-example gradient sketches. Scores, FKL and RKL are ascent directions."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from panel import BANK, MODELS
from transformers import AutoConfig, AutoModelForCausalLM

START = time.monotonic()


def msg(*args):
    print(round(time.monotonic() - START, 2), *args, flush=True)


def init(n=18):
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)
    torch.manual_seed(261212)
    torch.set_flush_denormal(True)


def model_path(key):
    if key == "u320":
        return BANK[key] / "model"
    names = {
        "u0": "Qwen--Qwen3-1.7B",
        "teacher": "Qwen--Qwen3-4B-Instruct-2507",
        "r1": "deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B",
    }
    return next((MODELS / names[key]).glob("*/config.json")).parent


def model(key):
    p = model_path(key)
    return checked_model(p)


def checked_model(p):
    msg("loading", str(p))
    doc = json.loads((p / "config.json").read_text())
    cfg = AutoConfig.from_pretrained(p, local_files_only=True)
    rp = doc.get("rope_parameters", {})
    assert rp.get("rope_type", "default") == "default"
    base = rp.get("rope_theta", doc.get("rope_theta"))
    assert base is not None and doc.get("rope_scaling") is None
    cfg.rope_theta = base
    m = AutoModelForCausalLM.from_pretrained(
        p, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    inv = m.model.rotary_emb.inv_freq.float()
    truth = base ** (-torch.arange(len(inv)).float() / len(inv))
    torch.testing.assert_close(inv, truth, rtol=0.005, atol=1.0e-10)
    msg("RoPE verified", cfg.rope_theta, inv[-1].item())
    return m.eval().requires_grad_(False)


def hidden(m, seq, pos, grad):
    lens = [len(x) for x in seq]
    x = torch.tensor([s + [0] * (max(lens) - len(s)) for s in seq])
    emb = m.model.embed_tokens(x).detach().requires_grad_(grad)
    h = m.model(inputs_embeds=emb, use_cache=False).last_hidden_state
    return h[torch.arange(len(x))[:, None], torch.as_tensor(pos)].contiguous()


class Sketch:
    """Sample rows and columns separately within each matrix. Same coordinates per model."""

    def __init__(self, m, k=48, seed=901):
        self.coords = torch.Generator().manual_seed(seed)
        self.k = k
        self.saved = {}
        self.hooks = []
        self.names = []
        for name, mod in m.model.layers.named_modules():
            if isinstance(mod, torch.nn.Linear):
                self.hooks.append(mod.register_forward_hook(self.hook(name, mod)))
                self.names.append(name)
        self.head = m.lm_head.weight.detach()
        msg("tracked matrices", len(self.names), "width", k)

    def hook(self, name, mod):
        k = self.k
        a = torch.randperm(mod.in_features, generator=self.coords)[:k]
        b = torch.randperm(mod.out_features, generator=self.coords)[:k]
        scale = (mod.out_features * mod.in_features) ** 0.5 / k

        def fetch(_, inp, out):
            if not out.requires_grad:
                return
            X = inp[0].detach().index_select(-1, a).float()

            def capture(d):
                U = d.index_select(-1, b).float()
                self.saved[name] = U.transpose(1, 2).bmm(X) * scale

            out.register_hook(capture)

        return fetch

    def backward(self, h, dlogits, last=False):
        dh = (dlogits.bfloat16() @ self.head) / h.shape[1]
        return self.back_hidden(h, dh.view_as(h), last)

    def back_hidden(self, h, dh, last=False):
        self.saved.clear()
        h.backward(dh, retain_graph=not last)
        assert len(self.saved) == len(self.names)
        result = torch.stack([self.saved[k] for k in self.names], dim=1).flatten(2)
        assert result.isfinite().all()
        return result

    def close(self):
        for hk in self.hooks:
            hk.remove()


def grams(data, path, **metadata):
    # Split every matrix's sampled input columns into halves before the Gram product.
    msg("gram shapes", data.shape)
    halves = []
    for j in (0, 1):
        g = data[:, :, j::2].contiguous().flatten(1)
        halves.append((2 * (g @ g.T)).numpy())
        del g
    np.savez(Path(path), halves=np.stack(halves), norms=data.square().sum(-1).numpy(), **metadata)
    msg("wrote", path)


def score(p, tok):
    return (-p).scatter_add_(1, tok.reshape(-1, 1), torch.ones(p.size(0), 1))


def rkl(lp, lq):
    p = lp.exp()
    d = lq - lp
    return p * (d - (p * d).sum(1, keepdim=True))
