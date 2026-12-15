# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""All linear-weight coordinates in all transformer blocks, no sampled coordinates."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from grad import hidden, init, model, msg, score
from panel import ROOT
from stats import block, indices, score_metrics, summarize, table, within


def inner(x, u):
    return ((x @ x.transpose(-1, -2)) * (u @ u.transpose(-1, -2))).sum((-1, -2), dtype=torch.float64)


def gram(x, u, prompt):
    # The prompt activation is identical across the G sampled continuations.
    # Split X into prompt and answer, expand <X_i^T U_i, X_j^T U_j> into four terms.
    g = x.shape[0]
    assert torch.equal(x[:, :prompt], x[:1, :prompt].expand(g, -1, -1))
    xp = x[0, :prompt].float()
    up = u[:, :prompt].contiguous().float()
    xa = x[:, prompt:].flatten(0, 1).float()
    ua = u[:, prompt:].flatten(0, 1).float()
    h = ((xp @ xp.T) @ up).flatten(1) @ up.flatten(1).T
    if len(xa) == 0:
        return h.double()
    n = len(xa) // g
    k = ((xa @ xa.T) * (ua @ ua.T)).view(g, n, g, n).sum((1, 3), dtype=torch.float64)
    y = xp @ xa.T
    a = (up @ ua.T) * y
    c = a.view(g, prompt, g, n).sum((1, 3), dtype=torch.float64)
    return h.double() + k + c + c.T


class Track:
    def __init__(self, m):
        self.names = []
        self.params = 0
        self.saved = {}
        self.hooks = []
        for name, layer in m.model.layers.named_modules():
            if isinstance(layer, torch.nn.Linear):
                self.hooks.append(layer.register_forward_hook(self.hook(name)))
                self.params += layer.weight.numel()
                self.names.append(name)

    def hook(self, name):
        def capture(_, inp, out):
            x = inp[0].detach()

            def save(d):
                self.saved[name] = gram(x, d, self.prompt)

            out.register_hook(save)

        return capture

    def close(self):
        for h in self.hooks:
            h.remove()


def summary(path):
    f = np.load(path)
    actual = f["grams"].sum(1)
    a = np.load(ROOT / (str(f["source"]) + ".npz"))
    ix = indices(a["meta"], "replay_raw")[f["ix"]]
    approx = within(block(a["halves"].mean(0), ix))
    n, g, _ = actual.shape

    def results(arrays):
        K = np.zeros((n, g, n, g))
        out = {}
        for label, mat in zip(["all", "sample"], arrays, strict=False):
            K[np.arange(n), :, np.arange(n)] = mat
            out[label] = {
                key: v for key, v in score_metrics(K).items() if key not in ["group_cos", "group_cos_abs", "single_D"]
            }
        out["difference"] = {k: v - out["sample"][k] for k, v in out["all"].items()}
        return out

    aa = np.stack([actual, approx])
    rows = summarize(results, np.stack([aa, aa]))
    for item in rows:
        item.pop("half0")
        item.pop("half1")
        if item["metric"] in ("residual_fraction", "residual_to_group", "residual_to_single"):
            print(item)
    table(rows, path.stem)


def run(a):
    init(a.threads)
    m = model("r1")
    track = Track(m)
    msg("nparams", track.params)
    for src in sorted(ROOT.glob("r1-T*-n24-G16-L32-cdf.json.gz"), reverse=True):
        if a.protocol and not src.name.startswith("r1-T" + a.protocol + "-"):
            continue
        data = json.load(gzip.open(src, "rt"))
        tag = src.name.split(".json.gz")[0]
        cache = Path("/tmp/mirroropd-grpo-1212-fullscore") / tag
        cache.mkdir(exist_ok=True, parents=True)
        rng = np.random.default_rng(202612)
        idx = np.sort(
            np.concatenate(
                [
                    rng.choice([i for i, r in enumerate(data) if r["domain"] == d], a.n, replace=False)
                    for d in ["math", "science"]
                ]
            )
        )
        mats = []
        for i in idx:
            dest = cache / f"{i:03d}.npy"
            if dest.exists():
                mats.append(np.load(dest))
                continue
            b = data[i]
            seq = [b["prompt"] + y[:-1] for y in b["y"]]
            pos = [list(range(len(b["prompt"]) - 1, len(x))) for x in seq]
            track.prompt = len(b["prompt"])
            h = hidden(m, seq, pos, True)
            z = (h.detach().flatten(0, 1) @ m.lm_head.weight.T).float()
            delta = score(z.softmax(-1), torch.tensor(b["y"]))
            dh = (delta.bfloat16() @ m.lm_head.weight) / h.shape[1]
            h.backward(dh.view_as(h))
            assert len(track.names) == len(track.saved)
            M = torch.stack([track.saved[k] for k in track.names])
            H = M.sum(0)
            assert torch.min(torch.linalg.eigvalsh((H + H.T) / 2)) > -1e-5
            mats.append(M.numpy())
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, mats[-1])
            tmp.replace(dest)
            msg(tag, i, track.prompt, "frac", float(1 - H.mean() / H.diagonal().mean()))
            track.saved.clear()
        path = ROOT / f"full-{tag}-subset{a.n}.npz"
        np.savez(path, grams=np.array(mats), idx=idx, ix=idx, source=tag, names=track.names, params=track.params)
        summary(path)
    track.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--protocol", choices=["1.0", "0.6"])
    run(p.parse_args())
