# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired long-prefix readout at a frozen pure RKL checkpoint.

Cache d(-RKL)/dh and exact R cost for each response. In the second pass
differentiate several linear combinations of these same contributions.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from grad import Sketch, checked_model, grams, hidden, init, model, model_path, msg
from panel import BANK, ROOT, RUN
from tokenizers import Tokenizer

PURE = RUN / "qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-rkl-full-b256-r16-u320"
BANKS = {"initial": BANK["u0"], "current": PURE}


def records(args, banks=BANKS):
    groups = {}
    for bank, base in banks.items():
        qmap = {
            r["id"]: r for r in json.loads((base / "questions.json").read_text()) if r["dataset"] in ("AMC23", "AIME24")
        }
        assert len(qmap) == 70
        if bank == "initial":
            keys = list(np.random.default_rng(6214).permutation(sorted(qmap)))
            initial = qmap
        else:
            assert all(qmap[k]["prompt_ids"] == initial[k]["prompt_ids"] for k in keys)
        selected = set(keys[: args.n])
        scores = {}
        for line in (base / "results/scores.jsonl").open():
            v = json.loads(line)
            if v["source_id"] in selected:
                scores[v["id"]] = int(v["score"])
        for line in (base / "results/responses.jsonl").open():
            v = json.loads(line)
            q = v["source_id"]
            j = v["sample_index"]
            if q not in selected or j >= args.k:
                continue
            groups[bank, keys.index(q), j] = dict(
                bank=bank,
                q=keys.index(q),
                source_id=q,
                sample=j,
                prompt=qmap[q]["prompt_ids"],
                y=v["response_ids"][: args.cap],
                raw=v["response_tokens"],
                seed=v["seed"],
                score=scores[v["id"]],
                dataset=v["dataset"],
            )
    for i in range(args.n):
        for j in range(args.k):
            assert all(groups[b, i, j]["seed"] == groups["initial", i, j]["seed"] for b in banks)
    return [groups[b, i, j] for i in range(args.n) for j in range(args.k) for b in banks]


def student():
    return checked_model(PURE / "model")


def features(m, r, grad):
    prompt = r["prompt"]
    pos = torch.arange(len(r["y"])) + len(prompt) - 1
    return hidden(m, [prompt + r["y"][:-1]], pos[None, :], grad)


def primitive(s, t, h, ht, invalid):
    z = (h @ s.lm_head.weight.T).float()
    lq = (ht @ t.lm_head.weight.T).float().log_softmax(-1)
    lp = z.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    d = lp - lq
    kl = (p * d).sum(-1)
    dh = (p * (kl[:, None] - d)).bfloat16() @ s.lm_head.weight
    entropy = -(q * lq).sum(-1, keepdim=True)
    u = (-lq - entropy).clamp_min_(0)
    mass = p.index_select(1, invalid).sum(-1)
    p.index_fill_(1, invalid, 0)
    p = p / (1 - mass[:, None])
    cost = ((p - q) * u).sum(-1).clamp_min_(0)
    return dh, torch.stack([cost, kl, mass], 1)


def name(r):
    return f"{r['q']:02d}-{r['sample']}-{r['bank']}"


def atomic(x, path):
    tmp = path.with_suffix(".tmp")
    torch.save(x, tmp)
    os.replace(tmp, path)


def first_pass(rows, args):
    t = model("teacher")
    s = student()
    legal = set(Tokenizer.from_file(str(model_path("u0") / "tokenizer.json")).get_vocab().values())
    invalid = torch.tensor(sorted(set(range(s.lm_head.weight.shape[0])) - legal), dtype=torch.int64)
    msg("excluded", len(invalid))
    for r in rows:
        if r["q"] % args.world != args.rank:
            continue
        path = args.cache / (name(r) + ".pt")
        if path.exists():
            continue
        ht = features(t, r, False)[0]
        h = features(s, r, False)[0]
        out = [primitive(s, t, a, b, invalid) for a, b in zip(h.split(args.chunk), ht.split(args.chunk), strict=False)]
        dh = torch.cat([x[0] for x in out])
        obs = torch.cat([x[1] for x in out])
        assert dh.isfinite().all() and obs.isfinite().all()
        atomic(dict(dh=dh, obs=obs, source_id=r["source_id"], sample=r["sample"], length=len(r["y"])), path)
        msg("cache", name(r), len(h), round(float(obs[:, 0].sum()), 2))
        del h, ht, dh, obs, out


def weights(obs):
    a = obs[:, 0].double()
    cum = a.cumsum(0)
    soft = (-(cum - a) / 512).exp()
    hard = (cum <= 512).double()
    return soft, hard


def load(args, r):
    x = torch.load(args.cache / (name(r) + ".pt"), map_location="cpu", weights_only=True)
    assert (x["source_id"], x["sample"], x["length"]) == (r["source_id"], r["sample"], len(r["y"]))
    return x


def positions(rows, args):
    sums = torch.zeros(args.cap, dtype=torch.float64)
    counts = torch.zeros_like(sums)
    for r in rows:
        if r["bank"] == "current":
            soft, _ = weights(load(args, r)["obs"])
            sums[: len(soft)] += soft
            counts[: len(soft)] += 1
    return sums / counts.clamp_min(1)


def second_pass(rows, args):
    pos = positions(rows, args)
    s = student()
    sketch = Sketch(s, args.width)
    for r in rows:
        if r["q"] % args.world != args.rank:
            continue
        out = args.cache / (name(r) + f".k{args.width}.grads.pt")
        if out.exists():
            continue
        x = load(args, r)
        dh = x["dh"]
        obs = x["obs"]
        soft, hard = weights(obs)
        L = len(dh)
        arms = {"full": torch.ones_like(soft), "soft": soft, "head": (torch.arange(L) < 512).double()}
        if r["bank"] == "current":
            arms["hard"] = hard
            arms["position"] = pos[:L]
        h = features(s, r, True)
        # Cross-check the gradient forward against the frozen replay.
        dst = args.cache / (name(r) + ".320-336-480.pt")
        chk = torch.load(dst, map_location="cpu", weights_only=True) if dst.exists() else {}
        if "fingerprint" in chk:
            torch.testing.assert_close(h[0].detach()[:, ::173], chk["fingerprint"], rtol=0, atol=0)
        else:
            torch.testing.assert_close(h.detach(), features(s, r, False), rtol=0, atol=0)
        grads = {}
        checks = {}
        for key, w in arms.items():
            # Divide by a common deterministic scale. Ratios are taken later.
            g = sketch.back_hidden(
                h, ((w.float() / 2048)[:, None] * dh.float()).bfloat16()[None, :, :], last=key == list(arms)[-1]
            )
            grads[key] = g[0].clone()
            checks[key] = [float(w.sum()), float(w @ obs[:, 1].double()), float(w.square().sum())]
        atomic(
            dict(
                grad=grads,
                checks=checks,
                names=sketch.names,
                id=r["source_id"],
                fingerprint=h[0].detach()[:, ::173].clone(),
            ),
            out,
        )
        msg("grad", name(r), L, len(arms))
        del h, x, dh, grads
    sketch.close()


def collect(rows, args):
    storage = []
    meta = []
    checks = []
    observations = []
    for r in rows:
        x = torch.load(args.cache / (name(r) + f".k{args.width}.grads.pt"), map_location="cpu", weights_only=True)
        assert x["id"] == r["source_id"]
        obs = load(args, r)["obs"].numpy()
        observations.append(obs)
        for a, g in x["grad"].items():
            storage.append(g)
            meta.append((a, r["bank"], r["q"], r["sample"], r["score"], r["raw"], r["source_id"], r["dataset"]))
            checks.append(x["checks"][a])
    data = torch.stack(storage)
    storage.clear()
    grams(
        data,
        ROOT / (args.tag + ".npz"),
        meta=np.array(meta),
        checks=np.array(checks),
        obs=np.concatenate(observations),
        lengths=np.array([len(o) for o in observations]),
        names=x["names"],
        args=str(args),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["cache", "backward", "collect", "smoke", "plan"])
    for k, v in dict(n=70, k=2, cap=3072, width=48, chunk=160, threads=18, world=1, rank=0).items():
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args()
    init(a.threads)
    a.tag = f"long-n{a.n}-k{a.k}-L{a.cap}"
    a.cache = Path("/tmp") / ("mirroropd-grpo-1212-rope1m-" + a.tag)
    a.cache.mkdir(parents=True, exist_ok=True)
    rows = records(a)
    msg(a.tag, [(b, sum(len(r["y"]) for r in rows if r["bank"] == b)) for b in BANKS])
    if a.action in ["cache", "smoke"]:
        first_pass(rows, a)
    if a.action in ["backward", "smoke"]:
        second_pass(rows, a)
    if a.action in ["collect", "smoke"]:
        collect(rows, a)


if __name__ == "__main__":
    main()
