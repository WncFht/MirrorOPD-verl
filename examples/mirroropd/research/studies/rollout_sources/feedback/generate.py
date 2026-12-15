# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Probe the score identity on a paper backbone and measure label feedback on Qwen."""

import argparse
import gzip
import json

import numpy as np
import torch
from grad import Sketch, grams, hidden, init, model, model_path, msg, score
from panel import BANK, ROOT, get_panel
from tokenizers import Tokenizer
from transformers import AutoTokenizer


def draw(p):
    c = p.cumsum(-1, dtype=torch.float64)
    u = torch.rand((len(p), 1), dtype=torch.float64) * c[:, -1:]
    y = torch.searchsorted(c, u, right=True)
    assert (p.gather(1, y) > 0).all()
    return y


def prompts(n, kind):
    rng = np.random.default_rng(9951)
    math = get_panel("u0")
    if kind == "teacher":
        return [("math", math[i]["q"], math[i]["prompt"]) for i in sorted(rng.permutation(len(math))[:n])]
    sci = [r for r in json.loads((BANK["u320"] / "questions.json").read_text()) if r["dataset"] == "GPQA-Diamond"]
    src = Tokenizer.from_file(str(model_path("u0") / "tokenizer.json"))
    tgt = AutoTokenizer.from_pretrained(model_path("r1"), local_files_only=True)
    out = []
    for domain, rows in [("math", math), ("science", sci)]:
        for i in rng.permutation(len(rows))[:n]:
            r = rows[i]
            raw = src.decode(r.get("prompt", r.get("prompt_ids")), skip_special_tokens=False)
            content = raw.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]
            if domain == "math":
                content += "\nPlease reason step by step, and put your final answer within \\boxed{}."
            prompt = tgt.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True
            )
            out.append((domain, r.get("q", r.get("id")), prompt))
    return sorted(out, key=lambda r: len(r[-1]))


def transform(z, temp, top_p):
    p = (z / temp).softmax(-1)
    if top_p == 1:
        return p
    # Select the smallest descending prefix whose mass is >= top_p.
    v, idx = p.sort(dim=-1, descending=True)
    v.masked_fill_((v.cumsum(1) - v) >= top_p, 0.0)
    return torch.zeros_like(v).scatter_(1, idx, v / v.sum(1, keepdim=True))


def generate(m, rows, G, L, temp, top_p):
    prompts = [r[2] for r in rows for _ in range(G)]
    lengths = torch.tensor([len(x) for x in prompts])
    T = int(lengths.max())
    x = torch.tensor([[0] * (T - len(p)) + p for p in prompts])
    attn = torch.arange(T)[None, :] >= T - lengths[:, None]
    pos = attn.long().cumsum(1).sub(1).clamp(min=0)
    cache = None
    draws = []
    features = []
    chosen = []
    for t in range(L):
        o = m.model(x, attention_mask=attn.long(), position_ids=pos, past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        hh = o.last_hidden_state[:, -1, :].contiguous()
        logits = (hh @ m.lm_head.weight.T).float()
        p = transform(logits, temp, top_p)
        x = draw(p)
        chosen.append(p.gather(1, x))
        features.append(hh.clone())
        draws.append(x)
        attn = torch.cat((attn, torch.ones_like(x, dtype=torch.bool)), 1)
        pos = lengths[:, None] + t
    return torch.cat(draws, 1), torch.stack(features, 1), torch.cat(chosen, 1)


def run(args):
    init(args.threads)
    kind = args.model
    G, L, N = args.G, args.L, args.n
    rows = prompts(N, kind)
    m = model(kind)
    student = model("u0") if kind == "teacher" else m
    sketch = Sketch(student, args.width)
    head = sketch.head
    protocols = [(1.0, 1.0)] if kind == "teacher" else [(1.0, 1.0), (0.6, 0.95)]
    for temp, top_p in protocols:
        tag = f"{kind}-T{temp}-P{top_p}-n{N}-G{G}-L{L}-cdf"
        msg(tag, "rows", len(rows))
        data = []
        meta = []
        checks = []
        raw = []
        for i in range(0, len(rows), args.groups):
            block = rows[i : i + args.groups]
            y, hg, pr = generate(m, block, G, L, temp, top_p)
            msg("sample", i, len(rows), "max_prompt", max(len(r[2]) for r in block))
            for j in range(len(block)):
                d, q, prompt = block[j]
                lo = j * G
                raw.append(dict(q=q, domain=d, prompt=prompt, y=y[lo : lo + G].tolist()))
                for start in range(lo, lo + G, args.batch):
                    stop = min(start + args.batch, lo + G)
                    ids = y[start:stop]
                    a = ids.flatten()
                    seq = [prompt + dy[:-1] for dy in ids.tolist()]
                    pos = [list(range(len(x) - L, len(x))) for x in seq]
                    h = hidden(student, seq, pos, True)
                    z = (hg[start:stop].flatten(0, 1) @ m.lm_head.weight.T).float()
                    b = transform(z, temp, top_p)
                    err = (b.gather(1, a[:, None]).flatten() - pr[start:stop].flatten()).abs()
                    checks.append((float(err.max()), float(err.mean()), int((a == m.config.eos_token_id).sum())))
                    if kind == "teacher":
                        p = (h.detach().flatten(0, 1) @ head.T).float().softmax(-1)
                        fresh = draw(b)
                        arms = {"soft": b - p, "recorded": score(p, a), "independent": score(p, fresh)}
                    else:
                        # Evaluate the logit score at the distribution used in decoding.
                        # Recompute only the hidden-state Jacobian with teacher forcing.
                        arms = {"behavior": score(b, a) / temp}
                        if temp != 1:
                            arms["raw"] = score(z.softmax(-1), a)
                            arms["temperature"] = score((z / temp).softmax(-1), a) / temp
                        # Independently audit a replayed policy without truncation.
                        zz = (h.detach().flatten(0, 1) @ head.T).float()
                        arms["replay_raw"] = score(zz.softmax(-1), a)
                    for name, delta in arms.items():
                        data.append(sketch.backward(h, delta, last=name == list(arms)[-1]))
                        meta.extend((name, d, i + j, s - lo) for s in range(start, stop))
                    del h, arms, z, b
        with gzip.open(ROOT / f"{tag}.json.gz", "wt") as fp:
            json.dump(raw, fp)
        data = torch.cat(data)
        msg(
            "max probability error, mean, EOS count",
            np.max(np.array(checks)[:, 0]),
            np.mean(np.array(checks)[:, 1]),
            np.sum(np.array(checks)[:, 2]),
        )
        grams(
            data, ROOT / f"{tag}.npz", meta=np.array(meta), checks=np.array(checks), args=str(args), names=sketch.names
        )
        del data
    sketch.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["r1", "teacher"])
    for name, d in dict(G=16, L=32, n=24, batch=8, groups=3, width=48, threads=14).items():
        p.add_argument("--" + name, type=int, default=d)
    run(p.parse_args())
