# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Nested prompt / rollout / label experiment on real evaluation trajectories."""

import argparse

import numpy as np
import torch
from grad import Sketch, grams, hidden, init, model, msg, rkl, score
from panel import ROOT, get_panel


def run(args):
    init(args.threads)
    ck = args.ck
    rows = {b: get_panel(b) for b in ["u0", "u320"]}
    n = args.n
    k = args.k
    v = args.v
    L = args.L
    B = args.batch
    assert 0 < k <= v <= 16 and n <= 100
    order = np.random.default_rng(6231).permutation(100)[:n]
    indices = sorted(order)
    records = []
    for i in indices:
        for bank in rows:
            row = rows[bank][i]
            for j in range(v if bank == ck else k):
                t = row["samples"][j]
                assert len(t["ids"]) >= L
                records.append((bank, i, j, row["prompt"], t["ids"][:L], t["reward"]))
    teacher = model("teacher")
    s = model(ck)
    assert teacher.lm_head.weight.size(0) == s.lm_head.weight.size(0)
    sketch = Sketch(s, args.width)
    arms = ["soft", "rkl", "eps0", "eps1", "score"]
    path = ROOT / f"moments-{ck}-q{n}-k{k}-v{v}-L{L}.npz"
    storage = []
    meta = []
    kls = []
    # Every question has the same number of supervised sketches. Additional
    # behavior draws only contribute scores, for tests of the G=16 identity.
    for active in [True, False]:
        rr = [r for r in records if (r[2] < k) == active]
        for offset in range(0, len(rr), B):
            part = rr[offset : offset + B]
            seq = [r[3] + r[4][:-1] for r in part]
            pos = [list(range(len(x) - L, len(x))) for x in seq]
            actual = torch.tensor([r[4] for r in part]).flatten()
            h = hidden(s, seq, pos, True)
            lp = (h.detach().flatten(0, 1) @ sketch.head.T).float().log_softmax(-1)
            p = lp.exp()
            if active:
                hq = hidden(teacher, seq, pos, False)
                lq = (hq.flatten(0, 1) @ teacher.lm_head.weight.T).float().log_softmax(-1)
                q = lq.exp()
                lab = torch.multinomial(q, 2, replacement=True)
                fk = (q * (lq - lp)).sum(1).reshape(len(part), L).mean(1)
                rk = (p * (lp - lq)).sum(1).reshape(len(part), L).mean(1)
                kls.extend([(x[0], x[1], x[2], float(a), float(b)) for x, a, b in zip(part, fk, rk, strict=False)])
                for a in arms[:-1]:
                    if a == "soft":
                        d = q - p
                    elif a == "rkl":
                        d = rkl(lp, lq)
                    else:
                        d = score(q, lab[:, int(a[-1])])
                    storage.append(sketch.backward(h, d))
                    meta.extend([(a, r[0], r[1], r[2], r[5]) for r in part])
                    del d
                del hq, q, lq, lab
            storage.append(sketch.backward(h, score(p, actual), last=True))
            meta.extend([("score", r[0], r[1], r[2], r[5]) for r in part])
            del h, p, lp
            if offset % (B * 4) == 0:
                msg("teacher+student" if active else "scores", offset, len(rr))
    data = torch.cat(storage)
    storage.clear()
    sketch.close()
    del teacher, s
    assert len(meta) == n * (k * 9 + v) == len(data)
    grams(
        data,
        path,
        meta=np.array(meta),
        kl=np.array(kls),
        args=str(args),
        names=sketch.names,
        ids=np.array([r["q"] for r in rows["u0"]]),
        datasets=np.array([r["dataset"] for r in rows["u0"]]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ck", choices=["u0", "u320"])
    for name, d in dict(n=100, k=4, v=16, L=48, batch=8, width=48, threads=18).items():
        p.add_argument("--" + name, type=int, default=d)
    run(p.parse_args())
