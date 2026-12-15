# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross the three RKL student snapshots with four matched rollout banks, without fitting weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from grad import checked_model, init, model, model_path, msg
from long import BANKS, PURE, features, name, records
from panel import ROOT
from tokenizers import Tokenizer

STEPS = (320, 336, 480)
SOURCES = dict(BANKS)
for step in STEPS[1:]:
    SOURCES[f"u{step}"] = PURE.with_name(PURE.name.replace("u320", f"u{step}"))
METRICS = ("rkl", "fkl", "entropy", "cost", "invalid_mass")


def score(student, h, lq, q, surprise, invalid):
    lp = (h @ student.lm_head.weight.T).float().log_softmax(-1)
    p = lp.exp()
    diff = lp - lq
    kl = (p * diff).sum(-1)
    fkl = -(q * diff).sum(-1)
    ent = -(p * lp).sum(-1)
    invalid_mass = p.index_select(1, invalid).sum(-1)
    p.index_fill_(1, invalid, 0)
    cost = ((p / (1 - invalid_mass[:, None]) - q) * surprise).sum(-1).clamp_min_(0)
    return torch.stack((kl, fkl, ent, cost, invalid_mass), dim=-1)


@torch.no_grad()
def evaluate(row, teacher, students, invalid, chunk):
    ht = features(teacher, row, False)[0]
    hidden = [features(s, row, False)[0] for s in students]
    values = []
    for start in range(0, len(ht), chunk):
        seg = slice(start, start + chunk)
        lq = (ht[seg] @ teacher.lm_head.weight.T).float().log_softmax(-1)
        q = lq.exp()
        surprise = (-lq + (lq * q).sum(-1, keepdim=True)).clamp_min_(0)
        values.append(
            torch.stack([score(s, h[seg], lq, q, surprise, invalid) for s, h in zip(students, hidden, strict=True)], 1)
        )
    y = torch.cat(values)
    assert y.shape == (len(row["y"]), len(STEPS), len(METRICS)) and y.isfinite().all()
    assert y[:, :, :2].min() > -1e-4
    return y.numpy(), hidden[0][:, ::173].float().numpy(), ht[:, ::197].float().numpy()


def metadata(row):
    digest = hashlib.sha256(json.dumps([row["prompt"], row["y"]]).encode()).hexdigest()
    return [str(row[k]) for k in ("bank", "q", "sample", "dataset", "source_id", "score", "raw", "seed")] + [digest]


def read(path, row):
    with np.load(path) as data:
        assert list(data["meta"]) == metadata(row)
        assert tuple(data["steps"]) == STEPS and tuple(data["metrics"]) == METRICS
        assert data["values"].shape == (len(row["y"]), len(STEPS), len(METRICS))
        assert np.isfinite(data["values"]).all()
        return data["values"], data["checks"]


def check_previous(args, r, y, fingerprint):
    checks = np.full(6, np.nan)
    if r["bank"] not in BANKS:
        return checks
    base = args.reference / name(r)
    if base.with_suffix(".pt").exists():
        saved = torch.load(base.with_suffix(".pt"), map_location="cpu", weights_only=True)
        assert saved["source_id"] == r["source_id"] and saved["sample"] == r["sample"]
        gap = np.abs(saved["obs"].numpy() - y[:, 0, [3, 0, 4]])
        checks[:3] = [gap[:, 1].mean(), gap[:, 1].max(), gap[:, 0].mean()]
    if base.with_suffix(".k48.grads.pt").exists():
        saved = torch.load(base.with_suffix(".k48.grads.pt"), map_location="cpu", weights_only=True)
        assert saved["id"] == r["source_id"]
        checks[3] = np.abs(saved["fingerprint"].float().numpy() - fingerprint).mean()
    if base.with_suffix(".320-336-480.pt").exists():
        saved = torch.load(base.with_suffix(".320-336-480.pt"), map_location="cpu", weights_only=True)
        assert tuple(saved["steps"]) == STEPS and saved["id"] == r["source_id"]
        diff = saved["y"].numpy()[:, :, :2] - y[:, :, :2]
        checks[4:] = [np.abs(diff).mean(), np.abs(diff - diff[:, 0:1, :]).mean()]
    return checks


def calculate(args, rows):
    todo = []
    for r in rows:
        path = args.cache / (name(r) + ".npz")
        if path.exists():
            read(path, r)
        else:
            todo.append((path, r))
    msg("remaining", len(todo))
    if not todo:
        return
    t = model("teacher")
    students = [checked_model(base / "model") for base in list(SOURCES.values())[1:]]
    valid = set(Tokenizer.from_file(str(model_path("u0") / "tokenizer.json")).get_vocab().values())
    invalid = torch.tensor(sorted(set(range(students[0].lm_head.weight.shape[0])) - valid), dtype=torch.int64)
    for i, (path, r) in enumerate(todo):
        y, fp, tp = evaluate(r, t, students, invalid, args.chunk)
        if i == 0 or (args.every and i % args.every == 0):
            repeat, fp2, tp2 = evaluate(r, t, students, invalid, args.chunk)
            np.testing.assert_array_equal(y, repeat)
            np.testing.assert_array_equal(fp, fp2)
            np.testing.assert_array_equal(tp, tp2)
            msg("exact repeat", name(r))
        checks = check_previous(args, r, y, fp)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, meta=metadata(r), values=y, checks=checks, steps=STEPS, metrics=METRICS, student=fp, teacher=tp)
        os.replace(tmp, path)
        msg(name(r), len(y), y[:, :, 0].mean(0), checks)


def collect(args, rows):
    data = [read(args.cache / (name(r) + ".npz"), r) for r in rows]
    values, checks = zip(*data, strict=True)
    np.savez(
        ROOT / (args.tag + ".npz"),
        meta=[metadata(r) for r in rows],
        lengths=list(map(len, values)),
        values=np.concatenate(values),
        checks=checks,
        steps=STEPS,
        metrics=METRICS,
        columns=["bank", "q", "sample", "dataset", "source_id", "score", "raw", "seed", "sha256"],
        sources=list(SOURCES),
        threads=args.threads,
        chunk=args.chunk,
    )
    msg("collected", args.tag, len(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("calc", "plan", "collect"))
    for k, v in dict(threads=13, chunk=160, world=1, rank=0, cap=3072, n=70, k=2, every=35).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--banks", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    a = p.parse_args()
    assert 0 <= a.rank < a.world and 0 < a.n <= 70 and 0 < a.k <= 16
    init(a.threads)
    a.tag = f"cross-n{a.n}-k{a.k}-L{a.cap}-t{a.threads}-c{a.chunk}"
    a.cache = ROOT / a.tag
    a.cache.mkdir(parents=True, exist_ok=True)
    a.reference = Path("/tmp") / f"mirroropd-grpo-1212-rope1m-long-n{a.n}-k{a.k}-L{a.cap}"
    for step, base in zip(STEPS, list(SOURCES.values())[1:], strict=True):
        assert int(json.loads((base / "source.json").read_text())["optimizer_update"]) == step
    rows = records(a, SOURCES)
    assert len(rows) == len(SOURCES) * a.n * a.k
    assert all(len(r["y"]) == min(r["raw"], a.cap) for r in rows)
    assert all(len({r["seed"] for r in rows if r["q"] == i}) == a.k for i in range(a.n))
    msg("validated", len(rows), {b: sum(len(r["y"]) for r in rows if r["bank"] == b) for b in SOURCES})
    if a.action == "calc":
        calculate(a, [r for r in rows if r["q"] % a.world == a.rank and r["bank"] in a.banks])
    elif a.action == "collect":
        collect(a, rows)


if __name__ == "__main__":
    main()
