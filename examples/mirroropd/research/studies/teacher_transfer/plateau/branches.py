# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair completed student continuations at their first differing action.

At a shared prompt and prefix, compare the ordering implied by the teacher,
a local logit descent step, or an actual subsequent checkpoint, with outcomes
of continuations from the original student. Never regenerate or optimize here.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import torch

from examples.mirroropd import paths
from examples.mirroropd.research.studies.coherence_plateau import exp_tables

from .outcomes import MATH, SMALL, block
from .prefix_panel import LONG, model
from .rollouts import digest

SETS = {
    "S": "u0-qwen3-1.7b",
    "C80": "rkl-current-7k-u80",
    "C160": "rkl-current-7k-u160",
    "I80": "rkl-s0-7k-u80",
    "I160": "rkl-s0-7k-u160",
    "B80": "full-fkl-u80",
    "B160": "full-fkl-u160",
    "T80": "fkl-teacher-u80",
    "T160": "fkl-teacher-u160",
    "TC160": "fkl-current-u160",
    "R160": "baseline-u160",
    "R320": "baseline-u320",
    "F320": "full-fkl-u320",
}
SMALL_SETS = ["R960", "F960", "F160"]
FOLLOW = {
    "S": ["C80", "I80", "B80", "T80", "R80", "F80"],
    "C80": ["C160"],
    "I80": ["I160"],
    "B80": ["B160"],
    "T80": ["T160", "TC160"],
    "R160": ["R320", "R960"],
    "R320": ["R960"],
    "F160": ["F320", "F960"],
    "F320": ["F960"],
}
ALL = list(SETS) + SMALL_SETS


def candidates(a, b, horizon):
    for i, (x, y) in enumerate(zip(a[:horizon], b[:horizon], strict=False)):
        if x != y:
            return i, x, y
    return None


def load_answers(key, archive, horizon):
    if key in SETS:
        folder = next(r.math for r in exp_tables.ROWS if r.theta_key == SETS[key])
        source = paths.benchmarks_root() / "math5_questions.json"
        panel = MATH
    else:
        kl = {"R": "rkl", "F": "fkl"}[key[0]]
        folder = LONG / f"qwen4bi-{kl}-full-b256-r16-u{int(key[1:]):03d}/results"
        source = folder.parent / "questions.json"
        panel = SMALL
    scores, info = block(archive, folder, panel)
    if hashlib.sha256(source.read_bytes()).hexdigest() not in info["questions"].split(":"):
        raise ValueError(f"Questions do not match {source}")
    prompts = {str(d["id"]): d["prompt_ids"] for d in orjson.loads(source.read_bytes())}
    records = {}
    seeds = set()
    with (folder / "responses.jsonl").open("rb") as file:
        for line in file:
            r = orjson.loads(line)
            if r["dataset"] not in panel:
                continue
            qid = str(r["source_id"])
            seed = qid, r["seed"]
            index = qid, r["sample_index"]
            if seed in seeds or index in records or len(r["response_ids"]) != r["response_tokens"]:
                raise ValueError("Duplicate response, duplicate seed, or padding")
            seeds.add(seed)
            records[index] = (r["response_ids"][:horizon], r["response_tokens"], r["finish_reason"])
    if len(records) != len(scores):
        raise ValueError("Unpaired responses")
    for (task, qid), g in scores.groupby(["task", "qid"]):
        retrieval = []
        for row in g.itertuples():
            seq, n, end = records[(qid, row.sample)]
            if row.length != n or row.finish != end:
                raise ValueError("Scored answer identity mismatch")
            retrieval.append(
                dict(
                    seq=seq,
                    score=row.score,
                    strict=row.score * (end == "stop"),
                    by8=row.score * (end == "stop" and n <= 8192),
                    sample=row.sample,
                    stop=float(end == "stop"),
                )
            )
        yield task, qid, prompts[qid], retrieval


def prepare(key, archive, out, horizon):
    contexts = {}
    pairs = []
    for task, qid, prompt, rollouts in load_answers(key, archive, horizon):
        prompt_hash = digest(prompt)
        for a, b in itertools.combinations(rollouts, 2):
            z = candidates(a["seq"], b["seq"], horizon)
            if z is None:
                ctx = -1
                pos = x = y = -1
            else:
                pos, x, y = z
                seq = tuple(prompt + a["seq"][:pos])
                ctx = contexts.setdefault(seq, len(contexts))
            pairs.append(
                [
                    task,
                    prompt_hash,
                    qid,
                    ctx,
                    pos,
                    x,
                    y,
                    a["sample"],
                    b["sample"],
                    a["score"] - b["score"],
                    a["strict"] - b["strict"],
                    a["by8"] - b["by8"],
                    a["stop"] - b["stop"],
                ]
            )
    df = pd.DataFrame(
        pairs, columns=["task", "prompt", "qid", "ctx", "pos", "x", "y", "i", "j", "score", "strict", "by8", "stop"]
    )
    if not df.groupby("qid").prompt.nunique().eq(1).all() or df.prompt.nunique() != df.qid.nunique():
        raise ValueError("Nonunique question identity")
    df.to_parquet(out / f"{key}.pairs.parquet", index=False)
    (out / f"{key}.contexts.json").write_bytes(orjson.dumps(list(contexts)))
    print(key, len(df), len(contexts), round((df.pos >= 0).mean(), 5), sum(map(len, contexts)), flush=True)


def forward(net, rows):
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows], batch_first=True)
    lengths = torch.tensor([len(r) for r in rows])
    h = net.model(ids, use_cache=False).last_hidden_state[torch.arange(len(rows)), lengths - 1]
    return net.lm_head(h).float().log_softmax(dim=1)


def compare(logp, logq, actions):
    p = logp.exp()
    q = logq.exp()
    rkl = (p * (logp - logq)).sum(1)
    fkl = (q * (logq - logp)).sum(1)
    stats = dict(rkl=rkl, fkl=fkl, h=-(p * logp).sum(1), ht=-(q * logq).sum(1))
    p0, ctx = actions
    lp, lq = logp[ctx, p0], logq[ctx, p0]
    delta = lq - lp
    scores = dict(
        logp=lp,
        logq=lq,
        ratio=delta,
        rkl_u=lp.exp() * (delta + rkl[ctx]),
        fkl_u=lq.exp() - lp.exp(),
        same_top=(logp.argmax(1) == logq.argmax(1))[ctx].float(),
    )
    scores.update({key: val[ctx] for key, val in stats.items()})
    return {key: val.numpy() for key, val in scores.items()}


def capture_actions(df):
    return (
        pd.concat([df[["ctx", side]].rename(columns={side: "token"}) for side in ["x", "y"]])
        .query("ctx>=0")
        .drop_duplicates()
        .sort_values(["ctx", "token"], ignore_index=True)
    )


@torch.inference_mode()
def measure(key, root, threads, limit, fp32):
    torch.set_num_threads(threads)
    starts = time.monotonic()
    contexts = orjson.loads((root / f"{key}.contexts.json").read_bytes())
    df = pd.read_parquet(root / f"{key}.pairs.parquet")
    actions = capture_actions(df)
    lookup = actions.groupby("ctx").groups
    codes = [key, "T", *FOLLOW.get(key, [])]
    nets = {name: model(name, torch.float32 if fp32 else torch.bfloat16) for name in codes}
    ids = sorted(range(len(contexts)), key=lambda i: len(contexts[i]))
    print("Loaded", codes, len(ids), time.monotonic() - starts, flush=True)
    result = []
    start = 0
    while start < len(ids):
        end = start + 1
        while end < len(ids) and (end + 1 - start) * len(contexts[ids[end]]) <= limit and end - start < 64:
            end += 1
        indexes = ids[start:end]
        rows = [contexts[j] for j in indexes]
        near = actions.loc[np.concatenate([lookup[j] for j in indexes])].copy()
        pos = {idx: i for i, idx in enumerate(indexes)}
        ctx = torch.as_tensor(near.ctx.map(pos).values)
        tokens = torch.as_tensor(near.token.values)
        lp = forward(nets[key], rows)
        lq = forward(nets["T"], rows)
        values = compare(lp, lq, (tokens, ctx))
        for later in FOLLOW.get(key, []):
            values[f"shift_{later}"] = forward(nets[later], rows)[ctx, tokens].numpy() - values["logp"]
        result.append(near.assign(**values))
        if start // 500 != end // 500:
            print(key, end, len(ids), time.monotonic() - starts, flush=True)
        start = end
    out = pd.concat(result).sort_index()
    if not np.isfinite(out.to_numpy()).all() or not out[["ctx", "token"]].equals(actions):
        raise ValueError(key)
    out.to_parquet(root / f"{key}.values.parquet", index=False)
    print("Done", key, len(out), time.monotonic() - starts, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "measure"])
    p.add_argument("--archive", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--keys", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=3072)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        if args.mode == "prepare":
            prepare(key, args.archive, args.root, args.horizon)
        else:
            measure(key, args.root, args.threads, args.batch_tokens, args.fp32)


if __name__ == "__main__":
    main()
