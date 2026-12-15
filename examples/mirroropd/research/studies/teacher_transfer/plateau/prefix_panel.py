# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay matched, unpadded prefixes through frozen HF checkpoints on CPU.

Position zero predicts the first response token from the complete saved prompt.
Within each non-overlapping interval sample one uniform position and retain its
inclusion weight. Evaluate the final token and first eight tokens exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from examples.mirroropd import paths

from .rollouts import FORK, MODELS, ROOTS, RUNS, digest, load_tokens

SEED = 20261214
LONG = RUNS / "qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
MATH = RUNS / "eval-math5-n32-20261210"
HF = paths.model_root() / "hub"
MODELS_BY_NAME = {
    "T": HF / "Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554",
    "S": HF / "Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    **{f"C{u}": MODELS / f"rkl-current-7k-u160/ckpts/global_step_{u // 16}/hf" for u in (80, 160)},
    **{f"I{u}": MATH / f"exported_models/rkl-s0-7k-u{u}" for u in (80, 160)},
    "T80": FORK / "exports/teacher-u80",
    "T160": FORK / "exports/teacher-u160",
    "TC160": FORK / "exports/current-u160",
    **{
        f"{code}{u}": LONG / f"qwen4bi-{kl}-full-b256-r16-u{u:03d}/model"
        for code, kl in [("R", "rkl"), ("F", "fkl")]
        for u in (80, 160, 320, 640, 960)
    },
    **{
        f"B{u}": RUNS
        / f"qwen-forward-kl-full-160u-evaluations-20261203/checkpoints/qwen4bi-forward-kl-full-u{u:03d}/model"
        for u in (80, 160)
    },
}
PANELS = {
    "ci": (["C7", "I7"], ["C80", "I80", "C160", "I160"]),
    "fork": (["T", "TC"], ["T80", "T160", "TC160", "B160"]),
    "unseen": (["EMA15", "I4R1"], ["C80", "I80", "C160", "I160", "T80", "T160", "TC160", "B160"]),
}


def model(code, dtype=torch.bfloat16):
    from examples.mirroropd.research.studies.feature_learning.qwen_probe import model as load_model

    path = MODELS_BY_NAME[code]
    theta = 5_000_000 if code == "T" else 1_000_000
    obj = load_model(path, dtype=dtype)
    if obj.device.type != "cpu" or obj.config.vocab_size != 151936:
        raise ValueError((path, obj.device, obj.config.vocab_size))
    inv = obj.model.rotary_emb.inv_freq.float().cpu()
    desired = theta ** (-torch.arange(0, 128, 2, dtype=torch.float32) / 128)
    torch.testing.assert_close(inv, desired, rtol=1e-5, atol=1e-10)
    return obj.eval()


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")


def choose(raw, panel, per_outer):
    a, b = PANELS[panel][0]
    left, right = (pd.read_parquet(raw / f"{key}.parquet") for key in (a, b))
    subset = range(11, 16) if panel == "unseen" else range(6, 11)
    left = left[left.outer.isin(subset)].copy()
    right = right[right.prompt.isin(left.prompt)].copy()
    left["rank"] = left.prompt.map(seed_for)
    joined = left.merge(right, on=["prompt", "target_hash", "input_hash"], validate="one_to_one")
    if len(joined) != len(left) or (panel != "unseen" and not (joined.outer_x == joined.outer_y).all()):
        raise ValueError(f"Unpaired {panel}")
    chosen = left.sort_values(["outer", "rank"]).groupby("outer").head(per_outer)
    if len(chosen) != per_outer * len(subset):
        raise ValueError("Not enough paired prompts")
    if panel == "unseen":
        for arm in ["C7", "I7", "T", "TC"]:
            if set(chosen.prompt) & set(pd.read_parquet(raw / f"{arm}.parquet").prompt):
                raise ValueError("Overlap with checkpoint training prompts")
    return [(r, right.set_index("prompt", drop=False).loc[r.prompt]) for _, r in chosen.iterrows()]


def positions(n, stride, key):
    if n <= 0 or stride <= 0:
        raise ValueError((n, stride))
    rng = np.random.default_rng(seed_for(key))
    start = min(n - 1, 8)
    indices = list(range(start))
    weights = [1] * start
    for left in range(start, n - 1, stride):
        right = min(n - 1, left + stride)
        indices.append(int(rng.integers(left, right)))
        weights.append(right - left)
    indices.append(n - 1)
    weights.append(1)
    return np.array(indices), np.array(weights)


def states(net, sample, pos):
    prompt, response = sample["prompt_ids"], sample["response_ids"]
    x = torch.tensor([prompt + response[: int(max(pos))]])
    indexes = torch.as_tensor(pos + len(prompt) - 1)
    return net.model(x, use_cache=False).last_hidden_state[0].index_select(0, indexes)


def stats(z, teacher, labels):
    logp, logq = z.float().log_softmax(-1), teacher.float().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    r = logp - logq
    rkl = (p * r).sum(1)
    fkl = -(q * r).sum(1)
    grad_r, grad_f = p * (r - rkl[:, None]), p - q
    common = {
        "t_nll": -logq.gather(1, labels[:, None])[:, 0],
        "t_entropy": -(q * logq).sum(1),
        "t_eos": q[:, 151645],
        "t_top": q.amax(1),
        "t_agree": (q.argmax(1) == labels).float(),
    }
    own = {
        "rkl": rkl,
        "fkl": fkl,
        "tv": 0.5 * grad_f.abs().sum(1),
        "nll": -logp.gather(1, labels[:, None])[:, 0],
        "entropy": -(p * logp).sum(1),
        "eos": p[:, 151645],
        "top_agree": (q.argmax(1) == p.argmax(1)).float(),
        "g_r": grad_r.norm(dim=1),
        "g_f": grad_f.norm(dim=1),
        "opp": (grad_r * grad_f).sum(1),
        "rvar": (p * r.square()).sum(1) - rkl.square(),
        "missing": (q * (r < -2)).sum(1),
        "excess": (p * (r > 2)).sum(1),
        "eos_r": grad_r[:, 151645],
        "eos_f": grad_f[:, 151645],
    }
    return common, own


def replay(nets, row, stride):
    sample = load_tokens(ROOTS[row.arm] / row.file)
    if digest(sample["response_ids"]) != row.response or digest(sample["prompt_ids"]) != row.prompt:
        raise ValueError("Archive changed")
    pos, wt = positions(row.n, stride, row.prompt)
    states_by_model = {key: states(net, sample, pos) for key, net in nets.items()}
    labels = torch.as_tensor(sample["response_ids"])[pos]
    chunks = []
    for a in range(0, len(wt), 128):
        sl = slice(a, a + 128)
        teacher = nets["T"].lm_head(states_by_model["T"][sl])
        out = {}
        for key, net in nets.items():
            if key == "T":
                continue
            common, own = stats(net.lm_head(states_by_model[key][sl]), teacher, labels[sl])
            out.update(common)
            out.update({f"{key}_{k}": v for k, v in own.items()})
        chunks.append(pd.DataFrame({k: v.numpy() for k, v in out.items()}))
    data = pd.concat(chunks, ignore_index=True)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Non-finite logits")
    return data.assign(
        prompt=row.prompt,
        arm=row.arm,
        outer=row.outer,
        n=row.n,
        pos=pos,
        wt=wt,
        token=labels.numpy(),
        behavior_nll=-np.asarray(sample["response_logprobs"])[pos],
        stopped=row.stop,
        cap=row.cap,
        repeat=row["repeat"],
        box=row.box_match,
    )


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    pairs = choose(args.raw, args.panel, args.per_outer)[args.index :: args.shards]
    keys = ["T", *PANELS[args.panel][1]]
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    print(args.panel, args.index, len(pairs), keys, dtype, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(
        panel=args.panel,
        dtype=str(dtype),
        stride=args.stride,
        seed=SEED,
        models={k: str(MODELS_BY_NAME[k]) for k in keys},
        torch=str(torch.__version__),
    )
    if args.index == 0:
        (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    nets = {k: model(k, dtype) for k in keys}
    print("Loaded", time.monotonic() - started, flush=True)
    for j, pair in enumerate(pairs):
        dest = args.out / (pair[0].prompt + ".parquet")
        if dest.exists() and args.resume:
            continue
        data = pd.concat([replay(nets, row, args.stride) for row in pair], ignore_index=True)
        tmp = dest.with_suffix(".tmp")
        data.to_parquet(tmp, index=False)
        tmp.replace(dest)
        print(j + 1, len(pairs), sum(row.n for row in pair), round(time.monotonic() - started, 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--per-outer", type=int, default=64)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 0 <= args.index < args.shards:
        p.error("Require 0 <= index < shards")
    run(args)


if __name__ == "__main__":
    main()
