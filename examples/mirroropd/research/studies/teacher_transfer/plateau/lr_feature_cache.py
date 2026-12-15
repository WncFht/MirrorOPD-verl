# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cache aligned, frozen S0 prefixes for two readouts without repeated model forwards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from examples.mirroropd.research.studies.feature_learning import qwen_probe
from verl.experimental.rollout_policy.identity import checkpoint_identity

from .lr_wide_features import LAYERS, POSITIONS, TASKS, encode, panel, parse_checkpoint

COUNTS = dict(zip(TASKS, (500, 40, 30, 30, 30), strict=True))


def digest(samples):
    return hashlib.sha256(json.dumps(samples, separators=(",", ":")).encode()).hexdigest()


def select(samples, *, per_task=None, order="hashed"):
    """Select the first n by ID or seeded hash, or each complete dataset."""
    if order not in ("hashed", "id"):
        raise ValueError("Unknown ordering")
    out = []
    for task in TASKS:
        indices = [i for i, row in enumerate(samples) if row[0] == task]
        if per_task and len(indices) < per_task:
            raise ValueError(f"{task} has fewer than {per_task} examples")
        if order == "id":
            indices.sort(key=lambda i: samples[i][1])
        else:
            indices.sort(key=lambda i: hashlib.sha256(f"20261215:{task}:{samples[i][1]}".encode()).hexdigest())
        out.extend(indices[:per_task])
    return np.asarray(out)


def full_panel(responses):
    samples = panel(responses, None)
    for task, n in COUNTS.items():
        if sum(t == task for t, _, _ in samples) != n:
            raise ValueError(f"Missing S0 sample-0 prefix for {task}")
    return samples


def read_cache(root, label, expected_digest):
    with np.load(root / f"{label}.npz", allow_pickle=False) as cache:
        meta = json.loads(str(cache["metadata"]))
        if expected_digest != meta["panel"]:
            raise ValueError(f"Panel mismatch for {label}")
        values = {k: cache[k] for k in ("prompt", "prefix")}
        if not all(v.shape == (len(LAYERS), meta["samples"], 2048) and np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Invalid feature matrix for {label}")
    return meta, values


def run(args):
    torch.set_num_threads(args.threads)
    samples = full_panel(args.responses)
    args.output.mkdir(exist_ok=True, parents=True)
    if len({name for name, _ in args.checkpoint}) != len(args.checkpoint):
        raise ValueError("Repeated checkpoint label")
    for name, path in args.checkpoint:
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError(f"Missing exported HF checkpoint {path}")
        print("Encoding", name, flush=True)
        meta = {
            "name": name,
            "model": checkpoint_identity(path),
            "checkpoint": str(path.resolve()),
            "panel": digest(samples),
            "samples": len(samples),
            "layers": list(LAYERS),
            "positions": POSITIONS,
            "batch_size": args.batch_size,
            "forward_dtype": "float32",
            "input_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
            "prompt": "final prompt token only",
            "prefix": "mean over final prompt and first 15 response tokens",
        }
        dest = args.output / f"{name}.npz"
        if dest.exists():
            if read_cache(args.output, name, meta["panel"])[0] != meta:
                raise ValueError(f"Existing features differ at {dest}")
            continue
        model = qwen_probe.model(path, dtype=torch.float32).eval()
        model.requires_grad_(False)
        prompt, prefix = encode(model, samples, batch_size=args.batch_size, pad_id=151643, return_prompt=True)
        del model
        arrays = {key: np.stack([v[i].numpy() for i in LAYERS]) for key, v in (("prompt", prompt), ("prefix", prefix))}
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, **arrays, metadata=json.dumps(meta, sort_keys=True))
        tmp.replace(dest)
        print("Cached", name, meta["model"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=10)
    run(parser.parse_args())
