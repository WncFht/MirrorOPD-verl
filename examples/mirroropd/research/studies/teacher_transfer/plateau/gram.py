# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Construct exact coordinate-space inner products for specified projection blocks.

The large per-answer matrices are local scratch. Only small Gram matrices and
the observation index are needed for the subsequent paired analysis.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from .vjp import LAYERS

SITES = [*(f"o{layer:02}" for layer in LAYERS), "down03", "down14", "down24", "norms"]


def index_files(root, panels):
    rows = []
    settings = {}
    for d in panels:
        for path in sorted((root / d).glob("*.safetensors")):
            r = json.loads(path.with_suffix(".json").read_text())
            if settings.setdefault(d, r["settings"]) != r["settings"]:
                raise ValueError(f"Mixed settings in {d}")
            for mode in r["settings"]["modes"]:
                rows.append(
                    dict(
                        folder=d,
                        arm=r["arm"],
                        mode=mode,
                        prompt=r["prompt"],
                        file=path.name,
                        slot="full" if mode in r["identical"] else mode,
                        n=r["n"],
                        mass=r["masses"][mode],
                        box=r.get("box"),
                        stop=r.get("stop"),
                        original=r.get("original"),
                        outer=r.get("outer"),
                        source=r["source"],
                        **r.get("metrics", {}),
                    )
                )
    if set(settings) != set(panels) or len({s["checkpoint"] for s in settings.values()}) != 1:
        raise ValueError("Every gradient must refer to the same frozen model")
    df = pd.DataFrame(rows)
    if df.duplicated(["folder", "arm", "prompt", "mode"]).any() or (df.mass <= 0).any():
        raise ValueError("Duplicate trajectory or empty supervision")
    return df, settings


def groups(key):
    if key == "norms":
        return ("norms",)
    layer = int(key[-2:])
    depth = "early" if layer <= 8 else "middle" if layer < 19 else "late"
    unit = "attention" if key.startswith("o") else "mlp"
    return ("projections", depth, unit)


def matrix(root, frame, site):
    x = None
    for i, r in enumerate(frame.itertuples(index=False)):
        with safe_open(root / r.folder / r.file, framework="pt", device="cpu") as f:
            v = f.get_tensor(f"{r.slot}/{site}")
            if x is None:
                x = torch.empty((len(frame), v.numel()), dtype=v.dtype)
            if v.ndim != 1 or len(v) != x.size(1) or v.dtype != x.dtype:
                raise ValueError(f"Shape/precision changed at {r.file}")
            x[i].copy_(v)
    return x


def gram(x, chunk=16384):
    # Never round a completed inner product to BF16. Accumulate partial FP32
    # products and sums of parameter blocks in FP64, across the full coordinates.
    n = x.shape[0]
    gram = torch.zeros(n, n, dtype=torch.float64)
    for part in x.split(chunk, dim=1):
        u = part.contiguous().float()
        gram.addmm_(u.double(), u.double().T) if x.dtype == torch.float64 else gram.add_(u @ u.T)
    if not gram.isfinite().all() or (gram.diag() < 0).any():
        raise ValueError("Nonfinite gradient statistics")
    # Repeat inner products for a deterministic small block in strictly FP64.
    idx = torch.linspace(0, n - 1, min(n, 5)).long()
    check = x.index_select(0, idx).double()
    expected = check @ check.T
    norms = expected.diag().clamp_min(1e-30).sqrt()
    err = ((gram[idx, :][:, idx] - expected).abs() / (norms[:, None] * norms[None, :])).max()
    if err > 2e-5:
        raise ValueError(f"Low dot product accuracy {err}")
    return gram.numpy(), float(err)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--panels", nargs="+", default=["ci", "unseen", "value-C80-strict"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--chunk", type=int, default=16384)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    frame, settings = index_files(a.root, a.panels)
    a.out.mkdir(exist_ok=True, parents=True)
    frame.to_parquet(a.out / "rows.parquet", index=False)
    totals = defaultdict(lambda: np.zeros((len(frame), len(frame)), dtype=np.float64))
    dims = defaultdict(int)
    errors = {}
    start = time.monotonic()
    print(len(frame), settings, flush=True)
    for key in SITES:
        x = matrix(a.root, frame, key)
        val, error = gram(x, a.chunk)
        for group in groups(key):
            totals[group] += val
            dims[group] += x.shape[1]
        errors[key] = error
        print(key, tuple(x.shape), error, time.monotonic() - start, flush=True)
        del x
    np.savez_compressed(a.out / "grams.npz", **totals)
    (a.out / "settings.json").write_text(
        json.dumps(
            dict(panels=settings, dimensions=dims, error=errors, n=len(frame), torch=str(torch.__version__)), indent=2
        )
    )


if __name__ == "__main__":
    main()
