# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Near-deterministic categorical law on the same CPU and torch version as the probes."""

import json

import torch
from panel import ROOT


def test(mode, seed=1212, vocab=151936, batches=32, n=256):
    torch.manual_seed(seed)
    dt = torch.float64 if mode == "fp64_single" else torch.float32
    p = torch.full((n, vocab), 1.0e-23, dtype=dt)
    p[:, 100000] = 1.0
    bad = 0
    for _ in range(batches):
        if mode.endswith("single"):
            y = torch.multinomial(p, 1)
        elif mode == "fp32_two":
            y = torch.multinomial(p, 2, replacement=True)[:, :1]
        else:
            c = p.cumsum(-1, dtype=torch.float64)
            u = torch.rand((len(p), 1), dtype=torch.float64) * c[:, -1:]
            y = torch.searchsorted(c, u, right=True)
        bad += int((y != 100000).sum())
    return dict(mode=mode, vocab=vocab, n=n * batches, off_mode=bad, expected_upper=(vocab - 1) * 1.0e-23 * n * batches)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_flush_denormal(True)
    out = dict(torch=torch.__version__, rows=[])
    for mode in ["fp32_single", "fp32_two", "fp64_single", "fp64_cdf"]:
        r = test(mode)
        out["rows"].append(r)
        print(r)
    (ROOT / "sampler_audit.json").write_text(json.dumps(out, indent=2) + "\n")
