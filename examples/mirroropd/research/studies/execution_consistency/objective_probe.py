# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent full-vocab KL readout for the trainable adapter smoke tests."""

import json

import torch

from verl.utils.linear import project


@torch.no_grad()
def verify(hs, ws, ht, wt, measured, folder, label):
    values = []
    for start in range(0, len(hs), 32):
        zp, zt = project(hs[start : start + 32], ws).double(), project(ht[start : start + 32], wt).double()
        lp = zp - zp.logsumexp(-1, keepdim=True)
        lq = zt - zt.logsumexp(-1, keepdim=True)
        values.append((lp.exp() * (lp - lq)).sum(-1).cpu())
    rows = torch.cat(values)
    expected = float(rows.mean())
    report = dict(
        measured=float(measured.detach()),
        reference=expected,
        difference=float(measured.detach()) - expected,
        rows=rows.tolist(),
    )
    (folder / f"objective-{label}.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        dict(
            student_hidden=hs.detach().cpu(),
            teacher_hidden=ht.detach().cpu(),
            student_weight_samples=ws[::8192].cpu(),
            teacher_weight_samples=wt[::8192].cpu(),
        ),
        folder / f"objective-{label}.pt",
    )
    print("OBJECTIVE_CHECK", label, report["measured"], expected, report["difference"], flush=True)
    if not torch.isfinite(measured) or abs(report["difference"]) > 1e-5:
        raise ValueError("Fused RKL differs from independent FP64 row formula")
    return report
