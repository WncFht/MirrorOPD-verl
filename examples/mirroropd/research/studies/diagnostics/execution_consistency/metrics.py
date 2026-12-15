# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize two-GPU replay, head-only controls, and same-scorer weight drift."""

import json

import numpy as np
import torch

from .paths import OUTPUT as ROOT


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("Sample identities differ")
    differences = []
    mismatch = 0
    prefixes = {h: [] for h in (32, 128, 256, 512, 1024, 2048, 4096, 6144)}
    for key in sorted(left):
        a, b = left[key].contiguous(), right[key].contiguous()
        if a.dtype != torch.float32 or a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Incompatible or nonfinite token scores")
        mismatch += int((a.view(torch.int32) != b.view(torch.int32)).sum())
        d = a.double().numpy() - b.double().numpy()
        differences.append(d)
        cumulative = np.cumsum(d)
        for h, values in prefixes.items():
            if len(d) > h:
                values.append(cumulative[h - 1])
    flat = np.concatenate(differences)

    def ess(values):
        v = np.asarray(values)
        w = np.exp(v - v.max())
        return dict(
            n=len(v),
            ess_fraction=float(w.sum() ** 2 / np.square(w).sum() / len(w)),
            max_normalized_weight=float(w.max() / w.sum()),
            logweight_quantiles=np.quantile(v, [0, 0.5, 1]).tolist(),
        )

    return dict(
        tokens=len(flat),
        bitwise_mismatch_fraction=mismatch / len(flat),
        delta_mean=float(flat.mean()),
        delta_std=float(flat.std()),
        abs_p99=float(np.quantile(np.abs(flat), 0.99)),
        abs_max=float(np.abs(flat).max()),
        k3=float(np.mean(np.expm1(flat) - flat)),
        token_ess=ess(flat),
        prefix={h: ess(v) for h, v in prefixes.items() if v},
    )


def main():
    data = {}
    result = {"same_weight": {}, "controls": {}, "weight_drift": {}}
    for checkpoint in (29, 30, 31):
        for outer in (30, 31, 32):
            p = ROOT / f"direct-checkpoint-{checkpoint:02d}/rollout-{outer:02d}.pt"
            if p.exists():
                data[checkpoint, outer] = torch.load(p, map_location="cpu", weights_only=False)["rows"]
        if (checkpoint, checkpoint + 1) not in data:
            continue
        rows = data[checkpoint, checkpoint + 1]
        behavior = {k: v["behavior"] for k, v in rows.items()}
        for name in ("native_raw", "native_legal", "bf16_legal", "probe_legal"):
            result["same_weight"][f"checkpoint{checkpoint}/{name}"] = compare(
                {k: v["values"][name] for k, v in rows.items()}, behavior
            )
        for left, right in (
            ("probe_legal", "native_legal"),
            ("native_raw", "native_legal"),
            ("bf16_legal", "native_legal"),
        ):
            result["controls"][f"checkpoint{checkpoint}/{left}_vs_{right}"] = compare(
                {k: v["values"][left] for k, v in rows.items()}, {k: v["values"][right] for k, v in rows.items()}
            )
        for suffix in ("repeat", "layout8192"):
            p = ROOT / f"direct-checkpoint-{checkpoint:02d}/rollout-{checkpoint + 1:02d}-{suffix}.pt"
            if not p.exists():
                continue
            control = torch.load(p, map_location="cpu", weights_only=False)["rows"]
            if any(rows[k]["input_sha256"] != control[k]["input_sha256"] for k in rows):
                raise ValueError("Inputs changed in A/A or A/C")
            result["controls"][f"checkpoint{checkpoint}/{suffix}"] = compare(
                {k: v["values"]["native_legal"] for k, v in control.items()},
                {k: v["values"]["native_legal"] for k, v in rows.items()},
            )
    for outer, old, new in ((30, 29, 30), (30, 29, 31), (31, 30, 31)):
        if (old, outer) in data and (new, outer) in data:
            before, after = data[old, outer], data[new, outer]
            if before.keys() != after.keys() or any(
                before[k]["input_sha256"] != after[k]["input_sha256"] for k in before
            ):
                raise ValueError("Inputs changed across checkpoints")
            result["weight_drift"][f"rollout{outer}/checkpoint{new}_vs_{old}"] = compare(
                {k: v["values"]["native_legal"] for k, v in data[new, outer].items()},
                {k: v["values"]["native_legal"] for k, v in data[old, outer].items()},
            )
    (ROOT / "tim-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for group, values in result.items():
        for name, value in values.items():
            print(
                group,
                name,
                "tokenESS",
                value["token_ess"]["ess_fraction"],
                "prefix4096",
                value["prefix"].get(4096),
                flush=True,
            )
