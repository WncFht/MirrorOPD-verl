# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-pass vocabulary reduction for teacher excess, without dense probabilities."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Z, PART, V: tl.constexpr, S: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    c = part * B + tl.arange(0, B)
    z = tl.load(Z + row * S + c, c < V, -float("inf"))
    bad = tl.sum(((z != z) | (z == float("inf"))).to(tl.int32), 0)
    mx = tl.max(z, 0)
    ref = tl.where(mx > -float("inf"), mx, 0.0)
    relative = z - ref
    weights = tl.exp(relative)
    finite_relative = tl.where(z > -float("inf"), relative, 0.0)
    ix = (row * P + part) * 4
    tl.store(PART + ix, mx)
    tl.store(PART + ix + 1, tl.sum(weights, 0))
    tl.store(PART + ix + 2, tl.sum(weights * finite_relative, 0))
    tl.store(PART + ix + 3, bad)


@triton.jit
def _finish(Z, A, PART, OUT, BAD, V: tl.constexpr, S: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    ix = (row * P + j) * 4
    mx = tl.load(PART + ix, j < P, -float("inf"))
    mass = tl.load(PART + ix + 1, j < P, 0.0)
    moment = tl.load(PART + ix + 2, j < P, 0.0)
    bad = tl.sum(tl.load(PART + ix + 3, j < P, 0.0), 0) > 0
    maximum = tl.max(mx, 0)
    reference = tl.where(maximum > -float("inf"), maximum, 0.0)
    relative = mx - reference
    scale = tl.exp(relative)
    denominator = tl.sum(scale * mass, 0)
    first = tl.sum(scale * (moment + mass * tl.where(mass > 0, relative, 0.0)), 0)
    action = tl.load(A + row)
    valid = (action >= 0) & (action < V)
    chosen = tl.load(Z + row * S + action, valid, 0.0) - reference
    cost = tl.maximum(first / denominator - chosen, 0.0)
    tl.store(OUT + row, cost)
    tl.store(BAD + row, bad | (denominator <= 0) | ~valid)


def excess_rows(logits, actions):
    if logits.stride(1) != 1:
        raise ValueError("Excess reduction requires contiguous vocabulary coordinates")
    n, v = logits.shape
    parts = triton.cdiv(v, 4096)
    scratch = logits.new_empty((n, parts, 4))
    out = logits.new_empty(n)
    bad = torch.empty(n, dtype=torch.bool, device=logits.device)
    if n:
        _partials[(n, parts)](logits, scratch, v, logits.stride(0), parts, 4096, enable_fp_fusion=False)
        _finish[(n,)](
            logits,
            actions,
            scratch,
            out,
            bad,
            v,
            logits.stride(0),
            parts,
            triton.next_power_of_2(parts),
            enable_fp_fusion=False,
        )
    return out, bad
