# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Two vocabulary reads, four tiled kernels, O(rows * vocabulary_tiles) scratch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _moments(P, Q, PART, V: tl.constexpr, PS: tl.constexpr, QS: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    j = part * B + tl.arange(0, B)
    p = tl.load(P + row * PS + j, j < V, -float("inf")).to(tl.float32)
    q = tl.load(Q + row * QS + j, j < V, -float("inf")).to(tl.float32)
    mp, mq = tl.max(p, 0), tl.max(q, 0)
    sp, sq = tl.where(mp > -float("inf"), mp, 0), tl.where(mq > -float("inf"), mq, 0)
    wp, wq = tl.exp(p - sp), tl.exp(q - sq)
    rq = tl.where(q > -float("inf"), q - sq, 0)
    bad = tl.sum(
        (
            (j < V)
            & (
                (p != p)
                | (q != q)
                | (p == float("inf"))
                | (q == float("inf"))
                | ((p > -float("inf")) & (q == -float("inf")))
            )
        ).to(tl.int32),
        0,
    )
    ix = (row * N + part) * 7
    tl.store(PART + ix, mp)
    tl.store(PART + ix + 1, tl.sum(wp, 0))
    tl.store(PART + ix + 2, mq)
    tl.store(PART + ix + 3, tl.sum(wq, 0))
    tl.store(PART + ix + 4, tl.sum(wq * rq, 0))
    tl.store(PART + ix + 5, tl.sum((wq * rq) * rq, 0))
    tl.store(PART + ix + 6, bad)


@triton.jit
def _normalize(PART, STATS, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    ix = (row * N + j) * 7
    mp = tl.load(PART + ix, j < N, -float("inf")).to(tl.float64)
    mq = tl.load(PART + ix + 2, j < N, -float("inf")).to(tl.float64)
    xp, xq = tl.max(mp, 0), tl.max(mq, 0)
    xp, xq = tl.where(xp > -float("inf"), xp, 0), tl.where(xq > -float("inf"), xq, 0)
    wp, wq = tl.exp(mp - xp), tl.exp(mq - xq)
    massp = tl.load(PART + ix + 1, j < N, 0).to(tl.float64)
    massq = tl.load(PART + ix + 3, j < N, 0).to(tl.float64)
    first = tl.load(PART + ix + 4, j < N, 0).to(tl.float64)
    second = tl.load(PART + ix + 5, j < N, 0).to(tl.float64)
    shift = tl.where(massq > 0, mq - xq, 0)
    zp, zq = tl.sum(wp * massp, 0), tl.sum(wq * massq, 0)
    mean = tl.sum(wq * (first + massq * shift), 0) / zq
    second = tl.sum(wq * (second + 2 * first * shift + massq * shift * shift), 0) / zq
    bad = tl.sum(tl.load(PART + ix + 6, j < N, 0), 0) + (zp <= 0) + (zq <= 0)
    tl.store(STATS + row * 8, xp)
    tl.store(STATS + row * 8 + 1, tl.log(zp))
    tl.store(STATS + row * 8 + 2, xq)
    tl.store(STATS + row * 8 + 3, tl.log(zq))
    tl.store(STATS + row * 8 + 4, mean)
    tl.store(STATS + row * 8 + 5, tl.maximum(0.0, tl.log(zq) - mean))
    tl.store(STATS + row * 8 + 6, tl.maximum(0.0, second - mean * mean))
    tl.store(STATS + row * 8 + 7, bad)


@triton.jit
def _excess(
    P,
    Q,
    STATS,
    PART,
    V: tl.constexpr,
    PS: tl.constexpr,
    QS: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    RKL: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    j = part * B + tl.arange(0, B)
    p = tl.load(P + row * PS + j, j < V, -float("inf")).to(tl.float32)
    q = tl.load(Q + row * QS + j, j < V, -float("inf")).to(tl.float32)
    mp, lp = tl.load(STATS + row * 8), tl.load(STATS + row * 8 + 1)
    mq, lq = tl.load(STATS + row * 8 + 2), tl.load(STATS + row * 8 + 3)
    mu = tl.load(STATS + row * 8 + 4)
    rp, rq = p - mp.to(tl.float32), q - mq.to(tl.float32)
    pp = tl.exp(rp - lp.to(tl.float32))
    qq = tl.exp(rq - lq.to(tl.float32))
    u = tl.where((j < V) & (q > -float("inf")), tl.maximum(0.0, mu.to(tl.float32) - rq), 0.0)
    # Normalize the small difference in FP64 registers, never two dense FP64
    # probability tensors. expm1 preserves near-identical p/q differences.
    gap = ((rp.to(tl.float64) - rq.to(tl.float64)) - (lp - lq)).to(tl.float32)
    difference = tl.where(tl.abs(gap) < 0.5, qq * libdevice.expm1(gap), pp - qq)
    ix = (row * N + part) * (6 if RKL else 5)
    a, mass = tl.sum(pp * u, 0), tl.sum(pp, 0)
    mean = a / tl.maximum(mass, 1.0e-300)
    tl.store(PART + ix, a)
    tl.store(PART + ix + 1, tl.sum(qq * u, 0))
    tl.store(PART + ix + 2, tl.sum(difference * u, 0))
    tl.store(PART + ix + 3, mass)
    tl.store(PART + ix + 4, tl.sum((pp * (u - mean)) * (u - mean), 0))
    if RKL:
        # Reuse the same normalized probabilities and log-ratio. Zero student
        # mass contributes zero, including masked/padded vocabulary positions.
        tl.store(PART + ix + 5, tl.sum(tl.where(pp > 0, pp * gap, 0.0), 0))


@triton.jit
def _finish(
    P,
    Q,
    ACTION,
    STATS,
    PART,
    OUT,
    BAD,
    KL,
    V: tl.constexpr,
    PS: tl.constexpr,
    QS: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    RKL: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    ix = (row * N + j) * (6 if RKL else 5)
    local_a = tl.load(PART + ix, j < N, 0)
    a = tl.sum(local_a, 0)
    b = tl.sum(tl.load(PART + ix + 1, j < N, 0), 0)
    delta = tl.sum(tl.load(PART + ix + 2, j < N, 0), 0)
    mass = tl.load(PART + ix + 3, j < N, 0)
    m2 = tl.load(PART + ix + 4, j < N, 0)
    difference = local_a / tl.maximum(mass, 1.0e-300) - a
    variance = tl.sum(m2 + mass * difference * difference, 0)
    action = tl.load(ACTION + row)
    valid = (action >= 0) & (action < V)
    p = tl.load(P + row * PS + action, valid, 0).to(tl.float64)
    q = tl.load(Q + row * QS + action, valid, 0).to(tl.float64)
    lp = (p - tl.load(STATS + row * 8)) - tl.load(STATS + row * 8 + 1)
    lq = (q - tl.load(STATS + row * 8 + 2)) - tl.load(STATS + row * 8 + 3)
    tl.store(OUT + row * 8, lq)
    tl.store(OUT + row * 8 + 1, lp)
    tl.store(OUT + row * 8 + 2, tl.load(STATS + row * 8 + 5))
    tl.store(OUT + row * 8 + 3, tl.load(STATS + row * 8 + 6))
    tl.store(OUT + row * 8 + 4, a)
    tl.store(OUT + row * 8 + 5, b)
    tl.store(OUT + row * 8 + 6, delta)
    tl.store(OUT + row * 8 + 7, tl.maximum(0.0, variance))
    tl.store(BAD + row, (~valid) | (tl.load(STATS + row * 8 + 7) > 0))
    if RKL:
        tl.store(KL + row, tl.sum(tl.load(PART + ix + 5, j < N, 0), 0))


def paired_rows(student, teacher, actions, *, return_rkl=False):
    """Return compact rows, health flags and optional fused per-row RKL.

    RKL reuses the second vocabulary read; the default output/schema is unchanged.
    No device synchronization is performed here.
    """
    if student.stride(-1) != 1 or teacher.stride(-1) != 1:
        raise ValueError("Paired CUDA logits require contiguous vocabulary coordinates")
    rows, vocab = student.shape
    out = torch.empty((rows, 8), device=student.device, dtype=torch.float32)
    rkl = torch.empty(rows if return_rkl else 0, device=student.device, dtype=torch.float32)
    if not rows:
        result = (out, torch.empty(0, device=student.device, dtype=torch.bool))
        return (*result, rkl) if return_rkl else result
    tile, parts = 2048, triton.cdiv(vocab, 2048)
    partial = torch.empty((rows, parts, 7), device=student.device, dtype=torch.float64)
    stats = torch.empty((rows, 8), device=student.device, dtype=torch.float64)
    sums = torch.empty((rows, parts, 6 if return_rkl else 5), device=student.device, dtype=torch.float64)
    bad = torch.empty(rows, device=student.device, dtype=torch.bool)
    args = dict(V=vocab, PS=student.stride(0), QS=teacher.stride(0), N=parts)
    _moments[(rows, parts)](student, teacher, partial, **args, B=tile)
    _normalize[(rows,)](partial, stats, N=parts, B=triton.next_power_of_2(parts))
    _excess[(rows, parts)](student, teacher, stats, sums, **args, B=tile, RKL=return_rkl)
    _finish[(rows,)](
        student,
        teacher,
        actions.contiguous(),
        stats,
        sums,
        out,
        bad,
        rkl,
        **args,
        B=triton.next_power_of_2(parts),
        RKL=return_rkl,
    )
    return (out, bad, rkl) if return_rkl else (out, bad)
