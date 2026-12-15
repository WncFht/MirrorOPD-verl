# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled row statistics and weighted logit VJPs on once-projected heads.

Only projections and the GEMM operand span the full row-by-vocabulary block.
Small partials reduce in a fixed order, including column sums for biased heads.
"""

import math

import torch
import triton
import triton.language as tl

from verl.trainer.distillation.robust_prox import nonnegative, potential


@triton.jit
def _lse(x, valid):
    m = tl.max(tl.where(valid, x, -float("inf")), 0)
    return m + tl.log(tl.sum(tl.exp(tl.where(valid, x - m, -float("inf"))), 0))


@triton.jit
def _centered_difference(x, y, mx, my):
    # Subtract nearby logits first, retaining tiny differences between heads.
    # For independently shifted heads, remove each large offset first.
    return tl.where(tl.abs(mx - my) < 0.5, (x - y) - (mx - my), (x - mx) - (y - my))


@triton.jit
def _mass_difference(p, q, d):
    # p - q = q * expm1(log(p/q)). Both branches execute on the GPU.
    limit: tl.constexpr = 0.001 if p.dtype == tl.float64 else 0.05
    s = tl.minimum(tl.maximum(d, -limit), limit)
    near = s * (1 + s * (0.5 + s * (1.0 / 6 + s * (1.0 / 24 + s / 120))))
    return tl.where(tl.abs(d) < limit, q * near, p - q)


@triton.jit
def _tile_mass(x, valid):
    m = tl.max(tl.where(valid, x, -float("inf")), 0)
    return m, tl.exp(tl.where(valid, x - m, -float("inf")))


@triton.jit
def _normalizers(
    Z,
    T,
    A,
    OUT,
    V: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    ANCHOR: tl.constexpr,
    USE_FP64: tl.constexpr,
    B: tl.constexpr,
):
    dtype: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    r, j = tl.program_id(0), tl.program_id(1)
    c = j * B + tl.arange(0, B)
    ix = r * V + c
    out = OUT + r * P + j
    stride: tl.constexpr = N * P
    z = tl.load(Z + ix, c < V, 0).to(dtype)
    mz, p = _tile_mass(z, c < V)
    tl.store(out, mz)
    tl.store(out + stride, tl.sum(p, 0))
    for k in tl.static_range(1 + ANCHOR):
        target = T if k == 0 else A
        t = tl.load(target + ix, c < V, 0).to(dtype)
        mt, q = _tile_mass(t, c < V)
        pair = out + (2 + k * 3) * stride
        tl.store(pair, mt)
        tl.store(pair + stride, tl.sum(q, 0))
        tl.store(pair + 2 * stride, tl.sum(_mass_difference(p, q, _centered_difference(z, t, mz, mt)), 0))


@triton.jit
def _reduce_normalizers(PART, C, N: tl.constexpr, P: tl.constexpr, ANCHOR: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    src = PART + r * P + j
    stride: tl.constexpr = N * P
    mz = tl.load(src, j < P, -float("inf")).to(tl.float64)
    sz = tl.load(src + stride, j < P, 0).to(tl.float64)
    row_z = tl.max(mz, 0)
    wz = tl.exp(mz - row_z)
    total_z = tl.sum(wz * sz, 0)
    log_z = tl.log(total_z)
    tl.store(C + r, row_z)
    tl.store(C + N + r, log_z)
    for k in tl.static_range(1 + ANCHOR):
        pair = src + (2 + k * 3) * stride
        mt = tl.load(pair, j < P, -float("inf")).to(tl.float64)
        st = tl.load(pair + stride, j < P, 0).to(tl.float64)
        diff = tl.load(pair + 2 * stride, j < P, 0).to(tl.float64)
        row_t = tl.max(mt, 0)
        wt = tl.exp(mt - row_t)
        total_t = tl.sum(wt * st, 0)
        log_t = tl.log(total_t)
        # wz*sz - wt*st = wz*(sz-st) + (wz-wt)*st. Summing the
        # differences directly preserves the normalizer ratio near equality.
        rel = tl.sum(wz * diff + (wz - wt) * st, 0) / total_t
        s = tl.minimum(tl.maximum(rel, -0.001), 0.001)
        log_ratio = tl.where(tl.abs(rel) < 0.001, s * (1 - s * (0.5 - s * (1.0 / 3 - s / 4))), log_z - log_t)
        out = C + (2 + 3 * k) * N + r
        tl.store(out, row_t)
        tl.store(out + N, log_t)
        tl.store(out + 2 * N, log_ratio)


@triton.jit
def _target_logs(T, ix, valid, C, r, N: tl.constexpr, z, mz):
    t = tl.load(T + ix, valid, 0).to(z.dtype)
    mt = tl.load(C + r, r < N, 0)
    lt = (t - mt) - tl.load(C + N + r, r < N, 0)
    d = _centered_difference(z, t, mz, mt) - tl.load(C + 2 * N + r, r < N, 0)
    return tl.where(valid, lt, 0.0), tl.where(valid, d, 0.0)


@triton.jit
def _kl(p, q, d):
    # p log(p/q) + q - p. Around equality its linear terms cancel.
    limit: tl.constexpr = 0.001 if p.dtype == tl.float64 else 0.1
    s = tl.minimum(tl.maximum(d, -limit), limit)
    rem = s * s * (0.5 + s * (-1.0 / 6 + s * (1.0 / 24 + s * (-1.0 / 120 + s / 720))))
    return tl.where(tl.abs(d) < limit, p * rem, p * d + (q - p))


@triton.jit
def _renyi(lp, lq, p, q, delta, valid, ALPHA: tl.constexpr):
    # 1 - sum(p**alpha q**(1-alpha)), evaluated as pointwise AM-GM deficits.
    d = tl.abs(delta)
    f = tl.where(delta > 0, tl.full((), 1.0 - ALPHA, p.dtype), tl.full((), ALPHA, p.dtype))
    limit: tl.constexpr = 0.001 if p.dtype == tl.float64 else 0.1
    s = tl.minimum(d, limit)
    f2 = 1 + f + f * f
    series = 0.5 + s * (-(1 + f) / 6 + s * (f2 / 24 - s * (1 + f * f2) / 120))
    near = tl.maximum(p, q) * (ALPHA * (1 - ALPHA)) * s * s * series
    mixed = ALPHA * lp + (1.0 - ALPHA) * lq
    # Factor around the higher-weight head so the absolute error also
    # shrinks with min(alpha, 1-alpha) before dividing by alpha*(1-alpha).
    if ALPHA <= 0.5:
        far = ALPHA * (p - q) - _mass_difference(tl.exp(mixed), q, ALPHA * delta)
    else:
        far = (1.0 - ALPHA) * (q - p) - _mass_difference(tl.exp(mixed), p, -(1.0 - ALPHA) * delta)
    deficit = tl.where(d < limit, near, far)
    return tl.sum(tl.where(valid, deficit, 0.0), 0), _lse(mixed, valid)


@triton.jit
def _moments(
    Z,
    T,
    A,
    C,
    OUT,
    LOG_Q_MIN,
    LOG_RATIO,
    V: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    MODE: tl.constexpr,
    ANCHOR: tl.constexpr,
    ALPHA: tl.constexpr,
    B: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    dtype: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    r, j = tl.program_id(0), tl.program_id(1)
    c = j * B + tl.arange(0, B)
    ix = r * V + c
    valid = c < V
    z = tl.load(Z + ix, valid, 0).to(dtype)
    mz = tl.load(C + r)
    lp = tl.where(valid, (z - mz) - tl.load(C + N + r), 0.0)
    lq, d = _target_logs(T, ix, valid, C + 2 * N, r, N, z, mz)
    p, q = tl.exp(lp), tl.exp(lq)
    if ANCHOR:
        la, da = _target_logs(A, ix, valid, C + 5 * N, r, N, z, mz)
        a = tl.exp(la)
    out = OUT + r * P + j
    stride: tl.constexpr = N * P
    if MODE == "full_tv":
        sign = (d > 0).to(tl.int32) - (d < 0).to(tl.int32)
        tl.store(out, 0.5 * tl.sum(tl.abs(_mass_difference(p, q, d)), 0))
        tl.store(out + stride, tl.sum(p * sign, 0))
    elif MODE == "full_topq_rescue":
        mask = valid & (lq >= LOG_Q_MIN) & (d < LOG_RATIO)
        tl.store(out, tl.sum(_kl(p, q, d), 0))
        tl.store(out + stride, tl.sum(tl.where(valid, p * d, 0.0), 0))
        tl.store(out + 2 * stride, tl.sum(tl.where(mask, q * (-d), 0.0), 0))
        tl.store(out + 3 * stride, tl.sum(tl.where(mask, q, 0.0), 0))
    elif MODE == "rprox_renyi":
        gap, log_mix = _renyi(lp, lq, p, q, d, valid, ALPHA)
        tl.store(out, gap)
        tl.store(out + stride, log_mix)
        if ANCHOR:
            gap_a, mix_a = _renyi(lp, la, p, a, da, valid, ALPHA)
            tl.store(out + 2 * stride, gap_a)
            tl.store(out + 3 * stride, mix_a)
    else:
        tl.store(out, tl.sum(_kl(q, p, -d), 0))
        if MODE == "full_eopd":
            tl.store(out + stride, tl.sum(_kl(p, q, d), 0))
            tl.store(out + 2 * stride, tl.sum(-q * lq, 0))
            # The VJP uses E_p[d]. Summing it directly preserves a saturated
            # peak, where adding and then removing q-p can perturb the gradient.
            tl.store(out + 3 * stride, tl.sum(tl.where(valid, p * d, 0.0), 0))
            if ANCHOR:
                tl.store(out + 4 * stride, tl.sum(_kl(p, a, da), 0))
                tl.store(out + 5 * stride, tl.sum(tl.where(valid, p * da, 0.0), 0))
        elif ANCHOR:
            tl.store(out + stride, tl.sum(_kl(a, p, -da), 0))


@triton.jit
def _apply(
    Z,
    T,
    A,
    C,
    PARAM,
    W,
    DZ,
    RKL,
    DB,
    LOG_Q_MIN,
    LOG_RATIO,
    RESCUE_W,
    N: tl.constexpr,
    V: tl.constexpr,
    P: tl.constexpr,
    MODE: tl.constexpr,
    ANCHOR: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BIASED: tl.constexpr,
    ALPHA: tl.constexpr,
    LAM: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    dtype: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    g, j = tl.program_id(0), tl.program_id(1)
    r = g * R + tl.arange(0, R)
    c = j * B + tl.arange(0, B)
    ix = r[:, None] * V + c[None, :]
    valid = (r[:, None] < N) & (c[None, :] < V)
    z = tl.load(Z + ix, valid, 0).to(dtype)
    row = r[:, None]
    mz = tl.load(C + row, row < N, 0)
    lp = tl.where(valid, (z - mz) - tl.load(C + N + row, row < N, 0), 0.0)
    lq, d = _target_logs(T, ix, valid, C + 2 * N, row, N, z, mz)
    p, q = tl.exp(lp), tl.exp(lq)
    tl.store(RKL + r * P + j, tl.sum(_kl(p, q, d), 1), r < N)
    first = tl.load(PARAM + r, r < N, 0)[:, None]
    if ANCHOR:
        la, da = _target_logs(A, ix, valid, C + 5 * N, row, N, z, mz)
    if MODE == "full_tv":
        sign = (d > 0).to(tl.int32) - (d < 0).to(tl.int32)
        dz = 0.5 * p * (sign - first)
    elif MODE == "full_topq_rescue":
        mask = valid & (lq >= LOG_Q_MIN) & (d < LOG_RATIO)
        w_mass = tl.load(PARAM + N + r, r < N, 0)[:, None]
        dz = p * (d - first) + w_mass * p - tl.where(mask, RESCUE_W * q, 0.0)
    elif MODE == "full_eopd":
        coef = tl.load(PARAM + N + r, r < N, 0)[:, None]
        dz = p * (d - first) + coef * _mass_difference(p, q, d)
        if ANCHOR:
            rkl_a = tl.load(PARAM + 2 * N + r, r < N, 0)[:, None]
            dz += LAM * p * (da - rkl_a)
    else:
        if MODE == "rprox_renyi":
            log_bc = tl.load(PARAM + 2 * N + r, r < N, 0)[:, None]
            q = tl.exp(tl.minimum(ALPHA * lp + (1.0 - ALPHA) * lq - log_bc, 0.0))
            d = (1.0 - ALPHA) * d + log_bc
        dz = first * _mass_difference(p, q, d)
        if ANCHOR:
            second = tl.load(PARAM + N + r, r < N, 0)[:, None]
            if MODE == "rprox_renyi":
                log_bc_a = tl.load(PARAM + 3 * N + r, r < N, 0)[:, None]
                a = tl.exp(tl.minimum(ALPHA * lp + (1.0 - ALPHA) * la - log_bc_a, 0.0))
                da = (1.0 - ALPHA) * da + log_bc_a
            else:
                a = tl.exp(la)
            dz += second * _mass_difference(p, a, da)
        if MODE == "rprox_renyi":
            dz /= 1.0 - ALPHA
    if WEIGHTED:
        dz *= tl.load(W + r, r < N, 0).to(dtype)[:, None]
    tl.store(DZ + ix, dz, valid)
    if BIASED:
        tl.store(DB + g * V + c, tl.sum(tl.where(valid, dz, 0.0).to(DB.dtype.element_ty), 0), c < V)


_TRAIN_TILE = 4096
_ORACLE_TILE = 512
_BIAS_ROWS = 8
_BIAS_TILE = 128


def fused_workspace(v, models, projection_dtype, dtype, biased):
    """Fixed bytes and bytes per row for a training block, including masked tails."""
    parts = triton.cdiv(v, _ORACLE_TILE if projection_dtype == torch.float64 else _TRAIN_TILE)
    apply_parts = triton.cdiv(v, _BIAS_TILE) if biased else parts
    # A partial group and the column sum each need at most one bias vector.
    fixed = 2 * v * 4 if biased else 0
    projections = v * (projection_dtype.itemsize * models + (2 if dtype == torch.bfloat16 else 4))
    bias = triton.cdiv(4 * v, _BIAS_ROWS) if biased else 0
    # Up to eight normalizer fields or six FP64 moments per tile. Row
    # normalizers, potentials, and their reduction temporaries are O(1).
    return fixed, projections + bias + max(8 * projection_dtype.itemsize, 48) * parts + 8 * apply_parts + 256


def fused_block(z, t, a, spec, weights, db, bad_flag, dtype):
    """Input projections are contiguous. FP16 keeps FP32 precomputed gradients."""
    n, v = z.shape
    use_fp64 = z.dtype == torch.float64
    b = _ORACLE_TILE if use_fp64 else _TRAIN_TILE
    parts = triton.cdiv(v, b)
    anchor = a is not None
    mode = spec.objective
    alpha = spec.rprox_alpha
    options = dict(enable_fp_fusion=False)

    fields = 5 + 3 * anchor
    norms = z.new_empty((fields, n, parts))
    c = z.new_empty((fields, n))
    _normalizers[n, parts](z, t, a, norms, v, parts, n, anchor, use_fp64, b, **options)
    _reduce_normalizers[(n,)](norms, c, n, parts, anchor, triton.next_power_of_2(parts), **options)
    del norms
    log_q_min = math.log(spec.topq_rescue_q_min)
    log_ratio = math.log(spec.topq_rescue_ratio)
    rescue_w = float(spec.topq_rescue_weight)
    count = {
        "rprox_renyi": 2 + 2 * anchor,
        "full_eopd": 4 + 2 * anchor,
        "full_topq_rescue": 4,
        "full_tv": 2,
        "rprox_fkl": 1 + anchor,
    }[mode]
    moments = z.new_empty((count, n, parts), dtype=torch.float64)
    _moments[n, parts](
        z, t, a, c, moments, log_q_min, log_ratio, v, n, parts, mode, anchor, alpha, b, use_fp64, **options
    )

    def checked(x):
        return nonnegative(x, x.abs(), bad_flag=bad_flag)

    def divergence(i):
        if mode == "rprox_fkl":
            return checked(moments[i].sum(-1))
        gap = moments[i].sum(-1)
        # Small overlap requires a log-space reduction. Near equality use
        # the AM-GM deficit to preserve arbitrarily small positive losses.
        log_bc = torch.where(gap < 0.5, torch.log1p(-gap.clamp_max(0.5)), moments[i + 1].logsumexp(-1))
        return checked(-log_bc / (alpha * (1 - alpha)))

    lam = spec.rprox_lambda
    if mode == "full_tv":
        values, expectation = moments.sum(-1)
        params = expectation
    elif mode == "full_topq_rescue":
        sums = moments.sum(-1)
        rkl, rescue_kl = checked(sums[0]), checked(sums[2])
        values = rkl + rescue_w * rescue_kl
        params = torch.stack([sums[1], rescue_w * sums[3]])
    elif mode == "full_eopd":
        sums = moments.sum(-1)
        fkl, rkl, entropy = (checked(x) for x in sums[:3])
        coef = spec.eopd_fkl_weight * (entropy > spec.eopd_entropy_threshold).to(entropy.dtype)
        values = rkl + coef * fkl
        params = [sums[3], coef]
        if anchor:
            rkl_a = checked(sums[4])
            values += lam * rkl_a
            params.append(sums[5])
        params = torch.stack(params)
    else:
        fq = divergence(0)
        fa = divergence(2 if mode == "rprox_renyi" else 1) if anchor else torch.zeros_like(fq)
        arg = fq if spec.rprox_decoupled else fq + lam * fa
        values, wq = potential(arg, spec.rprox_power, spec.rprox_eps)
        if spec.rprox_decoupled:
            values = values + lam * fa
        wa = torch.full_like(wq, lam) if spec.rprox_decoupled else lam * wq
        params = [wq, wa]
        if mode == "rprox_renyi":
            params.extend([-alpha * (1 - alpha) * fq, -alpha * (1 - alpha) * fa])
        params = torch.stack(params)

    params = params.to(c.dtype)
    r, b = (_BIAS_ROWS, _BIAS_TILE) if db is not None else (1, b)
    groups, parts = triton.cdiv(n, r), triton.cdiv(v, b)
    dz = torch.empty_like(z, dtype=torch.float32 if dtype == torch.float16 else dtype)
    partial_rkl = z.new_empty((n, parts), dtype=torch.float64)
    partial_db = db.new_empty((groups, v)) if db is not None else None
    _apply[groups, parts](
        z,
        t,
        a,
        c,
        params,
        None if weights is None else weights.contiguous(),
        dz,
        partial_rkl,
        partial_db,
        log_q_min,
        log_ratio,
        rescue_w,
        n,
        v,
        parts,
        mode,
        anchor,
        weights is not None,
        db is not None,
        alpha,
        lam,
        r,
        b,
        use_fp64,
        **options,
    )
    if db is not None:
        db.add_(partial_db.sum(0))
    return values, dz, partial_rkl.sum(-1)
