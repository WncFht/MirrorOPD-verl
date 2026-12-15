# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact proximal and TV objectives with bounded token-by-vocabulary workspace.

Precompute retains full projections within a bounded workspace. Explicit
streaming replays tiles and the oversized-block fallback caches a bounded
prefix. Frozen targets and row diagnostics never enter the backward graph.
"""

import math
from functools import partial

import torch

from verl.trainer.distillation.execution import resolve_execution, validate_fused_backend
from verl.trainer.distillation.results import FullVocabObjectiveResult
from verl.trainer.distillation.vjp import add_product, precompute
from verl.utils.linear import project

OBJECTIVES = ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue")


_WORKSPACE_BYTES = 768 << 20


def potential(x, power, eps):
    """Cancellation-resistant smoothed power potential and its derivative."""
    if power == 2:
        return x, torch.ones_like(x)
    root = (2 * x + eps**2).sqrt()
    value = (
        2 * x / (root + eps)
        if power == 1
        else (eps**power / power) * torch.expm1((power / 2) * torch.log1p(2 * x / eps**2))
    )
    return value, (2 * x + eps**2).pow((power - 2) / 2)


def nonnegative(value, magnitude, *, bad_flag, eps_dtype=None):
    """Clamp roundoff only; a materially negative divergence indicates a bug."""
    dtype = value.dtype if eps_dtype is None else eps_dtype
    tolerance = 128 * torch.finfo(dtype).eps * magnitude.clamp_min(1)
    bad_flag.logical_or_((value < -tolerance).any())
    return value.clamp_min(0)


def _project_logits(hidden, weight, bias, dtype):
    logits = project(hidden, weight).to(dtype)
    if bias is not None:
        logits.add_(bias.to(dtype))
    return logits


def _block(hs, ws, ht, wt, hq, wq, *, spec, vocab_chunk, biases, cache_bytes, bad_flag):
    alpha, lam = spec.rprox_alpha, spec.rprox_lambda
    anchored = spec.anchor_payload is not None
    tile_dtype = torch.float32 if hs.is_cuda and hs.dtype in (torch.bfloat16, torch.float16) else torch.float64
    cp = hs.new_full((len(hs),), -torch.inf, dtype=torch.float64)
    cq, ca, tq, ta = (cp.clone() for _ in range(4))
    eq, ea = torch.zeros_like(cp), torch.zeros_like(cp)
    erq, era, etq = torch.zeros_like(cp), torch.zeros_like(cp), torch.zeros_like(cp)

    cached = {}
    bytes_per_column = len(hs) * (2 + anchored) * tile_dtype.itemsize

    def tiles():
        for v in range(0, len(ws), vocab_chunk):
            end = min(v + vocab_chunk, len(ws))
            logits = cached.get(v)
            if logits is None:
                logits = [
                    None if h is None else _project_logits(h, w[v:end], None if b is None else b[v:end], tile_dtype)
                    for h, w, b in zip((hs, ht, hq), (ws, wt, wq), biases, strict=True)
                ]
                if end * bytes_per_column <= cache_bytes:
                    cached[v] = logits
            yield v, end, logits

    checked = partial(nonnegative, bad_flag=bad_flag, eps_dtype=tile_dtype)
    for _, _, (z, t, b) in tiles():
        next_cp = torch.logaddexp(cp, z.logsumexp(-1).double())
        next_cq = torch.logaddexp(cq, t.logsumexp(-1).double())
        if spec.objective in ("rprox_fkl", "full_eopd"):
            q_tile = (t - next_cq.to(tile_dtype)[:, None]).exp()
            q_scale = (cq - next_cq).exp()
            eq = q_scale * eq + (q_tile * (t - z)).sum(-1).double()
            if spec.objective == "full_eopd":
                etq = q_scale * etq + (q_tile * t).sum(-1).double()
                p_tile = (z - next_cp.to(tile_dtype)[:, None]).exp()
                p_scale = (cp - next_cp).exp()
                erq = p_scale * erq + (p_tile * (z - t)).sum(-1).double()
        cp = next_cp
        cq = next_cq
        if spec.objective == "rprox_renyi":
            tq = torch.logaddexp(tq, (alpha * z + (1 - alpha) * t).logsumexp(-1).double())
        if anchored:
            next_ca = torch.logaddexp(ca, b.logsumexp(-1).double())
            if spec.objective == "rprox_fkl":
                ea = (ca - next_ca).exp() * ea + ((b - next_ca.to(tile_dtype)[:, None]).exp() * (b - z)).sum(
                    -1
                ).double()
            elif spec.objective == "full_eopd":
                era = p_scale * era + (p_tile * (z - b)).sum(-1).double()
            ca = next_ca
            if spec.objective == "rprox_renyi":
                ta = torch.logaddexp(ta, (alpha * z + (1 - alpha) * b).logsumexp(-1).double())

    if spec.objective == "full_tv":
        values, expectation = torch.zeros_like(cp), torch.zeros_like(cp)
        for _, _, (z, t, _) in tiles():
            p, q = (z - cp.to(tile_dtype)[:, None]).exp(), (t - cq.to(tile_dtype)[:, None]).exp()
            values += 0.5 * (p - q).abs().sum(-1).double()
            expectation += (p * (p - q).sign()).sum(-1).double()
    elif spec.objective == "full_eopd":
        rkl_q = checked(erq + cq - cp, erq.abs() + cp.abs() + cq.abs())
        fkl_q = checked(eq + cp - cq, eq.abs() + cp.abs() + cq.abs())
        teacher_entropy = checked(cq - etq, cq.abs() + etq.abs())
        fkl_coef = spec.eopd_fkl_weight * (teacher_entropy > spec.eopd_entropy_threshold).to(cp.dtype)
        rkl_a = checked(era + ca - cp, era.abs() + cp.abs() + ca.abs()) if anchored else torch.zeros_like(cp)
        values = rkl_q + fkl_coef * fkl_q + (lam * rkl_a if anchored else 0)
    elif spec.objective == "full_topq_rescue":
        log_q_min = math.log(spec.topq_rescue_q_min)
        log_ratio = math.log(spec.topq_rescue_ratio)
        rescue_w = spec.topq_rescue_weight
        cp_row, cq_row = cp.to(tile_dtype)[:, None], cq.to(tile_dtype)[:, None]
        rkl_val, rkl_exp = torch.zeros_like(cp), torch.zeros_like(cp)
        rescue_kl, rescue_mass = torch.zeros_like(cp), torch.zeros_like(cp)
        for _, _, (z, t, _) in tiles():
            lp_tile, lq_tile = z - cp_row, t - cq_row
            d_tile = lp_tile - lq_tile
            p_tile, q_tile = lp_tile.exp(), lq_tile.exp()
            rkl_val += (p_tile * d_tile + (q_tile - p_tile)).sum(-1).double()
            rkl_exp += (p_tile * d_tile).sum(-1).double()
            mask = (lq_tile >= log_q_min) & (d_tile < log_ratio)
            rescue_kl += torch.where(mask, q_tile * (-d_tile), 0.0).sum(-1).double()
            rescue_mass += torch.where(mask, q_tile, 0.0).sum(-1).double()
        values = checked(rkl_val, rkl_val.abs() + 1.0) + rescue_w * checked(rescue_kl, rescue_kl.abs() + 1.0)
    else:
        if spec.objective == "rprox_renyi":
            factor = alpha * (1 - alpha)
            fq = checked(
                (alpha * cp + (1 - alpha) * cq - tq) / factor,
                (cp.abs() + cq.abs() + tq.abs()) / factor,
            )
            fa = (
                checked(
                    (alpha * cp + (1 - alpha) * ca - ta) / factor,
                    (cp.abs() + ca.abs() + ta.abs()) / factor,
                )
                if anchored
                else torch.zeros_like(cp)
            )
        else:
            fq = checked(eq + cp - cq, eq.abs() + cp.abs() + cq.abs())
            fa = checked(ea + cp - ca, ea.abs() + cp.abs() + ca.abs()) if anchored else torch.zeros_like(cp)
        argument = fq if spec.rprox_decoupled else fq + lam * fa
        values, wq_scale = potential(argument, spec.rprox_power, spec.rprox_eps)
        if spec.rprox_decoupled:
            values = values + lam * fa
            wa_scale = torch.full_like(wq_scale, lam if anchored else 0)
        else:
            wa_scale = lam * wq_scale if anchored else torch.zeros_like(wq_scale)

    teacher_rkl = torch.zeros_like(cp)

    def gradients():
        cp_t, cq_t, ca_t = cp.to(tile_dtype), cq.to(tile_dtype), ca.to(tile_dtype)
        tq_t, ta_t = tq.to(tile_dtype), ta.to(tile_dtype)
        exp_t = expectation.to(tile_dtype) if spec.objective == "full_tv" else None
        eopd = spec.objective == "full_eopd"
        topq_rescue = spec.objective == "full_topq_rescue"
        rkl_q_t = rkl_q.to(tile_dtype) if eopd else (rkl_exp.to(tile_dtype) if topq_rescue else None)
        rkl_a_t = rkl_a.to(tile_dtype) if eopd else None
        fkl_c_t = fkl_coef.to(tile_dtype) if eopd else None
        rescue_m_t = (spec.topq_rescue_weight * rescue_mass).to(tile_dtype) if topq_rescue else None
        wq_t = None if spec.objective in ("full_tv", "full_eopd", "full_topq_rescue") else wq_scale.to(tile_dtype)
        wa_t = None if spec.objective in ("full_tv", "full_eopd", "full_topq_rescue") else wa_scale.to(tile_dtype)
        for v, end, (z, t, b) in tiles():
            log_p = z - cp_t[:, None]
            p = log_p.exp()
            log_q = t - cq_t[:, None]
            teacher_rkl.add_((p * (log_p - log_q)).sum(-1).double())
            if spec.objective == "full_tv":
                q = log_q.exp()
                dz = 0.5 * p * ((p - q).sign() - exp_t[:, None])
            elif topq_rescue:
                q = log_q.exp()
                d = log_p - log_q
                mask = (log_q >= log_q_min) & (d < log_ratio)
                dz = (
                    p * (d - rkl_q_t[:, None])
                    + rescue_m_t[:, None] * p
                    - torch.where(mask, spec.topq_rescue_weight * q, 0.0)
                )
            elif eopd:
                q = log_q.exp()
                dz = p * (log_p - log_q - rkl_q_t[:, None]) + fkl_c_t[:, None] * (p - q)
                if anchored:
                    log_a = b - ca_t[:, None]
                    dz += lam * p * (log_p - log_a - rkl_a_t[:, None])
            else:
                renyi = spec.objective == "rprox_renyi"
                q = (alpha * z + (1 - alpha) * t - tq_t[:, None]).exp() if renyi else (t - cq_t[:, None]).exp()
                dz = (wq_t + wa_t)[:, None] * p - wq_t[:, None] * q
                if anchored:
                    a = (alpha * z + (1 - alpha) * b - ta_t[:, None]).exp() if renyi else (b - ca_t[:, None]).exp()
                    dz -= wa_t[:, None] * a
                if renyi:
                    dz /= 1 - alpha
            yield v, end, dz

    return values, gradients, teacher_rkl


def _program(hs, ws, ht, wt, hq, wq, *, spec, token_chunk, vocab_chunk, row_weights, biases, backend):
    dtype = torch.float64 if hs.dtype == torch.float64 else torch.float32
    rows = hs.new_empty(len(hs), dtype=dtype)
    rkl = hs.new_empty(len(hs), dtype=dtype)
    dh, dw = torch.zeros_like(hs, dtype=dtype), torch.zeros_like(ws, dtype=dtype)
    db = None if biases[0] is None else torch.zeros_like(biases[0], dtype=dtype)
    total = rows.new_zeros(())
    bad_flag = torch.zeros((), dtype=torch.bool, device=hs.device)
    models = 2 + (hq is not None)
    fused = hs.is_cuda and backend != "streaming" and hs.dtype in (torch.float32, torch.bfloat16, torch.float16)
    logit_dtype = torch.float32 if hs.is_cuda and hs.dtype in (torch.bfloat16, torch.float16) else torch.float64
    step = token_chunk
    if fused:
        from verl.trainer.distillation.robust_prox_triton import fused_block, fused_workspace

        # A frozen FP64 reference keeps its precision through normalization.
        # Ordinary training heads, including biased FP32 heads, project into FP32.
        wide = any(h is not None and h.dtype == torch.float64 for h in (ht, hq))
        projection_dtype = torch.float64 if wide else torch.float32
        fixed_bytes, bytes_per_row = fused_workspace(len(ws), models, projection_dtype, hs.dtype, db is not None)
        max_fused_rows = (_WORKSPACE_BYTES - fixed_bytes) // bytes_per_row
        if max_fused_rows >= 64:
            max_fused_rows = (max_fused_rows // 64) * 64
        step = min(token_chunk, max(1, max_fused_rows))
    else:
        fixed_bytes = 0
        bytes_per_row = len(ws) * (models + 10) * logit_dtype.itemsize
    for start in range(0, len(hs), step):
        stop = min(start + step, len(hs))
        student, teacher = hs[start:stop], ht[start:stop]
        anchor = None if hq is None else hq[start:stop]
        scale = None if row_weights is None else row_weights[start:stop]
        bytes_needed = fixed_bytes + (stop - start) * bytes_per_row
        full = backend != "streaming" and (bytes_needed <= _WORKSPACE_BYTES or (not fused and vocab_chunk >= len(ws)))
        if fused and full:
            logits = [
                None if h is None else _project_logits(h, w, b, projection_dtype)
                for h, w, b in zip((student, teacher, anchor), (ws, wt, wq), biases, strict=True)
            ]
            values, gemm_dz, block_rkl = fused_block(*logits, spec, scale, db, bad_flag, hs.dtype)
            add_product(dh[start:stop], gemm_dz, ws)
            add_product(dw, gemm_dz.T, student)
            del logits, gemm_dz
        else:
            cache_bytes = 0 if backend == "streaming" else _WORKSPACE_BYTES // 2
            tile = vocab_chunk
            if full:
                tile, cache_bytes = len(ws), bytes_needed
            elif backend != "streaming":
                scratch_per_column = (stop - start) * (models + 10) * logit_dtype.itemsize
                tile = min(vocab_chunk, max(1, (_WORKSPACE_BYTES - cache_bytes) // scratch_per_column))
            values, gradients, block_rkl = _block(
                student,
                ws,
                teacher,
                wt,
                anchor,
                wq,
                spec=spec,
                vocab_chunk=tile,
                biases=biases,
                cache_bytes=cache_bytes,
                bad_flag=bad_flag,
            )
            for v, end, dz in gradients():
                if scale is not None:
                    dz = dz * scale[:, None]
                gemm_dz = dz.to(hs.dtype) if hs.is_cuda and hs.dtype == torch.bfloat16 else dz.to(dtype)
                add_product(dh[start:stop], gemm_dz, ws[v:end])
                add_product(dw[v:end], gemm_dz.T, student)
                if db is not None:
                    db[v:end] += dz.to(dtype).sum(0)
            del gradients, dz, gemm_dz
        rows[start:stop] = values
        total += (values.sum() if scale is None else (values * scale).sum()).to(dtype)
        rkl[start:stop] = block_rkl.clamp_min(0)
    if bad_flag.item():
        raise FloatingPointError("Materially negative streamed divergence")
    outputs = (total, rows, rows, rkl[:, None], None, None)
    return outputs, dh, dw, db


class _BiasedVJP(torch.autograd.Function):
    """Bias variant of PrecomputedVJP; trainable head inputs remain explicit."""

    @staticmethod
    def forward(ctx, hs, ws, bias, ht, wt, hq, wq, program):
        outputs, dh, dw, db = program(hs, ws, ht, wt, hq, wq)
        ctx.dtypes = (hs.dtype, ws.dtype, bias.dtype)
        ctx.save_for_backward(
            *(g if dtype == torch.float16 else g.to(dtype) for g, dtype in zip((dh, dw, db), ctx.dtypes, strict=True))
        )
        ctx.mark_non_differentiable(outputs[1], outputs[2], outputs[3])
        return outputs[:4]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream, *unused):
        gradients = tuple((g * upstream).to(dtype) for g, dtype in zip(ctx.saved_tensors, ctx.dtypes, strict=True))
        return *gradients, None, None, None, None, None


def robust_prox_result(
    hs,
    ws,
    ht,
    wt,
    *,
    spec,
    hq=None,
    wq=None,
    backend="precompute",
    token_chunk=512,
    vocab_chunk=8192,
    row_weights=None,
    student_bias=None,
    teacher_bias=None,
    anchor_bias=None,
):
    """Stream exact local losses and scalar VJPs, freezing all target tensors."""
    resolve_execution(backend, objective=spec.objective)
    validate_fused_backend(backend, hs)
    spec.__post_init__()
    if spec.objective not in OBJECTIVES:
        raise ValueError("Unknown robust proximal objective")
    if any(type(c) is not int or c <= 0 for c in (token_chunk, vocab_chunk)):
        raise ValueError("Positive integer token/vocabulary chunk sizes required")
    anchored = spec.anchor_payload is not None
    if anchored and (hq is None or wq is None):
        raise ValueError("Proximal objective requires frozen anchor hidden/head")
    if not anchored:
        hq = wq = anchor_bias = None
    pairs = [(hs, ws), (ht, wt)] + ([(hq, wq)] if anchored else [])
    if not len(ws) or any(
        h.ndim != 2 or w.ndim != 2 or len(h) != len(hs) or len(w) != len(ws) or h.shape[1] != w.shape[1]
        for h, w in pairs
    ):
        raise ValueError("Expected aligned 2-D hidden/head shapes and equal nonempty vocabulary support")
    biases = (student_bias, teacher_bias, anchor_bias)
    if any(b is not None and b.shape != (len(ws),) for b in biases):
        raise ValueError("Bias must match vocabulary support")
    if row_weights is not None and row_weights.shape != (len(hs),):
        raise ValueError("Row weights must match hidden rows")
    program = partial(
        _program,
        spec=spec,
        token_chunk=token_chunk,
        vocab_chunk=vocab_chunk,
        row_weights=row_weights,
        biases=biases,
        backend=backend,
    )
    if student_bias is None:

        def unbiased(*args):
            outputs, dh, dw, _ = program(*args)
            return outputs, dh, dw

        total, rows, _, info, *_ = precompute(hs, ws, ht, wt, hq, wq, program=unbiased)
    else:
        total, rows, _, info = _BiasedVJP.apply(hs, ws, student_bias, ht, wt, hq, wq, program)
    return FullVocabObjectiveResult(total, rows, {"teacher_rkl": info[:, 0]}, rows, rows.sum())
