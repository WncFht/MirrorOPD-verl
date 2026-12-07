# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Directional local objectives and detached block-local LM-head norm control."""

import math

import torch

from verl.trainer.distillation.numerics import kl_rows, log_softmax, working

NORM_DIAGNOSTICS = ("row_grad_norm/ess_fraction", "row_grad_norm/top10_mass_fraction")


def validate_options(config):
    """Shared contract for dataclass construction and direct objective callers."""

    def finite(x):
        return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)

    for name in ("sym_kl_beta", "deadzone_mix_lambda", "aligned_anchor_tv_threshold"):
        x = config.get(name)
        if not finite(x) or not 0 <= x <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    for name in ("deadzone_eps", "aligned_anchor_coef"):
        x = config.get(name)
        if not finite(x) or x < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name in ("deadzone_tau", "row_grad_norm_eps"):
        x = config.get(name)
        if not finite(x) or x <= 0:
            raise ValueError(f"{name} must be finite and positive")
    x = config.get("row_grad_norm_power")
    if not finite(x) or not 0 < x <= 1:
        raise ValueError("row_grad_norm_power must be finite and in (0, 1]")
    mode = config.get("row_grad_norm_mode")
    if mode not in ("none", "power", "clip"):
        raise ValueError("row_grad_norm_mode must be none, power or clip")
    if type(config.get("row_grad_norm_renorm")) is not bool:
        raise ValueError("row_grad_norm_renorm must be bool")
    clip, quantile = config.get("row_grad_norm_clip"), config.get("row_grad_norm_clip_quantile")
    if clip is not None and (not finite(clip) or clip <= 0):
        raise ValueError("row_grad_norm_clip must be finite and positive")
    if quantile is not None and (not finite(quantile) or not 0 < quantile < 1):
        raise ValueError("row_grad_norm_clip_quantile must be in (0, 1)")
    if clip is not None and quantile is not None:
        raise ValueError("row_grad_norm_clip and row_grad_norm_clip_quantile are mutually exclusive")
    if mode == "clip" and clip is None and quantile is None:
        raise ValueError("row_grad_norm clip requires an absolute or quantile threshold")
    if mode != "clip" and (clip is not None or quantile is not None):
        raise ValueError("row_grad_norm thresholds require clip mode")


@torch.no_grad()
def scale_row_gradient(dz, hs, config, valid=None):
    """Scale both H/W VJPs before GEMMs, after reduction/future weights.

    Quantiles and mean renormalization use valid rows of this token block, not
    the whole microbatch. Thus token_chunk_size defines the normalization scope.
    renorm=False preserves absolute clipping; renorm=True preserves mean weight,
    and may increase some norms beyond the absolute threshold. No extra backward.
    """
    g, h = working(dz.detach()), working(hs.detach())
    norms = g.norm(dim=-1) * h.norm(dim=-1)
    valid = torch.ones_like(norms, dtype=torch.bool) if valid is None else valid
    n = norms[valid]
    weights = torch.ones_like(norms)
    if not n.numel():
        return dz, {k: torch.zeros_like(norms) for k in NORM_DIAGNOSTICS}
    if config.row_grad_norm_mode == "power":
        w = (n + config.row_grad_norm_eps).pow(-config.row_grad_norm_power)
    else:
        threshold = config.row_grad_norm_clip
        if threshold is None:
            threshold = torch.quantile(n, config.row_grad_norm_clip_quantile)
        w = (threshold / (n + config.row_grad_norm_eps)).clamp(max=1)
    if config.row_grad_norm_renorm:
        w = w / (w.mean() + 1e-12)
    weights[valid] = w
    # ESS is over detached row weights; concentration is over unscaled head norms.
    ess = w.sum().square() / (w.square().sum() * len(w)).clamp_min(1e-30)
    top = n.topk(max(1, math.ceil(0.1 * len(n)))).values.sum() / n.sum().clamp_min(1e-30)
    info = {k: torch.where(valid, v, 0) for k, v in zip(NORM_DIAGNOSTICS, (ess, top), strict=True)}
    return (g * weights[:, None]).to(dz.dtype), info


def directional_rows(z, teacher, *, objective, config, anchor=None):
    """Return row monitor, analytic VJP and detached diagnostics on equal support.

    The deadzone field is a prescribed surrogate VJP, not the derivative of TV.
    Dense execution uses a detached linear surrogate while retaining true TV as
    its scalar monitor. Symmetric KL has the ordinary differentiable scalar.
    """
    z, teacher = working(z), working(teacher).detach()
    if z.shape != teacher.shape or z.ndim != 2 or not z.shape[-1]:
        raise ValueError("directional objectives require equal nonempty vocabulary supports")
    lp, lq = log_softmax(z), log_softmax(teacher)
    p, q = lp.exp(), lq.exp()
    if objective == "sym_kl":
        rkl, gr = kl_rows(z, teacher)
        fkl = (q * (lq - lp)).sum(-1)
        beta = config.sym_kl_beta
        values, dz = beta * rkl + (1 - beta) * fkl, beta * gr + (1 - beta) * (p - q)
        if config.aligned_anchor_coef > 0:
            if anchor is None or anchor.shape != z.shape:
                raise ValueError("aligned anchor requires matching frozen anchor logits")
            la = log_softmax(working(anchor).detach())
            a = la.exp()
            aligned = (0.5 * (a - q).abs().sum(-1) < config.aligned_anchor_tv_threshold).detach()
            coef = config.aligned_anchor_coef * aligned
            values = values + coef * (a * (la - lp)).sum(-1)
            dz = dz + coef[:, None] * (p - a)
    elif objective == "deadzone_smooth":
        # Opposite near-FP32-limit logits can overflow their subtraction; an
        # inf-inf gap has zero mass in both measures and contributes no field.
        r = torch.nan_to_num(lq - lp, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50, 50)
        t = r.sign() * torch.tanh((r.abs() - config.deadzone_eps).clamp_min(0) / config.deadzone_tau)
        mu = config.deadzone_mix_lambda * p + (1 - config.deadzone_mix_lambda) * q
        dz = -mu * (t - (mu * t).sum(-1, keepdim=True) / mu.sum(-1, keepdim=True))
        tv = (0.5 * (p - q).abs().sum(-1)).detach()
        # Subtract before multiplying: the monitor stays finite even when a
        # nonzero linear surrogate sum would overflow at extreme finite logits.
        values = tv + ((z - z.detach()) * dz.detach()).sum(-1)
    else:
        raise ValueError(f"Unknown directional objective: {objective}")
    return values, dz, {"tv": (0.5 * (p - q).abs().sum(-1)).detach()}


def prepare_directional(hs, ws, ht, wt, hq, wq, *, objective, config):
    from verl.utils.linear import project

    anchor = project(hq, wq) if config.aligned_anchor_coef > 0 and hq is not None and wq is not None else None
    values, dz, info = directional_rows(
        project(hs, ws), project(ht, wt), objective=objective, config=config, anchor=anchor
    )
    dtype = torch.float32 if hs.dtype == torch.float16 else hs.dtype
    return values, dz.to(dtype), values, info["tv"][:, None], None
