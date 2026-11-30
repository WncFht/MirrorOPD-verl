# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only full-head teacher statistics, with bounded projection workspace.

No sampling transforms, support truncation, training objectives or gradients.
Each vocabulary tile is projected once. Max-relative softmax moments are merged
with weighted central moments; only row accumulators use FP64 on the GPU.
"""

import torch

from verl.utils.linear import project


def _statistics(tile, actions, rows, vocab, *, device, dtype, vocab_chunk):
    maximum = torch.full((rows,), -torch.inf, device=device, dtype=dtype)
    mass = torch.zeros(rows, device=device, dtype=torch.float64)
    mean = torch.zeros_like(mass)
    m2 = torch.zeros_like(mass)
    chosen = torch.zeros(rows, device=device, dtype=dtype)
    invalid = torch.zeros((), device=device, dtype=torch.bool)
    for start in range(0, vocab, vocab_chunk):
        z = tile(start, min(start + vocab_chunk, vocab)).to(dtype)
        invalid |= (torch.isnan(z) | torch.isposinf(z)).any()
        local_max = z.amax(-1)
        reference = torch.where(torch.isfinite(local_max), local_max, 0)
        relative = z - reference[:, None]
        weights = relative.exp()
        relative = torch.where(torch.isfinite(z), relative, 0)
        local_mass = weights.sum(-1, dtype=torch.float64)
        first = (weights * relative).sum(-1, dtype=torch.float64)
        # Multiply by probability first: squaring a large finite negative logit
        # can overflow FP32 even when its weighted contribution is exactly zero.
        second = ((weights * relative) * relative).sum(-1, dtype=torch.float64)
        local_mean = first / local_mass.clamp_min(torch.finfo(torch.float64).tiny)
        local_m2 = (second - first * local_mean).clamp_min(0)

        new_max = torch.maximum(maximum, local_max)
        safe_max = torch.where(torch.isfinite(new_max), new_max, 0)
        old_scale = (maximum.double() - safe_max.double()).exp()
        new_scale = (local_max.double() - safe_max.double()).exp()
        old_mass, new_mass = mass * old_scale, local_mass * new_scale
        total = old_mass + new_mass
        denominator = total.clamp_min(torch.finfo(torch.float64).tiny)
        # Means use the new maximum as origin. Empty tiles contribute zero mass.
        old_mean = mean + torch.where(mass > 0, maximum.double() - safe_max.double(), 0)
        new_mean = local_mean + torch.where(local_mass > 0, local_max.double() - safe_max.double(), 0)
        delta = new_mean - old_mean
        m2 = m2 * old_scale + local_m2 * new_scale + delta.square() * old_mass * (new_mass / denominator)
        mean = old_mean + delta * (new_mass / denominator)
        mass, maximum = total, new_max
        index = (actions - start).clamp(0, z.shape[-1] - 1)
        value = z.gather(-1, index[:, None]).squeeze(-1)
        chosen = torch.where((actions >= start) & (actions < start + z.shape[-1]), value, chosen)
    if invalid.item() or not (mass > 0).all().item():
        raise ValueError("Teacher logits contain NaN/+inf or an empty probability distribution")
    log_mass = mass.log()
    return {
        "logprob": ((chosen.double() - maximum.double()) - log_mass).to(dtype),
        "entropy": (log_mass - mean).clamp_min(0).to(dtype),
        "varentropy": (m2 / mass).clamp_min(0).to(dtype),
    }


@torch.no_grad()
def teacher_statistics(hidden, weight, actions, *, token_chunk=128, vocab_chunk=8192):
    """Return action logprob, exact entropy and varentropy on every hidden row.

    Output is FP32 (FP64 for FP64 inputs); reduced-precision CUDA projection
    uses the existing FP32-output GEMM. No full-vocabulary trajectory is kept.
    ``weight`` is a materialized, bias-free LM head, not a vocabulary shard.
    ``-inf`` action logprob is valid for a zero-probability token.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1] or len(weight) < 1:
        raise ValueError("Expected compatible hidden rows and a nonempty complete LM head")
    if not hidden.is_floating_point() or not weight.is_floating_point() or hidden.device != weight.device:
        raise ValueError("Hidden/head must be floating point tensors on the same device")
    if actions.shape != (len(hidden),) or actions.dtype != torch.int64 or actions.device != hidden.device:
        raise ValueError("One int64 action on the hidden device is required per row")
    if any(type(x) is not int or x < 1 for x in (token_chunk, vocab_chunk)):
        raise ValueError("Positive integer token/vocabulary chunks required")
    if ((actions < 0) | (actions >= len(weight))).any().item():
        raise ValueError("Action outside teacher vocabulary")
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    result = {name: hidden.new_empty(len(hidden), dtype=dtype) for name in ("logprob", "entropy", "varentropy")}
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, len(hidden), token_chunk):
            h = hidden[start : start + token_chunk]

            def tile(begin, end, h=h):
                return project(h, weight[begin:end].to(h.dtype))

            values = _statistics(
                tile,
                actions[start : start + len(h)],
                len(h),
                len(weight),
                device=hidden.device,
                dtype=dtype,
                vocab_chunk=vocab_chunk,
            )
            for name, value in values.items():
                result[name][start : start + len(h)] = value
    return result
