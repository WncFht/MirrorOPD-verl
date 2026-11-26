# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Population/reference weight rules deliberately excluded from the actor path."""

import math

import torch


@torch.no_grad()
def pearson_projection(log_weights, *, rho):
    """Reference on a COMPLETE equally weighted empirical measure, not microbatches.

    Intrinsically normalized; intentionally not registered as a raw training mode.
    The caller must gather the whole optimizer-step measure before using this.
    """
    if log_weights.ndim != 1 or not len(log_weights) or not torch.isfinite(log_weights).all():
        raise ValueError("Pearson projection requires a finite, nonempty global log-weight vector")
    if not 0 < rho <= 1:
        raise ValueError("Pearson rho must be in (0, 1]")
    u = log_weights.detach().double()
    if rho == 1:
        return torch.ones_like(u)

    def normalized(log_lambda):
        b = u if log_lambda is None else -torch.logaddexp(-u, u.new_tensor(log_lambda))
        return len(u) * b.softmax(0)

    exact = normalized(None)
    if exact.square().mean() <= 1 / rho:
        return exact
    # lambda scales inversely with w; center the bracket in log space.
    low, high = float(-u.max()) - 64, float(-u.min()) + 64
    for _ in range(100):
        mid = (low + high) / 2
        if normalized(mid).square().mean() > 1 / rho:
            low = mid
        else:
            high = mid
    return normalized(high)


@torch.no_grad()
def conditional_prefix_weights(current, behavior, counts, *, divergence, rho, horizon):
    """Predictable mixture reference; divergence requires the full behavior vocab.

    This helper is not connected to the training actor: sampled logprobs alone
    cannot supply the conditional chi-square divergence.
    """
    if not 0 < rho <= 1 or horizon < 2:
        raise ValueError("Require rho in (0, 1] and horizon >= 2")
    if current.shape != behavior.shape or divergence.shape != current.shape or sum(counts) != len(current):
        raise ValueError("Conditional budget requires aligned action scores and full-vocab divergences")
    if any(n > horizon for n in counts):
        raise ValueError("Response exceeds fixed conditional-budget horizon")
    if not torch.isfinite(divergence).all() or (divergence < 0).any():
        raise ValueError("Conditional divergence must be finite and nonnegative")
    delta = current.detach().double() - behavior.detach().double()
    if not torch.isfinite(delta).all():
        raise ValueError("Conditional action log ratios must be finite")
    budget = (1 / rho - 1) / (horizon - 1)
    result, etas = [], []
    for values, ds in zip(delta.split(counts), divergence.detach().double().split(counts), strict=True):
        log_a = values.new_zeros(())
        rows, mixes = [], []
        for value, d in zip(values, ds, strict=True):
            rows.append(log_a)
            if d == 0:
                eta = d.new_ones(())
            elif budget == 0:
                eta = d.new_zeros(())
            else:
                eta = ((math.log(budget) - 2 * log_a - d.log()) / 2).exp().clamp(max=1)
            log_a = log_a + torch.logaddexp(torch.log1p(-eta), eta.log() + value)
            mixes.append(eta)
        result.extend(rows)
        etas.extend(mixes)
    empty = delta.new_empty(0)
    return (torch.stack(result).exp().float() if result else empty), (torch.stack(etas) if etas else empty)
