# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached prefix measures; independent of models, kernels and distributed layout."""

import math

import torch

from verl.utils.metric.observations import Observation
from verl.workers.config.distillation_spec import validate_prefix_weighting


@torch.no_grad()
def normalize_prefix_gradients(parameters, totals, *, group):
    """Self-normalize an accumulated pure token-mean objective before clipping.

    totals contains detached [weight mass, valid row count, weighted loss sum]
    over all local micro-batches. One DP reduction gives the optimizer-batch
    denominator; dividing gradients by its mean is exactly the detached ratio
    estimator, without an extra model pass. No epsilon or implicit clipping.
    """
    torch.distributed.all_reduce(totals, group=group)
    mass, count, _ = totals.tolist()
    if not math.isfinite(mass) or mass <= 0 or count <= 0:
        raise ValueError("Prefix normalization requires finite positive global weight mass and token count")
    factor = count / mass
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(factor)
    return factor


@torch.no_grad()
def prefix_weights(
    current,
    behavior,
    counts,
    *,
    mode,
    alpha=0.5,
    gamma_shape=2.0,
    gamma_rate=3.0,
    rational_lambda=1.0,
    collect_metrics=True,
):
    """Exclusive per-response P/B scan, with no clipping or normalization.

    Inputs describe every generated action, including EOS, in response order.
    FP64 scans avoid accumulation error; only the applied row weights use FP32.
    """
    validate_prefix_weighting(
        mode, alpha=alpha, gamma_shape=gamma_shape, gamma_rate=gamma_rate, rational_lambda=rational_lambda
    )
    if mode == "none":
        raise ValueError("Unweighted loss does not require a prefix scan")
    if current.ndim != 1 or current.shape != behavior.shape or sum(counts) != len(current):
        raise ValueError("Prefix probabilities must cover the same complete response actions")
    delta = current.detach().double() - behavior.detach().double()
    torch._assert_async(torch.isfinite(delta).all(), "Nonfinite prefix action log probability")
    prefixes, totals = [], []
    for values in delta.split(counts):
        cumulative = values.cumsum(0)
        prefixes.append(torch.cat((values.new_zeros(min(1, len(values))), cumulative[:-1])))
        totals.append(values.sum())
    logs = torch.cat(prefixes) if prefixes else delta
    observations = prefix_observations(delta, logs, prefixes, totals) if collect_metrics else {}
    if mode != "exact":
        applied_prefixes, applied_totals = [], []
        for p, total, count in zip(prefixes, totals, counts, strict=True):
            if mode == "geometric_prefix":
                applied = p / torch.arange(len(p), device=p.device).clamp_min(1)
                terminal = total / max(count, 1)
            elif mode == "geometric_sequence":
                terminal = total / max(count, 1)
                applied = terminal.expand_as(p)
            elif mode == "power_prefix":
                applied, terminal = alpha * p, alpha * total
            elif mode == "vespo_prefix":
                applied = gamma_log_kernel(p, gamma_shape, gamma_rate)
                terminal = gamma_log_kernel(total, gamma_shape, gamma_rate)
            elif mode == "rational_prefix":
                applied = rational_log_kernel(p, rational_lambda)
                terminal = rational_log_kernel(total, rational_lambda)
            else:
                terminal = gamma_log_kernel(total, gamma_shape, gamma_rate)
                applied = terminal.expand_as(p)
            applied_prefixes.append(applied)
            applied_totals.append(terminal)
        applied_logs = torch.cat(applied_prefixes) if applied_prefixes else logs
        raw_base = "distillation/prefix/raw/"
        observations = {
            name.replace("distillation/prefix/", raw_base, 1): value for name, value in observations.items()
        }
        if collect_metrics:
            observations.update(prefix_observations(delta, applied_logs, applied_prefixes, applied_totals))
        logs = applied_logs
    weights = logs.exp().float()
    torch._assert_async(torch.isfinite(weights).all(), "Prefix weights overflow; no implicit clipping")
    return weights, observations


@torch.no_grad()
def prefix_loss_observations(costs, reduction):
    """Compare half-response loss mass, with the actual local reduction.

    Prefix training requires complete contiguous responses. Token midpoints at
    50% belong to the late half. Retain signed objective rows, including any
    numerical negatives; zero/nonpositive ratio denominators remain undefined.
    The common global loss scale cancels in all four ratios. These measure
    scalar objective mass, not gradient norms or causal training importance.
    """
    costs = costs.detach().double()
    base_weights = reduction.row_weights(costs.dtype, include_state=False)
    if base_weights is not None:
        costs = costs * base_weights
    applied = costs * reduction.state_weights.double()
    lengths = torch.tensor(reduction.counts, device=costs.device)[reduction.segments]
    late = 2 * reduction.times + 1 >= lengths
    base = "distillation/prefix/loss_position/"
    return {
        base + "early_attenuation": Observation.ratio(applied[~late].sum(), costs[~late].sum()),
        base + "late_attenuation": Observation.ratio(applied[late].sum(), costs[late].sum()),
        base + "unweighted_late_fraction": Observation.ratio(costs[late].sum(), costs.sum()),
        base + "weighted_late_fraction": Observation.ratio(applied[late].sum(), applied.sum()),
    }


def rational_log_kernel(log_ratio, strength):
    """Calibrated relative-density kernel, stable for arbitrarily large log-ratios."""
    if strength == 0:
        return log_ratio
    # Equivalent to log1p(lambda)+u-softplus(log(lambda)+u), without
    # cancellation for huge positive u. No ratio exponentiation is needed.
    return math.log1p(strength) - torch.logaddexp(-log_ratio, log_ratio.new_tensor(math.log(strength)))


def gamma_log_kernel(log_ratio, shape, rate):
    """Raw shifted Gamma kernel; overflow of the negative tail means zero weight."""
    return shape * log_ratio + rate - (log_ratio + math.log(rate)).exp()


def prefix_observations(delta, logs, prefixes, totals):
    """Merge sufficient statistics across DP/microbatches before computing ESS.

    Fixed horizons use one prefix per response. Completed responses retain their
    terminal density ratio (absorbing continuation). Pooled token ESS is explicitly
    named: correlated token rows are not interpreted as independent samples.
    """
    base = "distillation/prefix/"
    result = {
        base + "token_ratio_ess_fraction": Observation.ess(delta),
        base + "action_log_ratio_abs_max": Observation.maximum(delta.abs()),
        base + "pooled_row_ess_fraction": Observation.ess(logs),
        base + "weight_mean": Observation.log_moment(logs, "log_mean"),
        base + "weight_second_moment": Observation.log_moment(2 * logs, "log_mean"),
        base + "log_weight_min": Observation.minimum(logs),
        base + "log_weight_max": Observation.maximum(logs),
        base + "underflow_fraction": Observation.mean((logs.exp().float() == 0).double()),
    }
    for horizon in (0, 128, 512, 1024, 2048, 4096, 6144, 7168):
        values = (
            torch.stack([p[horizon] if horizon < len(p) else total for p, total in zip(prefixes, totals, strict=True)])
            if prefixes
            else logs.new_empty(0)
        )
        stem = base + f"h{horizon}/"
        result[stem + "ess_fraction"] = Observation.ess(values)
        result[stem + "weight_mean"] = Observation.log_moment(values, "log_mean")
        result[stem + "responses"] = Observation.total(len(values))
        result[stem + "alive_responses"] = Observation.total(sum(len(p) > horizon for p in prefixes))
    return result
