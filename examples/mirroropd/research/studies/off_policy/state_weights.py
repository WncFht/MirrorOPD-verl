# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached history weights for full-vocabulary OPD research branches.

These are state-weight adaptations, not reproductions of RL surrogate losses.
History weights exclude the current action; sequence weights use the full saved
answer. Exact full-vocabulary local expectations need no sampled-action IS.
Normalization is explicit and global.
"""

import math

import torch

from .replay_weights import stats


def state_logs(delta, method):
    prefix = torch.cat((delta.new_zeros(1), delta.cumsum(0)[:-1]))
    position = torch.arange(len(delta), dtype=torch.float64)
    if method in ("none", "anchor_kl1") or method.startswith(("behavior_kl", "mdpo_")):
        return torch.zeros_like(delta)
    if method == "ctpo_cost":
        return prefix.maximum(-0.025 * position.sqrt())
    if method in ("prefix", "prefix_sn", "prefix_full", "prefix_full_sn", "ess50", "ess80"):
        return prefix
    if method == "minpro_state":
        return torch.cat((delta.new_zeros(1), delta[:-1].cummin(0).values)).clamp(max=math.log(5))
    if method == "gspo_sequence":
        return delta.mean().expand_as(delta)
    if method == "sequence_sn":
        return delta.sum().expand_as(delta)
    if method.startswith("vespo_sequence"):
        total = delta.sum()
        a, c = (2, 3) if method.endswith("2") else (1, 1)
        return (a * total + c * (1 - total.clamp(max=700).exp())).expand_as(delta)
    if method == "geometric_state":
        return prefix / position.clamp_min(1)
    if method.startswith("window"):
        width = int(method.removeprefix("window"))
        previous = (
            torch.cat((delta.new_zeros(width), prefix[:-width])) if len(delta) > width else delta.new_zeros(len(delta))
        )
        return prefix - previous
    if method.startswith("vespo_state"):
        a, c = (2, 3) if method.endswith("2") else (1, 1)
        return a * prefix + c * (1 - prefix.clamp(max=700).exp())
    raise ValueError(f"Unknown state weighting method: {method}")


def make_weights(deltas, method):
    """Normalize once over the full token batch, never per microbatch.

    ESS tempering chooses a shared exponent to control response-wise mean
    weights and fixed-position cross sections with at least 16 responses.
    Correlated tokens are not treated as independent controller samples.
    """
    logs = [state_logs(d, method) for d in deltas]
    gamma = 1.0
    if method in ("ess50", "ess80"):
        target = 0.5 if method == "ess50" else 0.8

        panels = [
            torch.stack([x[h] for x in logs if len(x) > h])
            for h in (32, 128, 512, 1024, 2048, 4096, 6144)
            if sum(len(x) > h for x in logs) >= 16
        ]

        def response_ess(exponent):
            values = [
                stats(torch.stack([(x * exponent).logsumexp(0) - math.log(len(x)) for x in logs]))["ess_fraction"]
            ]
            values.extend(stats(panel * exponent)["ess_fraction"] for panel in panels)
            return min(values)

        low, high = 0.0, 1.0
        if response_ess(1) < target:
            # Verify by a scan: response averaging need not give monotone ESS.
            grid = torch.linspace(0, 1, 101).tolist()
            feasible = [g for g in grid if response_ess(g) >= target]
            low = max(feasible)
            high = min(1.0, low + 0.01)
            for _ in range(24):
                mid = (low + high) / 2
                if response_ess(mid) >= target:
                    low = mid
                else:
                    high = mid
            gamma = low
        logs = [x * gamma for x in logs]
    combined = torch.cat(logs)
    log_mean = combined.logsumexp(0) - math.log(len(combined))
    normalize = method not in ("none", "prefix", "prefix_full", "ctpo_cost", "anchor_kl1") and not method.startswith(
        ("behavior_kl", "mdpo_")
    )
    offset = log_mean if normalize else 0.0
    weights = [(x - offset).exp().float() for x in logs]
    response_logs = torch.stack([x.logsumexp(0) - math.log(len(x)) for x in logs])
    deciles = []
    for decile in range(10):
        slices = [w[len(w) * decile // 10 : len(w) * (decile + 1) // 10] for w in weights]
        values = torch.cat([w for w in slices if len(w)])
        deciles.append(float(values.double().mean()))
    report = dict(
        relative_position_mean_weights=deciles,
        gamma=gamma,
        raw=stats(combined),
        applied=stats(torch.cat([w.double().log() for w in weights])),
        response_mean=stats(response_logs),
        normalization_log_scale=float(offset),
        mean_weight=float(torch.cat(weights).double().mean()),
        underflow_fraction=float((torch.cat(weights) == 0).double().mean()),
    )
    return weights, report
