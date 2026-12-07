# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Global rollout calibration of cumulative teacher NLL against an R budget."""

import math

import torch


def _rows(costs):
    rows = [row.detach().to(device="cpu", dtype=torch.float64) for row in costs]
    if not rows or any(row.ndim != 1 or not torch.isfinite(row).all() or (row < 0).any() for row in rows):
        raise ValueError("Matching requires finite nonnegative one-dimensional response costs")
    if not sum(map(len, rows)):
        raise ValueError("Cannot calibrate an empty rollout")
    return rows


def match_surprisal(costs, target, *, soft, max_relative_residual=0.01):
    """Fit one shared B across all real rows, independently of DP/microbatch layout.

    Hard selection excludes the first strict crossing, including its successors.
    Soft weights use exclusive cumulative costs. Endpoints B=0/+inf are explicit
    limits; unattainable targets fail rather than silently changing the target.
    Ties in hard cumulative costs cannot be broken by arbitrary token filling.
    """
    rows = _rows(costs)
    if isinstance(target, bool) or not math.isfinite(target) or not 0 <= target <= sum(map(len, rows)):
        raise ValueError("Matching target must lie within the generated token count")
    if not math.isfinite(max_relative_residual) or not 0 <= max_relative_residual <= 1:
        raise ValueError("Invalid matching residual tolerance")
    cumulative = [row.cumsum(0) for row in rows]
    if soft:
        prefixes = [torch.cat((row.new_zeros(min(1, len(row))), row[:-1].cumsum(0))) for row in rows]
        flat = torch.cat(prefixes)
        minimum = int((flat == 0).sum())
        maximum = len(flat)
        if target < minimum - 1e-8:
            raise ValueError(f"Soft NLL cannot match mass {target}: minimum exclusive mass is {minimum}")
        if target >= maximum:
            budget, weights = math.inf, [torch.ones_like(row) for row in rows]
        elif target <= minimum:
            budget, weights = 0.0, [(row == 0).double() for row in prefixes]
        else:
            low, high = 0.0, max(float(flat.max()), 1.0)
            while float((-flat / high).exp().sum()) < target:
                high *= 2
            for _ in range(64):
                mid = (low + high) / 2
                if float((-flat / mid).exp().sum()) < target:
                    low = mid
                else:
                    high = mid
            budget = high
            weights = [(-row / budget).exp() for row in prefixes]
        values = [row.float() for row in weights]
        achieved = sum(float(row.double().sum()) for row in values)
    else:
        if int(target) != target:
            raise ValueError("Hard matching requires an integer token target")
        # All threshold events across the entire rollout. Equal cumulative costs
        # form indivisible groups; sorting is O(total tokens log(total tokens)).
        events, multiplicity = torch.cat(cumulative).unique(sorted=True, return_counts=True)
        totals = multiplicity.cumsum(0)
        budgets = torch.cat((events.new_zeros(1), events))
        totals = torch.cat(((torch.cat(cumulative) <= 0).sum().reshape(1), totals))
        index = int((totals - target).abs().argmin())
        budget = float(budgets[index])
        values = [torch.searchsorted(row, row.new_tensor(budget), right=True) for row in cumulative]
        achieved = sum(int(row) for row in values)
    residual = achieved - target
    if abs(residual) > max_relative_residual * max(target, 1) + 1e-6:
        raise ValueError(f"NLL matching target unreachable: target={target}, achieved={achieved}, B={budget}")
    return values, dict(
        signal="S=sum(-log q(actual_token))",
        budget=budget if math.isfinite(budget) else None,
        budget_limit="infinity" if math.isinf(budget) else ("zero" if budget == 0 else None),
        target=target,
        achieved=achieved,
        residual=residual,
        relative_residual=abs(residual) / max(target, 1),
        matching_quantity="raw_exclusive_weight_mass" if soft else "retained_tokens",
    )
