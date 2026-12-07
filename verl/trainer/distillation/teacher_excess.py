# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen teacher-only excess costs and exclusive per-response weights."""

import math

import torch

from verl.utils.linear import project


@torch.no_grad()
def excess_cost(logits, actions):
    """Compute [E_q(z)-z_y]+ without log-softmax or normalizer cancellation.

    CUDA FP32 uses tiled reductions and O(rows * vocab_tiles) scratch; CPU/FP64
    is an independent dense reference. A zero-probability observed action has
    infinite cost, which zeros subsequent weights without inf-inf subtraction.
    """
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.shape[1]:
        raise ValueError("Excess cost requires a nonempty floating vocabulary")
    if actions.shape != (len(logits),) or actions.dtype != torch.long or actions.device != logits.device:
        raise ValueError("Excess cost requires aligned int64 actions")
    torch._assert_async(((actions >= 0) & (actions < logits.shape[1])).all(), "Action outside teacher vocabulary")
    if logits.is_cuda and logits.dtype == torch.float32:
        from .teacher_excess_triton import excess_rows

        cost, bad = excess_rows(logits, actions.contiguous())
        torch._assert_async(~bad.any(), "Invalid teacher logits for excess cost")
        return cost
    z = logits.double()
    if (torch.isnan(z) | torch.isposinf(z)).any() or not torch.isfinite(z).any(-1).all():
        raise ValueError("Invalid teacher logits for excess cost")
    relative = z - z.amax(-1, keepdim=True)
    moment = (relative.softmax(-1) * torch.where(torch.isfinite(relative), relative, 0)).sum(-1)
    return (moment - relative.gather(-1, actions[:, None]).squeeze(-1)).clamp_min(0)


@torch.no_grad()
def exclusive_weights(cost, counts, budget):
    """Scan complete responses independently; retain FP32 weights, no floor/renorm."""
    if isinstance(budget, bool) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Teacher excess budget must be finite and positive")
    if cost.ndim != 1 or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != len(cost):
        raise ValueError("Excess costs must cover the declared response boundaries")
    torch._assert_async((~torch.isnan(cost) & (cost >= 0)).all(), "Invalid nonnegative excess cost")
    rows = []
    for c in cost.detach().double().split(counts):
        # Shift, rather than cumsum-cost: an impossible action may have +inf cost.
        prefix = torch.cat((c.new_zeros(min(1, len(c))), c[:-1].cumsum(0)))
        rows.append((-prefix / budget).exp().float())
    return torch.cat(rows) if rows else cost.new_empty(0, dtype=torch.float32)


@torch.no_grad()
def capture_weights(hidden, weight, actions, counts, *, budget, token_chunk):
    """One bounded teacher-head pass per fresh rollout; no student projection."""
    if type(token_chunk) is not int or token_chunk <= 0:
        raise ValueError("Teacher excess token chunk must be positive")
    costs = hidden.new_empty(len(hidden), dtype=torch.float32)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, len(hidden), token_chunk):
            stop = min(start + token_chunk, len(hidden))
            logits = project(hidden[start:stop], weight.to(hidden.dtype))
            costs[start:stop] = excess_cost(logits, actions[start:stop]).float()
    return exclusive_weights(costs, counts, budget)


@torch.no_grad()
def capture_expected_weights(
    student,
    student_head,
    teacher,
    teacher_head,
    actions,
    counts,
    *,
    budget,
    token_chunk,
    excluded_ids=None,
    return_nll=False,
):
    """Freeze R from aligned full-sampling logits, never from sampled-token P.

    Reuse the existing bounded paired Triton reduction. It directly reduces
    (r-q)*u before taking the positive part, preserving cancellation within a
    vocabulary row. The caller verifies untransformed, fresh on-policy sampling.
    """
    from .prefix_statistics import PrefixStatisticsCollector

    if type(token_chunk) is not int or token_chunk <= 0:
        raise ValueError("Expected excess token chunk must be positive")
    if sum(counts) != len(student) or len(teacher) != len(student):
        raise ValueError("Expected excess requires complete aligned responses")
    collector = PrefixStatisticsCollector(actions, excluded_ids)
    with torch.autocast(device_type=student.device.type, enabled=False):
        for start in range(0, len(student), token_chunk):
            stop = min(start + token_chunk, len(student))
            collector.observe(
                project(student[start:stop], student_head.to(student.dtype)),
                project(teacher[start:stop], teacher_head.to(teacher.dtype)),
            )
    values = collector.finish()
    cost = values[:, 6].clamp_min(0)
    result = (exclusive_weights(cost, counts, budget), cost, values[:, 1])
    return (*result, -values[:, 0]) if return_nll else result


def packed_weights(batch, positions):
    """Select persisted weights using original response coordinates, including gaps.

    Full response masks are preserved. This also handles synthetic masked rows
    without changing the original global token-mean denominator.
    """
    from verl.workers.utils.padding import response_target_coordinates

    targets, _ = response_target_coordinates(batch["input_ids"], batch["responses"], positions)
    values = batch["teacher_excess_weights"]
    counts = tuple(len(p) for p in positions)
    selected = []
    for row, response, times in zip(values.unbind(), batch["responses"].unbind(), targets.split(counts), strict=True):
        if row.shape != response.shape or row.requires_grad:
            raise ValueError("Frozen teacher weights must match the complete response")
        selected.append(row.index_select(0, times))
    result = torch.cat(selected) if selected else targets.new_empty(0, dtype=torch.float32)
    torch._assert_async((torch.isfinite(result) & (result >= 0) & (result <= 1)).all(), "Invalid frozen excess weights")
    return result.detach()
