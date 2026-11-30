# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prefix budget state shared by full-trajectory replay and future chunk rollout."""

import math
from dataclasses import dataclass

import torch

from .prefix_statistics import FIELDS

BUDGET_CONTRACT = "positive_expected_fp64_v1"


@dataclass(frozen=True)
class PrefixBudgetChunk:
    retain: torch.Tensor
    expected_cumulative: torch.Tensor
    positive_cumulative: torch.Tensor
    weighted_cumulative: torch.Tensor
    noise_cumulative: torch.Tensor


class PrefixBudgetState:
    """One trajectory, one frozen measure, contiguous chunks, crossing token excluded.

    ``measure`` binds trajectory ID, actor/teacher versions and sampling contract.
    The state is GPU-resident; input validation synchronizes once per chunk.
    Inspection of ``stopped`` belongs at the caller's generation checkpoint. Scored/discarded
    tokens remain in diagnostic curves; ``retained_cost`` only counts accepted
    positions and never exceeds the budget. This object does not own KV caches,
    requests, GPU leases or optimizer state.
    """

    def __init__(self, *, measure: str, budget: float, device):
        if not measure or not math.isfinite(budget) or budget < 0:
            raise ValueError("Prefix budget requires a measure identity and a finite nonnegative budget")
        self.measure, self.budget, self.offset = measure, float(budget), 0
        self.totals = torch.zeros(4, device=device, dtype=torch.float64)
        self.retained_cost = torch.zeros((), device=device, dtype=torch.float64)
        self.retained_tokens = torch.zeros((), device=device, dtype=torch.int64)
        self.stopped = torch.zeros((), device=device, dtype=torch.bool)

    @torch.no_grad()
    def advance(self, statistics, *, offset: int, measure: str):
        """Consume a contiguous [tokens, FIELDS] chunk and return first-crossing mask.

        Caller validates numerical health before using the decision. Offsets count
        scored response actions, not prompt tokens. Empty chunks are valid; replay,
        gaps and measure changes fail before mutating state. No generated token is
        reinterpreted as EOS. Do not change model weights within this state.
        """
        if measure != self.measure or offset != self.offset:
            raise ValueError("Prefix chunk measure/offset mismatch (duplicate, gap or model-version change)")
        if statistics.ndim != 2 or statistics.shape[1] != len(FIELDS) or statistics.device != self.totals.device:
            raise ValueError("Prefix chunk requires paired statistics on the state device")
        if not torch.isfinite(statistics).all().item():
            raise ValueError("Prefix stopping requires finite, validated paired statistics")
        s = statistics.detach().double()
        u = (-s[:, 0] - s[:, 2]).clamp_min(0)
        a, delta = s[:, 4], s[:, 6]
        rho = delta.clamp_min(0)
        weight = torch.where(a > 0, rho / a.clamp_min(torch.finfo(torch.float64).tiny), 0)
        increments = torch.stack((rho, u, torch.where(weight > 0, weight * u, 0), u - a), dim=-1)
        curves = increments.cumsum(0) + self.totals
        crossed = curves[:, 0] > self.budget
        # Once crossed, no recovery is possible, including across chunk boundaries.
        retain = ~(self.stopped | crossed.to(torch.int64).cumsum(0).bool())
        self.retained_cost += rho[retain].sum()
        self.retained_tokens += retain.sum()
        self.stopped |= crossed.any()
        if len(s):
            self.totals = curves[-1].clone()
        self.offset += len(s)
        return PrefixBudgetChunk(retain, *(curves[:, i] for i in range(4)))
