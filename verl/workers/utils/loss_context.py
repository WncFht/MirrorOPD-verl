# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable per-call normalization, separate from static policy configuration."""

from dataclasses import asdict, dataclass

from verl.utils import tensordict_utils as tu


@dataclass(frozen=True)
class LossContext:
    dp_size: int = 1
    batch_num_tokens: int | None = None
    global_batch_size: int | None = None
    loss_scale_factor: float | None = None

    @classmethod
    def from_batch(cls, data, config):
        """Keep explicit global denominators; never infer them from a filtered mask."""
        return cls(
            dp_size=tu.get(data, "dp_size"),
            batch_num_tokens=tu.get(data, "batch_num_tokens", default=None),
            global_batch_size=tu.get(data, "global_batch_size", default=None),
            loss_scale_factor=getattr(config, "loss_scale_factor", None),
        )

    def aggregate(self, values, mask, mode):
        from verl.trainer.ppo.core_algos import agg_loss

        return agg_loss(values, mask, mode, **asdict(self))

    def normalize_token_sum(self, total):
        if self.batch_num_tokens is None or self.batch_num_tokens <= 0:
            raise ValueError("full KL requires positive globally valid token count")
        return total * self.dp_size / self.batch_num_tokens

    def full_vocab_scale(self, mode, *, num_sequences=None):
        """Scale an already row-weighted numerator with optimizer-batch counts."""
        from verl.trainer.distillation.reduction import reduction_scale

        return reduction_scale(
            mode,
            dp_size=self.dp_size,
            num_tokens=self.batch_num_tokens,
            num_sequences=num_sequences,
            fixed_scale=self.loss_scale_factor,
        )


class PrefixNormalization:
    """One optimizer batch's detached ratio denominator, finalized before clipping."""

    def __init__(self, device):
        import torch

        self.totals = torch.zeros(3, device=device, dtype=torch.float64)
        self.finalized = False

    def accumulate(self, mass, count, numerator):
        import torch

        if self.finalized:
            raise RuntimeError("Prefix normalization has already been finalized")
        self.totals.add_(torch.stack((mass, mass.new_tensor(count), numerator.detach().double())))

    def finalize(self, parameters, *, group):
        from verl.trainer.distillation.prefix_weighting import normalize_prefix_gradients

        if self.finalized:
            raise RuntimeError("Prefix normalization cannot finalize twice")
        self.finalized = True
        return normalize_prefix_gradients(parameters, self.totals, group=group)
