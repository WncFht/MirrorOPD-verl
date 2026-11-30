# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Full derivative of a fixed-history, prefix-weighted local KL sum.

Alongside local W_<t grad KL_t, differentiating the prefix ratio adds
score_j * sum_{t>j} W_<t KL_t. The batch normalization factor is detached.
The bounded-workspace VJP uses the same production projection and KL kernels.
"""

import torch


def suffix_cost(values):
    """Exclusive future sum, retaining small tails beside large local costs."""
    sums = values.flip(0).cumsum(0).flip(0)
    return torch.cat((sums[1:], values.new_zeros(1)))


def full_prefix_result(
    hidden, weight, teacher_hidden, teacher_weight, *, row_weights, actions, illegal, score_weights=None, chunk=128
):
    from verl.trainer.distillation.vjp import add_product, precompute

    def program(hs, ws, ht, wt, hq, wq):
        from verl.trainer.distillation.full_vocab_triton import fused_rows
        from verl.trainer.distillation.trajectory import action_score
        from verl.utils.linear import project

        dh, dw = torch.zeros_like(hs, dtype=torch.float32), torch.zeros_like(ws, dtype=torch.float32)
        costs = hs.new_empty(len(hs), dtype=torch.float32)
        total = costs.new_zeros(())
        carry = costs.new_zeros(())
        for stop in range(len(hs), 0, -chunk):
            start = max(0, stop - chunk)
            z = project(hs[start:stop], ws)
            target = project(ht[start:stop], wt)
            kl, dz = fused_rows(z, target, torch.float32)
            local = row_weights[start:stop]
            weighted = kl * local
            score_cost = weighted if score_weights is None else kl * score_weights[start:stop]
            future = suffix_cost(score_cost) + carry
            carry = carry + score_cost.sum()
            score_logits = z.index_fill(-1, illegal, -torch.inf)
            _, score = action_score(score_logits, actions[start:stop], None)
            dz = (dz * local[:, None] + future[:, None] * score).to(hs.dtype)
            add_product(dh[start:stop], dz, ws)
            add_product(dw, dz.T, hs[start:stop])
            costs[start:stop] = kl
            total += weighted.sum()
        return (total, costs), dh, dw

    return precompute(hidden, weight, teacher_hidden, teacher_weight, program=program)
