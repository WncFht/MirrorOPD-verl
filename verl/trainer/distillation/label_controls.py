# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed hard-label CE and explicit non-conservative RKL gradient controls."""

from functools import partial

import torch

from verl.trainer.distillation.results import FullVocabObjectiveResult
from verl.trainer.distillation.vjp import precompute_rows
from verl.utils.linear import project


def _rows(hs, ws, ht, wt, labels, unused, *, objective):
    z = project(hs, ws)
    lp = z.log_softmax(-1)
    p = lp.exp()
    ratio = lp - project(ht, wt).log_softmax(-1)
    kl = (p * ratio).sum(-1)
    if objective in ("rollout_ce", "rollout_ce_centered"):
        loss = -lp.gather(1, labels[:, None]).squeeze(1)
        dz = p.scatter_add(1, labels[:, None], -torch.ones_like(loss[:, None]))
        if objective == "rollout_ce_centered":
            dz = dz - dz.mean(-1, keepdim=True)
    else:
        # Forward reports RKL. Backward adds stopgrad(K) times p or uniform
        # to its true VJP. Neither surrogate is a probability divergence.
        loss = kl
        if objective == "rkl_uncentered":
            dz = p * ratio
        elif objective == "rkl_gauge":
            dz = p * (ratio - kl[:, None]) + kl[:, None] / p.size(1)
        else:
            raise ValueError(f"Unknown label control: {objective}")
    return loss, dz.to(hs.dtype), loss, kl[:, None], None


def label_result(hs, ws, ht, wt, objective, labels, chunk, weights):
    if len(ws) != len(wt) or len(hs) != len(ht) or chunk <= 0:
        raise ValueError("Label controls require matching supports, aligned rows and positive chunk size")
    if objective in ("rollout_ce", "rollout_ce_centered") and (labels is None or labels.shape != (len(hs),)):
        raise ValueError("CE needs one shifted rollout action per retained prediction")
    total, values, costs, info, _, _ = precompute_rows(
        hs,
        ws,
        ht.detach(),
        wt.detach(),
        chunk,
        partial(_rows, objective=objective),
        hq=labels,
        diagnostic_count=1,
        row_weights=weights,
    )
    return FullVocabObjectiveResult(total, values, {"teacher_rkl": info[:, 0]}, costs, costs.sum())
