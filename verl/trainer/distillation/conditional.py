# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact common-support reverse KL with aligned projection and VJP matrices."""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F

from verl.trainer.distillation.results import FullKLResult
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result, validate_reverse_kl_inputs
from verl.trainer.distillation.vjp import precompute_rows
from verl.utils.linear import project


@dataclass(frozen=True)
class ConditionalSupport:
    """Validated same-ID support; compile once outside the microbatch loop."""

    index: torch.Tensor
    width: int
    prefix: bool

    @classmethod
    def compile(cls, ids, *, width, device):
        ids = tuple(ids)
        if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < width for i in ids):
            raise ValueError("Conditional KL requires distinct supported integer token IDs")
        return cls(torch.tensor(ids, device=device, dtype=torch.long), width, ids == tuple(range(len(ids))))


def conditional_reverse_kl_result(hs, ws, ht, wt, *, support_ids, token_chunk=128, row_weights=None):
    """Condition both raw heads on the same explicit token IDs, preserving head layout.

    Selected coordinates are padded to a multiple of 128 for CUDA GEMMs. Padding
    has zero probability and gradient; it never enters either normalizer. Teacher
    hidden/head are frozen. Native KL and differently mapped model vocabularies
    should continue to use their existing entry points.
    """
    backend = "precompute_fused" if hs.is_cuda else "dense"
    validate_reverse_kl_inputs(
        hs, ws, ht, wt, backend=backend, token_chunk=token_chunk, vocab_chunk=8192, termination_token_ids=()
    )
    support = (
        support_ids
        if isinstance(support_ids, ConditionalSupport)
        else ConditionalSupport.compile(support_ids, width=len(ws), device=ws.device)
    )
    if support.width != len(ws) or support.index.device != ws.device:
        raise ValueError("Compiled support must match the student head width and device")
    if row_weights is not None:
        if row_weights.shape != (len(hs),):
            raise ValueError("Conditional KL row_weights must have one entry per token")
        row_weights = row_weights.detach()
    ht = ht.detach()
    index = support.index
    size = len(index)
    aligned = size + (-size) % 128
    if hs.is_cuda and len(hs) and support.prefix and aligned <= min(len(ws), len(wt)):
        # A contiguous legal prefix can reuse aligned raw-head views. The tail
        # coordinates are masked, so their raw values never enter the support.
        student, teacher = ws[:aligned], wt.detach()[:aligned]
    else:
        student = ws.index_select(0, index)
        teacher = wt.detach().index_select(0, index.to(wt.device))
        if hs.is_cuda and len(hs) and aligned > size:
            student, teacher = F.pad(student, (0, 0, 0, aligned - size)), F.pad(teacher, (0, 0, 0, aligned - size))
    if not hs.is_cuda or not len(hs):
        return full_reverse_kl_result(
            hs, student, ht, teacher, backend=backend, token_chunk=token_chunk, row_weights=row_weights
        )
    total, raw, rows, _, _, _ = precompute_rows(
        hs,
        student,
        ht.detach(),
        teacher,
        token_chunk,
        partial(prepare_conditional, support_size=size),
        row_weights=row_weights,
    )
    return FullKLResult(total, raw, rows)


def prepare_conditional(hs, ws, ht, wt, hq, wq, *, support_size):
    from verl.trainer.distillation.full_vocab_triton import difference, weighted_rows
    from verl.trainer.distillation.profiling import full_kl_range

    with full_kl_range("student_projection"):
        zp = project(hs, ws)
    with full_kl_range("teacher_projection"):
        zt = project(ht, wt)
    with full_kl_range("fused_kl_and_grad_logits"):
        # Pick a retained pivot before masking: inf-inf must never enter residuals.
        # At most 127 padding entries leave every 4096-wide partial tile nonempty.
        pivot = zp[:, :support_size].argmax(-1)
        residual = difference(zp, zt, pivot)
        zp[:, support_size:] = -torch.inf
        values, dz, _ = weighted_rows(zp, residual, torch.float32 if hs.dtype == torch.float16 else hs.dtype)
    return values, dz, values, hs.new_empty((len(hs), 0)), None
