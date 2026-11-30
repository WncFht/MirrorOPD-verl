# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Masked aligned VJP matches independent FP64 conditional probability oracles."""

import pytest
import torch

from verl.trainer.distillation.conditional import ConditionalSupport, conditional_reverse_kl_result
from verl.trainer.distillation.evaluation import score_rkl_rows
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("size", [1, 3, 127, 128, 129, 4095, 4096, 4097, 8191, 8192, 8193])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mapped", [False, True])
def test_aligned_support_matches_fp64_oracle_at_tile_boundaries(size, dtype, mapped):
    torch.manual_seed(71)
    n, width, dim = 3, ((size + 127) // 128) * 128 + 5, 16
    h = (torch.randn(n, dim, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    w = (torch.randn(width, dim, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    ht = (torch.randn(n, dim, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    wt = (torch.randn(width, dim, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    ids = tuple(range(size - 1, -1, -1)) if mapped else tuple(range(size))
    with torch.no_grad():
        # Huge logits outside the support must not affect a pivot or normalizer.
        w[size:] = 100
        wt[size:] = -100
    rh, rw = h.detach().double().requires_grad_(), w.detach().double().requires_grad_()
    lp = (rh @ rw[list(ids)].T).log_softmax(-1)
    lq = (ht.detach().double() @ wt.detach().double()[list(ids)].T).log_softmax(-1)
    rows = (lp.exp() * (lp - lq)).sum(-1)
    weights = torch.tensor([1, 0, 0.3], device="cuda")
    expected = (rows * weights.double()).sum()
    ref = torch.autograd.grad(expected, (rh, rw))
    support = ConditionalSupport.compile(ids, width=width, device=h.device)
    actual = conditional_reverse_kl_result(h, w, ht, wt, support_ids=support, token_chunk=2, row_weights=weights)
    torch.testing.assert_close(actual.loss_sum.double(), expected, rtol=0.002, atol=2e-6)
    torch.testing.assert_close(actual.token_kl.double(), rows, rtol=0.002, atol=2e-6)
    scale = 1024
    (actual.loss_sum * scale).backward()
    for got, oracle in zip((h.grad, w.grad), ref, strict=True):
        error = (got.double() / scale - oracle).norm()
        assert error <= 0.02 * oracle.norm() + 2e-6
        assert torch.isfinite(got).all()
    assert torch.count_nonzero(w.grad[size:]) == 0
    assert ht.grad is None and wt.grad is None


def test_no_grad_native_evaluation_never_calls_vjp(monkeypatch):
    from verl.trainer.distillation import vjp

    torch.manual_seed(32)
    hs, ht = torch.randn(7, 16, device="cuda"), torch.randn(7, 16, device="cuda")
    ws, wt = torch.randn(131, 16, device="cuda"), torch.randn(139, 16, device="cuda")
    with torch.no_grad():
        expected = full_reverse_kl_result(hs, ws, ht, wt, backend="precompute_fused", token_chunk=3)

    def fail(*args, **kwargs):
        raise AssertionError("Evaluation must not compute hidden/head gradients")

    monkeypatch.setattr(vjp, "add_product", fail)
    actual = score_rkl_rows(hs, ws, ht, wt, token_chunk=3)
    torch.testing.assert_close(actual, expected.token_kl, rtol=2e-5, atol=2e-6)
