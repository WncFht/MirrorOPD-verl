# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent conditional-KL oracle, invalid support and empty-token checks."""

import pytest
import torch

from verl.trainer.distillation.conditional import ConditionalSupport, conditional_reverse_kl_result


def test_gapped_reordered_support_matches_dense_oracle_and_freezes_reference():
    torch.manual_seed(21)
    h = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(9, 4, dtype=torch.float64, requires_grad=True)
    ht = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    wt = torch.randn(9, 3, dtype=torch.float64, requires_grad=True)
    ids = (7, 0, 3)
    weights = torch.tensor([1, 0, 2, 0.5, 3], dtype=torch.float64)
    lp = (h @ w[list(ids)].T).log_softmax(-1)
    lq = (ht.detach() @ wt.detach()[list(ids)].T).log_softmax(-1)
    rows = (lp.exp() * (lp - lq)).sum(-1)
    expected = (rows * weights).sum()
    grads = torch.autograd.grad(expected, (h, w), retain_graph=True)
    actual = conditional_reverse_kl_result(h, w, ht, wt, support_ids=ids, token_chunk=2, row_weights=weights)
    torch.testing.assert_close(actual.loss_sum, expected)
    torch.testing.assert_close(actual.token_kl, rows)
    actual.loss_sum.backward()
    torch.testing.assert_close(h.grad, grads[0])
    torch.testing.assert_close(w.grad, grads[1])
    assert ht.grad is None and wt.grad is None
    assert torch.count_nonzero(w.grad[[1, 2, 4, 5, 6, 8]]) == 0


@pytest.mark.parametrize("ids", [(), (0, 0), (-1,), (4,), (True,), (1.0,)])
def test_invalid_support_is_rejected(ids):
    h, w = torch.randn(2, 3), torch.randn(4, 3)
    with pytest.raises(ValueError, match="distinct supported"):
        conditional_reverse_kl_result(h, w, h, w, support_ids=ids)


def test_compiled_support_reuse_and_width_mismatch():
    h = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
    support = ConditionalSupport.compile((4, 1), width=5, device=h.device)
    direct = conditional_reverse_kl_result(h, w, h, w, support_ids=(4, 1))
    compiled = conditional_reverse_kl_result(h, w, h, w, support_ids=support)
    torch.testing.assert_close(compiled.loss_sum, direct.loss_sum)
    torch.testing.assert_close(compiled.token_kl, direct.token_kl)
    bad = ConditionalSupport.compile((1,), width=4, device=h.device)
    with pytest.raises(ValueError, match="width and device"):
        conditional_reverse_kl_result(h, w, h, w, support_ids=bad)
    with pytest.raises(ValueError, match="one entry per token"):
        conditional_reverse_kl_result(h, w, h, w, support_ids=support, row_weights=torch.ones(3, 1))


def test_empty_tokens_preserve_zero_gradient_contract():
    h = torch.empty(0, 3, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    result = conditional_reverse_kl_result(h, w, h, w, support_ids=(3, 0))
    result.loss_sum.backward()
    assert result.loss_sum == 0 and result.token_kl.numel() == 0
    assert h.grad.shape == h.shape and torch.count_nonzero(w.grad) == 0
