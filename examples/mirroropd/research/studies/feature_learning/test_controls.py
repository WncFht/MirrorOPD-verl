# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check packed multi-chunk logit VJPs, including the stop-gradient interventions."""

import pytest
import torch

from verl.trainer.distillation.full_vocab import full_vocab_objective_result
from verl.workers.config.distillation_spec import LABEL_CONTROLS, get_distillation_loss_settings


@pytest.mark.parametrize("mode", LABEL_CONTROLS)
@pytest.mark.parametrize("n", [0, 7])
def test_control(mode, n):
    torch.manual_seed(123)
    h, w, t, v = [torch.randn(*s, dtype=torch.double, requires_grad=True) for s in [(n, 5), (11, 5), (n, 6), (11, 6)]]
    y = torch.randint(11, (n,))
    result = full_vocab_objective_result(
        h, w, t, v, spec=get_distillation_loss_settings(mode), rollout_labels=y, backend="precompute", token_chunk=3
    )
    z = h @ w.T
    lp = z.log_softmax(-1)
    p = lp.exp()
    k = (p * (lp - (t @ v.T).detach().log_softmax(-1))).sum(-1)
    loss = k
    if mode.startswith("rollout_ce"):
        loss = torch.nn.functional.cross_entropy(z, y, reduction="none")
    else:
        drift = z.logsumexp(-1) if mode == "rkl_uncentered" else z.mean(-1)
        loss = k + k.detach() * (drift - drift.detach())
    torch.testing.assert_close(result.loss_sum, loss.sum())
    result.loss_sum.backward()
    assert t.grad is None and v.grad is None
    dh, dw = torch.autograd.grad(loss.sum(), (h, w))
    torch.testing.assert_close(h.grad, dh)
    torch.testing.assert_close(w.grad, dw)
