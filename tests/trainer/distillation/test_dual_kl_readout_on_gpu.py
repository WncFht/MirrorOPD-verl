# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Production-sized value-only CUDA KL readouts match independent double formulas."""

import pytest
import torch

from verl.trainer.distillation.evaluation import score_distribution_rows
from verl.utils.linear import project

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("near_copy", [False, True])
def test_native_dual_readout_matches_double_oracle(near_copy):
    torch.manual_seed(42)
    h = (torch.randn(7, 16, device="cuda") * 0.1).bfloat16()
    p = (torch.randn(151936, 16, device="cuda") * 0.1).bfloat16()
    q = p.clone() if near_copy else torch.randn_like(p) * 0.1
    if near_copy:
        q[0] += 0.01
    lp, lq = project(h, p).double().log_softmax(-1), project(h, q).double().log_softmax(-1)
    result = score_distribution_rows(h, p, h, q, token_chunk=3)
    for key, expected in [("rkl", (lp.exp() * (lp - lq)).sum(-1)), ("fkl", (lq.exp() * (lq - lp)).sum(-1))]:
        torch.testing.assert_close(result[key].double(), expected, atol=3e-10, rtol=2e-3)
        assert not result[key].requires_grad
