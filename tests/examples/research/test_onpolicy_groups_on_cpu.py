"""Check full-vocab readout against parameter-free autograd ground truth."""

import numpy as np
import torch

from examples.mirroropd.research.studies.rkl_optimizers.qwen_onpolicy_groups import classify, token_readout


def test_paper_sign_and_closed_boundary():
    ell = np.array([0.81, 0.8, 0, -0.8, -0.81])
    assert classify(ell, np.array([0.09, 0.1, 0, 0.2, 0.1])).tolist() == [
        "A_weak",
        "B_strong",
        "B_weak",
        "B_strong",
        "C_strong",
    ]


def test_fused_readout_matches_dual_kl_autograd():
    z = torch.tensor([[1.4, -2.0, 0.3], [-3.0, 2.1, 0.5]], dtype=torch.float64, requires_grad=True)
    lp = z.log_softmax(-1)
    lq = torch.tensor([[-1.2, 1.8, 0.7], [1.0, 0.3, -0.2]], dtype=torch.float64).log_softmax(-1)
    token = torch.tensor([[1], [2]])
    result = token_readout(lp, lq, token)
    reverse = (lp.exp() * (lp - lq)).sum(-1)
    forward = (lq.exp() * (lq - lp)).sum(-1)
    gr = torch.autograd.grad(reverse.sum(), z, retain_graph=True)[0]
    gf = torch.autograd.grad(forward.sum(), z)[0]
    torch.testing.assert_close(result[:, 0], (lq - lp).gather(1, token)[:, 0])
    torch.testing.assert_close(result[:, 3], reverse)
    torch.testing.assert_close(result[:, 4], forward)
    torch.testing.assert_close(result[:, 5], gr.abs().sum(-1))
    torch.testing.assert_close(result[:, 6], gf.abs().sum(-1))
    torch.testing.assert_close(result[:, 7], gr.gather(1, token)[:, 0])
    torch.testing.assert_close(result[:, 8], gf.gather(1, token)[:, 0])
