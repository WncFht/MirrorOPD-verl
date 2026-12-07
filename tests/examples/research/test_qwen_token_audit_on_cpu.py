"""Candidate and gradient diagnostics must match independent full-vocabulary autograd."""

import numpy as np
import torch

from examples.mirroropd.research.studies.rkl_optimizers.qwen_token_audit import distribution_audit


def test_exact_gradient_and_candidate_alignment():
    torch.manual_seed(17)
    p = torch.randn(7, 11, dtype=torch.float64, requires_grad=True)
    q = torch.randn(7, 13, dtype=torch.float64)
    q[:, 11:] = -10
    values = distribution_audit(p, q, topk=2)
    lp, lq = p.log_softmax(-1), q.log_softmax(-1)
    loss = (lp.exp() * (lp - lq[:, :11])).sum(-1)
    gradient = torch.autograd.grad(loss.sum(), p)[0]
    assert torch.allclose(values["rkl"], loss)
    assert torch.allclose(values["reverse_gradient_l1"], gradient.abs().sum(-1))
    assert torch.allclose(values["candidate_gradient"], gradient.gather(1, values["candidate_ids"]))
    assert values["gradient_sum"].abs().max() < 1e-12
    assert torch.allclose(values["positive_kl"] + values["negative_kl"], loss)


def test_reverse_kl_can_have_high_loss_and_tiny_gradient():
    p = torch.tensor([[30.0, 0.0]], dtype=torch.float64)
    q = torch.tensor([[0.0, 15.0]], dtype=torch.float64)
    values = distribution_audit(p, q, topk=1)
    assert values["rkl"].item() > 14
    assert values["reverse_gradient_l1"].item() < 1e-9
    assert values["forward_gradient_l1"].item() > 1.99
    assert np.isfinite(values["candidate_teacher_lp"].numpy()).all()


def test_transition_groups_preserve_fixed_positions_and_total_residual():
    import pandas as pd

    from examples.mirroropd.research.studies.rkl_optimizers.qwen_token_report import transition_summary

    before = pd.DataFrame(
        dict(
            id=["a"] * 4,
            position=[1, 2, 3, 4],
            student_top_id=[0, 1, 1, 0],
            teacher_top_id=[0] * 4,
            rkl=[0.1, 2, 3, 0.4],
        )
    )
    after = pd.DataFrame(
        dict(
            id=["a"] * 4,
            position=[1, 2, 3, 4],
            student_top_id=[0, 0, 1, 1],
            teacher_top_id=[0] * 4,
            rkl=[0.01, 0.2, 3, 2],
            bank=["initial"] * 4,
            method=["R512"] * 4,
        )
    )
    rows = pd.DataFrame(transition_summary(before, after)).set_index("group")
    assert rows["n"].sum() == 4
    assert np.isclose(rows.kl_share.sum(), 1)
    assert np.isclose((rows.fraction * rows.after).sum(), after.rkl.mean())
    assert rows.loc["persistent disagreement", "before"] == 3
    assert rows.loc["new disagreement", "before"] == 0.4
