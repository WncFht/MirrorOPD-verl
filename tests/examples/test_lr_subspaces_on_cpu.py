# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Small matrix controls for the OPD feature diagnostics."""

import pytest
import torch

from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_tangent import readout_metrics
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_weight_subspaces import basis, project


def test_full_update_spectrum_distinguishes_early_from_orthogonal_subspaces():
    first = torch.diag(torch.tensor([3.0, 2.0, 0.0, 0.0], dtype=torch.float64))
    later = first.flip((0, 1))
    early = basis(first, 2)
    same = project(first, early, rank=2)
    assert same["early_joint_vs_optimal"] == pytest.approx(1.0)
    assert same["left_mpa_vs_u32"] == pytest.approx(0.0)
    other = project(later, early, rank=2)
    assert other["early_joint_vs_optimal"] == pytest.approx(0.0)
    assert other["left_mpa_vs_u32"] == pytest.approx(90.0)
    assert other["right_mpa_vs_u32"] == pytest.approx(90.0)


def test_readout_swap_is_exact_for_one_changed_factor():
    rng = torch.Generator().manual_seed(1234)
    h, w = torch.randn((2, 3, 4), generator=rng), torch.randn((17, 4), generator=rng)
    for change_hidden in (True, False):
        h1 = h + 0.05 if change_hidden else h
        w1 = w if change_hidden else w * 1.2
        teacher = (h1 @ w1.T).log_softmax(-1)
        stats = readout_metrics(h, h1, h1 - h, w, w1, teacher)
        zero = torch.zeros(2)
        torch.testing.assert_close(stats["kl_to_linear"], zero, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(stats["hidden_gain"] + stats["head_gain"], stats["teacher_fkl_gain"])
        torch.testing.assert_close(stats["head_gain" if change_hidden else "hidden_gain"], zero)
        assert torch.all(stats["teacher_fkl_gain"] > 0)
