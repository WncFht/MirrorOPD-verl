# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Population identities for reference rules, independent of actor integration."""

import itertools

import pytest
import torch


def test_pearson_global_reference_hits_budget_and_is_shift_invariant():
    from examples.mirroropd.research.studies.learning_signal.off_policy.prefix_references import pearson_projection

    u = torch.tensor([-20.0, -2.0, 0.0, 10.0])
    a = pearson_projection(u, rho=0.75)
    assert float(a.mean()) == pytest.approx(1)
    assert float(a.square().mean()) == pytest.approx(1 / 0.75)
    torch.testing.assert_close(a, pearson_projection(u + 1000, rho=0.75))
    torch.testing.assert_close(pearson_projection(u, rho=1), torch.ones(4).double())


def test_conditional_reference_preserves_population_mass_and_per_depth_budget():
    from examples.mirroropd.research.studies.learning_signal.off_policy.prefix_references import (
        conditional_prefix_weights,
    )

    paths = torch.tensor(list(itertools.product((0, 1), repeat=3)))
    p = torch.tensor([0.3, 0.7]).double()
    b = torch.tensor([0.6, 0.4]).double()
    current, behavior = p[paths].log().flatten(), b[paths].log().flatten()
    divergence = ((p - b).square() / b).sum().expand_as(current)
    mass = b[paths].prod(1)
    for rho in (0.25, 0.5, 0.75, 1.0):
        weights, etas = conditional_prefix_weights(
            current, behavior, (3,) * 8, divergence=divergence, rho=rho, horizon=3
        )
        a = weights.reshape(8, 3).double()
        torch.testing.assert_close(mass @ a, torch.ones(3).double(), rtol=1e-6, atol=1e-7)
        assert torch.all(mass @ a.square() <= 1 / rho + 1e-6)
        assert torch.all((etas >= 0) & (etas <= 1))
