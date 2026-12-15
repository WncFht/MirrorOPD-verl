# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure CPU checks for the dated plateau audit utilities."""

import numpy as np
import pandas as pd
import torch

from examples.mirroropd.research.studies.teacher_transfer.plateau.gram import gram
from examples.mirroropd.research.studies.teacher_transfer.plateau.overlap import normalize
from examples.mirroropd.research.studies.teacher_transfer.plateau.transfer import build, evaluate, matrix
from examples.mirroropd.research.studies.teacher_transfer.plateau.visitation import decompose, repeated_prefix
from examples.mirroropd.research.studies.teacher_transfer.plateau.vjp import reductions


def test_counterfactual_decomposition_reconstructs_crossed_difference():
    effects = decompose(0.8, 0.7, 0.5, 0.6)

    assert effects["fit"] == -0.2
    assert np.isclose(effects["visit"], 0.0)
    assert effects["fit"] + effects["visit"] == effects["net"]
    np.testing.assert_allclose(effects["interaction"], 0.2)


def test_repeated_prefix_flags_only_previously_seen_context_ngrams():
    tokens = [1, 2, 3, 4, 5, 2, 3, 4, 5, 2]

    assert repeated_prefix(tokens, width=4).tolist() == [False] * 9 + [True]


def test_vjp_reductions_preserve_full_mean_and_bound_hard_budget():
    metrics = torch.tensor(
        [[0.1, 0.2, 300.0, 1.0, 1.0, 1.0, 1.0], [0.2, 0.3, 0.0, 1.0, 1.0, 2.0, 2.0]],
        dtype=torch.float64,
    )
    weights = reductions(metrics, budget=100.0)

    assert torch.equal(weights["full"], torch.ones(2, dtype=torch.float64))
    assert weights["hard"].tolist() == [1.0, 0.0]
    assert weights["soft"][0] == 1.0
    assert 0.0 < weights["soft"][1] < 1.0
    assert torch.isclose(weights["rank"].mean(), torch.tensor(1.0, dtype=torch.float64))


def test_blockwise_gram_matches_fp64_reference():
    x = torch.randn(10, 113, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3))

    actual, error = gram(x, chunk=13)
    expected = x.double() @ x.double().T

    np.testing.assert_allclose(actual, expected.numpy(), rtol=4e-3, atol=1e-5)
    assert error < 2e-5


def test_linear_transfer_energy_uses_question_mean_and_preserves_direction():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    gram_matrix = vectors @ vectors.T
    weights = np.array([[1 / 3] * 3, [0.5, 0.5, 0.0]])

    result = evaluate(gram_matrix, weights, np.array([3, 2]))

    np.testing.assert_allclose(result["norm"], np.linalg.norm(weights @ vectors, axis=1))
    np.testing.assert_allclose(result["cos"], result["cos"].T)
    assert result["cos"][0, 1] > 0.99


def test_outcome_reference_aggregates_disjoint_question_folds():
    rows = pd.DataFrame(
        dict(
            folder=["screened-C80-strict"] * 8,
            arm=["screened"] * 8,
            mode=["full"] * 8,
            prompt=[f"fold{i}" for i in range(8)],
            mass=[1.0] * 8,
            n=[1] * 8,
        )
    )

    spec = build(rows)
    weights, n = matrix(rows, spec)

    assert list(spec) == ["screened/all_folds"]
    np.testing.assert_allclose(weights, np.full((1, 8), 1 / 8))
    assert n.tolist() == [8.0]


def test_overlap_normalization_removes_latex_spacing_variants():
    a = r"\left(\dfrac{1}{2}\right)"
    b = r"(\frac 1 2)"

    assert normalize(a) == normalize(b)
