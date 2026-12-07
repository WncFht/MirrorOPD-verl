# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent threshold/mass oracles for full-rollout NLL calibration."""

import math

import pytest
import torch

from verl.trainer.distillation.prefix_selection import select_training_prefix
from verl.trainer.distillation.surprisal_matching import match_surprisal
from verl.trainer.distillation.teacher_excess import capture_expected_weights, exclusive_weights
from verl.workers.config.distillation import FullVocabConfig


def test_hard_global_first_crossing_and_order_invariance():
    rows = [torch.tensor([1.0, 2.0, 4.0]), torch.tensor([2.0, 2.0]), torch.tensor([])]
    lengths, receipt = match_surprisal(rows, 3, soft=False)
    assert [int(x) for x in lengths] == [2, 1, 0]
    assert receipt["budget"] == 3
    reverse, other = match_surprisal(rows[::-1], 3, soft=False)
    assert [int(x) for x in reverse] == [0, 1, 2]
    assert other == receipt
    # Equal cumulative costs cannot be split to obtain a fictitious exact match.
    with pytest.raises(ValueError, match="unreachable"):
        match_surprisal([torch.ones(3), torch.ones(3)], 3, soft=False)


def test_soft_mass_matches_reference_and_not_per_response_normalization():
    s = [torch.tensor([1.0, 7.0, 2.0]), torch.tensor([9.0, 1.0])]
    reference = exclusive_weights(torch.tensor([2.0, 0.0, 3.0, 1.0, 2.0]), [3, 2], 2)
    target = float(reference.double().sum())
    rows, receipt = match_surprisal(s, target, soft=True)
    assert abs(sum(float(row.double().sum()) for row in rows) - target) < 2e-7
    assert all(row[0] == 1 and not row.requires_grad for row in rows)
    torch.testing.assert_close(torch.cat(rows), exclusive_weights(torch.cat(s), [3, 2], receipt["budget"]))
    reversed_rows, _ = match_surprisal(s[::-1], target, soft=True)
    for a, b in zip(rows, reversed_rows[::-1], strict=True):
        torch.testing.assert_close(a, b)
    assert not math.isclose(float(rows[0].mean()), float(rows[1].mean()))


def test_degenerate_limits_and_invalid_targets():
    rows = [torch.tensor([0.0, 1.0, 2.0]), torch.tensor([1.0])]
    weights, receipt = match_surprisal(rows, 4, soft=True)
    assert receipt["budget_limit"] == "infinity"
    assert all(torch.all(row == 1) for row in weights)
    weights, receipt = match_surprisal(rows, 3, soft=True)
    assert receipt["budget"] == 0
    assert sum(float(row.sum()) for row in weights) == 3
    with pytest.raises(ValueError, match="minimum"):
        match_surprisal(rows, 2, soft=True)
    for bad in (torch.tensor([float("nan")]), torch.tensor([-1.0]), torch.tensor([float("inf")])):
        with pytest.raises(ValueError):
            match_surprisal([bad], 1, soft=True)


@pytest.mark.parametrize("chunk", [1, 4])
def test_capture_uses_actual_teacher_nll_and_preserves_r_reference(chunk):
    g = torch.Generator().manual_seed(19)
    p, q = [torch.randn(7, 11, generator=g) for _ in range(2)]
    h, actions = torch.eye(7), torch.arange(7)
    counts = [3, 0, 4]
    captured = capture_expected_weights(h, p.T, h, q.T, actions, counts, budget=2, token_chunk=chunk, return_nll=True)
    expected = -q.double().log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    torch.testing.assert_close(captured[3].double(), expected, atol=2e-6, rtol=2e-6)
    hard = select_training_prefix(h, p.T, h, q.T, actions, counts, budget=2, chunk=chunk, signal="s_match_r")
    reference = select_training_prefix(h, p.T, h, q.T, actions, counts, budget=2, chunk=chunk)
    torch.testing.assert_close(hard["training_prefix_length"], reference["training_prefix_length"])
    torch.testing.assert_close(hard["training_prefix_nll"].values(), captured[3])
    FullVocabConfig(backend="precompute", training_prefix_budget=512, training_prefix_signal="s_match_r")
    FullVocabConfig(backend="precompute", teacher_excess_budget=512, teacher_excess_signal="s_match_r")
