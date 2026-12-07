# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared-cap allocation oracle and paired readout transport."""

import pytest
import torch

from verl.trainer.distillation.prefix_selection import match_fixed_cap_batch, select_training_prefix
from verl.trainer.distillation.prefix_statistics import paired_statistics
from verl.workers.config.distillation import FullVocabConfig


def test_all_targets_against_exhaustive_caps_and_row_permutation():
    lengths = torch.tensor([0, 1, 4, 4, 13, 29])
    for target in range(int(lengths.sum()) + 1):
        cap = min(range(30), key=lambda n: (abs(sum(min(int(x), n) for x in lengths) - target), n))
        expected = [min(int(x), cap) for x in lengths]
        selected, receipt = match_fixed_cap_batch(lengths, target, max_relative_residual=1)
        assert selected.tolist() == expected
        assert receipt["fixed_cap"] == cap
        reverse, other = match_fixed_cap_batch(lengths.flip(0), target, max_relative_residual=1)
        assert reverse.tolist() == expected[::-1]
        assert receipt == other
    # A shared cap cannot split two equal-length rows to hit an odd target.
    with pytest.raises(ValueError, match="cannot match"):
        match_fixed_cap_batch([10, 10], 3, max_relative_residual=0)
    for lengths, target in [([], 0), ([-1], 0), ([1.5], 1), ([2], 3), ([2], True)]:
        with pytest.raises(ValueError):
            match_fixed_cap_batch(lengths, target, max_relative_residual=1)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_r_reference_and_selected_costs_survive_jagged_transport(device):
    generator = torch.Generator().manual_seed(27)
    p, q = [torch.randn(9, 31, generator=generator).to(device) for _ in range(2)]
    h, actions = torch.eye(9, device=device), torch.arange(9, device=device)
    counts = [3, 0, 6]
    args = (h, p.T, h, q.T, actions, counts)
    out = select_training_prefix(*args, budget=0.2, chunk=4, signal="fixed_match_r")
    reference = select_training_prefix(*args, budget=0.2, chunk=4)
    for name in ("training_prefix_length", "training_prefix_cost", "training_prefix_full_cost"):
        torch.testing.assert_close(out[name], reference[name])
    expected = paired_statistics(p, q, actions)[:, 6].double().clamp_min(0)
    torch.testing.assert_close(out["training_prefix_r_increments"].values(), expected)
    selected, _ = match_fixed_cap_batch(counts, int(out["training_prefix_length"].sum()), max_relative_residual=1)
    offset = 0
    for row, n, keep in zip(out["training_prefix_r_increments"].unbind(), counts, selected, strict=True):
        torch.testing.assert_close(row[: int(keep)].sum(), expected[offset : offset + int(keep)].sum())
        offset += n
    FullVocabConfig(backend="precompute", training_prefix_budget=512, training_prefix_signal="fixed_match_r")
    with pytest.raises(ValueError, match="requires training_prefix_budget"):
        FullVocabConfig(backend="precompute", training_prefix_signal="fixed_match_r")
