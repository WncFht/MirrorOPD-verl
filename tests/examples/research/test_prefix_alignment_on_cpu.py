# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Absolute-window claims must remain valid for arbitrary within-bin KL."""

import numpy as np
import pytest

from examples.mirroropd.research.studies.reuse_budget.prefix_alignment_report import window_bounds


def test_absolute_bounds_cover_adversarial_within_bin_concentrations():
    # Every 3-token bin places all its KL on just one token. Enumerate all 3^4
    # placements so no uniform-within-decile interpolation can pass by chance.
    sums = np.array([1.0, 4.0, 2.0, 8.0])
    counts = np.full(4, 3)
    for locations in np.ndindex(3, 3, 3, 3):
        values = np.zeros(12)
        values[np.arange(4) * 3 + locations] = sums
        for left, right in [(0, 5), (2, 7), (6, 12), (0, 12)]:
            lower, upper = window_bounds(sums, counts, left, right)
            assert lower <= values[left:right].sum() <= upper
    assert np.array_equal(window_bounds(sums, counts, 3, 9), [6, 6])


def test_window_bounds_reject_incomplete_horizons_and_signed_observations():
    with pytest.raises(ValueError, match="fully observed"):
        window_bounds([1, 2], [3, 3], 0, 7)
    with pytest.raises(ValueError, match="nonnegative"):
        window_bounds([1, -2], [3, 3], 0, 6)
    with pytest.raises(ValueError, match="Invalid"):
        window_bounds([1, np.nan], [3, 3], 0, 6)


def test_exact_short_windows_preserve_eligibility_and_midpoint_ties():
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_early_report import window

    assert window(85, "first100") is None
    assert window(100, "first100") == (0, 100)
    assert window(100, "tokens11to100") == (10, 100)
    assert window(9, "first10") is None
    assert window(10, "first10") == (0, 10)
    # A token exactly at the relative boundary belongs to the following bin.
    assert window(10, "first5percent") is None
    assert window(30, "first5percent") == (0, 1)
    for length in (51, 85, 100, 101, 1625, 7168):
        _, stop = window(length, "first10percent")
        bins = ((2 * np.arange(length) + 1) * 10) // (2 * length)
        assert stop == np.count_nonzero(bins == 0)


def test_paired_short_window_interval_uses_ratio_of_question_means():
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_early_report import paired_ci

    before = np.array([1.0, 4.0, 10.0, 20.0])
    assert np.allclose(paired_ci(before, before * 0.6, np.array(["a", "a", "b", "b"])), [40, 40])
