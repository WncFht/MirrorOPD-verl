# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the paired estimator and saved sequence replay without a GPU."""

import pytest

from examples.mirroropd.benchmarks.profile.replay_packing import microbatches, partition
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_sweep_report import METRICS, paired_effect


def test_resampling_weights_tasks_equally_and_rejects_changed_identity():
    def task(score, n):
        return {"binding": {"sample": "a"}, "means": [[score] * len(METRICS)] * n}

    new = {"large": task(1, 8), "small": task(0, 2)}
    old = {"large": task(0, 8), "small": task(0, 2)}
    result = paired_effect(new, old, ("large", "small"), 2000)
    assert result["delta_score"] == result["score_ci95_low"] == result["score_ci95_high"] == 0.5
    new["small"]["binding"] = {"sample": "other"}
    with pytest.raises(ValueError, match="mismatch"):
        paired_effect(new, old, ("large", "small"), 2000)


def test_packing_replay_checks_actual_maximum_after_balancing():
    lengths = [225, 500, 800, 350] * 8
    ranks = partition(lengths, 8)
    assert sorted(x for group in ranks for x in group) == sorted(lengths)
    assert all(len(group) == 4 for group in ranks)
    count, peak = microbatches(ranks, 900)
    assert count >= 3
    assert peak <= 900
    with pytest.raises(ValueError, match="sequence exceeds"):
        microbatches(ranks, 700)
    # Two equal loads still cannot split these three sequences into two 10-token microbatches.
    assert microbatches([[6, 6, 6], [5, 4, 9]], 10) == (3, 9)


def test_pilot_cost_and_exact_random_subset_uncertainty():
    import numpy as np

    from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_screening import pilot_statistics

    binary = np.array([[[1, 2], [0, 6]]])
    singleton = np.array([[[0, 2]]])
    result = pilot_statistics([binary, singleton], 2)
    assert result["pilot"] == 0.5
    assert result["full"] == 0.25
    assert result["conditional_sd"] == 0.25
    assert result["token_fraction"] == 0.4
    assert pilot_statistics([binary, singleton], 1)["conditional_sd"] == 0


def test_coverage_cross_fit_matches_all_disjoint_half_splits():
    from itertools import combinations

    import numpy as np

    from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_coverage import task_effects

    base = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 1, 1]])
    candidate = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
    result = task_effects(candidate, base)
    effects = []
    for chosen in combinations(range(4), 2):
        seen = base[:, chosen].max(axis=1)
        remaining = sorted(set(range(4)) - set(chosen))
        effects.append((candidate - base)[:, remaining].mean(axis=1) * (1 - seen))
    np.testing.assert_allclose(result["gain_on_missed"], np.mean(effects, axis=0))
    np.testing.assert_allclose(result["gain_on_seen"] + result["gain_on_missed"], result["score_delta"])
    np.testing.assert_array_equal(result["pass4_delta"], [-1, 1, 0])
    with pytest.raises(ValueError, match="Binary"):
        task_effects(candidate + 0.5, base)
