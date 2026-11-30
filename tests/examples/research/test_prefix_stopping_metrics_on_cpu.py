# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify prefix stopping semantics, censoring and global token weighting."""

import numpy as np
import pytest

from examples.mirroropd.research.studies.rkl_optimizers.prefix_stopping_metrics import stopping_metrics


def record(diff):
    q = np.array(diff) - 10
    p = np.full(len(diff), -10.0)
    return dict(
        response_token_ids=np.arange(len(diff)),
        teacher_logprob=q,
        current_logprob=p,
        teacher_legal_logprob=q,
        current_legal_logprob=p,
    )


def test_abs_outside_sum_differs_from_sum_abs_and_one_sided():
    metrics = stopping_metrics([record([2, -2, 2, -2])], thresholds=[3])
    base = "prefix_stopping/native"
    assert metrics[f"{base}/one_sided/a3/hit_fraction"] == 0
    assert metrics[f"{base}/two_sided/a3/hit_fraction"] == 0
    assert metrics[f"{base}/absolute_increments/a3/hit_fraction"] == 1
    assert metrics[f"{base}/absolute_increments/a3/retained_mean"] == 2


def test_censoring_strict_crossing_and_token_saving_are_distinct_from_response_mean():
    metrics = stopping_metrics([record([-1, -1, -1]), record([0])], thresholds=[1])
    base = "prefix_stopping/native/one_sided/a1"
    assert metrics[f"{base}/retained_mean"] == 1.5
    assert metrics[f"{base}/hit_fraction"] == 0.5
    assert metrics[f"{base}/token_saving_fraction"] == 0.25
    assert metrics[f"{base}/retained_fraction_mean"] == pytest.approx(5 / 6)
    with pytest.raises(ValueError, match="nonfinite"):
        stopping_metrics([record([np.nan])])


def test_readout_aggregates_pre_update_states_and_rejects_missing_responses(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from examples.mirroropd.research.studies.rkl_optimizers.prefix_stopping_metrics import PrefixStoppingReadout
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import PerInnerReadout

    monkeypatch.setattr(PerInnerReadout, "on_optimizer_update", lambda *args: {"existing": 1})
    run = tmp_path / "run"
    folder = run / "student-traces/before-update-000017"
    folder.mkdir(parents=True)
    values = record([-2, -2]) | {"optimizer_step_before": 17}
    np.savez(folder / "response0.npz", **values)
    trainer = SimpleNamespace(
        actor_optimizer_step=18,
        reuse_controller=SimpleNamespace(current=16),
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(response_length=2)),
            trainer=SimpleNamespace(default_local_dir=run / "checkpoints"),
            data=SimpleNamespace(train_batch_size=2),
        ),
    )
    readout = PrefixStoppingReadout.__new__(PrefixStoppingReadout)
    with pytest.raises(ValueError, match="incomplete"):
        readout.on_optimizer_update(trainer)
    np.savez(folder / "response1.npz", **values)
    metrics = readout.on_optimizer_update(trainer)
    assert metrics["existing"] == 1
    assert metrics["prefix_stopping/responses"] == 2
    assert metrics["prefix_stopping/optimizer_step_before"] == 17
    assert metrics["prefix_stopping/outer"] == 2
    assert metrics["prefix_stopping/inner_before"] == 1
