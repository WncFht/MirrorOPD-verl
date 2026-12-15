# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Outer-only KL must not query or switch the actor at inner boundaries."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.reuse_budget.reuse_compare import PerInnerReadout
from verl.trainer.evaluation.coordinator import EvaluationCoordinator


def callback(monkeypatch, options=None):
    monkeypatch.setattr(EvaluationCoordinator, "__init__", lambda *a, **k: None)
    return PerInnerReadout(config=OmegaConf.create({"trainer": {"resume_mode": "disable"}}), options=options or {})


def test_default_scores_initial_and_completed_outer_without_inner(monkeypatch):
    c = callback(monkeypatch)
    assert c.heldout_cadence == "outer"
    assert not c.requires_optimizer_update_readout
    calls = []
    c.validate = lambda trainer: calls.append((trainer.actor_optimizer_step, c.pending_outer, c.before_sync)) or {
        "KL": 1
    }
    trainer = SimpleNamespace(actor_optimizer_step=0, update_budget=None, total_training_steps=2)
    c.pending_outer, c.before_sync = 0, False
    c.completed, c.pending_events = set(), {}
    assert c.requires_full_vocab_readout
    assert c.on_readout(trainer, 0) == {"KL": 1}
    for update in range(1, 17):
        trainer.actor_optimizer_step = update
        assert c.on_optimizer_update(trainer) == {}
    assert len(calls) == 1
    assert c.on_before_weight_sync(trainer, None, 1) == {"KL": 1}
    assert c.on_readout(trainer, 1) == {}
    assert calls == [(0, 0, False), (16, 1, True)]
    assert c.before_sync is False


def test_outer_failure_clears_lifecycle_flag(monkeypatch):
    c = callback(monkeypatch)

    def fail(trainer):
        raise RuntimeError("readout failure")

    c.validate = fail
    with pytest.raises(RuntimeError, match="readout failure"):
        c.on_before_weight_sync(None, None, 1)
    assert c.before_sync is False


def test_inner_requires_explicit_opt_in(monkeypatch):
    c = callback(monkeypatch, {"heldout_cadence": "inner"})
    assert c.requires_optimizer_update_readout
    assert c.on_before_weight_sync(None, None, 1) == {}
    with pytest.raises(ValueError, match="heldout_cadence"):
        callback(monkeypatch, {"heldout_cadence": "typo"})
