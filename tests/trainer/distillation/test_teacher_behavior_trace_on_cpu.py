# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check likelihood support, strict first passage, and immutable diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.mirroropd.research.studies.rkl_optimizers.teacher_behavior_length import TraceReadout, first_crossing
from examples.mirroropd.research.studies.rkl_optimizers.teacher_behavior_trace import save_response, score_actions


def test_unweighted_bridge_preserves_behavior_logprob_field(monkeypatch):
    monkeypatch.setattr(TraceReadout.__bases__[0], "on_readout", lambda *args: {})
    observed = []
    worker = SimpleNamespace(update_actor=lambda batch: observed.append(list(batch.fields)))
    trainer = SimpleNamespace(actor_rollout_wg=worker)
    callback = TraceReadout.__new__(TraceReadout)
    callback.on_readout(trainer, 0)
    callback.on_readout(trainer, 1)
    for _ in range(2):
        batch = SimpleNamespace(fields=["input_ids", "responses"])
        worker.update_actor(batch)
    assert all(fields == ["input_ids", "responses", "rollout_log_probs"] for fields in observed)


def test_first_crossing_keeps_observed_token_and_remembers_recovery():
    # S: -1,-2,-3,1; strict threshold2 first crosses on token3, then recovers.
    n, hit, sums = first_crossing([-2, -2, -2, 3], [-1, -1, -1, -1], 2)
    assert n == 3 and hit
    np.testing.assert_array_equal(sums, [-1, -2, -3, 1])


def test_non_crossing_is_retained_not_a_fabricated_hit():
    n, hit, _ = first_crossing([-1, -2], [-1, -1], 2)
    assert n == 2 and not hit
    with pytest.raises(ValueError, match="finite"):
        first_crossing([-np.inf], [-1], 2)


@pytest.mark.parametrize("chunk", [1, 3])
def test_native_and_behavior_legal_teacher_probabilities(chunk):
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [-1.0, -1.0]])
    actions = torch.tensor([0, 1, 0])
    raw, legal = score_actions(hidden, weight, actions, torch.tensor([2]), 3, chunk)
    logits = hidden @ weight.T
    expected_raw = logits.log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    logits[:, 2:] = -torch.inf
    expected_legal = logits.log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    torch.testing.assert_close(raw, expected_raw)
    torch.testing.assert_close(legal, expected_legal)
    assert not raw.requires_grad


def test_trace_refuses_conflicting_restart_or_nonfinite_action_logprob(tmp_path):
    values = dict(
        prompt=[3, 4], response=[5, 6], teacher=[-2, -3], teacher_legal=[-1, -2], behavior=[-1, -2], before=16, rank=0
    )
    path = tmp_path / "response.npz"
    save_response(path, **values)
    save_response(path, **values)
    with np.load(path) as trace:
        assert trace["outer"] == 2
        np.testing.assert_array_equal(trace["response_token_ids"], [5, 6])
    with pytest.raises(ValueError, match="Conflicting"):
        save_response(path, **(values | dict(teacher=[-2, -4])))
    with pytest.raises(ValueError, match="Nonfinite"):
        save_response(tmp_path / "bad.npz", **(values | dict(teacher=[-2, -np.inf])))
