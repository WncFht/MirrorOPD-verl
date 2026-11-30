# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen prefix selection never leaks crossing tokens or duplicates chunks."""

import json

import pytest
import torch

from examples.mirroropd.benchmarks.gpu_scheduling.studies.prefix_training import (
    batch,
    cuts,
    frozen_signal_summary,
    labels,
    matched_fixed_lengths,
)


def test_selection_crossing_and_chunk_identity(tmp_path):
    rows = [dict(id="r", prompt=[1], response=[2, 3, 4])]
    values = [[0, 0, 0, 0, 0, 0, delta, 0] for delta in (2, -5, 3)]
    scores = [dict(id="r", offset=0, values=values[:1]), dict(id="r", offset=1, values=values[1:])]
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores))
    assert cuts(tmp_path, rows, 2, device="cpu") == {"r": 2}
    assert cuts(tmp_path, rows, None, device="cpu") == {"r": 3}
    scores[1]["offset"] = 0
    path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="duplicate or missing"):
        cuts(tmp_path, rows, 2, device="cpu")


def test_truncates_backbone_input_and_teacher_labels_together():
    hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    data = batch([dict(row=dict(id="r", prompt=[1, 2], response=[3, 4, 5]), teacher_hidden=hidden)], {"r": 2})
    assert data["input_ids"].unbind()[0].tolist() == [1, 2, 3, 4]
    assert data["teacher_positions"].unbind()[0].tolist() == [1, 2]
    assert torch.equal(data["teacher_hidden"].unbind()[0], hidden[:2])
    # Use the same patched reader called by production microbatch IO.
    with labels(data):
        from verl.trainer.distillation import hidden_io

        restored = hidden_io.HiddenBatchIO.keywords["get"](keys=["r"], partition_id=0, select_fields=["teacher_hidden"])
        assert torch.equal(restored["teacher_hidden"].unbind()[0], hidden[:2])


def test_matched_fixed_cap_accounts_for_naturally_short_responses():
    rows = [dict(id="short", response=[0]), dict(id="long", response=[0] * 10)]
    lengths = matched_fixed_lengths(rows, {"short": 1, "long": 7})
    assert lengths == {"short": 1, "long": 7}


def test_frozen_telemetry_excludes_discarded_tokens():
    values = {"r": [[-3, -4, 1, 2, 4, 1, 3, 8], [-1000, -999, 500, 800, 900, 400, 500, 1]]}
    summary = frozen_signal_summary(values, [dict(id="r")], {"r": 1}, device="cpu")
    assert summary["rollout_frozen/teacher_entropy"] == 1
    assert summary["rollout_frozen/teacher_varentropy"] == 2
    assert summary["rollout_frozen/excess_surprisal"] == 2
    assert summary["rollout_frozen/expected_delta"] == 3


def test_capture_uses_contiguous_actual_rollout_scores(tmp_path):
    from examples.mirroropd.benchmarks.gpu_scheduling.studies.prefix_training import attach_behavior

    record = dict(row=dict(id="r", prompt=[1], response=[2, 3]), teacher_hidden=torch.zeros(2, 2))
    data = batch([record], {"r": 1})
    generation = [dict(id="r", offset=0, tokens=[2, 3], sampled_logprobs=[-0.3, -0.4])]
    path = tmp_path / "generation.json"
    path.write_text(json.dumps(generation))
    attach_behavior(data, tmp_path)
    torch.testing.assert_close(data["rollout_log_probs"].unbind()[0], torch.tensor([-0.3]))
    generation[0]["sampled_logprobs"] = []
    path.write_text(json.dumps(generation))
    with pytest.raises(ValueError, match="contiguous"):
        attach_behavior(data, tmp_path)
