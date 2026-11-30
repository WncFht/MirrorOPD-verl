# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Backfill preserves live-writer ownership, transport steps and late records."""

import json

import pytest

from examples.mirroropd.tools.swanlab_sync import missing_scalars


def test_backfill_acknowledgements_and_partial_live_records(tmp_path):
    path = tmp_path / "metrics.jsonl"
    first = {
        "step": 7,
        "data": {"step/optimizer": 3, "optim/actor/loss": 0.5, "perf/timing/teacher_forward_seconds": 2},
    }
    late = {"step": 7, "data": {"perf/timing/outer_step_seconds": 10}}
    path.write_text(json.dumps(first) + "\n" + json.dumps(late))
    rules = {"optim/actor/loss": {"name": "train/loss"}, "step/optimizer": {"name": "step/optimizer"}}
    points, applied = missing_scalars(path, rules, {})
    assert applied == 3
    assert points == [{"key": "timing/teacher_forward_seconds", "index": 7, "data": 2}]
    previous = {"7:timing/teacher_forward_seconds": 2}
    assert missing_scalars(path, rules, previous)[0] == []
    with path.open("a") as stream:
        stream.write("\n")
    assert missing_scalars(path, rules, previous)[0] == [{"key": "timing/outer_step_seconds", "index": 7, "data": 10}]


def test_backfill_refuses_live_name_collision(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps({"step": 0, "data": {"train/loss": 1}}) + "\n")
    with pytest.raises(ValueError, match="collide"):
        missing_scalars(path, {"optim/actor/loss": {"name": "train/loss"}}, {})
