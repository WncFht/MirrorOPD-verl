# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Campaign inspection distinguishes optimizer-update and outer logger coordinates."""

import json

from examples.mirroropd.research.studies.diagnostics.execution_consistency.campaign import inspect


def test_inspection_keeps_latest_update_metrics_with_outer_timing(tmp_path):
    records = [
        {"step": 16, "data": {"step/outer": 1, "step/optimizer": 16, "distill/teacher_rkl": 0.33}},
        {"step": 1, "data": {"step/outer": 1, "step/optimizer": 16, "perf/timing/outer_step_seconds": 220}},
    ]
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in records) + '{"incomplete":')
    result = inspect(tmp_path)
    assert result["step"] == 1
    assert result["metrics"]["step/optimizer"] == 16
    assert result["metrics"]["distill/teacher_rkl"] == 0.33
    assert json.loads((tmp_path / "training-start.json").read_text())["first_completed_outer"] == 1


def test_inspection_detects_nonfinite_update_before_outer_finishes(tmp_path):
    records = [
        {"step": 1, "data": {"step/outer": 1, "perf/timing/outer_step_seconds": 220}},
        {"step": 17, "data": {"step/outer": 2, "step/optimizer": 17, "distill/teacher_rkl": float("nan")}},
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    result = inspect(tmp_path)
    assert result["step"] == 2
    assert result["status"] == "nonfinite"
    assert result["nonfinite_metrics"] == ["distill/teacher_rkl"]
    assert not (tmp_path / "training-start.json").exists()
