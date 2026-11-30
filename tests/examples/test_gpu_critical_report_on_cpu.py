# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen workload comparisons must detect boundary shifts and duplicate rows."""

import json

import pytest

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.critical_report import (
    completed_cases,
    frozen_equivalence,
    score_rows,
)
from examples.mirroropd.benchmarks.gpu_scheduling.studies.critical_path import build


def test_plan_preserves_models_and_separates_frozen_from_real_updates(tmp_path):
    seed = dict(student="student", prompts=[[1, 2]] * 64, cases=[dict(teacher="teacher", actor_statistics="off")])
    plan = build(seed, tmp_path)
    assert len(plan["cases"]) == 31
    for case in plan["cases"]:
        assert case["teacher"] == "teacher" and case["student"] == "student"
        if case.get("replay"):
            assert case["budget"] is None and not case.get("actor_steps")
        if case.get("actor_steps"):
            assert case["actor_statistics"] == "off"
            assert case["export_labels"] and case["native_session"] and not case.get("replay")


def test_frozen_comparison_detects_cut_shift_and_duplicates(tmp_path):
    rows = [[0.0] * 8 for _ in range(3)]
    for row in rows:
        row[6] = 64
    path = tmp_path / "scores.json"
    path.write_text(json.dumps([dict(id="row-0", offset=0, values=rows)]))
    baseline = score_rows(tmp_path)
    exact = frozen_equivalence(tmp_path, baseline)
    assert exact["bitwise"] and exact["changed_cuts"]["128"] == 0
    rows[0][6] = 65
    path.write_text(json.dumps([dict(id="row-0", offset=0, values=rows)]))
    changed = frozen_equivalence(tmp_path, baseline)
    assert not changed["bitwise"] and changed["changed_cuts"]["128"] == 1
    path.write_text(json.dumps([dict(id="row-0", offset=0, values=rows)] * 2))
    with pytest.raises(ValueError, match="Duplicate"):
        score_rows(tmp_path)


def test_derived_summaries_do_not_count_as_completed_cases(tmp_path):
    for name in ("analysis", "analysis-live", "real-case", "unfinished-case"):
        (tmp_path / name).mkdir()
    for name in ("analysis", "analysis-live", "real-case"):
        (tmp_path / name / "summary.json").write_text("{}")
    for name in ("real-case", "unfinished-case"):
        (tmp_path / name / "config.json").write_text("{}")
    assert completed_cases(tmp_path) == [tmp_path / "real-case"]


def test_wider_head_actor_contract_is_inherited_from_update_cases(tmp_path):
    seed = dict(
        student="student",
        prompts=[[1]],
        cases=[dict(teacher="teacher"), dict(teacher="teacher", actor_statistics="off")],
    )
    plan = build(seed, tmp_path)
    assert all(c["actor_statistics"] == "off" for c in plan["cases"] if c.get("actor_steps"))
