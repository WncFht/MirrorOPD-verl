# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Protect pipeline run summaries against sparse W&B rows and overlapping timers."""

import json

import pytest

from examples.mirroropd.research.studies.diagnostics import pipeline_analysis as analyze


def row(step, seconds=10, tokens=640):
    return {
        "training/global_step": step,
        "_timestamp": 100 + step * 20,
        "timing_s/step": seconds,
        "timing_s/gen": seconds / 2,
        "perf/total_num_tokens": tokens,
        "perf/throughput": tokens / seconds / 8,
        "prompt_length/mean": 1,
        "response_length/mean": tokens / 64 - 1,
        "timing_s/testing": None,
        "timing_s/save_checkpoint": None,
    }


def test_sparse_summary_accounts_for_shared_teacher_without_double_counting_rollout(tmp_path):
    r = row(2, seconds=15)
    r.update(
        {
            "timing_s/gen": 6,
            "timing_s/teacher_forward": 3,
            "timing_s/teacher_transfer": 2,
            "timing_s/update_actor": 3,
            "timing_s/rollout_batch": 100,
        }
    )
    analyze.write_rows(tmp_path / "history.jsonl", [row(1), r, {"timing_s/step": None}])
    analyze.summarize_run(tmp_path, 8, 64)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["training_rows"] == 2
    assert result["observed_testing_seconds"] == 0
    assert result["stage_seconds"] == {
        "gen": 6,
        "teacher_forward": 3,
        "teacher_transfer": 2,
        "update_actor": 3,
        "other": 1,
    }
    assert "save_checkpoint" not in result["stage_seconds"]


def test_checkpoint_time_is_amortized_over_all_selected_steps(tmp_path):
    a, b = row(2), row(3)
    a["timing_s/save_checkpoint"] = 4
    analyze.write_rows(tmp_path / "history.jsonl", [a, b])
    analyze.summarize_run(tmp_path, 8, 64)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["stage_seconds"]["save_checkpoint"] == 2
    assert result["stage_seconds"]["other"] == 3


def test_aggregate_throughput_uses_ratio_of_sums(tmp_path):
    analyze.write_rows(tmp_path / "history.jsonl", [row(2, 1, 100), row(3, 3, 900)])
    result = analyze.summarize_run(tmp_path, 8, 64)
    # mean(100/1, 900/3) would be 200; ratio of sums is 1000 / 4 = 250.
    assert result["aggregate_valid_tokens_per_second"] == pytest.approx(250.0)
    assert result["normalized_valid_tokens_per_second"] == pytest.approx(31.25)
