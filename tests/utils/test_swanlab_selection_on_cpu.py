# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cloud naming preserves complete records and successful update steps."""

from unittest.mock import MagicMock

import pytest

from verl.utils.tracking import Tracking, _SwanlabMetricAdapter


def test_cloud_selection_keeps_local_records_and_deduplicates_per_metric():
    cloud, local = MagicMock(), MagicMock()
    adapter = _SwanlabMetricAdapter(
        cloud,
        {
            "loss": {"name": "train/rkl"},
            "H": {"name": "teacher/H", "once_per": "outer"},
            "variance": {"name": "teacher/variance", "once_per": "outer"},
        },
    )
    tracking = Tracking.__new__(Tracking)
    tracking.logger = {"swanlab": adapter, "file": local}
    tracking._finished = False
    original = {"outer": 1, "loss": 0.5, "H": 0.1, "unselected": 42}
    tracking.log(original, step=17)
    tracking.log({"outer": 1, "loss": 0.4, "H": 0.1, "variance": 0.2}, step=18)
    tracking.log({"outer": 2, "H": 0.3}, step=33)
    assert cloud.log.call_args_list[0].kwargs == {
        "data": {"outer": 1, "unselected": 42, "train/rkl": 0.5, "teacher/H": 0.1},
        "step": 17,
    }
    assert cloud.log.call_args_list[1].kwargs == {
        "data": {"outer": 1, "train/rkl": 0.4, "teacher/variance": 0.2},
        "step": 18,
    }
    assert cloud.log.call_args_list[2].kwargs == {"data": {"outer": 2, "teacher/H": 0.3}, "step": 33}
    assert local.log.call_args_list[0].kwargs == {"data": original, "step": 17}
    assert original["unselected"] == 42
    tracking.finish()
    tracking.finish()
    cloud.finish.assert_called_once()


def test_failed_upload_does_not_consume_coordinate():
    cloud = MagicMock()
    cloud.log.side_effect = [RuntimeError("transport failed"), None]
    adapter = _SwanlabMetricAdapter(cloud, {"H": {"name": "teacher/H", "once_per": "outer"}})
    with pytest.raises(RuntimeError):
        adapter.log({"H": 0.1, "outer": 1}, step=1)
    adapter.log({"H": 0.1, "outer": 1}, step=1)
    assert cloud.log.call_count == 2


def test_empty_payload_is_not_uploaded_and_missing_coordinates_fail():
    cloud = MagicMock()
    adapter = _SwanlabMetricAdapter(cloud, {"H": {"name": "teacher/H", "once_per": "outer"}})
    adapter.log({}, step=0)
    cloud.log.assert_not_called()
    with pytest.raises(ValueError, match="needs coordinate"):
        adapter.log({"H": 0.1}, step=0)


def test_all_metrics_grouped_without_rules_and_collisions_fail():
    cloud = MagicMock()
    adapter = _SwanlabMetricAdapter(cloud, {})
    adapter.log({"perf/timing/teacher_forward_seconds": 2, "distill/full_kl": 0.1, "step/inner": 4}, step=8)
    assert cloud.log.call_args.kwargs == {
        "data": {"timing/teacher_forward_seconds": 2, "distillation/full_kl": 0.1, "step/inner": 4},
        "step": 8,
    }
    with pytest.raises(ValueError, match="collision"):
        adapter.log({"optim/actor/loss": 1, "train/loss": 2}, step=9)


@pytest.mark.parametrize(
    "rules",
    [
        {"a": {"name": "x"}, "b": {"name": "x"}},
        {"a": {"name": "x", "unknown": True}},
        {"a": {"name": ""}},
        {"a": {"name": "x", "once_per": ""}},
    ],
)
def test_invalid_rules_fail_before_logging(rules):
    with pytest.raises(ValueError):
        _SwanlabMetricAdapter(MagicMock(), rules)
