# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Deferred checkpoint evaluation must not submit after failed owned training."""

import json
from unittest.mock import Mock

import pytest

from examples.mirroropd.tools import checkpoint_accuracy_handoff as handoff


def test_failed_training_never_exports_or_submits(tmp_path, monkeypatch):
    server = tmp_path / "server"
    (server / "hq-current").mkdir(parents=True)
    (server / "hq-current/access.json").write_text(json.dumps({"server_uid": "owned"}))
    manifest = tmp_path / "plan.json"
    manifest.write_text(
        json.dumps(
            {
                "output": str(tmp_path / "output"),
                "server_uid": "owned",
                "server_dir": str(server),
                "after_jobs": [110],
                "checkpoints": [{"label": "budget128-u160"}],
            }
        )
    )
    monkeypatch.setattr(handoff, "server_dir", lambda: server)
    monkeypatch.setattr(handoff, "wait_job", lambda _: 1)
    prepare, submit = Mock(), Mock()
    monkeypatch.setattr(handoff.evaluation, "prepare", prepare)
    monkeypatch.setattr(handoff.evaluation, "submit", submit)
    with pytest.raises(RuntimeError, match="failed"):
        handoff.execute(manifest)
    prepare.assert_not_called()
    submit.assert_not_called()


def test_duplicate_checkpoint_labels_rejected_before_waiting(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"checkpoints": [{"label": "same"}, {"label": "same"}]}))
    with pytest.raises(ValueError, match="unique"):
        handoff.execute(path)


@pytest.mark.parametrize("job_result,complete", [(1, False), (0, False), (0, True)])
def test_evaluation_gate_requires_success_and_result_receipts(tmp_path, monkeypatch, job_result, complete):
    server = tmp_path / "server"
    (server / "hq-current").mkdir(parents=True)
    (server / "hq-current/access.json").write_text(json.dumps({"server_uid": "owned"}))
    root = tmp_path / "evaluation"
    target = root / "checkpoints" / "budget-u160"
    target.mkdir(parents=True)
    result = target / "results"
    result.mkdir()
    (target / "evaluation.json").write_text(json.dumps({"output": str(result)}))
    (target / "source.json").write_text(json.dumps({"checkpoint": "native", "optimizer_update": 160}))
    if complete:
        (result / "complete.json").write_text("{}")
    manifest = tmp_path / "plan.json"
    manifest.write_text(
        json.dumps(
            {
                "output": str(root),
                "server_uid": "owned",
                "server_dir": str(server),
                "after_jobs": [],
                "dataset_root": str(tmp_path),
                "checkpoints": [{"label": "budget-u160", "checkpoint": "native", "update": 160}],
            }
        )
    )
    monkeypatch.setattr(handoff, "server_dir", lambda: server)
    monkeypatch.setattr(handoff, "wait_job", lambda _: job_result)
    monkeypatch.setattr(handoff.evaluation, "submit", lambda _: {"job_id": 123})
    monkeypatch.setattr(handoff.subprocess, "Popen", Mock())
    if job_result or not complete:
        with pytest.raises(RuntimeError, match="failed|no completion receipt"):
            handoff.execute(manifest, wait_for_completion=True)
        assert json.loads((root / "handoff-state.json").read_text())["phase"] == "evaluating"
    else:
        handoff.execute(manifest, wait_for_completion=True)
        assert json.loads((root / "handoff-state.json").read_text())["phase"] == "complete"
