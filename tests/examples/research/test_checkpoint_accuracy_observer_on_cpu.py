# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluation hooks stay silent in queue and survive delivery failures."""

from types import SimpleNamespace

import pytest

from examples.mirroropd.tools import checkpoint_accuracy_observer as observer


def test_hook_lifecycle_and_delivery_retry(tmp_path, monkeypatch):
    snapshot = dict(server_uid="server", job=8, state="running", tasks=[dict(state="waiting")])
    observer.write(tmp_path / "inspection-latest.json", snapshot)
    calls = []

    def deliver(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(observer.subprocess, "run", deliver)
    observer.notify(tmp_path, thread="thread", remote=None, now=0)
    observer.notify(tmp_path, thread="thread", remote=None, now=2400)
    assert not calls
    snapshot["tasks"] = [dict(state="running")]
    observer.write(tmp_path / "inspection-latest.json", snapshot)
    observer.notify(tmp_path, thread="thread", remote="host", now=2400)
    assert len(calls) == 1 and "host" in calls[0]
    observer.notify(tmp_path, thread="thread", remote=None, now=3599)
    assert len(calls) == 1
    snapshot.update(state="terminal", tasks=[dict(state="finished")])
    observer.write(tmp_path / "inspection-latest.json", snapshot)

    def fail(*args, **kwargs):
        raise RuntimeError("delivery unavailable")

    monkeypatch.setattr(observer.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="unavailable"):
        observer.notify(tmp_path, thread="thread", remote=None, now=3600)
    assert not observer.read(tmp_path / "inspection-hook.json")["terminal_delivered"]
    monkeypatch.setattr(observer.subprocess, "run", deliver)
    observer.notify(tmp_path, thread="thread", remote=None, now=3601)
    observer.notify(tmp_path, thread="thread", remote=None, now=4802)
    assert len(calls) == 2
    assert observer.read(tmp_path / "inspection-hook.json")["terminal_delivered"]


def test_finished_generation_without_guardian_receipt_is_not_terminal(tmp_path, monkeypatch):
    observer.write(
        tmp_path / "hq-job.json",
        dict(job_id=9, server_uid="server", tasks=[dict(id=0, label="model", phase="generate")]),
    )
    observer.write(tmp_path / "request.json", dict(tasks=[]))
    monkeypatch.setattr(observer, "refresh", lambda root: [dict(id=0, state="finished")])
    monkeypatch.setattr(observer, "state_root", lambda: tmp_path)
    monkeypatch.setattr(observer, "status", lambda: {})
    assert observer.inspect(tmp_path) is False
    snapshot = observer.read(tmp_path / "inspection-latest.json")
    assert snapshot["reclaim"]["model"]["reclaim_required"]
    assert not (tmp_path / "observation-final.json").exists()


def test_training_dependency_gate_does_not_trigger_evaluation_hooks(tmp_path, monkeypatch):
    observer.write(
        tmp_path / "hq-job.json",
        dict(tasks=[dict(id=0, phase="gate"), dict(id=1, phase="generate")]),
    )
    snapshot = dict(
        server_uid="server",
        job=124,
        state="running",
        tasks=[dict(id=0, state="running"), dict(id=1, state="waiting")],
    )
    observer.write(tmp_path / "inspection-latest.json", snapshot)
    calls = []
    monkeypatch.setattr(
        observer.subprocess, "run", lambda *args, **kwargs: calls.append(args) or SimpleNamespace(stdout="", stderr="")
    )
    observer.notify(tmp_path, thread="thread", remote=None, now=0)
    observer.notify(tmp_path, thread="thread", remote=None, now=2400)
    assert not calls
    snapshot["tasks"] = [dict(id=0, state="finished"), dict(id=1, state="running")]
    observer.write(tmp_path / "inspection-latest.json", snapshot)
    observer.notify(tmp_path, thread="thread", remote=None, now=2401)
    assert len(calls) == 1


def test_coverage_counts_completed_lines_and_handles_append_truncate_and_receipts(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    observer.write(tmp_path / "evaluation.json", dict(output=str(output)))
    observer.write(
        tmp_path / "request.json", dict(tasks=[dict(label="model", config=str(tmp_path / "evaluation.json"))])
    )
    path = output / "responses.jsonl"
    path.write_bytes(b'{}\n{"unfinished":')
    assert observer.coverage(tmp_path)["model"]["responses"] == 1
    with path.open("ab") as stream:
        stream.write(b"1}\n")
    assert observer.coverage(tmp_path)["model"]["responses"] == 2
    path.write_bytes(b"{}\n")
    assert observer.coverage(tmp_path)["model"]["responses"] == 1
    observer.write(output / "progress.json", dict(generated=6, graded=4))
    assert observer.coverage(tmp_path)["model"] == dict(responses=6, scores=4, complete=False)
    observer.write(output / "complete.json", dict(responses=8, scores=8))
    assert observer.coverage(tmp_path)["model"] == dict(responses=8, scores=8, complete=True)
