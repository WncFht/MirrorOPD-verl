# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Notification gating is independent of stale campaign status files."""

from examples.mirroropd.research.studies.rkl_optimizers.reuse_monitor import decision


def test_no_periodic_hooks_without_owned_training():
    assert decision(None, None, 10000, 0, None) is None
    assert decision(None, {"arm": "reuse2"}, 10000, 0, 9990) is None


def test_live_hooks_every_twenty_minutes_and_exit_check_once():
    active = {"arm": "sweep0_power25"}
    assert decision(active, active, 1199, 0, None) is None
    assert decision(active, active, 1200, 0, None) == "periodic"
    assert decision(None, active, 1320, 1200, 1200) == "exit_check"
    assert decision(None, None, 2000, 1200, None) is None


def test_successful_delivery_persists_timer_and_exit_ack(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from examples.mirroropd.research.studies.rkl_optimizers import reuse_monitor as m

    monkeypatch.setattr(m, "scope", lambda: {"host": "test"})
    monkeypatch.setattr(m, "state_root", lambda: tmp_path / "queue")
    live = [{"pid": 1, "created": 2, "arm": "a"}]
    monkeypatch.setattr(m, "owned_trainers", lambda _: live)
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="{}"))
    send = Mock()
    monkeypatch.setattr(m, "notify", send)
    first = m.tick(tmp_path, tmp_path, {}, now=100)
    second = m.tick(tmp_path, tmp_path, first, now=1300)
    assert second["last_hook"] == 1300
    persisted = json.loads((tmp_path / "state.json").read_text())
    assert m.tick(tmp_path, tmp_path, persisted, now=1301).get("hook_sent") is None
    live.clear()
    ended = m.tick(tmp_path, tmp_path, second, now=1400)
    ack = m.tick(tmp_path, tmp_path, ended, now=1520)
    assert ack["previous"] is None and ack["ended_at"] is None
    m.tick(tmp_path, tmp_path, ack, now=9999)
    assert send.call_count == 2


def test_failed_notification_remains_due_and_foreign_state_is_reset(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from examples.mirroropd.research.studies.rkl_optimizers import reuse_monitor as m

    monkeypatch.setattr(m, "scope", lambda: {"host": "test"})
    monkeypatch.setattr(m, "state_root", lambda: tmp_path / "queue")
    monkeypatch.setattr(m, "owned_trainers", lambda _: [{"pid": 1}])
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="{}"))
    monkeypatch.setattr(m, "notify", Mock(side_effect=RuntimeError("delivery failed")))
    saved = {"scope": {"host": "test"}, "last_hook": 0, "previous": {"pid": 1}}
    failed = m.tick(tmp_path, tmp_path, saved, now=1200)
    assert failed["last_hook"] == 0 and "error" in failed
    fresh = m.tick(tmp_path, tmp_path, dict(saved, scope={"host": "other"}), now=1201)
    assert fresh["last_hook"] == 1201


def test_state_directory_override_does_not_bypass_singleton(tmp_path):
    import socket

    import pytest
    from gpu_guard import lock

    from examples.mirroropd.research.studies.rkl_optimizers.reuse_monitor import monitor

    with lock(tmp_path / "monitor" / socket.gethostname() / "monitor.lock", wait=False):
        with pytest.raises(BlockingIOError):
            monitor(tmp_path, directory=tmp_path / "other-state")


def test_terminal_owned_job_stops_monitor_after_exit_ack(tmp_path, monkeypatch):
    from gpu_guard import scheduler

    from examples.mirroropd.research.studies.rkl_optimizers import reuse_monitor as m

    monkeypatch.setattr(m, "tick", lambda *a, **k: {"previous": None, "hook_sent": "exit_check"})
    monkeypatch.setattr(scheduler, "job_status", lambda _: {"state": "finished"})
    monkeypatch.setattr(m.time, "sleep", lambda _: (_ for _ in ()).throw(AssertionError("terminal monitor slept")))
    m.monitor(tmp_path, job=110)
