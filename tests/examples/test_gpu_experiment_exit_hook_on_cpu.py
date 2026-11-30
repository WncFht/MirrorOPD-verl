# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Queued GPU work stays silent and terminal delivery is not repeated."""

from types import SimpleNamespace

from examples.mirroropd.tools import gpu_experiment_exit_hook as hook


def test_queue_silence_reclaim_gate_and_single_delivery(tmp_path, monkeypatch):
    receipt = tmp_path / "receipt.json"
    hook.write(receipt, dict(job_id=1))
    root = tmp_path / "observer"
    states = iter([(dict(state="queued"), False), (dict(state="complete"), False), (dict(state="complete"), True)])
    monkeypatch.setattr(hook, "inspect_job", lambda _: next(states))
    sleeps, deliveries = [], []
    monkeypatch.setattr(hook.time, "sleep", lambda seconds: sleeps.append(seconds))

    def deliver(command, **kwargs):
        deliveries.append(command)
        assert len(sleeps) == 2
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(hook.subprocess, "run", deliver)
    hook.watch(root, [receipt], "owned-thread", 10)
    assert len(deliveries) == 1
    assert (root / "delivered.json").exists()
    hook.watch(root, [receipt], "owned-thread", 10)
    assert len(deliveries) == 1
