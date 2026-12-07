# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline sync preserves transport coordinates and final flushes."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

from examples.mirroropd.tools import swanlab_offline_follow as sync


def test_last_step_ignores_partial_live_record(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 4}\n{"step": 3}\n{"step": 99')
    assert sync.last_step(path) == 4
    assert sync.last_step(tmp_path / "absent") == 0


def test_terminal_sync_replays_overlap_and_acknowledges_after_success(tmp_path, monkeypatch):
    import gpu_guard
    from gpu_guard import scheduler

    (tmp_path / "hq-current").mkdir()
    (tmp_path / "hq-current/access.json").write_text(json.dumps(dict(server_uid="owned")))
    (tmp_path / "hq-job.json").write_text(json.dumps(dict(server_uid="owned", job_id=123)))
    arm = tmp_path / "arm"
    (arm / "swanlog/run-date-runid").mkdir(parents=True)
    (arm / "metrics.jsonl").write_text('{"step": 12}\n')
    output = tmp_path / "swanlab-sync"
    output.mkdir()
    (output / "state.json").write_text(json.dumps(dict(arm=dict(run_id="runid", end_step=9))))
    monkeypatch.setattr(gpu_guard, "lock", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(scheduler, "server_dir", lambda: tmp_path)
    monkeypatch.setattr(scheduler, "hq", lambda *args: {"123": [dict(state="finished")]})
    commands = []

    def upload(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sync.subprocess, "run", upload)
    sync.follow(tmp_path, ["arm"])
    command = commands[0]
    assert command[command.index("--start-step") + 1] == "8"
    assert command[command.index("--end-step") + 1] == "12"
    assert command[command.index("--id") + 1] == "runid"
    assert "--api-key" not in command
    assert json.loads((output / "state.json").read_text())["arm"]["end_step"] == 12
    assert (output / "completed.json").exists()
