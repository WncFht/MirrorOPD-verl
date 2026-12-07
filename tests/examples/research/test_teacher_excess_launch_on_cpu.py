# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Queued logging must not require a TTY, and failures must block successors."""

import hashlib
import json
import subprocess

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers import teacher_excess_sweep as sweep


@pytest.mark.parametrize("fails", [False, True])
def test_run_arm_uses_online_driver_and_ray_logging_and_records_failure(tmp_path, monkeypatch, fails):
    arm = sweep.ARMS[0][0]
    run = tmp_path / arm
    run.mkdir()
    panel = tmp_path / "heldout.json"
    panel.write_text("[]")
    (tmp_path / "gpu-validation.json").write_text("{}")
    (run / "setting.json").write_text(
        json.dumps(
            dict(
                heldout_panel=str(panel),
                heldout_panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
                runtime_source=str(tmp_path),
            )
        )
    )
    OmegaConf.save(
        OmegaConf.create(
            dict(ray_kwargs=dict(ray_init=dict(runtime_env=dict(env_vars={"SWANLAB_MODE": "cloud"}), _temp_dir="/tmp")))
        ),
        run / "config.yaml",
    )
    monkeypatch.setenv("SWANLAB_MODE", "cloud")
    monkeypatch.setenv("SWANLAB_API_KEY", "not-a-real-key")

    def launch(command, *, cwd, env, check):
        assert env["SWANLAB_MODE"] == "cloud"
        assert env["SWANLAB_API_KEY"] == "not-a-real-key"
        assert env["SWANLAB_LOG_DIR"] == str(run / "swanlog")
        if fails:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(sweep.subprocess, "run", launch)
    monkeypatch.setattr(sweep, "validate_completion", lambda *args, **kwargs: {"applied": 160})
    if fails:
        with pytest.raises(subprocess.CalledProcessError):
            sweep.run_arm(tmp_path, arm)
    else:
        sweep.run_arm(tmp_path, arm)
    status = json.loads((tmp_path / "campaign-status.json").read_text())
    assert status["state"] == ("failed" if fails else "between_arms")
    assert (run / "training-completed.json").exists() is not fails


def test_gate_uses_declared_predecessor_and_requires_all_complete(tmp_path, monkeypatch):
    from gpu_guard import scheduler

    previous = tmp_path / "evaluation"
    previous.mkdir()
    access = tmp_path / "hq-current"
    access.mkdir()
    (access / "access.json").write_text(json.dumps(dict(server_uid="test-server")))
    (tmp_path / "campaign-plan.json").write_text(
        json.dumps(dict(predecessor=dict(root=str(previous), job=125, server_uid="test-server")))
    )
    tasks = []
    for i in range(20):
        result = previous / str(i)
        result.mkdir()
        config = result / "config.json"
        config.write_text(json.dumps(dict(output=str(result))))
        (result / "complete.json").write_text(json.dumps(dict(responses=3120, scores=3120)))
        tasks.append(dict(label=str(i), config=str(config)))
    (previous / "request.json").write_text(json.dumps(dict(tasks=tasks)))
    monkeypatch.setattr(scheduler, "server_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(scheduler, "wait_job", lambda job: calls.append(job) or 0)
    monkeypatch.setattr(sweep, "validate_logging", lambda root: None)
    sweep.gate(tmp_path)
    assert calls == [125]
    assert json.loads((tmp_path / "predecessor-gate.json").read_text())["checkpoints"] == 20
    (previous / "19/complete.json").write_text(json.dumps(dict(responses=3120, scores=3000)))
    with pytest.raises(RuntimeError, match="Incomplete predecessor"):
        sweep.gate(tmp_path)


def test_ray_socket_path_is_short_unique_and_bindable(tmp_path):
    import socket

    from examples.mirroropd.research.studies.rkl_optimizers.topk_matched_sweep import short_ray_temp

    long_root = tmp_path / ("long-campaign-" * 18)
    first = short_ray_temp(long_root, "justrl-excess-r512")
    assert first == short_ray_temp(long_root, "justrl-excess-r512")
    assert first != short_ray_temp(long_root, "qwen4bi-excess-r512")
    assert first != short_ray_temp(tmp_path, "justrl-excess-r512")
    path = first + "/session_2026-12-03_02-42-43_289929_99999999/sockets/plasma_store"
    assert len(path.encode()) <= 107
    from pathlib import Path

    parent = Path(path).parent
    parent.mkdir(parents=True)
    try:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(path)
    finally:
        Path(path).unlink(missing_ok=True)
        parent.rmdir()
        parent.parent.rmdir()
        parent.parent.parent.rmdir()
