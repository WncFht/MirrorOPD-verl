# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Long reuse preserves optimizer progress but uses one common prompt batch."""

import json
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers import reuse_handoff, reuse_long
from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import PerInnerReadout
from verl.trainer.ppo.v1.reuse import UpdateBudget


@pytest.mark.parametrize("origin", [0, 160, 480])
def test_reuse128_is_not_split_by_absolute_budget(origin):
    total = origin + 128
    budget = UpdateBudget(total, total, total)
    assert budget.epochs(origin, 128) == 128
    assert budget.due(total, save=True)


def test_local_inner_and_no_refresh(tmp_path, monkeypatch):
    run = tmp_path / "long160"
    run.mkdir()
    (run / "setting.json").write_text('{"branch_start_update": 160}')
    monkeypatch.setattr(PerInnerReadout, "on_optimizer_update", lambda self, trainer: {})
    callback = object.__new__(reuse_long.LongReuseReadout)
    trainer = SimpleNamespace(
        global_steps=21,
        actor_optimizer_step=161,
        config=OmegaConf.create({"trainer": {"default_local_dir": str(run / "checkpoints")}}),
    )
    assert callback.on_optimizer_update(trainer)["step/inner"] == 1
    trainer.actor_optimizer_step = 288
    assert callback.on_optimizer_update(trainer)["step/inner"] == 128
    trainer.global_steps += 1
    with pytest.raises(ValueError, match="must not refresh"):
        callback.on_optimizer_update(trainer)


def test_handoff_waits_for_child_and_never_advances_old_queue(tmp_path, monkeypatch):
    child_file = tmp_path / "child.pid"
    advanced = tmp_path / "advanced"
    script = (
        "import subprocess,time;from pathlib import Path;"
        "p=subprocess.Popen(['sleep','0.5']);"
        f"Path({str(child_file)!r}).write_text(str(p.pid));"
        f"p.wait();Path({str(advanced)!r}).touch()"
    )
    parent = subprocess.Popen([sys.executable, "-c", script])
    proc = psutil.Process(parent.pid)
    try:
        deadline = time.monotonic() + 5
        while not child_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        proc.suspend()
        child = psutil.Process(int(child_file.read_text()))
        (tmp_path / "fork8").mkdir()
        (tmp_path / "handoff.json").write_text(
            json.dumps(
                {
                    "coordinator": reuse_handoff.identity(proc),
                    "trainer": reuse_handoff.identity(child),
                }
            )
        )
        deadline = time.monotonic() + 5
        while child.status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
            time.sleep(0.01)
        monkeypatch.setattr(reuse_handoff, "verify_final", lambda root: None)
        reuse_handoff.wait_for_fork(tmp_path)
        parent.wait(timeout=5)
        assert not advanced.exists()
        assert json.loads((tmp_path / "handoff.json").read_text())["state"] == "ready"
        assert json.loads((tmp_path / "fork8/training-completed.json").read_text())["updates"] == 640
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
