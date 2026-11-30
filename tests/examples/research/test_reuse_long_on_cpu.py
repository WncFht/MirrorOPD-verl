# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Long reuse preserves optimizer progress but uses one common prompt batch."""

import json
from types import SimpleNamespace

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


@pytest.mark.parametrize("same_server", [True, False])
def test_handoff_binds_server_and_waits_for_guardian(tmp_path, monkeypatch, same_server):
    from gpu_guard import scheduler

    server = tmp_path / "server"
    (server / "hq-current").mkdir(parents=True)
    (server / "hq-current/access.json").write_text(json.dumps({"server_uid": "current"}))
    receipt = dict(job_id=42, server_uid="current" if same_server else "previous", server_dir=str(server))
    (tmp_path / "hq-job.json").write_text(json.dumps(receipt))
    (tmp_path / "fork8").mkdir()
    (tmp_path / "fork8/training-completed.json").write_text("{}")
    events = []
    monkeypatch.setattr(reuse_handoff, "server_dir", lambda: server)
    monkeypatch.setattr(reuse_handoff, "verify_final", lambda root: events.append("verify"))
    monkeypatch.setattr(reuse_handoff, "_env", lambda root: {})
    monkeypatch.setattr(scheduler, "hq", lambda *args: events.append(("cancel", args[-1])))
    monkeypatch.setattr(scheduler, "wait_job", lambda job: events.append(("reclaim", job)))
    monkeypatch.setattr(scheduler, "submit_gpu", lambda *args, **kwargs: events.append("submit") or {"job_id": 43})
    if same_server:
        assert reuse_handoff.install(tmp_path) == {"job_id": 43}
        assert events == ["verify", ("cancel", 42), ("reclaim", 42), "submit"]
    else:
        with pytest.raises(RuntimeError, match="Server identity changed"):
            reuse_handoff.install(tmp_path)
        assert events == []
