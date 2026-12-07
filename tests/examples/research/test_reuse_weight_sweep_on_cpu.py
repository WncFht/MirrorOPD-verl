# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Sweep coordinates and endpoints must not inherit reuse128 assumptions."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import PerInnerReadout
from examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep import VARIANTS, SweepReadout
from verl.trainer.ppo.v1.reuse import UpdateBudget


@pytest.mark.parametrize("origin", [0, 160])
def test_sweep_update_count_and_readout(tmp_path, monkeypatch, origin):
    run = tmp_path / "sweep"
    run.mkdir()
    (run / "setting.json").write_text(f'{{"branch_start_update":{origin}}}')
    monkeypatch.setattr(PerInnerReadout, "on_optimizer_update", lambda self, trainer: {})
    callback = object.__new__(SweepReadout)
    trainer = SimpleNamespace(
        global_steps=1,
        actor_optimizer_step=origin + 1,
        config=OmegaConf.create({"trainer": {"default_local_dir": str(run / "checkpoints")}}),
    )
    assert callback.on_optimizer_update(trainer)["step/inner"] == 1
    trainer.actor_optimizer_step = origin + 32
    assert callback.on_optimizer_update(trainer)["step/inner"] == 32
    budget = UpdateBudget(origin + 32, origin + 32, origin + 32)
    assert budget.epochs(origin, 32) == 32
    trainer.global_steps = 2
    with pytest.raises(ValueError, match="refresh"):
        callback.on_optimizer_update(trainer)
    assert len(VARIANTS) == len({label for label, _, _ in VARIANTS}) == 6


@pytest.mark.parametrize("fail", [False, True])
def test_sweep_runner_stops_on_failure_and_preserves_arm_order(tmp_path, monkeypatch, fail):
    import json

    from examples.mirroropd.research.studies.rkl_optimizers import reuse_weight_sweep

    (tmp_path / "weight-sweep-plan.json").write_text(json.dumps({"arms": [["first", 32], ["second", 32]]}))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("GPU_GUARD_EXECUTION", "test-job")
    called = []

    def phase(root, stage, arm):
        called.append(arm)
        if fail:
            raise RuntimeError("experiment failure")

    monkeypatch.setattr(reuse_weight_sweep, "_phase", phase)
    if fail:
        with pytest.raises(RuntimeError, match="experiment failure"):
            reuse_weight_sweep.run(tmp_path)
        assert called == ["first"]
    else:
        reuse_weight_sweep.run(tmp_path)
        assert called == ["first", "second"]
    state = json.loads((tmp_path / "weight-sweep-status.json").read_text())
    assert state["state"] == ("failed" if fail else "complete")


def test_delegation_selects_only_owned_arms_and_preserves_order():
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep import sweep_arms

    plan = {
        "arms": [["done", 32], ["a", 32], ["b", 32]],
        "continue_campaign": False,
        "delegation": {"remaining_arms": ["b", "a"]},
    }
    assert sweep_arms(plan) == [("b", 32), ("a", 32)]
    plan["selected_arms"] = ["a"]
    assert sweep_arms(plan) == [("a", 32)]
    plan["selected_arms"] = ["unknown"]
    with pytest.raises(ValueError, match="subset"):
        sweep_arms(plan)


def test_writer_lease_excludes_another_host_and_releases_on_failure(tmp_path):
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep import writer_lock

    with pytest.raises(ValueError):
        with writer_lock(tmp_path):
            with pytest.raises(RuntimeError, match="leased"):
                with writer_lock(tmp_path):
                    pytest.fail("Concurrent output writer admitted")
            raise ValueError("training failed")
    assert not (tmp_path / ".weight-sweep-writer").exists()


def test_raw_run_is_rejected_without_queue(tmp_path, monkeypatch):
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep import run

    monkeypatch.delenv("GPU_GUARD_EXECUTION", raising=False)
    with pytest.raises(RuntimeError, match="HyperQueue"):
        run(tmp_path)


def test_launch_is_durable_and_idempotent_without_a_supervisor(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock

    from gpu_guard import scheduler

    from examples.mirroropd.research.studies.rkl_optimizers.reuse_weight_sweep import launch

    (tmp_path / "weight-sweep-plan.json").write_text(json.dumps({"arms": [["a", 32]]}))
    submit = Mock(return_value={"job_id": 42})
    monkeypatch.setattr(scheduler, "submit_gpu", submit)
    monkeypatch.setattr(scheduler, "job_status", lambda job: {"state": "running"})
    first = launch(tmp_path)
    assert launch(tmp_path)["job_id"] == first["job_id"]
    assert submit.call_count == 1
    assert submit.call_args.kwargs["gpu_count"] == 8


def test_sweep_eta_counts_only_selected_arms_and_includes_startup(tmp_path):
    import json
    import os

    from examples.mirroropd.research.studies.rkl_optimizers.reuse_inspection import sweep_eta

    for arm, times in [("done", [100, 110, 120]), ("active", [150, 160])]:
        for step, timestamp in enumerate(times):
            path = tmp_path / arm / f"evaluation-256-64/events/outer-{step}/manifest.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"status": "complete", "metadata": {"optimizer_steps": step}}))
            os.utime(path, (timestamp, timestamp))
    (tmp_path / "done/training-completed.json").write_text(json.dumps({"time": 125}))
    (tmp_path / "active/metrics.jsonl").write_text(
        json.dumps(
            {
                "data": {
                    "step/update": 1,
                    "optim/actor/update_applied": 1,
                }
            }
        )
        + "\n"
    )
    for arm in ("active", "queued"):
        (tmp_path / arm).mkdir(exist_ok=True)
        (tmp_path / arm / "setting.json").write_text(json.dumps({"updates": 160}))
    eta = sweep_eta(tmp_path, [("done", 2), ("active", 2), ("queued", 2)], "active", 160)
    assert eta["active_arm_remaining_seconds"] == 1590
    assert eta["startup_seconds_per_queued_arm"] == 25
    assert eta["selected_arm_remaining_seconds"] == {"active": 1590, "queued": 1625}
    assert eta["campaign_remaining_seconds_projected"] == 3215
    with (tmp_path / "active/metrics.jsonl").open("a") as stream:
        stream.write(json.dumps({"data": {"perf/timing/outer_step_seconds": 100}}) + "\n")
    eta = sweep_eta(tmp_path, [("done", 2), ("active", 2), ("queued", 2)], "active", 160)
    assert eta["active_arm_remaining_seconds"] == 159 * 50
