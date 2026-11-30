# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-source forks preserve tensors and enforce their new rollout identity."""

import json
import os
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers import reuse_sources, reuse_weight_sweep
from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import PerInnerReadout


@pytest.mark.parametrize("arm,origin", [("initial_rollout", 480), ("teacher_to_current", 560)])
def test_fork_preserves_parent_and_resumes_own_identity(tmp_path, monkeypatch, arm, origin):
    from verl.experimental.rollout_policy import identity, validation
    from verl.trainer.ppo.v1 import reuse

    source = tmp_path / "reuse8/checkpoints/global_step_60"
    (source / "actor").mkdir(parents=True)
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (source / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"payload")
    (source / "trainer_state.json").write_text(json.dumps({"actor_optimizer_step": origin}))
    (source / "reuse_control.json").write_text('{"parent":true}')
    (source / "data.pt").write_bytes(b"dataloader")
    parent_state = {"schema": 2, "semantics": {"model": "current"}}
    (source / "rollout_state.json").write_text(json.dumps(parent_state))
    run = tmp_path / arm
    run.mkdir()
    config = OmegaConf.create(
        {
            "trainer": {"resume_mode": "resume_path", "update_budget": {"total": 640}},
            "actor_rollout_ref": {"actor": {"ppo_epochs": 1}},
            "rollout_policy": {"mode": "single", "model": {"kind": "initial"}},
        }
    )
    OmegaConf.save(config, run / "config.yaml")
    (run / "setting.json").write_text(json.dumps({"source_checkpoint": str(source), "branch_start_update": origin}))
    budget = reuse.UpdateBudget(640, 640, 40)
    controller = reuse.ReuseController(1, reuse.ReuseOptions(mode="fixed", minimum=1))
    monkeypatch.setattr(reuse, "build_training_control", lambda config: (budget, controller))
    state = {"schema": 2, "semantics": {"model": "initial"}}

    def bind(config, policy):
        assert config.trainer.resume_mode == "disable"
        return {}, state

    monkeypatch.setattr(identity, "bind_policy", bind)
    monkeypatch.setattr(validation, "validate_policy", lambda *args, **kwargs: None)
    result = reuse_sources.initialize(tmp_path, arm)
    view = tmp_path / "shared/source-checkpoints" / arm / source.name
    assert result.trainer.resume_from_path == str(view)
    assert json.loads((source / "rollout_state.json").read_text()) == parent_state
    assert json.loads((source / "reuse_control.json").read_text()) == {"parent": True}
    for name in ("data.pt", "actor/optim_world_size_8_rank_0.pt"):
        assert os.stat(source / name).st_ino == os.stat(view / name).st_ino
    assert os.stat(source / "rollout_state.json").st_ino != os.stat(view / "rollout_state.json").st_ino
    reuse_sources.initialize(tmp_path, arm)
    own = run / "checkpoints/global_step_100"
    own.mkdir(parents=True)
    (own / "trainer_state.json").write_text('{"actor_optimizer_step":600}')
    (own.parent / "latest_checkpointed_iteration.txt").write_text("100")
    identity.save_bindings(own, state)
    assert reuse_sources.initialize(tmp_path, arm).trainer.resume_from_path == str(own)
    identity.save_bindings(own, parent_state)
    with pytest.raises(ValueError, match="identity changed"):
        reuse_sources.initialize(tmp_path, arm)


def test_readout_rejects_reused_rollout(monkeypatch):
    monkeypatch.setattr(PerInnerReadout, "on_optimizer_update", lambda self, trainer: {})
    readout = object.__new__(reuse_sources.SourceReadout)
    trainer = SimpleNamespace(global_steps=61)
    readout.on_optimizer_update(trainer)
    trainer.global_steps = 62
    readout.on_optimizer_update(trainer)
    with pytest.raises(ValueError, match="fresh rollout"):
        readout.on_optimizer_update(trainer)


def test_observation_excludes_startup_and_queue():
    state = {"notified": []}
    action = reuse_sources.observation_action
    assert action(state, live=False, applied=480, now=1000) is None
    assert action(state, live=True, applied=480, now=5000) is None
    assert "started_at" not in state
    assert action(state, live=True, applied=481, now=6000) == 0
    state["notified"] = [0]
    assert action(state, live=True, applied=482, now=6299) is None
    assert action(state, live=True, applied=482, now=6300) == 300
    assert action(state, live=True, applied=490, now=7800) == 1800


def test_successor_runs_sources_before_sweeps(tmp_path, monkeypatch):
    (tmp_path / "weight-sweep-plan.json").write_text(
        json.dumps({"before_arms": [["initial_rollout", 1], ["teacher_rollout", 1]], "arms": [["sweep", 32]]})
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("GPU_GUARD_EXECUTION", "test-job")
    called = []
    monkeypatch.setattr(reuse_weight_sweep, "_phase", lambda root, stage, arm: called.append(arm))
    reuse_weight_sweep.run(tmp_path)
    assert called == ["initial_rollout", "teacher_rollout", "sweep"]
