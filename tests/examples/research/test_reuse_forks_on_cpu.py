# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fork metadata must never mutate a shared model/optimizer checkpoint."""

import json
import os

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers.reuse_forks import checkpoint_view
from examples.mirroropd.research.studies.rkl_optimizers.reuse_inspection import summarize


def test_checkpoint_view_keeps_payload_and_isolates_control(tmp_path, monkeypatch):
    from verl.trainer.ppo.v1 import reuse

    source = tmp_path / "parent/global_step_60"
    (source / "actor").mkdir(parents=True)
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (source / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"payload")
    (source / "trainer_state.json").write_text(json.dumps({"actor_optimizer_step": 480}))
    (source / "data.pt").write_bytes(b"sampler")
    (source / "reuse_control.json").write_text('{"original": true}')
    config = OmegaConf.create(
        {"trainer": {"update_budget": {"total": 640}}, "actor_rollout_ref": {"actor": {"ppo_epochs": 2}}}
    )
    budget = reuse.UpdateBudget(640, 640, 160)
    controller = reuse.ReuseController(2, reuse.ReuseOptions(mode="fixed", minimum=1))
    monkeypatch.setattr(reuse, "build_training_control", lambda config: (budget, controller))
    destination = tmp_path / "fork/global_step_60"
    checkpoint_view(source, destination, config, 480)
    assert json.loads((source / "reuse_control.json").read_text()) == {"original": True}
    reuse.load_training_control(destination, budget, controller, 480)
    assert controller.current == 2
    assert os.stat(source / "data.pt").st_ino == os.stat(destination / "data.pt").st_ino
    assert os.stat(source / "reuse_control.json").st_ino != os.stat(destination / "reuse_control.json").st_ino
    checkpoint_view(source, destination, config, 480)
    with pytest.raises(ValueError, match="optimizer update"):
        checkpoint_view(source, tmp_path / "invalid", config, 479)


def test_rebound_coordinates_start_at_shared_checkpoint():
    rows = [
        {"step": step, "data": {"eval/rkl_256_64/public_initial/all/question_mean": value}}
        for step, value in [(480, 0.3), (481, 0.2), (482, 0.25)]
    ]
    result = summarize(rows, "reuse2", [("reuse2", 2)], 0, budget=640, origin=480, future_updates=160)
    assert result["branch_update"] == 2
    outer = result["rebound"]["latest_complete_outer"]
    assert outer["outer"] == 1
    assert outer["banks"]["public_initial"]["latest_minus_minimum"] == pytest.approx(0.05)


def test_resume_prefers_progress_after_original_checkpoint_pruned(tmp_path):
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_forks import initialize_arm

    (tmp_path / "fork-plan.json").write_text('{"fork_update": 480}')
    run = tmp_path / "reuse8"
    own = run / "checkpoints/global_step_60"
    own.mkdir(parents=True)
    (own / "trainer_state.json").write_text('{"actor_optimizer_step": 480}')
    (own.parent / "latest_checkpointed_iteration.txt").write_text("60")
    OmegaConf.save(OmegaConf.create({"trainer": {}}), run / "config.yaml")
    config = initialize_arm(tmp_path, "reuse8")
    assert config.trainer.resume_from_path == str(own.resolve())


def test_signed_changes_use_inner0_and_actual_previous_inner():
    key = "eval/rkl_256_64/public_initial/all/question_mean"
    rows = [{"step": i, "data": {key: value}} for i, value in enumerate([1.0, 0.8, 0.72, 0.756])]
    result = summarize(rows, "reuse8", [("reuse8", 8)], 0)
    points = result["rebound"]["current_partial_outer"]["banks"]["public_initial"]["inner_values"]
    assert points[0]["change_percent_from_previous_inner"] is None
    assert points[1]["change_percent_from_inner0"] == pytest.approx(-20)
    assert points[2]["change_percent_from_previous_inner"] == pytest.approx(-10)
    assert points[3]["change_percent_from_previous_inner"] == pytest.approx(5)
    assert points[3]["change_percent_from_inner0"] == pytest.approx(-24.4)


def test_missing_inner0_does_not_substitute_first_observation():
    key = "eval/rkl_256_64/public_initial/all/question_mean"
    result = summarize([{"step": 2, "data": {key: 0.5}}], "reuse8", [("reuse8", 8)], 0)
    point = result["rebound"]["current_partial_outer"]["banks"]["public_initial"]["inner_values"][0]
    assert point["change_percent_from_inner0"] is None
    assert point["change_percent_from_previous_inner"] is None


def test_sparse_readouts_do_not_invent_adjacent_steps_or_true_minimum():
    key = "eval/rkl_256_64/public_initial/all/question_mean"
    rows = [{"step": i, "data": {key: value}} for i, value in [(0, 1.0), (2, 0.7), (4, 0.9)]]
    result = summarize(rows, "reuse4", [("reuse4", 4)], 0)
    bank = result["rebound"]["latest_complete_outer"]["banks"]["public_initial"]
    assert bank["minimum_is_sampled"] is True
    assert bank["minimum_inner"] == 2
    assert bank["maximum_adjacent_increase"] is None
    assert all(p["change_percent_from_previous_inner"] is None for p in bank["inner_values"])
    assert not result["recent10"]
