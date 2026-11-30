# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate remote path isolation and completion acceptance without loading models."""

import json

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers.remote_online import configure, run, verify


def test_remote_config_isolates_writes_and_retains_shared_inputs(tmp_path):
    primary = tmp_path / "primary"
    (primary / "online").mkdir(parents=True)
    original = {
        "trainer": {"evaluation": {"bootstrap": "/shared/bootstrap", "compact_panel": "/shared/panel.json"}},
        "actor_rollout_ref": {
            "actor": {"ppo_epochs": 8, "checkpoint": {"load_contents": ["model", "optimizer", "extra"]}}
        },
        "rollout_policy": {"model": None},
        "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {}}}},
        "data": {"train_files": ["/shared/train.parquet"]},
    }
    OmegaConf.save(OmegaConf.create(original), primary / "online/config.yaml")
    before = (primary / "online/config.yaml").read_bytes()
    output = tmp_path / "remote"
    config = configure(primary, output, "host2")
    assert config.trainer.update_budget.total == 640
    assert config.actor_rollout_ref.actor.ppo_epochs == 1
    assert config.rollout_policy.model.kind == "current"
    assert config.trainer.evaluation.bootstrap == "/shared/bootstrap"
    assert config.data.train_files == ["/shared/train.parquet"]
    assert config.actor_rollout_ref.actor.checkpoint.load_contents == ["model", "optimizer", "extra"]
    assert config.trainer.default_local_dir == str(output / "online/checkpoints")
    assert str(output) in config.ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR
    assert "host2" in config.ray_kwargs.ray_init._temp_dir
    assert (primary / "online/config.yaml").read_bytes() == before
    with pytest.raises(ValueError, match="separate output"):
        configure(primary, primary / "nested", "host2")


def make_checkpoint(root):
    run = root / "online"
    folder = run / "checkpoints/global_step_220"
    (folder / "actor").mkdir(parents=True)
    (folder.parent / "latest_checkpointed_iteration.txt").write_text("220")
    (folder / "trainer_state.json").write_text(json.dumps({"actor_optimizer_step": 640}))
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (folder / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"native")
    for name in ("data.pt", "reuse_control.json"):
        (folder / name).write_bytes(b"native")
    for step in range(480, 641):
        path = run / f"evaluation-256-64/events/outer-{step:03d}/manifest.json"
        path.parent.mkdir(parents=True)
        metrics = {}
        for bank, count in [("public_initial", 256), ("public_teacher", 64)]:
            metrics[f"eval/rkl_256_64/{bank}/all/valid_rows"] = count
            metrics[f"eval/rkl_256_64/{bank}/all/invalid_rows"] = 0
            metrics[f"eval/rkl_256_64/{bank}/all/question_mean"] = 0.3
        path.write_text(json.dumps({"status": "complete", "metadata": {"optimizer_steps": step, "metrics": metrics}}))
    rows = [
        {
            "data": {
                "step/update": step,
                "optim/actor/update_applied": 1,
                "optim/actor/loss": 0.3,
                "optim/actor/grad_norm_preclip": 0.5,
            }
        }
        for step in range(481, 641)
    ]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return folder


def test_completion_requires_all_readouts_and_native_optimizer(tmp_path):
    folder = make_checkpoint(tmp_path)
    missing = tmp_path / "online/evaluation-256-64/events/outer-500/manifest.json"
    saved = missing.read_text()
    missing.unlink()
    with pytest.raises(RuntimeError, match="500"):
        verify(tmp_path)
    assert not (tmp_path / "online/training-completed.json").exists()
    missing.write_text(saved)
    shard = folder / "actor/optim_world_size_8_rank_7.pt"
    shard.unlink()
    with pytest.raises(RuntimeError, match="optim"):
        verify(tmp_path)
    shard.write_bytes(b"native")
    assert verify(tmp_path) == folder
    assert json.loads((tmp_path / "online/training-completed.json").read_text())["additional_updates"] == 160


def test_raw_launch_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("GPU_GUARD_EXECUTION", raising=False)
    with pytest.raises(RuntimeError, match="HyperQueue"):
        run(tmp_path)


@pytest.mark.parametrize("defect", ["applied", "nan", "empty_shard"])
def test_successful_process_cannot_mask_incomplete_science(tmp_path, defect):
    folder = make_checkpoint(tmp_path)
    metrics = tmp_path / "online/metrics.jsonl"
    if defect == "empty_shard":
        (folder / "actor/model_world_size_8_rank_0.pt").write_bytes(b"")
    else:
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        rows[0]["data"]["optim/actor/update_applied" if defect == "applied" else "optim/actor/loss"] = (
            0 if defect == "applied" else float("nan")
        )
        metrics.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(RuntimeError):
        verify(tmp_path)
    assert not (tmp_path / "online/training-completed.json").exists()


def test_sparse_heldout_schedule_is_explicit_and_strict(tmp_path):
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_validation import validate_completion

    make_checkpoint(tmp_path)
    run = tmp_path / "online"
    schedule = [480, 560, 640]
    for path in (run / "evaluation-256-64/events").glob("*/manifest.json"):
        if json.loads(path.read_text())["metadata"]["optimizer_steps"] not in schedule:
            path.unlink()
    kwargs = dict(origin=480, target=640, banks={"public_initial": 256, "public_teacher": 64})
    result = validate_completion(run, readout_steps=schedule, **kwargs)
    assert result["heldout_states"] == result["expected_heldout_states"] == 3
    with pytest.raises(RuntimeError, match="Missing complete"):
        validate_completion(run, **kwargs)
    with pytest.raises(RuntimeError, match="500"):
        validate_completion(run, readout_steps=[480, 500, 640], **kwargs)
