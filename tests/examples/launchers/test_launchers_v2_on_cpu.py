# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Wave 1 launcher modules: policy, checkpoints, callbacks, and runtime."""

from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import callbacks, checkpoints, policy, runtime
from verl.trainer.evaluation.coordinator import EvaluationCoordinator
from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions
from verl.utils.import_utils import load_extern_object, load_module


def _formal_cfg(tmp_path: Path, *, target: str = policy.COORDINATOR_TARGET, extra_eval: dict | None = None) -> dict:
    evaluation = {
        "_target_": target,
        "output": str(tmp_path / "evaluation"),
        "bootstrap": str(tmp_path / "bootstrap"),
        "datasets": [],
        "protocols": {},
        "accuracy_enabled": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }
    if extra_eval:
        evaluation.update(extra_eval)
    return {
        "trainer": {
            "logger": ["console", "swanlab"],
            "use_v1": True,
            "default_local_dir": str(tmp_path / "models" / "exp" / "ckpts"),
            "rollout_data_dir": str(tmp_path / "models" / "exp" / "rollouts"),
            "evaluation": evaluation,
        },
        "actor_rollout_ref": {"model": {"path": "student"}},
    }


def _make_full_ckpt(
    root: Path,
    *,
    global_step: int = 5,
    update: int = 80,
    world_size: int = 2,
    with_reuse: bool = True,
    with_critic: bool = False,
) -> Path:
    roles = ("actor", "critic") if with_critic else ("actor",)
    for role in roles:
        role_dir = root / role
        role_dir.mkdir(parents=True, exist_ok=True)
        for rank in range(world_size):
            for kind in ("model", "optim", "extra_state"):
                (role_dir / f"{kind}_world_size_{world_size}_rank_{rank}.pt").write_bytes(
                    f"{role}-{kind}-{rank}".encode()
                )
    (root / "data.pt").write_bytes(b"dataloader-state")
    (root / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "global_step": global_step,
                "actor_optimizer_step_attempts": update,
                "actor_optimizer_step": update,
            }
        ),
        encoding="utf-8",
    )
    if with_reuse:
        (root / "reuse_control.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "budget": {"total": update, "eval_every": 16, "save_every": 16},
                    "completed": update,
                    "controller": ReuseController(8, ReuseOptions(mode="fixed")).state_dict(),
                }
            ),
            encoding="utf-8",
        )
    return root


def _make_model_only_ckpt(
    root: Path,
    *,
    update: int = 32,
    world_size: int = 2,
    global_step: int | None = None,
) -> Path:
    actor = root / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    for rank in range(world_size):
        (actor / f"model_world_size_{world_size}_rank_{rank}.pt").write_bytes(f"weights-{rank}".encode())
    payload: dict[str, object] = {"kind": "model_only", "applied_update": update}
    if global_step is not None:
        payload["global_step"] = global_step
    (root / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def _make_hf_model(root: Path, *, architectures: list[str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = {"model_type": "qwen2"}
    if architectures is not None:
        cfg["architectures"] = architectures
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"hf-weights")
    return root


# ---------------------------------------------------------------------------
# policy.py tests
# ---------------------------------------------------------------------------


def test_policy_formal_vs_tmp_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    cfg = _formal_cfg(tmp_path / "store")
    policy.validate_run_policy(cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})
    policy.validate_run_policy(OmegaConf.create(cfg), mode="formal", env={"SWANLAB_MODE": "cloud"})

    with pytest.raises(ValueError, match="Unsupported run policy mode"):
        policy.validate_run_policy(cfg, mode="invalid")

    with pytest.raises(ValueError, match="swanlab"):
        policy.validate_run_policy({"trainer": {**cfg["trainer"], "logger": ["console"]}}, mode="formal")

    for bad_mode in ("disabled", "local", ""):
        with pytest.raises(ValueError, match="SWANLAB_MODE=cloud"):
            policy.validate_run_policy(cfg, mode="formal", env={"SWANLAB_MODE": bad_mode})

    for mutation, match in (
        ({"use_v1": False}, "use_v1"),
        ({"rollout_data_dir": None}, "rollout_data_dir"),
        ({"rollout_save_raw": False}, "unpadded"),
        ({"save_unpadded_rollouts": False}, "unpadded"),
        ({"default_local_dir": str(paths.tmp_root() / "bad")}, "tmp_root"),
        ({"rollout_data_dir": str(paths.tmp_root() / "bad")}, "tmp_root"),
        ({"evaluation": None}, "trainer.evaluation"),
        ({"evaluation": {**cfg["trainer"]["evaluation"], "_target_": "examples.mirroropd.other.Legacy"}}, "_target_"),
    ):
        mutated = {**cfg, "trainer": {**cfg["trainer"], **mutation}}
        with pytest.raises(ValueError, match=match):
            policy.validate_run_policy(mutated, mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Banks schedule enforcement: must run initially (0) and every outer (every=1, start<=1).
    bad_banks = _formal_cfg(tmp_path / "store", extra_eval={"schedules": {"banks": {"at": [], "every": 1, "start": 1}}})
    with pytest.raises(ValueError, match="initially"):
        policy.validate_run_policy(bad_banks, mode="formal")
    bad_every = _formal_cfg(
        tmp_path / "store",
        extra_eval={"schedules": {"banks": {"at": [0], "every": 2, "start": 1}}},
    )
    with pytest.raises(ValueError, match="every outer"):
        policy.validate_run_policy(bad_every, mode="formal")
    bad_start = _formal_cfg(
        tmp_path / "store",
        extra_eval={"schedules": {"banks": {"at": [0], "every": 1, "start": 2}}},
    )
    with pytest.raises(ValueError, match="every outer"):
        policy.validate_run_policy(bad_start, mode="formal")

    # Tmp mode checks.
    tmp_exp = paths.model_dir("smoke-check", tmp=True)
    tmp_cfg = {
        "hydra": {"run": {"dir": str(tmp_exp / "logs")}},
        "trainer": {
            "logger": ["console"],
            "default_local_dir": str(tmp_exp / "ckpts"),
            "rollout_data_dir": str(tmp_exp / "rollouts"),
            "validation_data_dir": str(tmp_exp / "validation"),
        },
    }
    policy.validate_run_policy(tmp_cfg, mode="tmp")

    with pytest.raises(ValueError, match="swanlab"):
        policy.validate_run_policy(
            {**tmp_cfg, "trainer": {**tmp_cfg["trainer"], "logger": ["console", "swanlab"]}},
            mode="tmp",
        )
    with pytest.raises(ValueError, match="console logger only"):
        policy.validate_run_policy(
            {**tmp_cfg, "trainer": {**tmp_cfg["trainer"], "logger": ["console", "file"]}},
            mode="tmp",
        )
    with pytest.raises(ValueError, match="must be under"):
        policy.validate_run_policy(
            {**tmp_cfg, "hydra": {"run": {"dir": str(tmp_path / "outside")}}},
            mode="tmp",
        )
    with pytest.raises(ValueError, match="must be under"):
        policy.validate_run_policy(
            {**tmp_cfg, "trainer": {**tmp_cfg["trainer"], "validation_data_dir": str(tmp_path / "outside")}},
            mode="tmp",
        )


def test_policy_strict_target_option_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    store = tmp_path / "store"

    # EvaluationCoordinator must NOT silently strip heldout_cadence, compact_panel, or branch_start_update.
    for extra in (
        {"heldout_cadence": "outer"},
        {"compact_panel": "panel.json"},
        {"branch_start_update": 480},
        {"unknown_extra_field": 123},
    ):
        bad = _formal_cfg(store, target=policy.COORDINATOR_TARGET, extra_eval=extra)
        with pytest.raises(ValueError, match="Unknown EvaluationConfig fields"):
            policy.validate_run_policy(bad, mode="formal")

    # PerInnerReadout accepts outer by default and explicit outer.
    per_inner_default = _formal_cfg(store, target=policy.PER_INNER_TARGET)
    policy.validate_run_policy(per_inner_default, mode="formal")
    per_inner_outer = _formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={"heldout_cadence": "outer"})
    policy.validate_run_policy(per_inner_outer, mode="formal")

    # PerInnerReadout rejects inner unless allow_inner_readout=True.
    per_inner_inner = _formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={"heldout_cadence": "inner"})
    with pytest.raises(ValueError, match="allow_inner_readout"):
        policy.validate_run_policy(per_inner_inner, mode="formal")
    policy.validate_run_policy(per_inner_inner, mode="formal", allow_inner_readout=True)

    # PerInnerReadout explicitly rejects retired options and unknown options.
    for retired_key in ("compact_panel", "branch_start_update"):
        retired_cfg = _formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={retired_key: "x"})
        with pytest.raises(ValueError, match="Retired PerInnerReadout options"):
            policy.validate_run_policy(retired_cfg, mode="formal")

    unknown_cfg = _formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={"bogus_option": True})
    with pytest.raises(ValueError, match="Unknown EvaluationConfig fields"):
        policy.validate_run_policy(unknown_cfg, mode="formal")


def test_compose_training_config_preserves_hydra_defaults_and_mapping(tmp_path: Path) -> None:
    extra = tmp_path / "extra_search"
    extra.mkdir()
    (extra / "shared.yaml").write_text("base_lr: 1.0e-6\ntrainer:\n  lr_copy: ${base_lr}\n", encoding="utf-8")

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    yaml_path = cfg_dir / "exp.yaml"
    yaml_path.write_text(
        f"hydra:\n  searchpath:\n    - file://{extra}\n  run:\n    dir: {tmp_path}/logs/${{tag}}\n"
        "defaults:\n  - shared\n  - _self_\n"
        "tag: alpha\n"
        "env_token: ${oc.env:TEST_COMPOSE_TOKEN,unset}\n",
        encoding="utf-8",
    )

    resolved = policy.compose_training_config(
        yaml_path,
        overrides=["tag=beta", "base_lr=2.0e-6"],
        env={"TEST_COMPOSE_TOKEN": "bound-value"},
    )
    assert resolved["base_lr"] == pytest.approx(2e-6)
    assert resolved["trainer"]["lr_copy"] == pytest.approx(2e-6)
    assert resolved["env_token"] == "bound-value"
    assert resolved["hydra"]["run"]["dir"] == f"{tmp_path}/logs/beta"

    # In-memory mapping composition does not mutate caller dict and resolves interpolations.
    source = {"a": 3, "b": "${a}", "nested": {"env_v": "${oc.env:INMEM_VAL}"}}
    composed_mem = policy.compose_training_config(source, overrides=["a=9"], env={"INMEM_VAL": "ok"})
    assert composed_mem == {"a": 9, "b": 9, "nested": {"env_v": "ok"}}
    assert source["a"] == 3
    assert "hydra" not in composed_mem


@pytest.mark.parametrize("profile", sorted(policy.SMOKE_PROFILES))
def test_smoke_profile_config_and_real_pkg_reward_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    cfg = policy.smoke_profile_config(
        profile,
        name=f"smoke-{profile}",
        student_model=tmp_path / "student",
        teacher_model=tmp_path / "teacher",
    )
    policy.validate_run_policy(cfg, mode="tmp")
    assert cfg["trainer"]["logger"] == ["console"]
    assert Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.model_dir(f"smoke-{profile}", tmp=True))
    assert cfg["reward"]["custom_reward_function"] == {
        "path": policy.REWARD_PKG_PATH,
        "name": policy.REWARD_FUNC_NAME,
    }
    assert cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(tmp_path / "teacher")

    # Verify default teacher falls back to student when omitted.
    self_cfg = policy.smoke_profile_config(profile, name=f"self-{profile}", student_model=tmp_path / "student")
    assert self_cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(tmp_path / "student")

    with pytest.raises(ValueError, match="Unsupported smoke profile"):
        policy.smoke_profile_config("nonexistent", name="bad", student_model="s")


def test_real_pkg_reward_module_load() -> None:
    module = load_module(policy.REWARD_PKG_PATH)
    fn = getattr(module, policy.REWARD_FUNC_NAME)
    assert callable(fn)
    extern_fn = load_extern_object(policy.REWARD_PKG_PATH, policy.REWARD_FUNC_NAME)
    assert extern_fn is fn


# ---------------------------------------------------------------------------
# checkpoints.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [2, 4])
def test_validate_checkpoint_arbitrary_world_size_and_model_only(tmp_path: Path, world_size: int) -> None:
    full_ckpt = _make_full_ckpt(
        tmp_path / f"ws{world_size}" / "global_step_5",
        global_step=5,
        update=40,
        world_size=world_size,
        with_critic=True,
    )
    state = checkpoints.validate_checkpoint(full_ckpt)
    assert state["actor_optimizer_step"] == 40
    assert checkpoints.checkpoint_update(full_ckpt) == 40

    # Empty shard fails validation.
    (full_ckpt / "actor" / f"optim_world_size_{world_size}_rank_{world_size - 1}.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete or empty actor optim shards"):
        checkpoints.validate_checkpoint(full_ckpt)

    # Model-only snapshot validation succeeds for arbitrary world_size.
    snap = _make_model_only_ckpt(
        tmp_path / f"snap{world_size}" / "global_step_2",
        update=16,
        world_size=world_size,
        global_step=2,
    )
    snap_state = checkpoints.validate_checkpoint(snap)
    assert snap_state == {"kind": "model_only", "actor_optimizer_step": 16, "global_step": 2}

    # Global step disagreement fails.
    (snap / "snapshot.json").write_text(json.dumps({"kind": "model_only", "applied_update": 16, "global_step": 99}))
    with pytest.raises(ValueError, match="outer step disagree"):
        checkpoints.validate_checkpoint(snap)

    # Disagreement between trainer_state.json and snapshot.json fails checkpoint_update.
    conflict = _make_full_ckpt(
        tmp_path / f"conflict{world_size}" / "global_step_3", global_step=3, update=24, world_size=world_size
    )
    (conflict / "snapshot.json").write_text(json.dumps({"kind": "full", "applied_update": 25}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        checkpoints.checkpoint_update(conflict)


def test_model_inventory_and_drift_detection(tmp_path: Path) -> None:
    hf_dir = _make_hf_model(tmp_path / "hf")
    assert checkpoints.has_hf_weights(hf_dir)
    inv1 = checkpoints.model_inventory(hf_dir)
    assert [entry[0] for entry in inv1] == ["config.json", "model.safetensors"]
    assert all(len(entry) == 4 for entry in inv1)

    # Replace model.safetensors atomically with same size -> new inode must trigger drift.
    tmp_file = hf_dir / "model.safetensors.new"
    tmp_file.write_bytes(b"hf-weights")
    os.replace(tmp_file, hf_dir / "model.safetensors")
    inv2 = checkpoints.model_inventory(hf_dir)
    assert inv2 != inv1

    # Empty safetensors fails has_hf_weights.
    (hf_dir / "model.safetensors").write_bytes(b"")
    assert not checkpoints.has_hf_weights(hf_dir)


def test_resolve_publish_and_fork_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ckpts = tmp_path / "ckpts"
    c1 = _make_model_only_ckpt(ckpts / "global_step_2", update=16, world_size=2, global_step=2)
    c2 = _make_full_ckpt(ckpts / "global_step_5", global_step=5, update=40, world_size=2)

    published = checkpoints.publish_checkpoints(ckpts)
    assert published == {16: c1.resolve(), 40: c2.resolve()}
    assert checkpoints.resolve_checkpoint(ckpts / "u16") == c1.resolve()
    assert checkpoints.resolve_checkpoint(ckpts / "u40") == c2.resolve()

    # Fork full checkpoint via u40 alias.
    forked = checkpoints.fork_checkpoint(
        ckpts / "u40",
        tmp_path / "forked" / "u40",
        expected_update=40,
        target_total_steps=80,
    )
    assert forked.name == "global_step_5"
    assert checkpoints.resolve_checkpoint(tmp_path / "forked" / "u40") == forked.resolve()
    assert (c2 / "data.pt").stat().st_ino == (forked / "data.pt").stat().st_ino
    assert json.loads((forked / "reuse_control.json").read_text())["budget"]["total"] == 80
    assert json.loads((c2 / "reuse_control.json").read_text())["budget"]["total"] == 40

    # Forking a model-only snapshot is rejected.
    with pytest.raises(ValueError, match="model-only"):
        checkpoints.fork_checkpoint(ckpts / "u16", tmp_path / "fork_snap")

    # Hardlink failure leaves zero staging residue.
    monkeypatch.setattr(checkpoints.os, "link", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        checkpoints.fork_checkpoint(c2, tmp_path / "failed_fork")
    assert not (tmp_path / "failed_fork").exists()
    assert not list(tmp_path.glob(".failed_fork.*"))


def test_export_hf_and_source_shard_drift_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = _make_full_ckpt(tmp_path / "ckpts" / "global_step_3", global_step=3, update=24, world_size=2)

    def fake_merge(cmd: list[str], **kwargs) -> None:
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        target = Path(cmd[cmd.index("--target_dir") + 1])
        _make_hf_model(target)

    monkeypatch.setattr(checkpoints.subprocess, "run", fake_merge)

    # Default canonical target is <src>/hf.
    out = checkpoints.export_hf(src)
    assert out == src / "hf"
    assert checkpoints.is_hf_export_complete(src, out)

    # Idempotent call succeeds without invoking merge again.
    monkeypatch.setattr(checkpoints.subprocess, "run", Mock(side_effect=AssertionError("should not re-merge")))
    assert checkpoints.export_hf(src, out) == out

    # Modifying a source shard invalidates completion and blocks blind reuse.
    (src / "actor" / "model_world_size_2_rank_0.pt").write_bytes(b"mutated-weights")
    assert not checkpoints.is_hf_export_complete(src, out)
    with pytest.raises(ValueError, match="Incomplete or unbound existing HF export"):
        checkpoints.export_hf(src, out)


def test_verify_scheduled_checkpoints_all_modes(tmp_path: Path) -> None:
    # 1. Explicit update_budget.save_at + terminal recoverability.
    ckpts1 = tmp_path / "case1"
    _make_model_only_ckpt(ckpts1 / "global_step_2", update=16, world_size=2, global_step=2)
    _make_model_only_ckpt(ckpts1 / "global_step_6", update=48, world_size=2, global_step=6)
    trainer_cfg1 = {
        "save_freq": 1,
        "update_budget": {"total": 80, "eval_every": 16, "save_every": 16, "save_at": [16, 48]},
    }
    with pytest.raises(ValueError, match="Expected one saved checkpoint for u80"):
        checkpoints.verify_scheduled_checkpoints(trainer_cfg1, ckpts1)

    # Terminal checkpoint as model_only must be rejected (requires trainer_state.json).
    _make_model_only_ckpt(ckpts1 / "global_step_10", update=80, world_size=2, global_step=10)
    with pytest.raises(ValueError, match="lacks full recovery state"):
        checkpoints.verify_scheduled_checkpoints(trainer_cfg1, ckpts1)

    # Replace terminal with full recovery checkpoint -> passes.
    (ckpts1 / "global_step_10" / "snapshot.json").unlink()
    _make_full_ckpt(ckpts1 / "global_step_10", global_step=10, update=80, world_size=2)
    res1 = checkpoints.verify_scheduled_checkpoints(trainer_cfg1, ckpts1)
    assert res1["expected"] == [16, 48, 80]
    assert res1["terminal_update"] == 80

    # 2. Empty save_at: only terminal update is expected and must be recoverable.
    ckpts2 = tmp_path / "case2"
    _make_full_ckpt(ckpts2 / "global_step_4", global_step=4, update=32, world_size=2)
    res2 = checkpoints.verify_scheduled_checkpoints(
        {"save_freq": 1, "update_budget": {"total": 32, "eval_every": 16, "save_every": 16, "save_at": []}},
        ckpts2,
    )
    assert res2["expected"] == [32]

    # 3. Periodic update_budget (save_at absent): expects save_every multiples + total.
    ckpts3 = tmp_path / "case3"
    _make_model_only_ckpt(ckpts3 / "global_step_2", update=20, world_size=2, global_step=2)
    _make_full_ckpt(ckpts3 / "global_step_5", global_step=5, update=40, world_size=2)
    res3 = checkpoints.verify_scheduled_checkpoints(
        {"save_freq": 1, "update_budget": {"total": 40, "eval_every": 20, "save_every": 20}},
        ckpts3,
    )
    assert res3["expected"] == [20, 40]

    # 4. Standard step-based periodic save_freq without update_budget.
    ckpts4 = tmp_path / "case4"
    _make_model_only_ckpt(ckpts4 / "global_step_2", update=2, world_size=2, global_step=2)
    _make_model_only_ckpt(ckpts4 / "global_step_4", update=4, world_size=2, global_step=4)
    _make_full_ckpt(ckpts4 / "global_step_5", global_step=5, update=5, world_size=2, with_reuse=False)
    res4 = checkpoints.verify_scheduled_checkpoints({"save_freq": 2, "total_training_steps": 5}, ckpts4)
    assert res4["expected"] == [2, 4, 5]
    assert res4["terminal_update"] == 5

    # 5. Disabled save_freq=-1 with no save_at passes; with nonempty save_at fails.
    res5 = checkpoints.verify_scheduled_checkpoints({"save_freq": -1}, tmp_path / "empty")
    assert res5["mode"] == "disabled" and res5["expected"] == []
    with pytest.raises(ValueError, match="save_freq <= 0"):
        checkpoints.verify_scheduled_checkpoints(
            {"save_freq": -1, "update_budget": {"total": 40, "save_at": [20]}},
            tmp_path / "empty",
        )


def test_train_complete_binding_match_and_mismatch_rejection(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    cfg = {"trainer": {"total_training_steps": 80, "save_freq": 20}, "lr": 1e-6}
    binding = checkpoints.train_complete_binding("exp-a", cfg, 80)

    # Legacy/unmatched TRAIN_COMPLETE existence alone is NEVER enough.
    exp_dir.mkdir()
    (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).write_text(json.dumps({"final_update": 80}), encoding="utf-8")
    assert not checkpoints.is_train_complete(exp_dir, expected_binding=binding)

    # Atomic write with exact binding matches.
    marker = checkpoints.write_train_complete(exp_dir, binding=binding, swanlab_url="https://swanlab.cn/run/1")
    assert marker.is_file()
    assert checkpoints.is_train_complete(exp_dir, expected_binding=binding)

    # Any change to config, exp_name, or final_update invalidates the binding.
    diff_cfg = checkpoints.train_complete_binding("exp-a", {**cfg, "lr": 2e-6}, 80)
    diff_name = checkpoints.train_complete_binding("exp-b", cfg, 80)
    diff_update = checkpoints.train_complete_binding("exp-a", cfg, 160)
    assert not checkpoints.is_train_complete(exp_dir, expected_binding=diff_cfg)
    assert not checkpoints.is_train_complete(exp_dir, expected_binding=diff_name)
    assert not checkpoints.is_train_complete(exp_dir, expected_binding=diff_update)


def test_keep_model_snapshots_infers_world_size_and_preserves_optimizer_at(tmp_path: Path) -> None:
    ckpts = tmp_path / "ckpts"
    u8 = _make_full_ckpt(ckpts / "global_step_1", global_step=1, update=8, world_size=4)
    u16 = _make_full_ckpt(ckpts / "global_step_2", global_step=2, update=16, world_size=4)
    u32 = _make_full_ckpt(ckpts / "global_step_4", global_step=4, update=32, world_size=4)
    (ckpts / "latest_checkpointed_iteration.txt").write_text("4\n", encoding="utf-8")

    cb = checkpoints.KeepModelSnapshots(
        config=OmegaConf.create({"trainer": {"reuse_control": {"mode": "fixed"}, "preserve_optimizer_at": [16]}}),
    )
    with pytest.raises(ValueError, match="synchronous"):
        cb.on_save(SimpleNamespace(config=cb.config), 4, str(u32), async_save=True)

    cb.on_save(SimpleNamespace(config=cb.config), 4, str(u32), async_save=False)

    # u8 was demoted to model_only: optimizer/extra_state/data.pt/trainer_state removed, model shards retained.
    assert json.loads((u8 / "snapshot.json").read_text()) == {
        "kind": "model_only",
        "applied_update": 8,
        "global_step": 1,
    }
    assert not (u8 / "trainer_state.json").exists()
    assert not (u8 / "data.pt").exists()
    assert not list((u8 / "actor").glob("optim_*"))
    assert len(list((u8 / "actor").glob("model_world_size_4_rank_*.pt"))) == 4
    assert checkpoints.validate_checkpoint(u8)["actor_optimizer_step"] == 8

    # u16 was in preserve_optimizer_at=(16,): full recovery state MUST remain intact!
    assert (u16 / "trainer_state.json").is_file()
    assert (u16 / "data.pt").is_file()
    assert len(list((u16 / "actor").glob("optim_world_size_4_rank_*.pt"))) == 4
    assert len(list((u16 / "actor").glob("extra_state_world_size_4_rank_*.pt"))) == 4
    assert checkpoints.validate_checkpoint(u16)["actor_optimizer_step"] == 16

    # u32 (newly committed) stays full with snapshot.json kind=full.
    assert json.loads((u32 / "snapshot.json").read_text()) == {"kind": "full", "global_step": 4, "applied_update": 32}
    assert checkpoints.validate_checkpoint(u32)["actor_optimizer_step"] == 32

    # Incomplete new checkpoint refuses to prune older state.
    u40 = _make_full_ckpt(ckpts / "global_step_5", global_step=5, update=40, world_size=4)
    (u40 / "actor" / "optim_world_size_4_rank_3.pt").unlink()
    (ckpts / "latest_checkpointed_iteration.txt").write_text("5\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Incomplete new checkpoint"):
        cb.on_save(SimpleNamespace(config=cb.config), 5, str(u40), async_save=False)
    # u32 must remain completely untouched after aborted retention!
    assert (u32 / "trainer_state.json").is_file()
    assert len(list((u32 / "actor").glob("optim_world_size_4_rank_*.pt"))) == 4


# ---------------------------------------------------------------------------
# callbacks.py tests
# ---------------------------------------------------------------------------


def test_per_inner_readout_cadence_rejection_and_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_options: list[dict] = []

    def fake_super_init(self, *, config, options):
        captured_options.append(dict(options))
        self.config = config
        self.options = options
        self.pending_events = {}
        self.completed = set()
        self.pending_outer = 0
        self.before_sync = False

    monkeypatch.setattr(EvaluationCoordinator, "__init__", fake_super_init)

    # Retired options rejected before super().__init__.
    for retired in ("compact_panel", "branch_start_update"):
        with pytest.raises(ValueError, match="Retired PerInnerReadout options"):
            callbacks.PerInnerReadout(config={}, options={retired: "bad"})

    with pytest.raises(ValueError, match="heldout_cadence"):
        callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "every_token"})

    # Default outer cadence.
    outer_cb = callbacks.PerInnerReadout(config={}, options={"output": "out"})
    assert outer_cb.heldout_cadence == "outer"
    assert outer_cb.requires_optimizer_update_readout is False
    assert outer_cb.requires_full_vocab_readout is True
    assert captured_options[-1] == {"output": "out"}

    # Outer cadence skips on_optimizer_update and runs on_before_weight_sync.
    validate_calls: list[int] = []
    monkeypatch.setattr(
        outer_cb,
        "validate",
        lambda trainer, **kw: validate_calls.append(outer_cb.pending_outer) or {"ok": 1.0},
    )
    trainer_stub = SimpleNamespace(actor_optimizer_step=12, global_steps=3, reuse_controller=SimpleNamespace(current=4))
    assert outer_cb.on_optimizer_update(trainer_stub) == {}
    assert outer_cb.on_before_weight_sync(trainer_stub, batch=None, outer=3) == {"ok": 1.0}
    assert validate_calls == [3]

    # Inner cadence sets requires_optimizer_update_readout=True, skips on_before_weight_sync, finishes event.
    inner_cb = callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "inner", "output": "out"})
    assert inner_cb.heldout_cadence == "inner"
    assert inner_cb.requires_optimizer_update_readout is True
    assert inner_cb.requires_full_vocab_readout is True
    assert inner_cb.on_before_weight_sync(trainer_stub, batch=None, outer=3) == {}

    finished_events: list[dict] = []
    event_stub = SimpleNamespace(finish=lambda *, metadata: finished_events.append(metadata))

    def fake_validate(trainer, **kw):
        inner_cb.pending_events[inner_cb.pending_outer] = (event_stub, {"m": 1})
        return {"eval/rkl": 0.25}

    monkeypatch.setattr(inner_cb, "validate", fake_validate)
    metrics = inner_cb.on_optimizer_update(trainer_stub)
    assert metrics["eval/rkl"] == 0.25
    assert metrics["step/inner"] == 4.0
    assert metrics["step/reuse"] == 4.0
    assert metrics["step/rollout_batch"] == 3.0
    assert 12 in inner_cb.completed
    assert finished_events == [{"m": 1}]

    # _UpdateTracking remaps step to step/optimizer and falls back to step when absent.
    logged: list[tuple[dict, int, object]] = []
    raw_logger = SimpleNamespace(
        marker="raw",
        log=lambda *, data, step, backend=None: logged.append((dict(data), step, backend)),
    )
    wrapped = callbacks._UpdateTracking(raw_logger)
    assert wrapped.marker == "raw"
    wrapped.log({"step/optimizer": 42, "loss": 0.1}, step=5, backend=["swanlab"])
    wrapped.log({"loss": 0.2}, step=7)
    assert logged == [
        ({"step/optimizer": 42, "loss": 0.1}, 42, ["swanlab"]),
        ({"loss": 0.2}, 7, None),
    ]

    # validate() wraps trainer.logger in _UpdateTracking exactly once.
    super_validate_calls: list[object] = []
    monkeypatch.setattr(
        EvaluationCoordinator,
        "validate",
        lambda self, trainer, **kw: super_validate_calls.append(trainer.logger) or {},
    )
    wrap_cb = callbacks.PerInnerReadout(config={}, options={"output": "out"})
    trainer_with_logger = SimpleNamespace(logger=raw_logger)
    wrap_cb.validate(trainer_with_logger)
    first_wrapped = trainer_with_logger.logger
    assert isinstance(first_wrapped, callbacks._UpdateTracking)
    wrap_cb.validate(trainer_with_logger)
    assert trainer_with_logger.logger is first_wrapped
    assert len(super_validate_calls) == 2


# ---------------------------------------------------------------------------
# runtime.py tests
# ---------------------------------------------------------------------------


def test_exclusive_lock_preserves_content_and_blocks_contenders(tmp_path: Path) -> None:
    lock_file = tmp_path / "nested" / "dir" / "pool.lock"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text("existing-payload\n", encoding="utf-8")

    with runtime.exclusive_lock(lock_file) as acquired:
        assert acquired == lock_file
        assert lock_file.read_text(encoding="utf-8") == "existing-payload\n"
        with lock_file.open("a+", encoding="utf-8") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    # Lock is cleanly released after exiting the context manager.
    with lock_file.open("a+", encoding="utf-8") as contender:
        fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(contender.fileno(), fcntl.LOCK_UN)
    assert lock_file.read_text(encoding="utf-8") == "existing-payload\n"


def test_clean_ray_env_and_detect_vllm_plugins(tmp_path: Path) -> None:
    env = {
        "RAY_ADDRESS": "10.0.0.1:6379",
        "RAY_ADDRESS_FOO": "bar",
        "RAY_NAMESPACE": "ns",
        "RAY_JOB_ID": "job1",
        "KEEP_ME": "yes",
    }
    preserved = runtime.clean_ray_env(dict(env), local_guard=True)
    assert preserved == env

    cleaned = runtime.clean_ray_env(dict(env), local_guard=False)
    assert cleaned == {"KEEP_ME": "yes"}

    fusion_dir = _make_hf_model(tmp_path / "fusion", architectures=["Qwen2MirrorOPDFusionForCausalLM"])
    plain_dir = _make_hf_model(tmp_path / "plain", architectures=["Qwen2ForCausalLM"])
    yaml_cfg = tmp_path / "train.yaml"
    yaml_cfg.write_text("vllm_plugin: mirroropd_fusion\n", encoding="utf-8")

    assert runtime.detect_vllm_plugins(fusion_dir) == "mirroropd_fusion"
    assert runtime.detect_vllm_plugins(plain_dir) == ""
    assert runtime.detect_vllm_plugins(yaml_cfg) == "mirroropd_fusion"
    assert runtime.detect_vllm_plugins(None) == ""

    target_env: dict[str, str] = {}
    runtime.apply_runtime_env(fusion_dir, env=target_env)
    assert target_env["VLLM_PLUGINS"] == "mirroropd_fusion"
    assert target_env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_resolve_python_env_overrides_and_reexec_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = tmp_path / "src_venv"
    dst = tmp_path / "dst_venv"
    (src / "bin").mkdir(parents=True)
    (src / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (src / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    env = {"MIRROROPD_VENV_SRC": str(src), "MIRROROPD_VENV_DST": str(dst)}
    assert runtime.default_venv_src(env) == src
    assert runtime.default_venv_dst(env) == dst

    disabled_env = {**env, "MIRROROPD_DISABLE_LOCAL_VENV": "1"}
    assert runtime.resolve_python(env=disabled_env) == Path(sys.executable)

    # Pre-populate matching local venv stamp so resolve_python returns dst without rsync.
    (dst / "bin").mkdir(parents=True)
    (dst / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (dst / ".sync_stamp").write_text(runtime._build_venv_stamp(src) + "\n", encoding="utf-8")
    assert runtime.resolve_python(env=env) == dst / "bin" / "python"

    # Verify maybe_reexec_local_venv sets BOTH MIRROROPD_LOCAL_VENV_ACTIVE and MIRROROPD_LOCAL_VENV_REEXEC.
    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.delenv("MIRROROPD_LOCAL_VENV_ACTIVE", raising=False)
    monkeypatch.setattr(runtime, "resolve_python", lambda: dst / "bin" / "python")
    monkeypatch.setattr(runtime.os, "execve", lambda exe, argv, e: exec_calls.append((exe, list(argv), dict(e))))

    assert runtime.maybe_reexec_local_venv(["export", "--src", "x"], no_local_venv=True) is False
    assert exec_calls == []

    assert runtime.maybe_reexec_local_venv(["export", "--src", "x"], no_local_venv=False) is True
    assert len(exec_calls) == 1
    exe, cmd, reexec_env = exec_calls[0]
    assert exe == str(dst / "bin" / "python")
    assert cmd[:3] == [str(dst / "bin" / "python"), "-m", "examples.mirroropd.launchers.runtime"]
    assert reexec_env["MIRROROPD_LOCAL_VENV_ACTIVE"] == "1"
    assert reexec_env["MIRROROPD_LOCAL_VENV_REEXEC"] == "1"


def test_runtime_cli_export_checks_export_source_receipt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = _make_full_ckpt(tmp_path / "ckpts" / "global_step_2", global_step=2, update=16, world_size=2)
    dst = tmp_path / "out_hf"
    _make_hf_model(dst)  # Has weights, but NO export_source.json!

    export_calls: list[tuple[Path, Path]] = []
    monkeypatch.setattr(checkpoints, "export_hf", lambda s, d: export_calls.append((Path(s), Path(d))) or Path(d))

    # Must NOT skip when export_source.json is missing, even though weights exist.
    rc = runtime.main(["--no-local-venv", "export", "--src", str(src), "--dst", str(dst)])
    assert rc == 0
    assert export_calls == [(src, dst)]

    # Once receipt matches current shards, --skip-if-done skips export.
    export_calls.clear()
    (dst / "export_source.json").write_text(json.dumps(checkpoints._export_manifest(src)), encoding="utf-8")
    rc2 = runtime.main(["--no-local-venv", "export", "--src", str(src), "--dst", str(dst)])
    assert rc2 == 0
    assert export_calls == []


def test_runtime_cli_train_checks_completion_binding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    exp_dir = paths.model_dir("rt-smoke", tmp=True)
    cfg_yaml = tmp_path / "smoke.yaml"
    cfg_yaml.write_text(
        "trainer:\n"
        "  logger: [console]\n"
        "  total_training_steps: 2\n"
        f"  default_local_dir: {exp_dir}/ckpts\n"
        f"  rollout_data_dir: {exp_dir}/rollouts\n",
        encoding="utf-8",
    )

    from examples.mirroropd.launchers import train

    train_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(train, "run_train", lambda name, cfg, **kw: train_calls.append((name, dict(cfg))) or exp_dir)

    # Stale/bare TRAIN_COMPLETE must NOT cause skip.
    exp_dir.mkdir(parents=True)
    (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).write_text('{"final_update": 2}\n', encoding="utf-8")
    assert (
        runtime.main(["--no-local-venv", "train", "--name", "rt-smoke", "--tmp", "--config-yaml", str(cfg_yaml)]) == 0
    )
    assert len(train_calls) == 1

    # Valid binding causes --skip-if-done to skip cleanly.
    train_calls.clear()
    composed = policy.compose_training_config(cfg_yaml)
    binding = checkpoints.train_complete_binding("rt-smoke", composed, 2)
    checkpoints.write_train_complete(exp_dir, binding=binding)
    assert (
        runtime.main(["--no-local-venv", "train", "--name", "rt-smoke", "--tmp", "--config-yaml", str(cfg_yaml)]) == 0
    )
    assert train_calls == []
