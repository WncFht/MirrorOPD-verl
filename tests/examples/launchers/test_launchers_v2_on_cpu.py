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
        "datasets": [
            {
                "name": "MATH-500",
                "domain": "math",
                "path": str(tmp_path / "questions.parquet"),
                "verifier": "math",
                "n": 1,
                "protocol": "public",
                "panel_ids": ["q0"],
            }
        ],
        "protocols": {"public": {"prompt_limit": 2048, "max_new_tokens": 4096}},
        "accuracy_enabled": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }
    if extra_eval:
        evaluation.update(extra_eval)
    return {
        "trainer": {
            "logger": ["console", "swanlab"],
            "use_v1": True,
            "val_before_train": True,
            "resume_mode": "disable",
            "test_freq": -1,
            "v1": {"trainer_mode": "sync"},
            "default_local_dir": str(tmp_path / "models" / "exp" / "ckpts"),
            "rollout_data_dir": str(tmp_path / "models" / "exp" / "rollouts"),
            "evaluation": evaluation,
        },
        "distillation": {"execution_mode": "shared_sync"},
        "actor_rollout_ref": {"model": {"path": "student"}, "rollout": {"n": 1}},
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


def test_policy_enforces_native_evaluation_coordinator_preconditions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    store = tmp_path / "store"

    for target in (policy.COORDINATOR_TARGET, policy.PER_INNER_TARGET):
        base = _formal_cfg(store, target=target)
        policy.validate_run_policy(base, mode="formal", env={"SWANLAB_MODE": "cloud"})

        # P0-2: val_before_train=False and non-disable resume_mode MUST be rejected!
        with pytest.raises(ValueError, match="val_before_train=True"):
            policy.validate_run_policy(
                {**base, "trainer": {**base["trainer"], "val_before_train": False}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )
        for bad_resume in ("auto", "resume_path", None):
            with pytest.raises(ValueError, match="resume_mode='disable'"):
                policy.validate_run_policy(
                    {**base, "trainer": {**base["trainer"], "resume_mode": bad_resume}},
                    mode="formal",
                    env={"SWANLAB_MODE": "cloud"},
                )
        with pytest.raises(ValueError, match="resume_from_path"):
            policy.validate_run_policy(
                {**base, "trainer": {**base["trainer"], "resume_from_path": "/tmp/ckpt"}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )
        with pytest.raises(ValueError, match="test_freq <= 0"):
            policy.validate_run_policy(
                {**base, "trainer": {**base["trainer"], "test_freq": 1}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )
        with pytest.raises(ValueError, match="trainer_mode='sync'"):
            policy.validate_run_policy(
                {**base, "trainer": {**base["trainer"], "v1": {"trainer_mode": "separate_async"}}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )
        with pytest.raises(ValueError, match="execution_mode='shared_sync'"):
            policy.validate_run_policy(
                {**base, "distillation": {"execution_mode": "standalone"}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )
        with pytest.raises(ValueError, match="rollout.n=1"):
            policy.validate_run_policy(
                {**base, "actor_rollout_ref": {"model": {"path": "student"}, "rollout": {"n": 2}}},
                mode="formal",
                env={"SWANLAB_MODE": "cloud"},
            )

        # Native preconditions also enforced if EvaluationCoordinator/PerInnerReadout is configured in tmp mode.
        tmp_exp = paths.model_dir("tmp-eval-precond", tmp=True)
        tmp_with_eval = {
            "trainer": {
                "logger": ["console"],
                "default_local_dir": str(tmp_exp / "ckpts"),
                "rollout_data_dir": str(tmp_exp / "rollouts"),
                "val_before_train": False,
                "resume_mode": "auto",
                "evaluation": base["trainer"]["evaluation"],
            }
        }
        with pytest.raises(ValueError, match="val_before_train=True"):
            policy.validate_run_policy(tmp_with_eval, mode="tmp")


def test_p0_runs_formal_configs_and_fresh_fork_continuation_match_coordinator_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples.mirroropd.research.studies.offline_fkl import p0_runs
    from verl.trainer.evaluation.checkpoint import validate_checkpoint_policy
    from verl.trainer.evaluation.config import EvaluationConfig
    from verl.trainer.evaluation.generation_contract import require_current_generation
    from verl.trainer.ppo.readout_callback import readout_definition
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))
    _make_hf_model(p0_runs.b3_weak_hf())
    _make_hf_model(p0_runs.b3_strong_hf())

    for arm in p0_runs.select_p0_arms("all"):
        cfg = p0_runs.build_p0_arm_config(arm, mode="formal", validate_distillation=True, validate_policy=True)
        assert cfg["trainer"]["val_before_train"] is True
        assert cfg["trainer"]["resume_mode"] == "disable"
        assert cfg["trainer"]["resume_from_path"] is None
        assert cfg["trainer"]["test_freq"] == -1
        assert cfg["actor_rollout_ref"]["rollout"]["n"] == 1

        oc = OmegaConf.create(cfg)
        # Verify real verl PPO validation + EvaluationCoordinator preconditions!
        validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))
        cb_cls, cb_opts = readout_definition(oc)
        assert cb_cls is EvaluationCoordinator
        require_current_generation(oc, independent_engine=True)
        parsed_eval = EvaluationConfig.parse(cb_opts)
        assert oc.trainer.v1.trainer_mode == "sync" and oc.distillation.execution_mode == "shared_sync"
        assert oc.trainer.test_freq <= 0 and oc.trainer.get("resume_mode", "disable") == "disable"
        assert oc.trainer.val_before_train and oc.actor_rollout_ref.rollout.n == 1
        validate_checkpoint_policy(oc, final_export=parsed_eval.final_export)

        # Trying to force incompatible resume_mode or val_before_train=false via overrides MUST fail policy!
        with pytest.raises(ValueError, match="resume_mode='disable'"):
            p0_runs.build_p0_arm_config(arm, mode="formal", overrides=["trainer.resume_mode=auto"])
        with pytest.raises(ValueError, match="val_before_train=True"):
            p0_runs.build_p0_arm_config(arm, mode="formal", overrides=["trainer.val_before_train=false"])

    # Explicit --resume-from fresh-fork continuation: accepts HF or exported FSDP, rejects unexported FSDP.
    ckpt_dir = _make_full_ckpt(tmp_path / "parent_run" / "ckpts" / "global_step_1", global_step=1, update=16)
    arm0 = p0_runs.select_p0_arms("weak_rkl")[0]
    with pytest.raises(ValueError, match="exported HF checkpoint"):
        p0_runs.build_p0_arm_config(arm0, mode="formal", exp_name_override="p0-fork", resume_from=ckpt_dir)

    exported_hf = _make_hf_model(checkpoints.canonical_hf_dir(ckpt_dir))
    (exported_hf / "export_source.json").write_text(
        json.dumps(checkpoints._export_manifest(ckpt_dir)), encoding="utf-8"
    )
    fork_cfg = p0_runs.build_p0_arm_config(arm0, mode="formal", exp_name_override="p0-fork", resume_from=ckpt_dir)
    assert fork_cfg["actor_rollout_ref"]["model"]["path"] == str(exported_hf.resolve())
    assert fork_cfg["trainer"]["val_before_train"] is True
    assert fork_cfg["trainer"]["resume_mode"] == "disable"
    assert fork_cfg["trainer"]["resume_from_path"] is None

    # CLI prepare-runs --resume-from requires single arm and --run-suffix.
    with pytest.raises(ValueError, match="single P0 arm"):
        p0_runs.cmd_prepare_runs(
            p0_runs.build_parser().parse_args(
                [
                    "prepare-runs",
                    "--arms",
                    "all",
                    "--resume-from",
                    str(exported_hf),
                    "--run-suffix",
                    "cont1",
                    "--dry-run",
                ]
            )
        )
    with pytest.raises(ValueError, match="--run-suffix"):
        p0_runs.cmd_prepare_runs(
            p0_runs.build_parser().parse_args(
                ["prepare-runs", "--arms", "weak_rkl", "--resume-from", str(exported_hf), "--dry-run"]
            )
        )
    manifest = p0_runs.cmd_prepare_runs(
        p0_runs.build_parser().parse_args(
            [
                "prepare-runs",
                "--arms",
                "weak_rkl",
                "--resume-from",
                str(ckpt_dir),
                "--run-suffix",
                "cont1",
                "--dry-run",
            ]
        )
    )
    assert manifest[0]["continuation_mode"] == "fresh_fork"
    assert manifest[0]["init_hf_path"] == str(exported_hf.resolve())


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
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.workers.config.execution import prepare_execution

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
    assert cfg["data"]["train_files"] == [str(paths.data_root() / "math" / "DAPO" / "train.parquet")]
    assert cfg["data"]["val_files"] == [str(paths.data_root() / "math" / "MATH-500" / "test.parquet")]
    assert all("gsm8k" not in str(p) for p in (*cfg["data"]["train_files"], *cfg["data"]["val_files"]))
    assert cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(tmp_path / "teacher")

    # P0-3: Verify canonical PPO base composition and real verl PPO preflight contract!
    oc = OmegaConf.create(cfg)
    assert "reward_model" in cfg["reward"]
    assert oc.reward.reward_model.enable is False
    assert isinstance(oc.reward.reward_model.rollout.full_determinism, bool)
    assert isinstance(oc.actor_rollout_ref.rollout.full_determinism, bool)
    assert "transfer_queue" in cfg and isinstance(oc.transfer_queue.enable, bool)
    assert oc.actor_rollout_ref.rollout.prompt_length == 256
    assert oc.actor_rollout_ref.rollout.response_length == 128
    assert "ray_kwargs" in cfg and "global_profiler" in cfg and "skip" in cfg
    prepare_execution(oc)
    validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))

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

    # Default outer cadence delegates cleanly to native EvaluationCoordinator.on_before_weight_sync.
    before_sync_calls: list[tuple[str, int, object]] = []

    def fake_super_before_sync(self, trainer, batch, outer):
        before_sync_calls.append((self.heldout_cadence, outer, batch))
        self.pending_outer = outer
        self.before_sync = True
        try:
            return self.validate(trainer, live_payload_bytes=128)
        finally:
            self.before_sync = False

    monkeypatch.setattr(EvaluationCoordinator, "on_before_weight_sync", fake_super_before_sync)

    outer_cb = callbacks.PerInnerReadout(config={}, options={"output": "out"})
    assert outer_cb.heldout_cadence == "outer"
    assert outer_cb.requires_optimizer_update_readout is False
    assert outer_cb.requires_full_vocab_readout is True
    assert captured_options[-1] == {"output": "out"}

    validate_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        EvaluationCoordinator,
        "validate",
        lambda self, trainer, live_payload_bytes=0, **kw: validate_calls.append(
            (self.pending_outer, live_payload_bytes)
        )
        or {"ok": 1.0},
    )
    trainer_stub = SimpleNamespace(actor_optimizer_step=12, global_steps=3, reuse_controller=SimpleNamespace(current=4))
    assert outer_cb.on_optimizer_update(trainer_stub) == {}
    batch_sentinel = object()
    assert outer_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=3) == {"ok": 1.0}
    assert before_sync_calls == [("outer", 3, batch_sentinel)]
    assert validate_calls == [(3, 128)]

    # Inner cadence: on_before_weight_sync runs native trajectory/history lifecycle while suppressing
    # duplicate outer validation, and on_optimizer_update tracks exact per-outer inner steps across
    # changing or shortened reuse schedules!
    inner_cb = callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "inner", "output": "out"})
    assert inner_cb.heldout_cadence == "inner"
    assert inner_cb.requires_optimizer_update_readout is True
    assert inner_cb.requires_full_vocab_readout is True

    validate_calls.clear()
    before_sync_calls.clear()
    finished_events: list[dict] = []
    event_stub = SimpleNamespace(finish=lambda *, metadata: finished_events.append(metadata))

    def fake_super_validate(self, trainer, **kw):
        validate_calls.append((self.pending_outer, kw.get("live_payload_bytes", 0)))
        self.pending_events[self.pending_outer] = (event_stub, {"step": self.pending_outer})
        return {"eval/rkl": 0.25}

    monkeypatch.setattr(EvaluationCoordinator, "validate", fake_super_validate)

    # Outer 1 has 3 inner updates (reuse=3), outer 2 has 2 inner updates (reuse=2),
    # outer 3 has 1 shortened inner update (reuse=4): old `step % reuse` gave WRONG inner=2 at step=4!
    observed_coords: list[tuple[float, float, float]] = []
    schedule = [
        (1, 1, 3),
        (1, 2, 3),
        (1, 3, 3),
        (2, 4, 2),
        (2, 5, 2),
        (3, 6, 4),
    ]
    prev_outer = None
    for outer_idx, opt_step, cur_reuse in schedule:
        if prev_outer is not None and outer_idx != prev_outer:
            # End of prior outer runs native on_before_weight_sync without duplicating validate().
            before_count = len(validate_calls)
            assert inner_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=prev_outer) == {}
            assert len(validate_calls) == before_count
        prev_outer = outer_idx
        t_step = SimpleNamespace(
            actor_optimizer_step=opt_step,
            global_steps=outer_idx,
            reuse_controller=SimpleNamespace(current=cur_reuse),
        )
        metrics = inner_cb.on_optimizer_update(t_step)
        assert metrics["eval/rkl"] == 0.25
        assert metrics["step/rollout_batch"] == float(outer_idx)
        observed_coords.append((metrics["step/outer"], metrics["step/inner"], metrics["step/reuse"]))
        assert opt_step in inner_cb.completed

    assert inner_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=3) == {}
    assert [c[1] for c in before_sync_calls] == [1, 2, 3]
    assert observed_coords == [
        (1.0, 1.0, 3.0),
        (1.0, 2.0, 3.0),
        (1.0, 3.0, 3.0),
        (2.0, 1.0, 2.0),
        (2.0, 2.0, 2.0),
        (3.0, 1.0, 4.0),
    ]
    assert len(finished_events) == 6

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

    # Pre-populate matching managed local venv stamp + ownership sentinel so resolve_python returns dst without rsync.
    (dst / "bin").mkdir(parents=True)
    (dst / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (dst / runtime.VENV_MANAGED_SENTINEL).write_text("mirroropd-managed-venv\n", encoding="utf-8")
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


def test_ensure_local_venv_ownership_guard_blocks_unsafe_and_unmanaged_dst(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    src = tmp_path / "src_venv"
    (src / "bin").mkdir(parents=True)
    (src / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (src / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    rsync_calls: list[list[str]] = []

    def fake_rsync(cmd: list[str], **kwargs) -> None:
        rsync_calls.append(list(cmd))
        dst_dir = Path(cmd[-1])
        (dst_dir / "bin").mkdir(parents=True, exist_ok=True)
        (dst_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(runtime.subprocess, "run", fake_rsync)

    # 1. Existing non-empty unmanaged destination MUST raise ValueError BEFORE rsync is invoked!
    unmanaged = tmp_path / "user_data"
    unmanaged.mkdir()
    (unmanaged / "precious.txt").write_text("keep-me", encoding="utf-8")
    with pytest.raises(ValueError, match="unmanaged non-empty"):
        runtime.ensure_local_venv(src=src, dst=unmanaged)
    assert rsync_calls == []
    assert (unmanaged / "precious.txt").read_text(encoding="utf-8") == "keep-me"

    # 2. Overlapping src / dst MUST be rejected BEFORE rsync!
    nested_parent = tmp_path / "venv_parent"
    nested_src = nested_parent / "src_venv"
    (nested_src / "bin").mkdir(parents=True)
    (nested_src / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    for bad_dst in (nested_src, nested_src / "nested", nested_parent):
        with pytest.raises(ValueError, match="overlapping"):
            runtime.ensure_local_venv(src=nested_src, dst=bad_dst)
    assert rsync_calls == []

    # 3. Root, /tmp, home, repo root, workspace root, store root MUST be rejected BEFORE rsync!
    for dangerous in (
        Path("/"),
        Path("/tmp"),
        Path.home(),
        paths.REPO_ROOT,
        paths.workspace_root(),
        paths.store_root(),
    ):
        with pytest.raises(ValueError, match="unsafe MIRROROPD_VENV_DST"):
            runtime.ensure_local_venv(src=src, dst=dangerous)
    assert rsync_calls == []

    # 4. Symlink destination and regular file destination MUST be rejected BEFORE rsync!
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    link_dst = tmp_path / "link_dst"
    link_dst.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        runtime.ensure_local_venv(src=src, dst=link_dst)
    file_dst = tmp_path / "regular_file"
    file_dst.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-directory"):
        runtime.ensure_local_venv(src=src, dst=file_dst)
    assert rsync_calls == []

    # 5. Non-existent or empty destination writes sentinel + protects sentinel from --delete!
    fresh_dst = tmp_path / "managed_venv"
    synced = runtime.ensure_local_venv(src=src, dst=fresh_dst)
    assert synced == fresh_dst.resolve()
    assert (fresh_dst / runtime.VENV_MANAGED_SENTINEL).is_file()
    assert (fresh_dst / ".sync_stamp").is_file()
    assert len(rsync_calls) == 1
    assert f"--filter=P {runtime.VENV_MANAGED_SENTINEL}" in rsync_calls[0]

    # Second call hits cached stamp without re-running rsync.
    assert runtime.ensure_local_venv(src=src, dst=fresh_dst) == fresh_dst.resolve()
    assert len(rsync_calls) == 1

    # Stale stamp on managed dir IS allowed to re-sync cleanly!
    (fresh_dst / ".sync_stamp").write_text("old-stamp\n", encoding="utf-8")
    assert runtime.ensure_local_venv(src=src, dst=fresh_dst) == fresh_dst.resolve()
    assert len(rsync_calls) == 2


def test_runtime_cli_train_delegates_skip_strictly_to_run_train(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    exp_dir = paths.model_dir("rt-smoke", tmp=True)
    cfg_yaml = tmp_path / "smoke.yaml"
    cfg_yaml.write_text(
        "trainer:\n"
        "  logger: [console]\n"
        "  total_training_steps: 2\n"
        "  save_freq: -1\n"
        f"  default_local_dir: {exp_dir}/ckpts\n"
        f"  rollout_data_dir: {exp_dir}/rollouts\n",
        encoding="utf-8",
    )

    from examples.mirroropd.launchers import train

    # 1. runtime.py MUST NOT perform a premature skip before train.run_train()!
    composed = policy.compose_training_config(cfg_yaml)
    binding = checkpoints.train_complete_binding("rt-smoke", composed, 2)
    checkpoints.write_train_complete(exp_dir, binding=binding)

    delegated: list[dict] = []

    def spy_run_train(name, cfg=None, **kw):
        delegated.append({"name": name, "cfg": cfg, **kw})
        return exp_dir

    monkeypatch.setattr(train, "run_train", spy_run_train)
    assert (
        runtime.main(["--no-local-venv", "train", "--name", "rt-smoke", "--tmp", "--config-yaml", str(cfg_yaml)]) == 0
    )
    assert len(delegated) == 1
    assert delegated[0]["config_yaml"] == cfg_yaml
    assert delegated[0]["skip_if_done"] is True

    # 2. End-to-end with real train.run_train(): valid binding skips inside run_train without launching subprocess,
    #    while policy-violating overrides STILL fail even though TRAIN_COMPLETE exists!
    monkeypatch.undo()
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    launch_calls: list[list[str]] = []
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: launch_calls.append(list(cmd)))

    assert (
        runtime.main(["--no-local-venv", "train", "--name", "rt-smoke", "--tmp", "--config-yaml", str(cfg_yaml)]) == 0
    )
    assert launch_calls == []

    # Policy violation is NOT bypassed by an existing TRAIN_COMPLETE marker!
    with pytest.raises(ValueError, match="swanlab"):
        runtime.main(
            [
                "--no-local-venv",
                "train",
                "--name",
                "rt-smoke",
                "--tmp",
                "--config-yaml",
                str(cfg_yaml),
                "trainer.logger=[console,swanlab]",
            ]
        )

    # --no-skip-if-done forces launch.
    assert (
        runtime.main(
            [
                "--no-local-venv",
                "train",
                "--name",
                "rt-smoke",
                "--tmp",
                "--no-skip-if-done",
                "--config-yaml",
                str(cfg_yaml),
            ]
        )
        == 0
    )
    assert len(launch_calls) == 1


def test_runtime_cli_eval_requires_authoritative_identity_bound_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples.mirroropd.launchers import eval as evaluation
    from verl.experimental.rollout_policy.identity import checkpoint_identity
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
    from verl.trainer.evaluation.standalone import input_binding

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))

    hf = _make_hf_model(tmp_path / "hf")
    bench = paths.benchmarks_root()
    bench.mkdir(parents=True)
    proto = GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))
    ds_spec = DatasetSpec("MATH-500", "math", str(bench / "MATH-500.parquet"), "math", 1, "math")
    (bench / "math5_questions.json").write_text(
        json.dumps(
            {
                "questions": [{"id": "q0", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1, 2]}],
                "datasets": {"MATH-500": ds_spec.__dict__},
                "protocols": {"math": proto.metadata()},
            }
        ),
        encoding="utf-8",
    )

    out_dir = paths.eval_dir("rt-eval", 16, "math5_n32", tmp=True)
    out_dir.mkdir(parents=True)

    eval_calls: list[dict] = []
    monkeypatch.setattr(evaluation, "run_eval", lambda **kw: eval_calls.append(kw) or out_dir)

    # 1. Stale summary.json alone MUST NEVER trigger skip!
    (out_dir / "summary.json").write_text(json.dumps({"acc": 0.9}), encoding="utf-8")
    assert (
        runtime.main(
            [
                "--no-local-venv",
                "eval",
                "--model",
                str(hf),
                "--suite",
                "math5_n32",
                "--name",
                "rt-eval",
                "--step",
                "16",
                "--tmp",
            ]
        )
        == 0
    )
    assert len(eval_calls) == 1

    # 2. Populate complete authoritative eval bound to current HF weights -> skip succeeds!
    eval_calls.clear()
    _, ds, ps, qhash = evaluation.load_suite_questions("math5_n32")
    model_id = checkpoint_identity(hf)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    (out_dir / "inputs.json").write_text(json.dumps(input_binding(inputs, ds, ps)), encoding="utf-8")
    key = ("MATH-500", "q0", 0)
    rid = evaluation.canonical_row_id(model_id, key)
    (out_dir / "responses.jsonl").write_text(
        json.dumps(
            {
                "id": rid,
                "dataset": "MATH-500",
                "source_id": "q0",
                "sample_index": 0,
                "seed": proto.sample_seed(*key),
                "protocol_id": proto.protocol_id,
                "response_ids": [5],
                "response_tokens": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "scores.jsonl").write_text(
        json.dumps(
            {
                "id": rid,
                "dataset": "MATH-500",
                "source_id": "q0",
                "sample_index": 0,
                "score": 1.0,
                "canonical_score": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "complete.json").write_text(json.dumps({"expected": 1, "responses": 1, "scores": 1}), encoding="utf-8")

    assert (
        runtime.main(
            [
                "--no-local-venv",
                "eval",
                "--model",
                str(hf),
                "--suite",
                "math5_n32",
                "--name",
                "rt-eval",
                "--step",
                "16",
                "--tmp",
            ]
        )
        == 0
    )
    assert eval_calls == []

    # 3. Mutating weights at the SAME checkpoint path MUST invalidate skip!
    (hf / "model.safetensors").write_bytes(b"new-changed-weights")
    assert (
        runtime.main(
            [
                "--no-local-venv",
                "eval",
                "--model",
                str(hf),
                "--suite",
                "math5_n32",
                "--name",
                "rt-eval",
                "--step",
                "16",
                "--tmp",
            ]
        )
        == 0
    )
    assert len(eval_calls) == 1


# ---------------------------------------------------------------------------
# Wave 5 Round 2 Regression Tests: P0-A, P0-B, P0-E
# ---------------------------------------------------------------------------


def _make_tiny_real_hf_dir(root: Path, *, weights: bytes, hidden_size: int = 16) -> Path:
    """Create a tiny real HF config + fast tokenizer + weights dir that loads on CPU without 4GB weights."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config

    root.mkdir(parents=True, exist_ok=True)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        architectures=["Qwen2ForCausalLM"],
    )
    cfg.save_pretrained(root)
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, "what": 4, "is": 5, "2": 6, "4": 7}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    tok.save_pretrained(root)
    (root / "model.safetensors").write_bytes(weights)
    return root


def test_p0a_real_evaluation_coordinator_lifecycle_policy_and_hq_bootstrap_dag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.mirroropd.launchers import hq as hq_launcher
    from examples.mirroropd.research.studies.offline_fkl import p0_runs
    from verl.trainer.evaluation.artifacts import GENERATION, ArtifactStore, identity
    from verl.trainer.evaluation.bootstrap import finalize_bootstrap
    from verl.trainer.evaluation.config import EvaluationConfig
    from verl.trainer.evaluation.coordinator import read_questions
    from verl.trainer.evaluation.generation_contract import engine_contract, prepared_generation_config
    from verl.trainer.evaluation.identity import model_identity
    from verl.trainer.evaluation.prepare import QUESTION
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.config import HFModelConfig

    store_dir = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store_dir))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))

    # 1. Policy rejects empty datasets, existing dataset with empty panel_ids, source-only sparse cadence,
    #    and overlapping bootstrap/output paths.
    empty_ds_cfg = _formal_cfg(store_dir, extra_eval={"datasets": [], "protocols": {}})
    with pytest.raises(ValueError, match="at least one dataset"):
        policy.validate_run_policy(empty_ds_cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})

    empty_panel_cfg = _formal_cfg(store_dir)
    empty_panel_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    with pytest.raises(ValueError, match="non-empty effective heldout panel"):
        policy.validate_run_policy(empty_panel_cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Native bootstrap requires non-empty datasets even when fixed_banks or source_enabled=True is set.
    fixed_banks_cfg = _formal_cfg(
        store_dir,
        extra_eval={
            "fixed_banks": {
                "public_initial": str(store_dir / "ext_initial"),
                "public_teacher": str(store_dir / "ext_teacher"),
            },
        },
    )
    fixed_banks_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    policy.validate_run_policy(fixed_banks_cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Source-only heldout MUST run every outer (source.every=2 is rejected; every=1 is accepted).
    source_sparse_cfg = _formal_cfg(
        store_dir,
        extra_eval={
            "protocols": {
                "public": {"prompt_limit": 2048, "max_new_tokens": 4096},
                "source": {"prompt_limit": 2048, "max_new_tokens": 4096},
            },
            "source_enabled": True,
            "source_file": str(store_dir / "source.parquet"),
            "schedules": {
                "banks": {"at": [0], "every": 1, "start": 1},
                "source": {"at": [0], "every": 2, "start": 1},
            },
        },
    )
    source_sparse_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    with pytest.raises(ValueError, match="schedules.source"):
        policy.validate_run_policy(source_sparse_cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})

    source_only_cfg = _formal_cfg(
        store_dir,
        extra_eval={
            "protocols": {
                "public": {"prompt_limit": 2048, "max_new_tokens": 4096},
                "source": {"prompt_limit": 2048, "max_new_tokens": 4096},
            },
            "source_enabled": True,
            "source_file": str(store_dir / "source.parquet"),
            "schedules": {
                "banks": {"at": [0], "every": 1, "start": 1},
                "source": {"at": [0], "every": 1, "start": 1},
            },
        },
    )
    source_only_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    policy.validate_run_policy(source_only_cfg, mode="formal", env={"SWANLAB_MODE": "cloud"})

    eval_out = store_dir / "evaluation"
    for bad_boot in (eval_out, eval_out / "bootstrap", store_dir):
        bad_overlap = _formal_cfg(store_dir, extra_eval={"output": str(eval_out), "bootstrap": str(bad_boot)})
        with pytest.raises(ValueError, match="strictly disjoint"):
            policy.validate_run_policy(bad_overlap, mode="formal", env={"SWANLAB_MODE": "cloud"})

    # 2. Build tiny real student/teacher HF dirs and tiny prepared question parquet.
    student_dir = _make_tiny_real_hf_dir(tmp_path / "student_hf", weights=b"student-weights-v1")
    teacher_dir = _make_tiny_real_hf_dir(tmp_path / "teacher_hf", weights=b"teacher-weights-v1")
    q_path = tmp_path / "tiny_math500.parquet"
    q_row = {
        "id": "q0",
        "dataset": "MATH-500",
        "domain": "math",
        "prompt": [{"role": "user", "content": "what is 2"}],
        "ground_truth": "4",
        "stratum": "MATH-500",
        "family": "f0",
    }
    pq.write_table(pa.Table.from_pylist([q_row], schema=QUESTION), q_path)

    arm = p0_runs.select_p0_arms("weak_rkl")[0]
    cfg = p0_runs.build_p0_arm_config(
        arm,
        mode="formal",
        init_hf_path=student_dir,
        teacher_path=teacher_dir,
        validate_distillation=True,
        validate_policy=True,
    )
    eval_cfg = cfg["trainer"]["evaluation"]
    assert eval_cfg["datasets"]
    assert Path(eval_cfg["bootstrap"]).resolve() != Path(eval_cfg["output"]).resolve()
    assert not Path(eval_cfg["bootstrap"]).resolve().is_relative_to(Path(eval_cfg["output"]).resolve())

    # 3. Before bootstrap exists, build_p0_hq_tasks emits bootstrap_initial -> bootstrap_teacher ->
    #    bootstrap_finalize -> train -> export_u16/u32/u48.
    cfg_yaml = tmp_path / "p0_formal.yaml"
    tasks_pending = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal", use_gpu_guard=True)
    assert [t["name"] for t in tasks_pending] == [
        "bootstrap_initial",
        "bootstrap_teacher",
        "bootstrap_finalize",
        "train",
        "export_u16",
        "export_u32",
        "export_u48",
    ]
    assert [t["id"] for t in tasks_pending] == [0, 1, 2, 3, 4, 5, 6]
    assert [t["deps"] for t in tasks_pending] == [[], [0], [1], [2], [3], [3], [3]]
    assert [t["gpus"] for t in tasks_pending] == [8, 8, 0, 8, 0, 0, 0]
    assert "--producer" in tasks_pending[0]["command"] and "initial" in tasks_pending[0]["command"]
    assert "--producer" in tasks_pending[1]["command"] and "teacher" in tasks_pending[1]["command"]
    assert "--producer" in tasks_pending[2]["command"] and "finalize" in tasks_pending[2]["command"]
    assert "gpu_guard" in tasks_pending[0]["command"] and "gpu_guard" in tasks_pending[1]["command"]
    assert "gpu_guard" not in tasks_pending[2]["command"]
    toml_text = hq_launcher.render_workflow_toml(arm.exp_name, tasks_pending, log_dir=tmp_path / "logs")
    assert "bootstrap_initial" in toml_text and "bootstrap_finalize" in toml_text

    # 4. Point datasets[0] to tiny temp parquet, populate initial & teacher artifacts, finalize via REAL
    #    verl.trainer.evaluation.bootstrap.finalize_bootstrap, and instantiate REAL EvaluationCoordinator!
    eval_cfg["datasets"][0]["path"] = str(q_path)
    eval_cfg["datasets"][0]["panel_ids"] = ["q0"]
    oc = OmegaConf.create(cfg)
    options_dict = {k: v for k, v in eval_cfg.items() if k != "_target_"}
    parsed = EvaluationConfig.parse(options_dict)
    spec = parsed.datasets[0]
    loaded_qs = read_questions(spec)
    proto = parsed.protocols[spec.protocol]
    input_model = omega_conf_to_dataclass(oc.actor_rollout_ref.model, dataclass_type=HFModelConfig)
    teacher_model_cfg = HFModelConfig(path=str(teacher_dir))

    boot_root = ArtifactStore.create(parsed.bootstrap, kind="evaluation_bootstrap", metadata={})
    for child_name, role_model, role_path in (
        ("initial", input_model, student_dir),
        ("teacher", teacher_model_cfg, teacher_dir),
    ):
        contract = engine_contract(
            prepared_generation_config(oc.actor_rollout_ref.rollout, role_model, input_model),
            role_model,
            input_model,
        )
        child_store = ArtifactStore.create(
            boot_root.root / child_name,
            kind="generation",
            metadata={
                "producer": child_name,
                "model_identity": model_identity(str(role_path)),
                "protocols": {k: v.metadata() for k, v in parsed.protocols.items()},
                "engine_contract": contract,
                "engine_contract_id": identity(contract),
                "question_set_sha256": identity([(spec.name, spec.n, spec.protocol, loaded_qs)]),
            },
        )
        child_store.write_rows(
            "generations/part-00000.parquet",
            [
                {
                    "id": f"{child_name}-row-0",
                    "source_id": "q0",
                    "outer": 0,
                    "prompt_ids": [4, 5, 6],
                    "response_ids": [7, 1],
                    "response_mask": [True, True],
                    "rollout_key": f"{child_name}:0",
                    "min_global_steps": 0,
                    "max_global_steps": 0,
                    "data_source": spec.name,
                    "finish_reason": "stop",
                    "bank": child_name,
                    "dataset": spec.name,
                    "domain": spec.domain,
                    "sample_index": 0,
                    "protocol_id": proto.protocol_id,
                    "seed": proto.sample_seed(spec.name, "q0", 0),
                    "producer": child_name,
                    "prompt_tokens": 3,
                    "response_tokens": 2,
                    "valid_tokens": 2,
                    "generation_seconds": 0.01,
                    "thinking_open": False,
                }
            ],
            schema=GENERATION,
        )
        child_store.finish()

    finalize_bootstrap(oc)
    assert boot_root.manifest(complete=True)["status"] == "complete"

    # Once completed bootstrap manifest exists, build_p0_hq_tasks skips bootstrap tasks!
    tasks_ready = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal", use_gpu_guard=True)
    assert [t["name"] for t in tasks_ready] == ["train", "export_u16", "export_u32", "export_u48"]
    assert [t["id"] for t in tasks_ready] == [0, 1, 2, 3]
    assert [t["deps"] for t in tasks_ready] == [[], [0], [0], [0]]

    # Instantiate REAL EvaluationCoordinator end-to-end on CPU!
    coordinator = EvaluationCoordinator(config=oc, options=options_dict)
    assert coordinator.store.manifest()["status"] == "active"
    assert coordinator.bootstrap.root != coordinator.store.root
    assert not coordinator.bootstrap.root.is_relative_to(coordinator.store.root)
    assert not coordinator.store.root.is_relative_to(coordinator.bootstrap.root)
    assert len(coordinator.fixed["public_initial"]) == 1
    assert len(coordinator.fixed["public_teacher"]) == 1


def test_p0b_default_venv_dst_and_resolve_python_unmanaged_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from examples.mirroropd.research.studies.offline_fkl import p0_runs

    # 1. Default destination is dedicated managed path /tmp/mirroropd-venv-vllm028 and validates on this host.
    assert runtime.default_venv_dst({}) == Path("/tmp/mirroropd-venv-vllm028")
    validated_src, validated_dst = runtime.validate_venv_sync_paths(
        runtime.default_venv_src({}),
        runtime.default_venv_dst({}),
    )
    assert validated_dst == Path("/tmp/mirroropd-venv-vllm028").resolve()
    assert validated_src == runtime.default_venv_src({}).resolve()

    # 2. Unmanaged non-empty dir STILL fails closed in validate_venv_sync_paths, ensure_local_venv,
    #    and EXPLICIT resolve_python (either dst= or MIRROROPD_VENV_DST=).
    src = tmp_path / "shared_venv"
    (src / "bin").mkdir(parents=True)
    shared_py = src / "bin" / "python"
    shared_py.write_text("#!/bin/sh\n", encoding="utf-8")
    (src / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    unmanaged = tmp_path / "unmanaged_venv"
    unmanaged.mkdir()
    (unmanaged / "existing.txt").write_text("keep-me", encoding="utf-8")

    with pytest.raises(ValueError, match="unmanaged non-empty"):
        runtime.validate_venv_sync_paths(src, unmanaged)
    with pytest.raises(ValueError, match="unmanaged non-empty"):
        runtime.ensure_local_venv(src=src, dst=unmanaged)
    with pytest.raises(ValueError, match="unmanaged non-empty"):
        runtime.resolve_python(src=src, dst=unmanaged, env={})
    with pytest.raises(ValueError, match="unmanaged non-empty"):
        runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(src), "MIRROROPD_VENV_DST": str(unmanaged)})
    assert not (unmanaged / runtime.VENV_MANAGED_SENTINEL).exists()

    # 3. Implicit default destination hitting an unmanaged non-empty dir warns and falls back safely
    #    to shared interpreter WITHOUT modifying or claiming ownership of the unmanaged dir.
    monkeypatch.setattr(runtime, "default_venv_dst", lambda env=None: unmanaged)
    resolved = runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(src)})
    captured = capsys.readouterr()
    assert resolved == shared_py
    assert "Warning" in captured.err
    assert not (unmanaged / runtime.VENV_MANAGED_SENTINEL).exists()
    assert (unmanaged / "existing.txt").read_text(encoding="utf-8") == "keep-me"

    # When shared src python does not exist either, falls back to sys.executable.
    missing_src = tmp_path / "missing_src"
    assert runtime.resolve_python(env={"MIRROROPD_VENV_SRC": str(missing_src)}) == Path(sys.executable)
    assert not (unmanaged / runtime.VENV_MANAGED_SENTINEL).exists()

    # 4. P1-B1: p0_runs._default_py_executable() ALWAYS serializes the stable shared interpreter,
    #    independent of whether the host managed venv is cold or already warmed!
    (unmanaged / "bin").mkdir()
    (unmanaged / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "default_venv_src", lambda env=None: src)
    assert p0_runs._default_py_executable() == str(shared_py)
    (unmanaged / runtime.VENV_MANAGED_SENTINEL).write_text("mirroropd-managed-venv\n", encoding="utf-8")
    assert p0_runs._default_py_executable() == str(shared_py)


def test_p0a1_p0a2_p1b1_round3_formal_panel_bootstrap_collision_and_binding_stability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.mirroropd.launchers import train
    from examples.mirroropd.research.studies.offline_fkl import p0_runs
    from verl.trainer.evaluation.prepare import QUESTION

    store_dir = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store_dir))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))

    # P0-A1: missing or empty eval parquet MUST fail loudly during formal preparation (never silent panel_ids=[]).
    missing_pq = tmp_path / "does_not_exist.parquet"
    with pytest.raises(FileNotFoundError, match="Formal heldout evaluation parquet not found"):
        p0_runs._load_eval_panel_ids(missing_pq)

    empty_pq = tmp_path / "empty_panel.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=QUESTION), empty_pq)
    with pytest.raises(ValueError, match="contains no question IDs"):
        p0_runs._load_eval_panel_ids(empty_pq)

    # P0-A2 (1): --eval-bootstrap with multi-arm selection MUST be rejected before touching disk.
    shared_boot = tmp_path / "shared_bootstrap"
    args_multi = p0_runs.build_parser().parse_args(
        ["prepare-runs", "--arms", "all", "--eval-bootstrap", str(shared_boot), "--dry-run"]
    )
    with pytest.raises(ValueError, match="single P0 arm"):
        p0_runs.cmd_prepare_runs(args_multi)

    args_two = p0_runs.build_parser().parse_args(
        ["prepare-runs", "--arms", "weak_rkl,strong_rkl", "--eval-bootstrap", str(shared_boot), "--dry-run"]
    )
    with pytest.raises(ValueError, match="single P0 arm"):
        p0_runs.cmd_prepare_runs(args_two)

    # P0-2 (Hydra --override collision): multi-arm sharing via --override MUST also be rejected before disk writes!
    args_override_collision = p0_runs.build_parser().parse_args(
        [
            "prepare-runs",
            "--arms",
            "weak_rkl,strong_rkl",
            "--override",
            f"trainer.evaluation.bootstrap={shared_boot}",
            "--dry-run",
        ]
    )
    with pytest.raises(ValueError, match="same trainer.evaluation.bootstrap"):
        p0_runs.cmd_prepare_runs(args_override_collision)

    # P0-1 (source_enabled=True): fresh bootstrap MUST NOT schedule duplicate bootstrap_source
    # (native bootstrap_initial already generates source); standalone bootstrap_source is scheduled
    # ONLY when initial is already complete and source is missing!
    source_boot = tmp_path / "source_bootstrap"
    arm = p0_runs.select_p0_arms("weak_rkl")[0]
    cfg_src = p0_runs.build_p0_arm_config(
        arm,
        mode="formal",
        eval_bootstrap=source_boot,
        overrides=(
            "trainer.evaluation.source_enabled=true",
            f"+trainer.evaluation.source_file={tmp_path / 'src.parquet'}",
            "+trainer.evaluation.protocols.source.prompt_limit=2048",
            "+trainer.evaluation.protocols.source.max_new_tokens=4096",
        ),
        validate_distillation=True,
        validate_policy=True,
    )
    cfg_src_yaml = tmp_path / "weak_rkl_src.yaml"
    tasks_src_fresh = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_src_yaml, cfg_src, mode="formal")
    assert [t["name"] for t in tasks_src_fresh[:4]] == [
        "bootstrap_initial",
        "bootstrap_teacher",
        "bootstrap_finalize",
        "train",
    ]
    assert "bootstrap_source" not in [t["name"] for t in tasks_src_fresh]

    # Once initial is complete but source is missing, standalone bootstrap_source IS scheduled.
    (source_boot / "initial").mkdir(parents=True, exist_ok=True)
    (source_boot / "initial" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    tasks_src_after_init = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_src_yaml, cfg_src, mode="formal")
    assert [t["name"] for t in tasks_src_after_init[:4]] == [
        "bootstrap_teacher",
        "bootstrap_source",
        "bootstrap_finalize",
        "train",
    ]
    assert [t["deps"] for t in tasks_src_after_init[:4]] == [[], [0], [1], [2]]

    # P1-1: Interrupted non-empty child artifact (status="active") MUST fail loudly before GPU allocation
    # while preserving the existing directory untouched!
    interrupted_boot = tmp_path / "interrupted_bootstrap"
    (interrupted_boot / "initial").mkdir(parents=True, exist_ok=True)
    active_manifest = interrupted_boot / "initial" / "manifest.json"
    active_manifest.write_text(json.dumps({"schema_version": 1, "status": "active"}), encoding="utf-8")
    cfg_interrupted = p0_runs.build_p0_arm_config(
        arm, mode="formal", eval_bootstrap=interrupted_boot, validate_distillation=True, validate_policy=True
    )
    with pytest.raises(RuntimeError, match="already non-empty"):
        p0_runs.build_p0_hq_tasks(arm.exp_name, tmp_path / "interrupted.yaml", cfg_interrupted, mode="formal")
    assert active_manifest.is_file()

    # P1 (accuracy_enabled=True): completed generation + incomplete accuracy MUST fail fast before GPU work!
    acc_boot = tmp_path / "interrupted_acc_bootstrap"
    (acc_boot / "initial").mkdir(parents=True, exist_ok=True)
    (acc_boot / "initial" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    (acc_boot / "initial-accuracy").mkdir(parents=True, exist_ok=True)
    (acc_boot / "initial-accuracy" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "active"}), encoding="utf-8"
    )
    cfg_acc = p0_runs.build_p0_arm_config(
        arm,
        mode="formal",
        eval_bootstrap=acc_boot,
        overrides=("trainer.evaluation.accuracy_enabled=true",),
        validate_distillation=True,
        validate_policy=True,
    )
    with pytest.raises(RuntimeError, match="initial-accuracy"):
        p0_runs.build_p0_hq_tasks(arm.exp_name, tmp_path / "interrupted_acc.yaml", cfg_acc, mode="formal")

    # Also verify teacher complete + missing teacher-accuracy fails fast before finalize!
    (acc_boot / "initial-accuracy" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    (acc_boot / "teacher").mkdir(parents=True, exist_ok=True)
    (acc_boot / "teacher" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="teacher-accuracy"):
        p0_runs.build_p0_hq_tasks(arm.exp_name, tmp_path / "interrupted_acc.yaml", cfg_acc, mode="formal")

    # P0 (Phase 2 manifest provenance): 4-arm prepare-runs MUST record EVERY arm's own init_hf_path & save_steps
    # matching its own serialized YAML (never leaking the last arm's cfg across earlier arms)!
    import yaml

    p0_runs.b3_weak_hf().mkdir(parents=True, exist_ok=True)
    p0_runs.b3_strong_hf().mkdir(parents=True, exist_ok=True)
    manifest_out = tmp_path / "four_arm_manifest.json"
    args_4arm = p0_runs.build_parser().parse_args(
        ["prepare-runs", "--arms", "all", "--run-suffix", "prov", "--manifest-out", str(manifest_out)]
    )
    four_manifest = p0_runs.cmd_prepare_runs(args_4arm)
    assert len(four_manifest) == 4
    saved_manifest = json.loads(manifest_out.read_text(encoding="utf-8"))["arms"]
    assert saved_manifest == four_manifest
    by_arm = {row["arm_key"]: row for row in four_manifest}
    assert "lr1e5" in by_arm["strong_rkl"]["init_hf_path"]
    assert "lr1e6" in by_arm["weak_rkl"]["init_hf_path"]
    assert "lr1e6" in by_arm["weak_fkl"]["init_hf_path"]
    assert "lr1e6" in by_arm["weak_term_rkl"]["init_hf_path"]
    for row in four_manifest:
        serialized_cfg = yaml.safe_load(Path(row["config_yaml"]).read_text(encoding="utf-8"))
        assert row["init_hf_path"] == serialized_cfg["actor_rollout_ref"]["model"]["path"]
        assert row["save_steps"] == list(serialized_cfg["trainer"]["update_budget"]["save_at"])

    # P0-A2 (2): Partially completed bootstrap retries skip completed child producers cleanly!
    cfg = p0_runs.build_p0_arm_config(
        arm, mode="formal", eval_bootstrap=shared_boot, validate_distillation=True, validate_policy=True
    )
    cfg_yaml = tmp_path / "weak_rkl.yaml"

    # Case 1: Nothing complete -> initial(0) -> teacher(1) -> finalize(2) -> train(3) -> exports(4,5,6)
    tasks_fresh = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal")
    assert [t["name"] for t in tasks_fresh[:4]] == [
        "bootstrap_initial",
        "bootstrap_teacher",
        "bootstrap_finalize",
        "train",
    ]
    assert [t["deps"] for t in tasks_fresh[:4]] == [[], [0], [1], [2]]

    # Case 2: initial child complete -> teacher(0) -> finalize(1) -> train(2) -> exports(3,4,5)
    (shared_boot / "initial").mkdir(parents=True, exist_ok=True)
    (shared_boot / "initial" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    tasks_after_init = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal")
    assert [t["name"] for t in tasks_after_init[:3]] == ["bootstrap_teacher", "bootstrap_finalize", "train"]
    assert [t["deps"] for t in tasks_after_init[:3]] == [[], [0], [1]]
    assert all(t["deps"] == [2] for t in tasks_after_init[3:])

    # Case 3: both initial & teacher complete -> finalize(0) -> train(1) -> exports(2,3,4)
    (shared_boot / "teacher").mkdir(parents=True, exist_ok=True)
    (shared_boot / "teacher" / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    tasks_after_both = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal")
    assert [t["name"] for t in tasks_after_both[:2]] == ["bootstrap_finalize", "train"]
    assert [t["deps"] for t in tasks_after_both[:2]] == [[], [0]]
    assert all(t["deps"] == [1] for t in tasks_after_both[2:])

    # Case 4: top-level bootstrap complete -> train(0) -> exports(1,2,3)
    (shared_boot / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
    )
    tasks_done = p0_runs.build_p0_hq_tasks(arm.exp_name, cfg_yaml, cfg, mode="formal")
    assert tasks_done[0]["name"] == "train" and tasks_done[0]["deps"] == []
    assert len(tasks_done) == 4

    # P1-B1: Cold vs warm managed venv MUST produce identical serialized config and identical train_complete_binding!
    shared_src = tmp_path / "shared_venv"
    (shared_src / "bin").mkdir(parents=True)
    shared_py = shared_src / "bin" / "python"
    shared_py.write_text("#!/bin/sh\n", encoding="utf-8")

    managed_dst = tmp_path / "managed_dst"
    monkeypatch.setattr(runtime, "default_venv_src", lambda env=None: shared_src)
    monkeypatch.setattr(runtime, "default_venv_dst", lambda env=None: managed_dst)

    cfg_cold = p0_runs.build_p0_arm_config(arm, mode="formal", validate_distillation=True, validate_policy=True)
    bind_cold = checkpoints.train_complete_binding(arm.exp_name, cfg_cold, 48)

    # Now simulate warmed managed venv on submission host.
    (managed_dst / "bin").mkdir(parents=True)
    managed_py = managed_dst / "bin" / "python"
    managed_py.write_text("#!/bin/sh\n", encoding="utf-8")
    (managed_dst / runtime.VENV_MANAGED_SENTINEL).write_text("mirroropd-managed-venv\n", encoding="utf-8")

    cfg_warm = p0_runs.build_p0_arm_config(arm, mode="formal", validate_distillation=True, validate_policy=True)
    bind_warm = checkpoints.train_complete_binding(arm.exp_name, cfg_warm, 48)

    assert cfg_cold["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)
    assert cfg_warm == cfg_cold
    assert bind_warm == bind_cold

    # At runtime on worker node after local-venv re-exec, per-attempt launch_cfg still rewrites to managed_py!
    import copy

    launch_copy = copy.deepcopy(cfg_cold)
    monkeypatch.setattr(train.sys, "executable", str(managed_py))
    rewrote = train._maybe_rewrite_ray_py_executable(
        launch_copy,
        {
            "MIRROROPD_LOCAL_VENV_REEXEC": "1",
            "MIRROROPD_VENV_SRC": str(shared_src),
            "MIRROROPD_VENV_DST": str(managed_dst),
        },
    )
    assert rewrote is True
    assert launch_copy["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(managed_py)
    assert cfg_cold["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)


def test_p0e_train_complete_revalidates_recovery_artifacts_before_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples.mirroropd.launchers import train

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    exp_name = "p0e-revalidate"
    exp_dir = paths.model_dir(exp_name, tmp=True).resolve()
    cfg = {
        "trainer": {
            "logger": ["console"],
            "save_freq": 2,
            "total_training_steps": 4,
            "default_local_dir": str(exp_dir / "ckpts"),
            "rollout_data_dir": str(exp_dir / "rollouts"),
        }
    }

    # Produce valid scheduled checkpoints + terminal trainer_state.json and matching TRAIN_COMPLETE.
    _make_model_only_ckpt(exp_dir / "ckpts" / "global_step_2", update=2, global_step=2)
    terminal_ckpt = _make_full_ckpt(exp_dir / "ckpts" / "global_step_4", global_step=4, update=4, with_reuse=False)
    binding = checkpoints.train_complete_binding(exp_name, cfg, 4)
    marker = checkpoints.write_train_complete(exp_dir, binding=binding)
    marker_bytes = marker.read_bytes()

    launch_calls: list[list[str]] = []
    monkeypatch.setattr(train.subprocess, "run", lambda cmd, **kw: launch_calls.append(list(cmd)))

    # 1. Valid binding + intact scheduled checkpoints & terminal trainer_state.json -> skips cleanly!
    assert train.run_train(exp_name, cfg, tmp=True, skip_if_done=True) == exp_dir
    assert launch_calls == []

    # 2. Corrupted terminal trainer_state.json -> MUST raise RuntimeError, NOT skip and NOT overwrite!
    state_path = terminal_ckpt / "trainer_state.json"
    orig_state = state_path.read_bytes()
    state_path.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="recovery artifact verification failed"):
        train.run_train(exp_name, cfg, tmp=True, skip_if_done=True)
    assert launch_calls == []
    assert marker.read_bytes() == marker_bytes

    # 3. Deleted terminal trainer_state.json -> MUST raise RuntimeError!
    state_path.unlink()
    with pytest.raises(RuntimeError, match="recovery artifact verification failed"):
        train.run_train(exp_name, cfg, tmp=True, skip_if_done=True)
    assert launch_calls == []
    assert marker.read_bytes() == marker_bytes

    # 4. Deleted terminal checkpoint directory -> MUST raise RuntimeError!
    state_path.write_bytes(orig_state)
    import shutil

    shutil.rmtree(terminal_ckpt)
    with pytest.raises(RuntimeError, match="recovery artifact verification failed"):
        train.run_train(exp_name, cfg, tmp=True, skip_if_done=True)
    assert launch_calls == []
    assert marker.read_bytes() == marker_bytes
