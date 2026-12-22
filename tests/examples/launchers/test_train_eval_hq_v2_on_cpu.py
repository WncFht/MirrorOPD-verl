# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and contract tests for unified v2 train.py, eval.py, and Wave 2B hygiene."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, policy, train
from examples.mirroropd.launchers import eval as evaluation
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.standalone import input_binding
from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions

WAVE2B_FILES = (
    "examples/mirroropd/launchers/train.py",
    "examples/mirroropd/launchers/eval.py",
    "examples/mirroropd/launchers/eval_pool.py",
    "examples/mirroropd/launchers/hq.py",
    "examples/mirroropd/benchmarks/replay_eval_pool.py",
    "tests/examples/test_eval_pool_on_cpu.py",
    "tests/examples/test_hq_orchestrator_on_cpu.py",
    "tests/examples/launchers/test_train_eval_hq_v2_on_cpu.py",
)


def _make_full_ckpt(
    root: Path,
    *,
    global_step: int = 5,
    update: int = 80,
    world_size: int = 2,
    with_reuse: bool = True,
) -> Path:
    actor = root / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    for rank in range(world_size):
        for kind in ("model", "optim", "extra_state"):
            (actor / f"{kind}_world_size_{world_size}_rank_{rank}.pt").write_bytes(f"{kind}-{rank}".encode())
    (root / "data.pt").write_bytes(b"dataloader")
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


def _make_model_only_ckpt(root: Path, *, update: int = 32, global_step: int = 2, world_size: int = 2) -> Path:
    actor = root / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    for rank in range(world_size):
        (actor / f"model_world_size_{world_size}_rank_{rank}.pt").write_bytes(f"model-{rank}".encode())
    (root / "snapshot.json").write_text(
        json.dumps({"kind": "model_only", "applied_update": update, "global_step": global_step}),
        encoding="utf-8",
    )
    return root


def _make_hf_dir(root: Path, *, architectures: list[str] | None = None, weights: bytes = b"hf-weights") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"model_type": "qwen3"}
    if architectures is not None:
        cfg["architectures"] = architectures
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(weights)
    return root


def _formal_cfg(exp_name: str, *, save_freq: int = 1, update_budget: dict[str, Any] | None = None) -> dict[str, Any]:
    exp_dir = paths.model_dir(exp_name, tmp=False).resolve()
    trainer_cfg: dict[str, Any] = {
        "logger": ["console", "swanlab"],
        "use_v1": True,
        "val_before_train": True,
        "resume_mode": "disable",
        "test_freq": -1,
        "v1": {"trainer_mode": "sync"},
        "save_freq": save_freq,
        "default_local_dir": str(exp_dir / "ckpts"),
        "rollout_data_dir": str(exp_dir / "rollouts"),
        "evaluation": {
            "_target_": policy.COORDINATOR_TARGET,
            "output": str(exp_dir / "evaluation"),
            "bootstrap": str(exp_dir / "bootstrap"),
            "datasets": [
                {
                    "name": "math500",
                    "domain": "math",
                    "path": str(exp_dir / "math500.parquet"),
                    "verifier": "math",
                    "n": 1,
                    "protocol": "public",
                    "panel_ids": ["q0"],
                }
            ],
            "protocols": {"public": {"temperature": 1.0, "max_new_tokens": 512, "prompt_limit": 256}},
            "accuracy_enabled": False,
            "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
        },
    }
    if update_budget is not None:
        trainer_cfg["update_budget"] = update_budget
    return {
        "trainer": trainer_cfg,
        "distillation": {"execution_mode": "shared_sync"},
        "actor_rollout_ref": {"model": {"path": "student"}, "rollout": {"n": 1}},
    }


@contextmanager
def _readonly_model_dir(root: Path):
    """Mark ``root`` and all files inside it read-only (0o555/0o444), restoring write bits on exit."""
    files = [p for p in root.rglob("*") if p.is_file()]
    dirs = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    try:
        for f in files:
            os.chmod(f, 0o444)
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            os.chmod(d, 0o555)
        yield root
    finally:
        for d in sorted(dirs, key=lambda p: len(p.parts)):
            if d.exists():
                os.chmod(d, 0o755)
        for f in files:
            if f.exists():
                os.chmod(f, 0o644)


# ---------------------------------------------------------------------------
# 1. Static Hygiene Across All 8 Wave 2B Files
# ---------------------------------------------------------------------------


def test_wave2b_files_static_hygiene() -> None:
    forbidden = (
        "." + "parents[",
        "sys" + ".path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
    )
    retired_imports = (
        "examples.mirroropd.assets.paths",
        "examples.mirroropd.launchers.local_venv",
        "examples.mirroropd.launchers.config_builder",
        "examples.mirroropd.launchers.run_task",
        "examples.mirroropd.launchers.offline_evaluation",
        "examples.mirroropd.launchers.accuracy_protocols",
        "examples.mirroropd.research.runtime.worker_pool",
    )
    for rel in WAVE2B_FILES:
        file_path = paths.REPO_ROOT / rel
        text = file_path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright 2026 MirrorOPD-verl contributors\n# SPDX-License-Identifier: Apache-2.0\n")
        for token in forbidden:
            assert token not in text, f"Forbidden token {token!r} found in {rel}"
        if rel.startswith("examples/"):
            for retired in retired_imports:
                if rel == "examples/mirroropd/launchers/hq.py" and retired.endswith("run_task"):
                    continue
                assert retired not in text, f"Retired reference {retired!r} found in {rel}"


# ---------------------------------------------------------------------------
# 2. Unified train.py Contracts
# ---------------------------------------------------------------------------


def test_train_config_mutual_exclusion_and_yaml_hydra_composition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    exp_dir = paths.model_dir("yaml-exp", tmp=False).resolve()

    # Build Hydra searchpath + defaults + interpolation YAML.
    search_dir = tmp_path / "hydra_extra"
    search_dir.mkdir()
    (search_dir / "base_formal.yaml").write_text(
        "base_seed: 11\n"
        "trainer:\n"
        "  logger: [console, swanlab]\n"
        "  use_v1: true\n"
        "  save_freq: -1\n"
        f"  default_local_dir: {exp_dir / 'ckpts'}\n"
        f"  rollout_data_dir: {exp_dir / 'rollouts'}\n"
        "  evaluation:\n"
        f"    _target_: {policy.COORDINATOR_TARGET}\n"
        f"    output: {exp_dir / 'evaluation'}\n"
        f"    bootstrap: {exp_dir / 'bootstrap'}\n"
        "    datasets:\n"
        "      - name: math500\n"
        "        domain: math\n"
        f"        path: {exp_dir / 'math500.parquet'}\n"
        "        verifier: math\n"
        "        n: 1\n"
        "        protocol: public\n"
        "        panel_ids: [q0]\n"
        "    protocols:\n"
        "      public:\n"
        "        temperature: 1.0\n"
        "        max_new_tokens: 512\n"
        "        prompt_limit: 256\n"
        "    accuracy_enabled: false\n"
        "    schedules:\n"
        "      banks:\n"
        "        at: [0]\n"
        "        every: 1\n"
        "        start: 1\n",
        encoding="utf-8",
    )
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    yaml_cfg = cfg_dir / "exp.yaml"
    yaml_cfg.write_text(
        f"hydra:\n  searchpath:\n    - file://{search_dir}\n"
        "defaults:\n  - base_formal\n  - _self_\n"
        "data:\n  seed: ${base_seed}\n"
        "actor_rollout_ref:\n  model:\n    path: initial\n",
        encoding="utf-8",
    )
    json_cfg = cfg_dir / "exp.json"
    json_cfg.write_text(json.dumps({"trainer": {"logger": ["console"]}}), encoding="utf-8")

    # Mutual exclusion in both Python API and CLI.
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.run_train("yaml-exp", config_json=json_cfg, config_yaml=yaml_cfg, dry_run=True)
    with pytest.raises(SystemExit):
        train.main(["run", "--name", "yaml-exp", "--config-json", str(json_cfg), "--config-yaml", str(yaml_cfg)])

    # YAML CANNOT bypass validate_run_policy()!
    with pytest.raises(ValueError, match="swanlab"):
        train.run_train(
            "yaml-exp",
            config_yaml=yaml_cfg,
            overrides=["trainer.logger=[console]"],
            dry_run=True,
            env={"SWANLAB_API_KEY": "k"},
        )

    # Valid YAML dry-run writes ZERO files into exp_dir (P0-4)!
    out = train.run_train(
        "yaml-exp",
        config_yaml=yaml_cfg,
        overrides=["base_seed=99"],
        dry_run=True,
        env={"SWANLAB_API_KEY": "k"},
    )
    assert out == exp_dir
    assert not exp_dir.exists()

    # Actual launch preserves Hydra defaults/searchpath/interpolation/overrides inside per-attempt launch_config.yaml
    # and NEVER overwrites an immutable exp_dir/config.yaml!
    exp_dir.mkdir(parents=True)
    immutable_input = exp_dir / "config.yaml"
    immutable_bytes = yaml_cfg.read_bytes()
    immutable_input.write_bytes(immutable_bytes)

    launched_cfgs: list[tuple[Path, dict[str, Any]]] = []

    def fake_launch(cmd: list[str], **kw: Any) -> None:
        cfg_dir_arg = Path(cmd[cmd.index("--config-path") + 1])
        cfg_name_arg = cmd[cmd.index("--config-name") + 1]
        launch_file = cfg_dir_arg / f"{cfg_name_arg}.yaml"
        assert cfg_dir_arg.parent == exp_dir / "attempts"
        assert cfg_name_arg == "launch_config"
        launched_cfgs.append((launch_file, OmegaConf.to_container(OmegaConf.load(launch_file), resolve=True)))
        Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]).write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/yaml", "rows": 1}),
            encoding="utf-8",
        )

    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(train.subprocess, "run", fake_launch)
    train.run_train(
        "yaml-exp",
        config_yaml=immutable_input,
        overrides=["base_seed=99"],
        env={"SWANLAB_API_KEY": "k"},
    )
    assert immutable_input.read_bytes() == immutable_bytes
    assert len(launched_cfgs) == 1
    assert launched_cfgs[0][1]["data"]["seed"] == 99
    assert launched_cfgs[0][1]["trainer"]["use_v1"] is True


def test_train_ray_env_cleaning_plugin_probing_and_selective_py_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    fusion_model = _make_hf_dir(tmp_path / "fusion", architectures=["MirrorOPDFusionForCausalLM"])
    src_venv = tmp_path / "shared_venv"
    dst_venv = tmp_path / "local_venv"
    shared_py = src_venv / "bin" / "python"
    local_py = dst_venv / "bin" / "python"
    shared_py.parent.mkdir(parents=True)
    local_py.parent.mkdir(parents=True)
    shared_py.write_text("", encoding="utf-8")
    local_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(train.sys, "executable", str(local_py))
    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    captured: list[tuple[list[str], dict[str, str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kw: Any) -> None:
        cfg_dir_arg = Path(cmd[cmd.index("--config-path") + 1])
        cfg_name_arg = cmd[cmd.index("--config-name") + 1]
        cfg_written = OmegaConf.to_container(OmegaConf.load(cfg_dir_arg / f"{cfg_name_arg}.yaml"), resolve=True)
        captured.append((list(cmd), dict(kw["env"]), cfg_written))

    monkeypatch.setattr(train.subprocess, "run", fake_run)

    base_env = {
        "MIRROROPD_VENV_SRC": str(src_venv),
        "MIRROROPD_VENV_DST": str(dst_venv),
        "RAY_ADDRESS": "10.0.0.1:6379",
        "RAY_ADDRESS_EXTRA": "x",
        "RAY_NAMESPACE": "ns",
        "RAY_JOB_ID": "job1",
    }

    # Case 1: Re-exec actually happened AND config points to known shared venv -> rewrite py_executable!
    cfg1 = {
        "trainer": {"logger": ["console"], "save_freq": -1},
        "actor_rollout_ref": {"model": {"path": str(fusion_model)}},
        "ray_kwargs": {"ray_init": {"runtime_env": {"py_executable": str(shared_py)}}},
    }
    train.run_train("reexec-shared", cfg1, tmp=True, env={**base_env, "MIRROROPD_LOCAL_VENV_REEXEC": "1"})
    _, env1, written1 = captured[-1]
    assert written1["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(local_py)
    assert env1["VLLM_PLUGINS"] == "mirroropd_fusion"
    for var in ("RAY_ADDRESS", "RAY_ADDRESS_EXTRA", "RAY_NAMESPACE", "RAY_JOB_ID"):
        assert var not in env1

    # Case 2: Re-exec happened, but config specifies a CUSTOM worker interpreter -> MUST preserve custom interpreter!
    cfg2 = {
        "trainer": {"logger": ["console"], "save_freq": -1},
        "actor_rollout_ref": {"model": {"path": str(fusion_model)}},
        "ray_kwargs": {"ray_init": {"runtime_env": {"py_executable": "/opt/custom/bin/python"}}},
    }
    train.run_train("reexec-custom", cfg2, tmp=True, env={**base_env, "MIRROROPD_LOCAL_VENV_REEXEC": "1"})
    _, _, written2 = captured[-1]
    assert written2["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == "/opt/custom/bin/python"

    # Case 3: Re-exec did NOT happen (MIRROROPD_LOCAL_VENV_REEXEC unset) -> MUST NOT rewrite py_executable!
    train.run_train("no-reexec", cfg1, tmp=True, env=base_env)
    _, _, written3 = captured[-1]
    assert written3["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] == str(shared_py)

    # Case 4: local_guard=True preserves ambient Ray variables.
    train.run_train("local-guard", cfg1, tmp=True, local_guard=True, env=base_env)
    _, env4, _ = captured[-1]
    assert env4["RAY_ADDRESS"] == "10.0.0.1:6379"
    assert env4["RAY_NAMESPACE"] == "ns"


def test_train_per_attempt_receipt_rejects_stale_and_verifies_checkpoints_and_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "deadbeef")
    exp_name = "formal-v2"
    exp_dir = paths.model_dir(exp_name, tmp=False).resolve()
    exp_dir.mkdir(parents=True)

    # Plant a STALE swanlab_receipt.json from a previous attempt -> MUST NOT satisfy this attempt!
    stale_receipt = exp_dir / "swanlab_receipt.json"
    stale_receipt.write_text(
        json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/stale", "rows": 5}),
        encoding="utf-8",
    )

    cfg = _formal_cfg(
        exp_name,
        save_freq=1,
        update_budget={"total": 80, "eval_every": 16, "save_every": 16, "save_at": [32]},
    )

    # Attempt 1: subprocess succeeds but does NOT write THIS attempt's unique MIRROROPD_RUN_RECEIPT.
    seen_receipt_paths: list[Path] = []

    def fake_run_no_receipt(cmd: list[str], **kw: Any) -> None:
        driver_receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        cfg_dir_arg = Path(cmd[cmd.index("--config-path") + 1])
        cfg_name_arg = cmd[cmd.index("--config-name") + 1]
        written_cfg = OmegaConf.to_container(OmegaConf.load(cfg_dir_arg / f"{cfg_name_arg}.yaml"), resolve=True)
        ray_receipt = Path(written_cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["MIRROROPD_RUN_RECEIPT"])
        assert driver_receipt == ray_receipt
        assert driver_receipt != stale_receipt
        assert not driver_receipt.exists()
        seen_receipt_paths.append(driver_receipt)

    monkeypatch.setattr(train.subprocess, "run", fake_run_no_receipt)
    with pytest.raises(RuntimeError, match="receipt missing"):
        train.run_train(exp_name, cfg, env={"SWANLAB_API_KEY": "secret-key"})
    assert not (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).exists()

    # Attempt 2: writes valid cloud receipt, but terminal checkpoint is model_only (unresumable) -> MUST fail!
    def fake_run_bad_terminal(cmd: list[str], **kw: Any) -> None:
        receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        assert receipt not in seen_receipt_paths
        seen_receipt_paths.append(receipt)
        receipt.write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/2", "rows": 10}),
            encoding="utf-8",
        )
        _make_model_only_ckpt(exp_dir / "ckpts" / "global_step_2", update=32, global_step=2)
        _make_model_only_ckpt(exp_dir / "ckpts" / "global_step_5", update=80, global_step=5)

    monkeypatch.setattr(train.subprocess, "run", fake_run_bad_terminal)
    with pytest.raises(ValueError, match="lacks full recovery state"):
        train.run_train(exp_name, cfg, env={"SWANLAB_API_KEY": "secret-key"})
    assert not (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).exists()

    # Attempt 3: valid cloud receipt + full resumable terminal checkpoint -> publishes u32, u80 & bound TRAIN_COMPLETE!
    def fake_run_good(cmd: list[str], **kw: Any) -> None:
        receipt = Path(kw["env"]["MIRROROPD_RUN_RECEIPT"])
        assert receipt not in seen_receipt_paths
        seen_receipt_paths.append(receipt)
        receipt.write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/3", "rows": 12}),
            encoding="utf-8",
        )
        (exp_dir / "ckpts" / "global_step_5" / "snapshot.json").unlink(missing_ok=True)
        _make_full_ckpt(exp_dir / "ckpts" / "global_step_5", global_step=5, update=80)

    monkeypatch.setattr(train.subprocess, "run", fake_run_good)
    out = train.run_train(exp_name, cfg, env={"SWANLAB_API_KEY": "secret-key"})
    assert out == exp_dir
    assert (exp_dir / "ckpts" / "u32").is_symlink()
    assert (exp_dir / "ckpts" / "u80").is_symlink()
    assert json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))["swanlab_url"] == "https://swanlab.cn/run/3"
    assert train.is_train_complete(exp_dir, exp_name=exp_name, config=cfg)

    # Bound TRAIN_COMPLETE skips exact replay without re-running subprocess!
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **kw: pytest.fail("should skip verified complete run"))
    assert train.run_train(exp_name, cfg, env={"SWANLAB_API_KEY": "secret-key"}) == exp_dir

    # Changing config/budget invalidates binding -> does NOT skip!
    rerun_calls: list[int] = []

    def fake_run_changed(cmd: list[str], **kw: Any) -> None:
        rerun_calls.append(1)
        Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]).write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/4", "rows": 12}),
            encoding="utf-8",
        )
        _make_full_ckpt(exp_dir / "ckpts" / "global_step_6", global_step=6, update=96)

    monkeypatch.setattr(train.subprocess, "run", fake_run_changed)
    cfg_extended = _formal_cfg(
        exp_name,
        save_freq=1,
        update_budget={"total": 96, "eval_every": 16, "save_every": 16, "save_at": [32]},
    )
    assert not train.is_train_complete(exp_dir, exp_name=exp_name, config=cfg_extended)
    train.run_train(exp_name, cfg_extended, env={"SWANLAB_API_KEY": "secret-key"})
    assert rerun_calls == [1]


def test_train_preserves_immutable_run_dir_config_across_dry_run_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import yaml

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setattr(train, "_git_commit", lambda: "cafe1234")
    exp_name = "immutable-retry-exp"
    exp_dir = paths.model_dir(exp_name, tmp=False).resolve()
    exp_dir.mkdir(parents=True)

    cfg = _formal_cfg(exp_name, save_freq=-1)
    cfg["trainer"]["total_training_steps"] = 4
    cfg_path = exp_dir / "config.yaml"
    original_bytes = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True).encode("utf-8")
    cfg_path.write_bytes(original_bytes)

    # 1. Dry-run writes ZERO files and leaves exp_dir/config.yaml byte-identical.
    before_entries = sorted(p.name for p in exp_dir.iterdir())
    train.run_train(exp_name, config_yaml=cfg_path, dry_run=True, env={"SWANLAB_API_KEY": "k"})
    assert sorted(p.name for p in exp_dir.iterdir()) == before_entries
    assert cfg_path.read_bytes() == original_bytes

    # 2. Failed attempt 1 writes per-attempt launch_config.yaml, NEVER modifies exp_dir/config.yaml.
    seen_attempts: list[tuple[Path, str]] = []

    def fake_fail_then_succeed(cmd: list[str], **kw: Any) -> None:
        attempt_dir = Path(cmd[cmd.index("--config-path") + 1])
        assert cmd[cmd.index("--config-name") + 1] == "launch_config"
        assert (attempt_dir / "launch_config.yaml").is_file()
        meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
        seen_attempts.append((attempt_dir, meta["config_sha256"]))
        if len(seen_attempts) == 1:
            raise RuntimeError("simulated transient failure")
        Path(kw["env"]["MIRROROPD_RUN_RECEIPT"]).write_text(
            json.dumps({"mode": "cloud", "uploaded": True, "url": "https://swanlab.cn/run/ok", "rows": 4}),
            encoding="utf-8",
        )

    monkeypatch.setattr(train.subprocess, "run", fake_fail_then_succeed)
    with pytest.raises(RuntimeError, match="transient failure"):
        train.run_train(exp_name, config_yaml=cfg_path, env={"SWANLAB_API_KEY": "k"})
    assert cfg_path.read_bytes() == original_bytes

    # 3. Retry attempt 2 produces identical config_sha256 & TRAIN_COMPLETE binding, still leaving config.yaml untouched!
    train.run_train(exp_name, config_yaml=cfg_path, env={"SWANLAB_API_KEY": "k"})
    assert cfg_path.read_bytes() == original_bytes
    assert len(seen_attempts) == 2
    assert seen_attempts[0][0] != seen_attempts[1][0]
    assert seen_attempts[0][1] == seen_attempts[1][1]
    assert train.is_train_complete(exp_dir, exp_name=exp_name, config=cfg)

    # 4. Attempt 3 skips cleanly against untouched immutable config.yaml!
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **kw: pytest.fail("should skip verified complete run"))
    train.run_train(exp_name, config_yaml=cfg_path, env={"SWANLAB_API_KEY": "k"})
    assert cfg_path.read_bytes() == original_bytes


@pytest.mark.parametrize("profile", sorted(policy.SMOKE_PROFILES))
def test_train_cli_tmp_smoke_profiles_use_pkg_reward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str
) -> None:
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    student = _make_hf_dir(tmp_path / "student")
    teacher = _make_hf_dir(tmp_path / "teacher")

    # Dry-run validates without writing any files into exp_dir!
    rc = train.main(
        [
            "run",
            "--name",
            f"smoke-{profile}",
            "--tmp",
            "--smoke-profile",
            profile,
            "--model-path",
            str(student),
            "--teacher-model-path",
            str(teacher),
            "--dry-run",
        ]
    )
    assert rc == 0
    exp_dir = paths.model_dir(f"smoke-{profile}", tmp=True)
    assert not exp_dir.exists()

    # Actual launch writes complete canonical PPO launch_config.yaml under attempts/<attempt_id>/!
    launched: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kw: Any) -> None:
        cfg_dir = Path(cmd[cmd.index("--config-path") + 1])
        cfg_name = cmd[cmd.index("--config-name") + 1]
        launched.append(OmegaConf.to_container(OmegaConf.load(cfg_dir / f"{cfg_name}.yaml"), resolve=True))

    monkeypatch.setattr(train, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(train.subprocess, "run", fake_run)
    rc2 = train.main(
        [
            "run",
            "--name",
            f"smoke-{profile}",
            "--tmp",
            "--smoke-profile",
            profile,
            "--model-path",
            str(student),
            "--teacher-model-path",
            str(teacher),
        ]
    )
    assert rc2 == 0
    assert len(launched) == 1
    saved = launched[0]
    assert not (exp_dir / "config.yaml").exists()
    assert saved["trainer"]["logger"] == ["console"]
    assert saved["reward"]["custom_reward_function"] == {
        "path": policy.REWARD_PKG_PATH,
        "name": policy.REWARD_FUNC_NAME,
    }
    assert "reward_model" in saved["reward"]
    assert "full_determinism" in saved["actor_rollout_ref"]["rollout"]
    assert "transfer_queue" in saved
    assert saved["actor_rollout_ref"]["model"]["path"] == str(student)
    assert saved["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(teacher)

    oc = OmegaConf.create(saved)
    validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))

    # --smoke-profile without --tmp MUST be rejected!
    with pytest.raises(SystemExit):
        train.main(["run", "--name", f"bad-{profile}", "--smoke-profile", profile, "--dry-run"])


# ---------------------------------------------------------------------------
# 3. Unified eval.py Contracts
# ---------------------------------------------------------------------------


def _build_all_suite_fixture(tmp_path: Path) -> tuple[Path, Path]:
    hf = _make_hf_dir(tmp_path / "hf_model")
    bench_root = tmp_path / "data" / "benchmarks"
    bench_root.mkdir(parents=True)

    math_proto = GenerationProtocol(max_new_tokens=32, stop_token_ids=(151643, 151645))
    ood_proto = GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))

    math_payload = {
        "questions": [{"id": "m0", "dataset": "MATH-500", "domain": "math", "prompt_ids": [1, 2]}],
        "datasets": {
            "MATH-500": DatasetSpec(
                "MATH-500", "math", str(bench_root / "MATH-500.parquet"), "math", 2, "math"
            ).__dict__
        },
        "protocols": {"math": math_proto.metadata()},
    }
    ood_payload = {
        "questions": [{"id": "o0", "dataset": "IFEval", "domain": "if", "prompt_ids": [3, 4]}],
        "datasets": {
            "IFEval": DatasetSpec("IFEval", "if", str(bench_root / "IFEval.parquet"), "ifeval", 1, "if").__dict__
        },
        "protocols": {"if": ood_proto.metadata()},
    }
    (bench_root / "math5_questions.json").write_text(json.dumps(math_payload), encoding="utf-8")
    (bench_root / "ood3_questions.json").write_text(json.dumps(ood_payload), encoding="utf-8")
    return hf, tmp_path / "data"


def _populate_complete_eval_dir(
    out_dir: Path, *, hf: Path, suite: str
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(suite)
    model_id = checkpoint_identity(hf)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs.json").write_text(json.dumps(input_binding(inputs, datasets, protocols)), encoding="utf-8")
    rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for q in questions:
        spec = datasets[q["dataset"]]
        proto = protocols[spec.protocol]
        for idx in range(spec.n):
            key = (q["dataset"], q["id"], idx)
            rid = evaluation.canonical_row_id(model_id, key)
            rows.append(
                {
                    "id": rid,
                    "dataset": q["dataset"],
                    "source_id": q["id"],
                    "sample_index": idx,
                    "seed": proto.sample_seed(*key),
                    "protocol_id": proto.protocol_id,
                    "response_ids": [10, 11],
                    "response_tokens": 2,
                }
            )
            scores.append(
                {
                    "id": rid,
                    "dataset": q["dataset"],
                    "source_id": q["id"],
                    "sample_index": idx,
                    "score": 1.0,
                    "canonical_score": 1.0,
                }
            )
    (out_dir / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    (out_dir / "complete.json").write_text(
        json.dumps({"expected": len(rows), "responses": len(rows), "scores": len(scores)}),
        encoding="utf-8",
    )
    return model_id, rows, scores


def test_is_eval_complete_read_only_slot3_seed_content_id_and_suite_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf, data_root = _build_all_suite_fixture(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    out_all = tmp_path / "eval_all"
    model_id, rows, scores = _populate_complete_eval_dir(out_all, hf=hf, suite="all")
    assert len(rows) == 3  # 2 math5 + 1 ood3
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True
    assert evaluation.is_eval_complete(out_all, suite="all", expected_model=model_id) is True
    # P0-5: omitting expected model identity MUST return False by default (never blindly trust inputs.json)!
    assert evaluation.is_eval_complete(out_all, suite="all") is False
    assert evaluation.is_eval_complete(out_all, suite="all", expected_model="different-model-digest") is False
    assert evaluation.eval_status(out_all)["state"] == "graded"

    # Changing weights at the SAME checkpoint path MUST invalidate skip!
    orig_weights = (hf / "model.safetensors").read_bytes()
    (hf / "model.safetensors").write_bytes(b"changed-weights-v2")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    (hf / "model.safetensors").write_bytes(orig_weights)
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True

    # Partial suite (math5_n32) MUST NOT pass --suite all!
    out_math = tmp_path / "eval_math"
    _populate_complete_eval_dir(out_math, hf=hf, suite="math5_n32")
    assert evaluation.is_eval_complete(out_math, suite="math5_n32", model=hf) is True
    assert evaluation.is_eval_complete(out_math, suite="all", model=hf) is False

    # 1. Path-derived row ID (eval.py:180 defect) MUST be rejected!
    bad_id_rows = [dict(r) for r in rows]
    bad_id_rows[0]["id"] = identity([str(hf), ("MATH-500", "m0", 0)])
    bad_id_scores = [dict(s) for s in scores]
    bad_id_scores[0]["id"] = bad_id_rows[0]["id"]
    (out_all / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad_id_rows), encoding="utf-8")
    (out_all / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in bad_id_scores), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    # 2. Bad seed MUST be rejected!
    bad_seed_rows = [dict(r) for r in rows]
    bad_seed_rows[0]["seed"] = bad_seed_rows[0]["seed"] + 1
    (out_all / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad_seed_rows), encoding="utf-8")
    (out_all / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    # 3. Duplicate/conflicting row MUST be rejected!
    dup_rows = [*rows, dict(rows[0])]
    (out_all / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dup_rows), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    # 4. Mismatched score ID MUST be rejected!
    (out_all / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    bad_score = [dict(s) for s in scores]
    bad_score[0]["id"] = "forged-score-id"
    (out_all / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in bad_score), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False

    # 5. summary.json != metrics.json MUST be rejected!
    (out_all / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    (out_all / "summary.json").write_text(json.dumps({"acc": 0.5}), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    (out_all / "summary.json").write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is True

    # 6. Strictly READ-ONLY: truncated responses.jsonl returns False and never writes append-repair.json.
    truncated_bytes = ("".join(json.dumps(r) + "\n" for r in rows) + '{"id":').encode("utf-8")
    (out_all / "responses.jsonl").write_bytes(truncated_bytes)
    before_files = sorted(p.name for p in out_all.iterdir())
    assert evaluation.is_eval_complete(out_all, suite="all", model=hf) is False
    assert (out_all / "responses.jsonl").read_bytes() == truncated_bytes
    assert sorted(p.name for p in out_all.iterdir()) == before_files
    assert not (out_all / "append-repair.json").exists()
    # Lightweight eval_status stays separate from authoritative gate.
    assert evaluation.eval_status(out_all)["state"] == "graded"
    assert model_id == checkpoint_identity(hf)


def test_seed_from_donor_verifies_original_identities_and_rejects_corrupted_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf, data_root = _build_all_suite_fixture(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    questions, datasets, protocols, qhash = evaluation.load_suite_questions("math5_n32")
    model_id = checkpoint_identity(hf)
    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}

    donor = tmp_path / "donor"
    donor.mkdir()
    donor_ds = {"MATH-500": DatasetSpec("MATH-500", "math", datasets["MATH-500"].path, "math", 1, "math")}
    (donor / "inputs.json").write_text(json.dumps(input_binding(inputs, donor_ds, protocols)), encoding="utf-8")

    key0 = ("MATH-500", "m0", 0)
    proto = protocols["math"]
    valid_row = {
        "id": evaluation.canonical_row_id(model_id, key0),
        "dataset": "MATH-500",
        "source_id": "m0",
        "sample_index": 0,
        "seed": proto.sample_seed(*key0),
        "protocol_id": proto.protocol_id,
        "response_ids": [5, 6],
        "response_tokens": 2,
    }

    # Corrupted donor row with path-derived or forged ID MUST be rejected (NEVER blindly re-signed!).
    forged_row = dict(valid_row, id=identity([str(hf), key0]))
    (donor / "responses.jsonl").write_text(json.dumps(forged_row) + "\n", encoding="utf-8")
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="Row ID mismatch"):
        evaluation.seed_from_donor(
            donor, target, hf, questions=questions, datasets=datasets, protocols=protocols, inputs=inputs
        )
    assert not (target / "responses.jsonl").exists()

    # Valid canonical donor row imports cleanly and keeps canonical content-derived ID.
    (donor / "responses.jsonl").write_text(json.dumps(valid_row) + "\n", encoding="utf-8")
    imported = evaluation.seed_from_donor(
        donor, target, hf, questions=questions, datasets=datasets, protocols=protocols, inputs=inputs
    )
    assert imported == 1
    assert (
        evaluation.seed_from_donor(
            donor, target, hf, questions=questions, datasets=datasets, protocols=protocols, inputs=inputs
        )
        == 0
    )
    saved_rows = [json.loads(line) for line in (target / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(saved_rows) == 1
    assert saved_rows[0]["id"] == evaluation.canonical_row_id(model_id, key0)


def test_immutable_model_manifest_single_hash_and_drift_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hf = _make_hf_dir(tmp_path / "hf")
    model_id, inventory = evaluation.compute_immutable_model_manifest(hf)
    assert model_id == checkpoint_identity(hf)
    assert [entry[0] for entry in inventory] == ["config.json", "model.safetensors", "tokenizer_config.json"]
    assert all(len(entry) == 4 for entry in inventory)

    # P0-6: A writable HF directory is NEVER immutable, even if caller passes immutable=True!
    assert evaluation.is_immutable_model_dir(hf) is False

    hash_calls: list[Path] = []
    real_cid = evaluation.checkpoint_identity

    def spy_cid(path: Path) -> str:
        hash_calls.append(Path(path))
        return real_cid(path)

    monkeypatch.setattr(evaluation, "checkpoint_identity", spy_cid)
    mutable_id, _ = evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=True)
    assert mutable_id == model_id
    assert len(hash_calls) == 1

    # 1. With an explicitly read-only published model dir + immutable=True + matching manifest,
    #    checkpoint_identity is NOT re-called!
    hash_calls.clear()
    with _readonly_model_dir(hf):
        assert evaluation.is_immutable_model_dir(hf) is True
        reused_id, reused_inv = evaluation.resolve_model_identity(
            hf, immutable_manifest=(model_id, inventory), immutable=True
        )
        assert reused_id == model_id and reused_inv == inventory
        assert hash_calls == []

        # 2. When immutable=False, ALWAYS recompute full content hash even for read-only dir!
        fresh_id, _ = evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=False)
        assert fresh_id == model_id
        assert len(hash_calls) == 1

    # 3. Any file drift (even same-size atomic inode replacement!) raises immediately!
    tmp_weights = hf / "model.safetensors.new"
    tmp_weights.write_bytes(b"hf-weights")
    os.replace(tmp_weights, hf / "model.safetensors")
    with pytest.raises(ValueError, match="drifted"):
        evaluation.verify_model_manifest(hf, inventory)
    with _readonly_model_dir(hf):
        with pytest.raises(ValueError, match="drifted"):
            evaluation.resolve_model_identity(hf, immutable_manifest=(model_id, inventory), immutable=True)

    # 4. run_eval detects drift occurring during evaluate_checkpoint (including same-size same-mtime
    #    in-place tampering on mutable models via full content rehash)!
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    hf2, data_root = _build_all_suite_fixture(tmp_path / "run_eval_case")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mid2, inv2 = evaluation.compute_immutable_model_manifest(hf2)

    def mutating_eval_inplace(**kwargs: Any) -> None:
        wpath = hf2 / "model.safetensors"
        st = wpath.stat()
        # Overwrite same byte length IN-PLACE and restore mtime_ns so inode/size/mtime all match!
        with wpath.open("r+b") as fh:
            fh.write(b"XF-WEIGHTS")
        os.utime(wpath, ns=(st.st_atime_ns, st.st_mtime_ns))

    monkeypatch.setattr(evaluation, "evaluate_checkpoint", mutating_eval_inplace)
    with pytest.raises(ValueError, match="drifted"):
        evaluation.run_eval(
            model=hf2,
            suite="math5_n32",
            name="drift-test",
            step=1,
            phase="score",
            immutable=True,
            immutable_manifest=(mid2, inv2),
        )


def test_direct_run_eval_and_seed_from_donor_acquire_common_writer_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    hf, data_root = _build_all_suite_fixture(tmp_path / "lock_case")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    out_dir = paths.eval_dir("locked-eval", 8, "math5_n32", tmp=False)
    lock_file = evaluation.eval_lock_path(out_dir)

    probe = (
        "import fcntl, sys; "
        "fh = open(sys.argv[1], 'a+'); "
        "\ntry:\n"
        "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    sys.exit(0)\n"
        "except BlockingIOError:\n"
        "    sys.exit(2)\n"
    )

    entered = threading.Event()
    release = threading.Event()

    def blocked_evaluate_checkpoint(**kwargs: Any) -> None:
        # While inside run_eval (including nested seed_from_donor), the common flock MUST be held!
        entered.set()
        release.wait(timeout=10)

    monkeypatch.setattr(evaluation, "evaluate_checkpoint", blocked_evaluate_checkpoint)

    # Create a valid donor so run_eval also exercises reentrant locking into seed_from_donor!
    donor = tmp_path / "donor"
    _populate_complete_eval_dir(donor, hf=hf, suite="math5_n32")

    worker = threading.Thread(
        target=lambda: evaluation.run_eval(
            model=hf,
            suite="math5_n32",
            name="locked-eval",
            step=8,
            phase="score",
            seed_from=donor,
        )
    )
    worker.start()
    assert entered.wait(timeout=10)
    try:
        res = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
        assert res.returncode == 2
    finally:
        release.set()
        worker.join(timeout=10)
    assert not worker.is_alive()

    # Lock is cleanly released after run_eval exits.
    res_after = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
    assert res_after.returncode == 0
