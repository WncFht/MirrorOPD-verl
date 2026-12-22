# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python Hydra config composition, smoke profiles, and strict run policy validation."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from examples.mirroropd import paths

REWARD_PKG_PATH = "pkg://verl.utils.reward_score.one_shot_opd"
REWARD_FUNC_NAME = "reward_func"

COORDINATOR_TARGET = "verl.trainer.evaluation.coordinator.EvaluationCoordinator"
PER_INNER_TARGET = "examples.mirroropd.launchers.callbacks.PerInnerReadout"
ALLOWED_EVAL_TARGETS = frozenset({COORDINATOR_TARGET, PER_INNER_TARGET})
RETIRED_EVAL_OPTIONS = frozenset({"compact_panel", "branch_start_update"})
SMOKE_PROFILES = frozenset({"sampled", "full_rkl", "full_fkl", "mirror"})
_HYDRA_DEFAULT_RUN_DIR = "outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}"


def _to_plain(obj: Any, *, resolve: bool = False) -> Any:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            if resolve:
                try:
                    return OmegaConf.to_container(obj, resolve=True)
                except Exception:
                    return OmegaConf.to_container(obj, resolve=False)
            return OmegaConf.to_container(obj, resolve=False)
    except ImportError:
        pass
    if isinstance(obj, Mapping):
        return {k: _to_plain(v, resolve=resolve) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v, resolve=resolve) for v in obj]
    return obj


def _is_under(path_value: str | os.PathLike[str], root: Path) -> bool:
    return Path(path_value).expanduser().resolve().is_relative_to(root.expanduser().resolve())


@contextmanager
def _scoped_env(env: Mapping[str, str] | None) -> Iterator[None]:
    if env is None:
        yield
        return
    previous = os.environ.copy()
    os.environ.clear()
    os.environ.update({str(k): str(v) for k, v in env.items()})
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


def validate_run_policy(
    config: Mapping[str, Any] | Any,
    mode: str = "formal",
    *,
    env: Mapping[str, str] | None = None,
    allow_inner_readout: bool = False,
) -> None:
    """Enforce formal vs tmp logging, raw rollout archival, path containment, and evaluation policy."""
    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported run policy mode: {mode!r}; expected 'formal' or 'tmp'")

    cfg = _to_plain(config, resolve=True)
    if not isinstance(cfg, Mapping):
        raise ValueError("config must be a mapping or DictConfig")

    trainer = cfg.get("trainer")
    if trainer is None:
        trainer = {}
    if not isinstance(trainer, Mapping):
        raise ValueError("config.trainer must be a mapping")

    logger = trainer.get("logger")
    if isinstance(logger, str):
        loggers = [logger]
    elif isinstance(logger, Sequence) and not isinstance(logger, bytes | bytearray):
        loggers = [str(item) for item in logger]
    else:
        loggers = []

    env_map = {} if env is None else env
    tmp_base = paths.tmp_root()

    if mode == "tmp":
        if "swanlab" in loggers:
            raise ValueError("tmp/smoke runs must not use swanlab logger")
        if loggers != ["console"]:
            raise ValueError(f"tmp/smoke runs must use console logger only, got {loggers!r}")
        hydra_cfg = cfg.get("hydra")
        hydra_run_dir = (
            hydra_cfg.get("run", {}).get("dir")
            if isinstance(hydra_cfg, Mapping) and isinstance(hydra_cfg.get("run"), Mapping)
            else None
        )
        output_candidates = (
            ("trainer.default_local_dir", trainer.get("default_local_dir")),
            ("trainer.rollout_data_dir", trainer.get("rollout_data_dir")),
            ("trainer.validation_data_dir", trainer.get("validation_data_dir")),
            ("hydra.run.dir", hydra_run_dir),
        )
        for field_name, candidate in output_candidates:
            if candidate and not _is_under(candidate, tmp_base):
                raise ValueError(f"tmp/smoke output path {field_name}={candidate!r} must be under {tmp_base}")
        tmp_eval = trainer.get("evaluation")
        if isinstance(tmp_eval, Mapping):
            tmp_target = tmp_eval.get("_target_")
            if isinstance(tmp_target, str) and tmp_target in ALLOWED_EVAL_TARGETS:
                _validate_native_evaluation_preconditions(cfg, trainer, tmp_target)
        return

    # mode == "formal"
    if "swanlab" not in loggers:
        raise ValueError(f"formal runs require 'swanlab' in trainer.logger, got {loggers!r}")

    raw_swanlab_mode = env_map["SWANLAB_MODE"] if "SWANLAB_MODE" in env_map else cfg.get("swanlab_mode", "cloud")
    swanlab_mode = str("" if raw_swanlab_mode is None else raw_swanlab_mode).strip().lower()
    if swanlab_mode != "cloud":
        raise ValueError(f"formal runs require SWANLAB_MODE=cloud, got {swanlab_mode!r}")

    if trainer.get("use_v1") is not True:
        raise ValueError("formal raw rollout saving requires trainer.use_v1=True")

    rollout_dir = trainer.get("rollout_data_dir")
    if not rollout_dir:
        raise ValueError("formal runs require trainer.rollout_data_dir for raw unpadded rollout saving")
    if trainer.get("rollout_save_raw") is False or trainer.get("save_unpadded_rollouts") is False:
        raise ValueError("formal runs must preserve raw unpadded rollout tokens")

    for key in ("default_local_dir", "rollout_data_dir"):
        val = trainer.get(key)
        if val and _is_under(val, tmp_base):
            raise ValueError(f"formal run trainer.{key}={val!r} must not write under tmp_root {tmp_base}")

    evaluation = trainer.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("formal runs require trainer.evaluation with fixed-bank RKL/FKL")

    target = evaluation.get("_target_")
    if not isinstance(target, str) or target not in ALLOWED_EVAL_TARGETS:
        raise ValueError(
            f"formal heldout requires trainer.evaluation._target_ in {sorted(ALLOWED_EVAL_TARGETS)}, got {target!r}"
        )

    _validate_native_evaluation_preconditions(cfg, trainer, target)

    from verl.trainer.evaluation.config import EvaluationConfig

    options = {k: v for k, v in evaluation.items() if k != "_target_"}
    if target == PER_INNER_TARGET:
        retired = sorted(RETIRED_EVAL_OPTIONS & set(options))
        if retired:
            raise ValueError(f"Retired PerInnerReadout options are forbidden: {retired}")
        cadence = options.pop("heldout_cadence", "outer")
        if cadence not in {"outer", "inner"}:
            raise ValueError(f"heldout_cadence must be 'outer' or 'inner', got {cadence!r}")
        if cadence == "inner" and not allow_inner_readout:
            raise ValueError("formal runs forbid inner-update heldout reads unless allow_inner_readout=True")

    parsed = EvaluationConfig.parse(options)
    if not parsed.datasets:
        raise ValueError("formal runs require at least one dataset in trainer.evaluation.datasets")
    has_public_panel = any(len(d.panel_ids) > 0 for d in parsed.datasets)
    has_external_fixed = bool(parsed.fixed_banks)
    has_source_holdout = bool(parsed.source_enabled)
    if not (has_public_panel or has_external_fixed or has_source_holdout):
        raise ValueError(
            "formal runs require a non-empty effective heldout panel "
            "(non-empty trainer.evaluation.datasets[*].panel_ids, fixed_banks, or source_enabled=True)"
        )
    boot = Path(parsed.bootstrap).expanduser().resolve()
    out = Path(parsed.output).expanduser().resolve()
    if boot == out or boot.is_relative_to(out) or out.is_relative_to(boot):
        raise ValueError(f"formal trainer.evaluation.bootstrap ({boot}) and output ({out}) must be strictly disjoint")
    banks = parsed.schedules["banks"]
    if not (banks.due(0, 1) and banks.every == 1 and banks.start <= 1):
        raise ValueError("formal heldout banks must run initially and every outer")
    if has_source_holdout and not (has_public_panel or has_external_fixed):
        source_sched = parsed.schedules["source"]
        if not (source_sched.due(0, 1) and source_sched.every == 1 and source_sched.start <= 1):
            raise ValueError(
                "formal source-only heldout requires trainer.evaluation.schedules.source "
                "to run initially and every outer"
            )

    actor_ref = cfg.get("actor_rollout_ref")
    actor_cfg = actor_ref.get("actor") if isinstance(actor_ref, Mapping) else None
    ckpt_cfg = actor_cfg.get("checkpoint") if isinstance(actor_cfg, Mapping) else None
    if isinstance(ckpt_cfg, Mapping) and "save_contents" in ckpt_cfg and "load_contents" in ckpt_cfg:
        from omegaconf import OmegaConf

        from verl.trainer.evaluation.checkpoint import validate_checkpoint_policy

        validate_checkpoint_policy(OmegaConf.create(cfg), final_export=parsed.final_export)


def _validate_native_evaluation_preconditions(
    cfg: Mapping[str, Any],
    trainer: Mapping[str, Any],
    target: str,
) -> None:
    """Enforce native ``EvaluationCoordinator`` / ``PerInnerReadout`` fresh-run & sync preconditions."""
    if "val_before_train" in trainer and trainer["val_before_train"] is not True:
        raise ValueError(f"{target} requires trainer.val_before_train=True, got {trainer['val_before_train']!r}")

    resume_mode = trainer.get("resume_mode", "disable")
    if resume_mode != "disable":
        raise ValueError(f"{target} requires a fresh run with trainer.resume_mode='disable', got {resume_mode!r}")

    if trainer.get("resume_from_path"):
        raise ValueError(
            f"{target} requires a fresh run without trainer.resume_from_path={trainer.get('resume_from_path')!r}"
        )

    test_freq = trainer.get("test_freq")
    if test_freq is not None and int(test_freq) > 0:
        raise ValueError(f"{target} owns schedules and requires trainer.test_freq <= 0, got {test_freq!r}")

    v1_cfg = trainer.get("v1")
    if isinstance(v1_cfg, Mapping) and "trainer_mode" in v1_cfg and v1_cfg["trainer_mode"] != "sync":
        raise ValueError(
            f"{target} requires synchronous training (trainer.v1.trainer_mode='sync'), got {v1_cfg['trainer_mode']!r}"
        )

    distill = cfg.get("distillation")
    if isinstance(distill, Mapping) and "execution_mode" in distill and distill["execution_mode"] != "shared_sync":
        raise ValueError(
            f"{target} requires shared-teacher synchronous training (distillation.execution_mode='shared_sync'), "
            f"got {distill['execution_mode']!r}"
        )

    actor_ref = cfg.get("actor_rollout_ref")
    if isinstance(actor_ref, Mapping):
        rollout = actor_ref.get("rollout")
        if isinstance(rollout, Mapping) and "n" in rollout and rollout["n"] != 1:
            raise ValueError(
                f"{target} requires one training trajectory per question (actor_rollout_ref.rollout.n=1), "
                f"got {rollout['n']!r}"
            )


def _compose_from_dir(
    config_dir: Path,
    config_name: str,
    *,
    overrides: Sequence[str],
    env: Mapping[str, str] | None,
) -> dict[str, Any]:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    override_list = [str(item) for item in overrides]
    explicit_hydra_override = any(
        item.lstrip("+~").startswith("hydra.run.dir=") or item.lstrip("+~").startswith("hydra.run=")
        for item in override_list
    )
    with (
        _scoped_env(env),
        initialize_config_dir(config_dir=str(config_dir), version_base=None),
    ):
        composed = compose(config_name=config_name, overrides=override_list, return_hydra_config=True)
        resolved: dict[str, Any] = {}
        for key in composed:
            if key == "hydra":
                continue
            value = composed[key]
            resolved[str(key)] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

        raw_hydra_run = OmegaConf.to_container(composed.hydra.run, resolve=False)
        raw_run_dir = raw_hydra_run.get("dir") if isinstance(raw_hydra_run, Mapping) else None
        if explicit_hydra_override or (raw_run_dir is not None and raw_run_dir != _HYDRA_DEFAULT_RUN_DIR):
            resolved_run_dir = OmegaConf.select(composed, "hydra.run.dir")
            resolved["hydra"] = {"run": {"dir": resolved_run_dir}}
        return resolved


def compose_training_config(
    config_source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    overrides: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compose a YAML/JSON file or in-memory mapping via Hydra and return a plain resolved dict.

    When given a YAML file path, Hydra composes directly from its parent directory so
    ``defaults`` lists, relative includes, ``hydra.searchpath``, and interpolations are preserved.
    """
    from omegaconf import OmegaConf

    if isinstance(config_source, str | os.PathLike):
        src_path = Path(config_source).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Training config file not found: {src_path}")
        if src_path.suffix.lower() != ".json":
            return _compose_from_dir(src_path.parent, src_path.stem, overrides=overrides, env=env)
        mapping: Any = json.loads(src_path.read_text(encoding="utf-8"))
        if not isinstance(mapping, Mapping):
            raise ValueError(f"JSON config must decode to a mapping: {src_path}")
        config_source = mapping

    plain = _to_plain(config_source, resolve=False)
    if not isinstance(plain, Mapping):
        raise TypeError(f"config_source must be a path or mapping, got {type(config_source).__name__}")

    with tempfile.TemporaryDirectory() as temporary:
        tmp_dir = Path(temporary)
        OmegaConf.save(OmegaConf.create(plain), tmp_dir / "config.yaml")
        return _compose_from_dir(tmp_dir, "config", overrides=overrides, env=env)


def compose_on_ppo_base(
    config_overrides: Mapping[str, Any],
    *,
    overrides: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compose ``config_overrides`` on top of canonical ``verl/trainer/config/ppo_trainer.yaml`` via Hydra."""
    from omegaconf import OmegaConf

    plain = _to_plain(config_overrides, resolve=False)
    if not isinstance(plain, Mapping):
        raise TypeError(f"config_overrides must be a mapping, got {type(config_overrides).__name__}")

    ppo_config_dir = (paths.REPO_ROOT / "verl" / "trainer" / "config").resolve()
    if not (ppo_config_dir / "ppo_trainer.yaml").is_file():
        raise FileNotFoundError(f"Canonical PPO base config not found: {ppo_config_dir / 'ppo_trainer.yaml'}")

    payload = dict(plain)
    existing_hydra = payload.get("hydra")
    hydra_block: dict[str, Any] = dict(existing_hydra) if isinstance(existing_hydra, Mapping) else {}
    existing_searchpath = hydra_block.get("searchpath")
    is_seq = isinstance(existing_searchpath, Sequence) and not isinstance(existing_searchpath, str | bytes)
    searchpath = list(existing_searchpath) if is_seq else []
    ppo_search = f"file://{ppo_config_dir}"
    if ppo_search not in searchpath:
        searchpath.append(ppo_search)
    hydra_block["searchpath"] = searchpath
    payload["hydra"] = hydra_block
    payload["defaults"] = ["ppo_trainer", "_self_"]

    with tempfile.TemporaryDirectory() as temporary:
        tmp_dir = Path(temporary)
        OmegaConf.save(OmegaConf.create(payload), tmp_dir / "config.yaml")
        return _compose_from_dir(tmp_dir, "config", overrides=overrides, env=env)


def smoke_profile_config(
    profile: str,
    *,
    name: str,
    student_model: str | os.PathLike[str],
    teacher_model: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build a policy-validated ``--tmp`` smoke training config composed on canonical ``ppo_trainer.yaml``."""
    if profile not in SMOKE_PROFILES:
        raise ValueError(f"Unsupported smoke profile {profile!r}; expected one of {sorted(SMOKE_PROFILES)}")

    exp_dir = paths.model_dir(name, tmp=True).resolve()
    student = str(student_model)
    teacher = student if teacher_model is None else str(teacher_model)

    if profile == "sampled":
        distill_loss: dict[str, Any] = {
            "loss_mode": "k1",
            "mirror": None,
            "use_task_rewards": False,
            "use_policy_gradient": True,
            "advantage_source": "current",
            "policy_loss_mode": "vanilla",
        }
        ppo_epochs = 1
        calculate_log_probs = True
        calculate_entropy = True
        n_gpus = 4
    elif profile == "full_rkl":
        distill_loss = {
            "loss_mode": "mirror",
            "mirror": {
                "objective": "mdpo",
                "estimator": "full_vocab",
                "kappa": 0,
                "eta": 1,
                "diagnostics": False,
            },
            "use_task_rewards": False,
            "use_policy_gradient": False,
            "advantage_source": "current",
            "policy_loss_mode": "vanilla",
            "full_vocab": {
                "backend": "precompute",
                "token_chunk_size": 128,
                "vocab_chunk_size": 8192,
                "async_write": True,
                "prefetch": True,
            },
        }
        ppo_epochs = 2
        calculate_log_probs = False
        calculate_entropy = False
        n_gpus = 4
    elif profile == "full_fkl":
        distill_loss = {
            "loss_mode": "full_forward_kl",
            "mirror": None,
            "use_task_rewards": False,
            "use_policy_gradient": False,
            "advantage_source": "current",
            "policy_loss_mode": "vanilla",
            "full_vocab": {
                "backend": "precompute_fused",
                "forward_teacher_support": "equal",
                "token_chunk_size": 128,
                "vocab_chunk_size": 8192,
                "async_write": False,
                "prefetch": False,
            },
        }
        ppo_epochs = 2
        calculate_log_probs = False
        calculate_entropy = False
        n_gpus = 4
    else:  # profile == "mirror"
        distill_loss = {
            "loss_mode": "mirror",
            "mirror": {
                "objective": "mdpo",
                "estimator": "full_vocab",
                "kappa": 0.5,
                "eta": 0.3,
                "diagnostics": False,
            },
            "use_task_rewards": False,
            "use_policy_gradient": False,
            "advantage_source": "current",
            "policy_loss_mode": "vanilla",
            "full_vocab": {
                "backend": "precompute_fused",
                "token_chunk_size": 128,
                "vocab_chunk_size": 8192,
                "async_write": True,
                "prefetch": True,
            },
        }
        ppo_epochs = 2
        calculate_log_probs = False
        calculate_entropy = False
        n_gpus = 2

    profile_overrides: dict[str, Any] = {
        "hydra": {"run": {"dir": str(exp_dir / "logs")}},
        "data": {
            "train_files": [str(paths.data_root() / "math" / "DAPO" / "train.parquet")],
            "val_files": [str(paths.data_root() / "math" / "MATH-500" / "test.parquet")],
            "train_batch_size": 2 * n_gpus,
            "max_prompt_length": 256,
            "max_response_length": 128,
            "filter_overlong_prompts": True,
            "truncation": "error",
            "shuffle": False,
            "seed": 42,
        },
        "actor_rollout_ref": {
            "hybrid_engine": True,
            "model": {
                "path": student,
                "use_remove_padding": True,
                "use_fused_kernels": False,
                "enable_gradient_checkpointing": True,
            },
            "actor": {
                "strategy": "fsdp2",
                "ppo_mini_batch_size": 2 * n_gpus,
                "ppo_epochs": ppo_epochs,
                "ppo_micro_batch_size": None,
                "ppo_micro_batch_size_per_gpu": 1,
                "use_dynamic_bsz": True,
                "ppo_max_token_len_per_gpu": 4096,
                "use_kl_loss": False,
                "entropy_coeff": 0.0,
                "calculate_entropy": calculate_entropy,
                "optim": {"lr": 1e-6, "lr_scheduler_type": "constant"},
                "fsdp_config": {"param_offload": True, "optimizer_offload": True},
                "checkpoint": {"async_save": False},
            },
            "rollout": {
                "name": "vllm",
                "n": 1,
                "tensor_model_parallel_size": 1,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.25,
                "max_num_seqs": 8,
                "calculate_log_probs": calculate_log_probs,
            },
        },
        "reward": {
            "custom_reward_function": {
                "path": REWARD_PKG_PATH,
                "name": REWARD_FUNC_NAME,
            }
        },
        "algorithm": {
            "adv_estimator": "grpo",
            "use_kl_in_reward": False,
        },
        "distillation": {
            "enabled": True,
            "execution_mode": "shared_sync",
            "nnodes": 0,
            "n_gpus_per_node": 0,
            "teacher_models": {"teacher_model": {"model_path": teacher}},
            "shared_teacher": {
                "infer_max_token_len_per_gpu": 4096,
                "model_dtype": "bfloat16",
            },
            "distillation_loss": distill_loss,
        },
        "trainer": {
            "use_v1": True,
            "v1": {"trainer_mode": "sync"},
            "nnodes": 1,
            "n_gpus_per_node": n_gpus,
            "total_epochs": 1,
            "total_training_steps": 2,
            "save_freq": -1,
            "test_freq": -1,
            "val_before_train": False,
            "resume_mode": "disable",
            "project_name": "MirrorOPD-verl",
            "experiment_name": name,
            "logger": ["console"],
            "default_local_dir": str(exp_dir / "ckpts"),
            "rollout_data_dir": str(exp_dir / "rollouts"),
            "validation_data_dir": str(exp_dir / "validation"),
            "evaluation": None,
        },
    }
    cfg = compose_on_ppo_base(profile_overrides)
    validate_run_policy(cfg, mode="tmp")
    return cfg
