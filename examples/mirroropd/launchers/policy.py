# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python Hydra config composition, smoke profiles, and strict run policy validation."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import runtime

REWARD_PKG_PATH = "pkg://verl.utils.reward_score.one_shot_opd"
REWARD_FUNC_NAME = "reward_func"
ROLLOUT_MODEL_RESOLVER = "examples.mirroropd.assets.registry.rollout_model_path"
EOS_PRIMARY_ID = 151645
EOS_ALT_ID = 151643
STOP_TOKEN_IDS: tuple[int, int] = (EOS_ALT_ID, EOS_PRIMARY_ID)
CLEANED_DAPO_TRAIN_RELPATH = "runs/tim-aligned-full-vocab-50outer-20261122/questions/train.parquet"
CLEANED_MATH500_EVAL_RELPATH = "runs/tim-aligned-full-vocab-50outer-20261122/questions/MATH-500.parquet"
MATH_VAL_BENCHMARKS: tuple[str, ...] = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")
TRAINING_PROFILES = frozenset({"tii_aligned", "native_fast"})

COORDINATOR_TARGET = "verl.trainer.evaluation.coordinator.EvaluationCoordinator"
PER_INNER_TARGET = "examples.mirroropd.launchers.callbacks.PerInnerReadout"
ALLOWED_EVAL_TARGETS = frozenset({COORDINATOR_TARGET, PER_INNER_TARGET})
RETIRED_EVAL_OPTIONS = frozenset({"compact_panel", "branch_start_update"})
SMOKE_PROFILES = frozenset({"sampled", "full_rkl", "full_fkl", "mirror"})
_HYDRA_DEFAULT_RUN_DIR = "outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}"

_to_plain = runtime.to_plain


def _is_under(path_value: str | os.PathLike[str], root: Path) -> bool:
    return Path(path_value).expanduser().resolve().is_relative_to(root.expanduser().resolve())


@contextmanager
def _scoped_env(env: Mapping[str, str] | None) -> Iterator[None]:
    if not env:
        yield
        return
    saved = {str(k): os.environ.get(str(k)) for k in env}
    for k, v in env.items():
        os.environ[str(k)] = str(v)
    try:
        yield
    finally:
        for k, previous in saved.items():
            if previous is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = previous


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

    env_map = os.environ if env is None else env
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
        if src_path.suffix.lower() != ".json":
            src_path.open("rb").close()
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
    (ppo_config_dir / "ppo_trainer.yaml").open("rb").close()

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


def default_train_parquet() -> Path:
    return paths.REPO_ROOT / CLEANED_DAPO_TRAIN_RELPATH


def default_eval_parquet() -> Path:
    return paths.REPO_ROOT / CLEANED_MATH500_EVAL_RELPATH


def default_val_parquets() -> list[Path]:
    return [paths.data_root() / "math" / bench / "test.parquet" for bench in MATH_VAL_BENCHMARKS]


@functools.lru_cache(maxsize=1)
def _base_ppo_trainer_config() -> dict[str, Any]:
    return compose_training_config(paths.REPO_ROOT / "verl" / "trainer" / "config" / "ppo_trainer.yaml")


@functools.lru_cache(maxsize=8)
def _cached_eval_panel_ids(dataset_path_str: str, mtime_ns: int, size: int, count: int | None) -> tuple[str, ...]:
    del mtime_ns, size
    import pyarrow.parquet as pq

    if count is None:
        return tuple(str(qid) for qid in pq.read_table(dataset_path_str, columns=["id"]).column("id").to_pylist())
    table = pq.read_table(dataset_path_str, columns=["id", "stratum"])
    pairs = sorted(
        zip(
            (str(s) for s in table.column("stratum").to_pylist()),
            (str(qid) for qid in table.column("id").to_pylist()),
            strict=True,
        )
    )
    if count >= len(pairs):
        return tuple(qid for _, qid in pairs)
    step = len(pairs) / float(count)
    return tuple(pairs[int(i * step)][1] for i in range(count))


def build_formal_eval_config(
    run_dir: Path,
    *,
    dataset_path: str | os.PathLike[str] | None = None,
    bootstrap_dir: str | os.PathLike[str] | None = None,
    panel_size: int | None = None,
    prompt_limit: int = 2048,
    max_new_tokens: int = 4096,
    enable_thinking: bool | None = None,
    seed: int = 42,
    custom: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical ``EvaluationCoordinator`` config for formal online OPD runs."""
    if custom is not None:
        result = copy.deepcopy(dict(custom))
        if bootstrap_dir is not None:
            result["bootstrap"] = str(Path(bootstrap_dir).expanduser().resolve())
        return result
    eval_path = Path(dataset_path).expanduser().resolve() if dataset_path is not None else default_eval_parquet()
    st = eval_path.stat()
    panel_ids = list(_cached_eval_panel_ids(str(eval_path), st.st_mtime_ns, st.st_size, panel_size))
    proto: dict[str, Any] = {
        "model_family": "auto",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "prompt_limit": int(prompt_limit),
        "max_new_tokens": int(max_new_tokens),
        "stop_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID],
        "seed": int(seed),
        "answer_channel": "after_thinking",
        "repetition_detection": {"min_pattern_size": 16, "max_pattern_size": 128, "min_count": 8},
    }
    if enable_thinking is not None:
        proto["template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    return {
        "_target_": COORDINATOR_TARGET,
        "output": str(run_dir / "evaluation"),
        "bootstrap": str(
            run_dir / "evaluation_bootstrap" if bootstrap_dir is None else Path(bootstrap_dir).expanduser().resolve()
        ),
        "datasets": [
            {
                "name": "MATH-500",
                "domain": "math",
                "path": str(eval_path),
                "verifier": "math",
                "n": 1,
                "protocol": "public",
                "panel_ids": panel_ids,
            }
        ],
        "protocols": {"public": proto},
        "source_enabled": False,
        "history_enabled": False,
        "accuracy_enabled": False,
        "final_export": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }


def _default_py_executable() -> str:
    src_py = runtime.default_venv_src() / "bin" / "python"
    return str(src_py) if src_py.is_file() else sys.executable


def build_training_config(
    *,
    exp_name: str,
    short_tag: str,
    init_model_path: str | os.PathLike[str],
    teacher_model_path: str | os.PathLike[str],
    objective_kind: str = "rkl",
    profile: str = "native_fast",
    mode: str = "formal",
    train_file: str | os.PathLike[str] | None = None,
    val_files: Sequence[str | os.PathLike[str]] | None = None,
    batch_size: int = 256,
    total_updates: int = 48,
    total_epochs: int = 1,
    save_steps: Sequence[int] = (16, 32, 48),
    ppo_epochs: int = 16,
    lr: float = 1.0e-6,
    data_seed: int = 42,
    max_prompt_length: int = 4096,
    max_response_length: int = 16384,
    enable_thinking: bool = False,
    evaluation: Mapping[str, Any] | None = None,
    eval_bootstrap: str | os.PathLike[str] | None = None,
    eval_dataset_path: str | os.PathLike[str] | None = None,
    eval_panel_size: int | None = None,
    eval_max_new_tokens: int = 4096,
    shared_teacher_forward_prefetch: bool = False,
    extra_env_vars: Mapping[str, str] | None = None,
    overrides: Sequence[str] = (),
    py_executable: str | None = None,
    validate_distillation: bool = True,
    validate_policy: bool = True,
) -> dict[str, Any]:
    """Compose a policy-validated MirrorOPD online distillation config from canonical ``ppo_trainer.yaml``."""
    from verl.workers.config.rollout import validate_repetition_detection

    if profile not in TRAINING_PROFILES:
        raise ValueError(f"Unsupported training profile {profile!r}; expected one of {sorted(TRAINING_PROFILES)}")
    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'formal' or 'tmp'")
    if ppo_epochs <= 0 or total_updates <= 0 or total_updates % ppo_epochs != 0:
        raise ValueError(f"total_updates ({total_updates}) must be a positive multiple of ppo_epochs={ppo_epochs}")

    sorted_saves = sorted({int(s) for s in save_steps})
    if not sorted_saves or any(s <= 0 or s > total_updates or (s % ppo_epochs != 0) for s in sorted_saves):
        raise ValueError(
            f"All save_steps must be positive multiples of ppo_epochs={ppo_epochs} within [1, {total_updates}]"
        )
    if total_updates not in sorted_saves:
        sorted_saves.append(total_updates)

    is_tmp = mode == "tmp"
    is_native = profile == "native_fast"
    run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
    resolved_train = str(Path(train_file).expanduser() if train_file is not None else default_train_parquet())
    resolved_vals = [
        str(Path(p).expanduser()) for p in (val_files if val_files is not None else default_val_parquets())
    ]

    cfg = copy.deepcopy(_base_ppo_trainer_config())
    cfg["hydra"] = {"run": {"dir": str(run_dir / "logs")}}
    cfg["rollout_model_resolver"] = ROLLOUT_MODEL_RESOLVER

    cfg["data"].update(
        {
            "train_files": [resolved_train],
            "val_files": resolved_vals,
            "max_prompt_length": int(max_prompt_length),
            "max_response_length": int(max_response_length),
            "train_batch_size": int(batch_size),
            "return_raw_chat": True,
            "shuffle": True,
            "seed": int(data_seed),
            "filter_overlong_prompts": True,
            "truncation": "error",
            "apply_chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            "continuous_token": {"model_family": "qwen3"},
        }
    )

    actor_ref = cfg["actor_rollout_ref"]
    actor_ref["hybrid_engine"] = True
    actor_ref["model"].update(
        {
            "path": str(Path(init_model_path).expanduser()),
            "use_remove_padding": True,
            "enable_gradient_checkpointing": True,
        }
    )

    actor = actor_ref["actor"]
    actor.update(
        {
            "strategy": "fsdp2",
            "ppo_mini_batch_size": int(batch_size),
            "ppo_micro_batch_size": None,
            "ppo_micro_batch_size_per_gpu": 1,
            "use_dynamic_bsz": True,
            "ppo_max_token_len_per_gpu": 65536,
            "ppo_epochs": int(ppo_epochs),
            "shuffle": False,
            "data_loader_seed": int(data_seed),
            "use_kl_loss": False,
            "entropy_coeff": 0.0,
            "calculate_entropy": False,
            "use_torch_compile": False,
            "grad_clip": 1.0,
        }
    )
    actor["optim"].update(
        {
            "optimizer": "AdamW",
            "lr": float(lr),
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "clip_grad": 1.0,
            "lr_scheduler_type": "constant",
            "override_optimizer_config": {"eps": 1.0e-8},
        }
    )
    actor["fsdp_config"].update(
        {
            "param_offload": True,
            "optimizer_offload": True,
            "forward_only_cpu_offload": True,
            "reshard_after_forward": False,
            "model_dtype": "fp32",
            "forward_precision": "bf16",
            "forward_implementation": "native" if is_native else "vllm_aligned",
        }
    )
    actor["checkpoint"].update(
        {
            "save_contents": ["model", "optimizer", "extra"],
            "load_contents": ["model", "optimizer", "extra"],
            "async_save": False,
            "strict": True,
            "preserve_hf_master_weights": True,
        }
    )

    rep_cfg = validate_repetition_detection({"min_pattern_size": 16, "max_pattern_size": 128, "min_count": 8})
    log_prob_max_tokens = 65536 if is_native else 32768
    rollout = actor_ref["rollout"]
    rollout.update(
        {
            "name": "vllm",
            "mode": "async",
            "n_gpus_per_node": 8,
            "temperature": 1.0,
            "top_k": -1,
            "top_p": 1.0,
            "repetition_detection": dict(rep_cfg) if rep_cfg is not None else None,
            "full_determinism": not is_native,
            "seed": 42,
            "prompt_length": int(max_prompt_length),
            "response_length": int(max_response_length),
            "dtype": "bfloat16",
            "gpu_memory_utilization": 0.80 if is_native else 0.78,
            "stop_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID],
            "enforce_eager": False,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
            "tensor_model_parallel_size": 1,
            "max_num_batched_tokens": 16384,
            "max_model_len": int(max_prompt_length) + int(max_response_length),
            "max_num_seqs": 64,
            "calculate_log_probs": not is_native,
            "log_prob_micro_batch_size": None,
            "log_prob_micro_batch_size_per_gpu": None,
            "log_prob_use_dynamic_bsz": True,
            "log_prob_max_token_len_per_gpu": log_prob_max_tokens,
            "skip_tokenizer_init": True,
            "n": 1,
        }
    )
    if is_native:
        rollout["routing_policy"] = "least_inflight"
    if isinstance(actor_ref.get("ref"), dict):
        actor_ref["ref"].update(
            {
                "log_prob_micro_batch_size": None,
                "log_prob_micro_batch_size_per_gpu": None,
                "log_prob_use_dynamic_bsz": True,
                "log_prob_max_token_len_per_gpu": 32768,
            }
        )
    rollout["engine_kwargs"]["vllm"] = (
        {
            "attention_config": {"backend": "FLASH_ATTN"},
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL"},
        }
        if is_native
        else {
            "attention_config": {"backend": "TRITON_ATTN"},
            "hf_overrides": {"head_dtype": "float32"},
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL", "custom_ops": ["all"]},
        }
    )

    cfg["reward"]["custom_reward_function"] = {"path": REWARD_PKG_PATH, "name": REWARD_FUNC_NAME}
    cfg["algorithm"]["adv_estimator"] = "grpo"
    cfg["algorithm"]["use_kl_in_reward"] = False

    distill = cfg["distillation"]
    distill.update({"enabled": True, "execution_mode": "shared_sync", "nnodes": 0, "n_gpus_per_node": 0})
    shared_teacher_cfg: dict[str, Any] = {
        "strategy": "fsdp2",
        "forward_only": True,
        "model_dtype": "bfloat16",
        "mixed_precision": {"param_dtype": "bfloat16", "reduce_dtype": "float32"},
        "param_offload": True,
        "reshard_after_forward": True,
        "use_dynamic_bsz": True,
        "infer_max_token_len_per_gpu": 65536 if is_native else 32768,
        "use_torch_compile": False,
    }
    if shared_teacher_forward_prefetch:
        shared_teacher_cfg["forward_prefetch"] = True
    distill["shared_teacher"].update(shared_teacher_cfg)
    distill["teacher_models"]["teacher_model"]["model_path"] = str(Path(teacher_model_path).expanduser())

    dl = distill["distillation_loss"]
    dl.update(
        {
            "use_task_rewards": False,
            "use_policy_gradient": False,
            "policy_loss_mode": "vanilla",
            "advantage_source": "current",
        }
    )
    dl["full_vocab"].update(
        {
            "backend": "precompute_fused",
            "token_chunk_size": 1024,
            "vocab_chunk_size": 8192,
            "async_write": True,
            "prefetch": True,
            "forward_teacher_support": "equal",
            "termination_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID] if objective_kind == "term_rkl" else [],
        }
    )
    if objective_kind in ("rkl", "term_rkl"):
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {"objective": "mdpo", "estimator": "full_vocab", "kappa": 0, "eta": 1, "diagnostics": False}
    elif objective_kind == "fkl":
        dl["loss_mode"] = "full_forward_kl"
        dl["mirror"] = None
    else:
        raise ValueError(f"Unsupported objective_kind: {objective_kind!r}")

    save_every = min(sorted_saves)
    eval_block = (
        None
        if is_tmp
        else build_formal_eval_config(
            run_dir,
            dataset_path=eval_dataset_path,
            bootstrap_dir=eval_bootstrap,
            panel_size=eval_panel_size,
            prompt_limit=min(2048, int(max_prompt_length)),
            max_new_tokens=eval_max_new_tokens,
            enable_thinking=True if enable_thinking else None,
            seed=42,
            custom=evaluation,
        )
    )
    cfg["trainer"].update(
        {
            "use_v1": True,
            "nnodes": 1,
            "n_gpus_per_node": 8,
            "total_epochs": int(total_epochs),
            "total_training_steps": int(total_updates),
            "save_freq": int(save_every),
            "test_freq": -1,
            "val_before_train": eval_block is not None,
            "resume_mode": "disable",
            "resume_from_path": None,
            "project_name": "MirrorOPD",
            "experiment_name": exp_name,
            "default_local_dir": str(run_dir / "ckpts"),
            "rollout_data_dir": str(run_dir / "rollouts"),
            "validation_data_dir": str(run_dir / "validation"),
            "checkpoint_callback_class": None,
            "update_budget": {
                "total": int(total_updates),
                "eval_every": int(total_updates),
                "save_every": int(save_every),
                "save_at": sorted_saves,
            },
            "reuse_control": {
                "mode": "fixed",
                "minimum": 1,
                "window": 5,
                "patience": 2,
                "threshold": 0.9,
                "warmup_updates": 0,
                "min_drop": 1.0e-8,
            },
            "logger": ["console"] if is_tmp else ["console", "swanlab", "file"],
            "evaluation": eval_block,
        }
    )

    short_hash = hashlib.sha256(exp_name.encode("utf-8")).hexdigest()[:6]
    cache_root = f"/tmp/mirroropd-{short_tag}-{short_hash}"
    env_vars: dict[str, str] = {
        "PYTHONPATH": os.pathsep.join([str(paths.REPO_ROOT), str(paths.workspace_root() / "cluster_tools")]),
        "WANDB_DIR": str(run_dir / "tracking"),
        "VERL_FILE_LOGGER_PATH": str(run_dir / "metrics.jsonl"),
        "SWANLAB_LOG_DIR": str(run_dir / "swanlog"),
        "SWANLAB_MODE": "disabled" if is_tmp else "cloud",
        "TRITON_CACHE_DIR": f"{cache_root}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{cache_root}/inductor",
        "VLLM_CACHE_ROOT": f"{cache_root}/vllm",
        "HF_DATASETS_CACHE": f"{cache_root}/datasets",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    if extra_env_vars:
        env_vars.update({str(k): str(v) for k, v in extra_env_vars.items()})
    cfg["ray_kwargs"]["ray_init"] = {
        "num_cpus": 64,
        "object_store_memory": 8589934592,
        "_temp_dir": f"/dev/shm/{short_tag}_{short_hash}",
        "include_dashboard": False,
        "runtime_env": {
            "py_executable": py_executable or _default_py_executable(),
            "env_vars": env_vars,
        },
    }

    if overrides:
        cfg = compose_training_config(cfg, overrides=overrides)
    if bool(cfg["actor_rollout_ref"]["actor"].get("use_dynamic_bsz", False)) != bool(
        cfg["actor_rollout_ref"]["rollout"].get("log_prob_use_dynamic_bsz", False)
    ):
        raise ValueError(
            "actor_rollout_ref.actor.use_dynamic_bsz must match actor_rollout_ref.rollout.log_prob_use_dynamic_bsz"
        )
    if validate_distillation:
        from omegaconf import OmegaConf

        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.distillation import DistillationLossConfig

        parsed_dl = omega_conf_to_dataclass(
            OmegaConf.create(cfg["distillation"]["distillation_loss"]), DistillationLossConfig
        )
        if objective_kind == "term_rkl" and not {EOS_ALT_ID, EOS_PRIMARY_ID} <= set(
            cfg["actor_rollout_ref"]["rollout"].get("stop_token_ids") or []
        ):
            raise ValueError("rollout.stop_token_ids does not cover termination_token_ids")
        _ = parsed_dl.loss_settings
    if validate_policy:
        validate_run_policy(
            cfg,
            mode=mode,
            env={"SWANLAB_MODE": cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["SWANLAB_MODE"]},
        )
    return cfg
