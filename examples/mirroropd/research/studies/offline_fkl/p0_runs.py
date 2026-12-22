# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 Early-OPD 4-arm config builder, FSDP2 AdamW audit, and facade for pair/rollout modules.

Pure-stdlib top-level (passes ``python3 -S -m ... --help``; zero CUDA init on import).
Re-exports B1-I5 ``PairSpec`` helpers from ``pair_registry.py`` and raw rollout auditing
from ``raw_rollout_audit.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd import paths
from examples.mirroropd.research.core.io import dump as write_json_atomic
from examples.mirroropd.research.core.io import write_text as write_text_atomic
from examples.mirroropd.research.studies.offline_fkl._orchestration import save_state_dict_safetensors_compat
from examples.mirroropd.research.studies.offline_fkl.pair_registry import (
    CLEANED_DAPO_TRAIN_RELPATH,
    CLEANED_MATH500_EVAL_RELPATH,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    INST_BASE_ALIAS,
    MATH_VAL_BENCHMARKS,
    RAW_BASE_ALIAS,
    ROLLOUT_MODEL_RESOLVER,
    STOP_TOKEN_IDS,
    TEACHER_ALIAS,
    PairSpec,
    b3_strong_hf,
    b3_weak_hf,
    checkpoint_hf_path,
    default_eval_parquet,
    default_hq_dir,
    default_pair_specs,
    default_train_parquet,
    default_val_parquets,
    inst_base_model,
    raw_base_model,
    resolve_pair_endpoints,
    select_pair_specs,
    teacher_model,
)
from examples.mirroropd.research.studies.offline_fkl.raw_rollout_audit import (
    cmd_analyze_raw_rollouts,
    parse_run_raw_rollouts,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "CLEANED_DAPO_TRAIN_RELPATH",
    "CLEANED_MATH500_EVAL_RELPATH",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "INST_BASE_ALIAS",
    "MATH_VAL_BENCHMARKS",
    "P0ArmSpec",
    "P0_ARM_KEYS",
    "PairSpec",
    "RAW_BASE_ALIAS",
    "ROLLOUT_MODEL_RESOLVER",
    "STOP_TOKEN_IDS",
    "TEACHER_ALIAS",
    "b3_strong_hf",
    "b3_weak_hf",
    "build_p0_arm_config",
    "build_p0_hq_tasks",
    "build_parser",
    "checkpoint_hf_path",
    "cmd_analyze_raw_rollouts",
    "cmd_prepare_runs",
    "default_eval_parquet",
    "default_hq_dir",
    "default_p0_arm_specs",
    "default_pair_specs",
    "default_train_parquet",
    "default_val_parquets",
    "inspect_fsdp_adamw_preconditioner",
    "inst_base_model",
    "main",
    "parse_run_raw_rollouts",
    "raw_base_model",
    "resolve_pair_endpoints",
    "select_p0_arms",
    "select_pair_specs",
    "teacher_model",
]


@dataclass(frozen=True)
class P0ArmSpec:
    arm_key: str
    exp_name: str
    short_tag: str
    init_hf_path: str
    objective_kind: str  # "rkl" | "fkl" | "term_rkl"
    description: str


P0_ARM_KEYS: tuple[str, ...] = ("weak_rkl", "strong_rkl", "weak_fkl", "weak_term_rkl")


def default_p0_arm_specs() -> tuple[P0ArmSpec, ...]:
    weak_init, strong_init = str(b3_weak_hf()), str(b3_strong_hf())
    return (
        P0ArmSpec(
            "weak_rkl",
            "p0-base-weak-rkl-u48",
            "p0wrkl",
            weak_init,
            "rkl",
            "Exact 48u replay of B3 weak init RKL saving full u16/u32/u48 checkpoints",
        ),
        P0ArmSpec(
            "strong_rkl",
            "p0-base-strong-rkl-u48",
            "p0srkl",
            strong_init,
            "rkl",
            "Exact 48u replay of B3 strong init RKL saving full u16/u32/u48 checkpoints",
        ),
        P0ArmSpec(
            "weak_fkl",
            "p0-base-weak-fkl-u48",
            "p0wfkl",
            weak_init,
            "fkl",
            "Causal flip: B3 weak init trained with native online full_forward_kl",
        ),
        P0ArmSpec(
            "weak_term_rkl",
            "p0-base-weak-term-rkl-u48",
            "p0wtrm",
            weak_init,
            "term_rkl",
            "Causal isolation: B3 weak init trained with native RKL + termination_token_ids=[151643,151645]",
        ),
    )


def select_p0_arms(spec: str = "all") -> list[P0ArmSpec]:
    arm_specs = default_p0_arm_specs()
    if spec == "all":
        return list(arm_specs)
    arm_map = {s.arm_key: s for s in arm_specs}
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names or any(n not in arm_map for n in names):
        raise ValueError(f"Invalid P0 arm selection {spec!r}; valid arms: {sorted(arm_map)}")
    return [arm_map[n] for n in names]


@functools.lru_cache(maxsize=1)
def _base_ppo_trainer_config() -> dict[str, Any]:
    from examples.mirroropd.launchers import policy

    return policy.compose_training_config(paths.REPO_ROOT / "verl" / "trainer" / "config" / "ppo_trainer.yaml")


def _default_py_executable() -> str:
    from examples.mirroropd.launchers import runtime

    src_py = runtime.default_venv_src() / "bin" / "python"
    return str(src_py) if src_py.is_file() else sys.executable


@functools.lru_cache(maxsize=4)
def _cached_eval_panel_ids(dataset_path_str: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    del mtime_ns, size
    import pyarrow.parquet as pq

    return tuple(str(qid) for qid in pq.read_table(dataset_path_str, columns=["id"]).column("id").to_pylist())


def _formal_evaluation_config(
    run_dir: Path,
    *,
    bootstrap_dir: str | os.PathLike[str] | None = None,
    seed: int = 42,
    custom: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from examples.mirroropd.launchers import policy

    if custom is not None:
        result = copy.deepcopy(dict(custom))
        if bootstrap_dir is not None:
            result["bootstrap"] = str(Path(bootstrap_dir).expanduser().resolve())
        return result
    dataset_path = default_eval_parquet()
    st = dataset_path.stat()
    panel_ids = list(_cached_eval_panel_ids(str(dataset_path), st.st_mtime_ns, st.st_size))
    return {
        "_target_": policy.COORDINATOR_TARGET,
        "output": str(run_dir / "evaluation"),
        "bootstrap": str(
            run_dir / "evaluation_bootstrap" if bootstrap_dir is None else Path(bootstrap_dir).expanduser().resolve()
        ),
        "datasets": [
            {
                "name": "MATH-500",
                "domain": "math",
                "path": str(dataset_path),
                "verifier": "math",
                "n": 1,
                "protocol": "public",
                "panel_ids": panel_ids,
            }
        ],
        "protocols": {
            "public": {
                "model_family": "auto",
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": -1,
                "prompt_limit": 2048,
                "max_new_tokens": 4096,
                "stop_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID],
                "seed": int(seed),
                "answer_channel": "after_thinking",
                "repetition_detection": {"min_pattern_size": 16, "max_pattern_size": 128, "min_count": 8},
            }
        },
        "source_enabled": False,
        "history_enabled": False,
        "accuracy_enabled": False,
        "final_export": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }


def _resolve_resume_fork_hf(resume_from: str | os.PathLike[str], *, require_exists: bool = False) -> str:
    from examples.mirroropd.launchers import checkpoints

    src = Path(resume_from).expanduser()
    if not src.exists():
        if src.name.startswith("u"):
            try:
                src = checkpoints.resolve_checkpoint(src)
            except (FileNotFoundError, ValueError) as exc:
                if require_exists:
                    raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}") from exc
                return str(src)
        elif require_exists:
            raise FileNotFoundError(f"Resume checkpoint not found: {src}")
        else:
            return str(src)

    resolved = src.resolve()
    if checkpoints.has_hf_weights(resolved):
        return str(resolved)
    ckpt_dir = checkpoints.resolve_checkpoint(resolved)
    hf_dir = checkpoints.canonical_hf_dir(ckpt_dir)
    if checkpoints.is_hf_export_complete(ckpt_dir, hf_dir) or checkpoints.has_hf_weights(hf_dir):
        return str(hf_dir.resolve())
    raise ValueError(f"Fresh-fork continuation requires exported HF checkpoint at {hf_dir}")


def build_p0_arm_config(
    arm: P0ArmSpec,
    *,
    mode: str = "formal",
    exp_name_override: str | None = None,
    init_hf_path: str | os.PathLike[str] | None = None,
    resume_from: str | os.PathLike[str] | None = None,
    teacher_path: str | os.PathLike[str] | None = None,
    train_file: str | os.PathLike[str] | None = None,
    total_updates: int = 48,
    save_steps: Sequence[int] = (16, 32, 48),
    ppo_epochs: int = 16,
    overrides: Sequence[str] = (),
    evaluation: Mapping[str, Any] | None = None,
    eval_bootstrap: str | os.PathLike[str] | None = None,
    py_executable: str | None = None,
    validate_distillation: bool = True,
    validate_policy: bool = True,
) -> dict[str, Any]:
    """Compose a policy-validated P0 training config directly from canonical ``ppo_trainer.yaml``."""
    from examples.mirroropd.launchers import policy
    from verl.workers.config.rollout import validate_repetition_detection

    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'formal' or 'tmp'")
    if init_hf_path is not None and resume_from is not None:
        raise ValueError("Specify either init_hf_path or resume_from, not both")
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
    exp_name = exp_name_override or arm.exp_name
    run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
    resolved_init = (
        _resolve_resume_fork_hf(resume_from)
        if resume_from is not None
        else str(Path(init_hf_path).expanduser() if init_hf_path is not None else Path(arm.init_hf_path))
    )
    resolved_teacher = str(Path(teacher_path).expanduser() if teacher_path is not None else teacher_model())
    resolved_train = str(Path(train_file).expanduser() if train_file is not None else default_train_parquet())

    cfg = copy.deepcopy(_base_ppo_trainer_config())
    cfg["hydra"] = {"run": {"dir": str(run_dir / "logs")}}
    cfg["rollout_model_resolver"] = ROLLOUT_MODEL_RESOLVER

    cfg["data"].update(
        {
            "train_files": [resolved_train],
            "val_files": [str(p) for p in default_val_parquets()],
            "max_prompt_length": 4096,
            "max_response_length": 16384,
            "train_batch_size": 256,
            "return_raw_chat": True,
            "shuffle": True,
            "seed": 42,
            "filter_overlong_prompts": True,
            "truncation": "error",
            "apply_chat_template_kwargs": {"enable_thinking": False},
            "continuous_token": {"model_family": "qwen3"},
        }
    )

    actor_ref = cfg["actor_rollout_ref"]
    actor_ref["hybrid_engine"] = True
    actor_ref["model"].update(
        {"path": resolved_init, "use_remove_padding": True, "enable_gradient_checkpointing": True}
    )

    actor = actor_ref["actor"]
    actor.update(
        {
            "strategy": "fsdp2",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size": None,
            "ppo_micro_batch_size_per_gpu": 1,
            "use_dynamic_bsz": True,
            "ppo_max_token_len_per_gpu": 65536,
            "ppo_epochs": int(ppo_epochs),
            "shuffle": False,
            "data_loader_seed": 42,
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
            "lr": 1.0e-6,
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
            "forward_implementation": "vllm_aligned",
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
            "full_determinism": True,
            "seed": 42,
            "prompt_length": 4096,
            "response_length": 16384,
            "dtype": "bfloat16",
            "gpu_memory_utilization": 0.78,
            "stop_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID],
            "enforce_eager": False,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
            "tensor_model_parallel_size": 1,
            "max_num_batched_tokens": 16384,
            "max_model_len": 20480,
            "max_num_seqs": 64,
            "calculate_log_probs": True,
            "log_prob_micro_batch_size": None,
            "log_prob_micro_batch_size_per_gpu": None,
            "log_prob_use_dynamic_bsz": True,
            "log_prob_max_token_len_per_gpu": 32768,
            "skip_tokenizer_init": True,
            "n": 1,
        }
    )
    if isinstance(actor_ref.get("ref"), dict):
        actor_ref["ref"].update(
            {
                "log_prob_micro_batch_size": None,
                "log_prob_micro_batch_size_per_gpu": None,
                "log_prob_use_dynamic_bsz": True,
                "log_prob_max_token_len_per_gpu": 32768,
            }
        )
    rollout["engine_kwargs"]["vllm"] = {
        "attention_config": {"backend": "TRITON_ATTN"},
        "hf_overrides": {"head_dtype": "float32"},
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL", "custom_ops": ["all"]},
    }

    cfg["reward"]["custom_reward_function"] = {"path": policy.REWARD_PKG_PATH, "name": policy.REWARD_FUNC_NAME}
    cfg["algorithm"]["adv_estimator"] = "grpo"
    cfg["algorithm"]["use_kl_in_reward"] = False

    distill = cfg["distillation"]
    distill.update({"enabled": True, "execution_mode": "shared_sync", "nnodes": 0, "n_gpus_per_node": 0})
    distill["shared_teacher"].update(
        {
            "strategy": "fsdp2",
            "forward_only": True,
            "model_dtype": "bfloat16",
            "mixed_precision": {"param_dtype": "bfloat16", "reduce_dtype": "float32"},
            "param_offload": True,
            "reshard_after_forward": True,
            "use_dynamic_bsz": True,
            "infer_max_token_len_per_gpu": 32768,
            "use_torch_compile": False,
        }
    )
    distill["teacher_models"]["teacher_model"]["model_path"] = resolved_teacher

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
            "termination_token_ids": [EOS_ALT_ID, EOS_PRIMARY_ID] if arm.objective_kind == "term_rkl" else [],
        }
    )
    if arm.objective_kind in ("rkl", "term_rkl"):
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {"objective": "mdpo", "estimator": "full_vocab", "kappa": 0, "eta": 1, "diagnostics": False}
    elif arm.objective_kind == "fkl":
        dl["loss_mode"] = "full_forward_kl"
        dl["mirror"] = None
    else:
        raise ValueError(f"Unsupported objective_kind: {arm.objective_kind!r}")

    save_every = min(sorted_saves)
    eval_block = (
        None if is_tmp else _formal_evaluation_config(run_dir, bootstrap_dir=eval_bootstrap, seed=42, custom=evaluation)
    )
    cfg["trainer"].update(
        {
            "use_v1": True,
            "nnodes": 1,
            "n_gpus_per_node": 8,
            "total_epochs": 1,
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
    cache_root = f"/tmp/mirroropd-{arm.short_tag}-{short_hash}"
    cfg["ray_kwargs"]["ray_init"] = {
        "num_cpus": 64,
        "object_store_memory": 8589934592,
        "_temp_dir": f"/dev/shm/{arm.short_tag}_{short_hash}",
        "include_dashboard": False,
        "runtime_env": {
            "py_executable": py_executable or _default_py_executable(),
            "env_vars": {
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
            },
        },
    }

    if overrides:
        cfg = policy.compose_training_config(cfg, overrides=overrides)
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
        if arm.objective_kind == "term_rkl" and not {EOS_ALT_ID, EOS_PRIMARY_ID} <= set(
            cfg["actor_rollout_ref"]["rollout"].get("stop_token_ids") or []
        ):
            raise ValueError("rollout.stop_token_ids does not cover termination_token_ids")
        _ = parsed_dl.loss_settings
    if validate_policy:
        policy.validate_run_policy(
            cfg,
            mode=mode,
            env={"SWANLAB_MODE": cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["SWANLAB_MODE"]},
        )
    return cfg


def _is_artifact_complete(artifact_dir: str | os.PathLike[str]) -> bool:
    manifest_path = Path(artifact_dir).expanduser() / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(payload, dict) and payload.get("schema_version") == 1 and payload.get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def _assert_clean_bootstrap_target(child_dir: Path, producer: str) -> None:
    if child_dir.exists() and (not child_dir.is_dir() or any(e.name != ".writer.lock" for e in child_dir.iterdir())):
        raise RuntimeError(
            f"Cannot schedule bootstrap producer {producer!r}: {child_dir} is already non-empty; "
            "clean that incomplete child or pass a fresh --eval-bootstrap root."
        )


def build_p0_hq_tasks(
    exp_name: str,
    config_yaml: Path,
    cfg: Mapping[str, Any],
    *,
    mode: str = "formal",
    use_gpu_guard: bool = True,
    priority: int = 0,
) -> list[dict[str, Any]]:
    from examples.mirroropd.launchers import hq as hq_launcher

    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported mode {mode!r}")
    base_tasks = hq_launcher.build_workflow_tasks(
        exp_name=exp_name,
        steps=list(cfg["trainer"]["update_budget"]["save_at"]),
        mode="train_export",
        config_yaml=config_yaml,
        tmp=(mode == "tmp"),
        priority=priority,
        use_gpu_guard=use_gpu_guard,
        skip_completed=False,
    )
    eval_cfg = cfg.get("trainer", {}).get("evaluation") if mode == "formal" else None
    bootstrap_raw = eval_cfg.get("bootstrap") if isinstance(eval_cfg, Mapping) else None
    if not bootstrap_raw or _is_artifact_complete(bootstrap_raw):
        return base_tasks

    bootstrap_root = Path(str(bootstrap_raw)).expanduser()
    resolved_cfg_path = Path(config_yaml).expanduser().resolve()
    log_dir = paths.model_dir(exp_name, tmp=False) / "logs" / "hq"
    py = sys.executable
    common_env = hq_launcher._worker_environment()
    cpu_env = {**common_env, "CUDA_VISIBLE_DEVICES": ""}

    source_enabled = bool(eval_cfg.get("source_enabled", False))
    accuracy_enabled = bool(eval_cfg.get("accuracy_enabled", True))
    initial_complete = _is_artifact_complete(bootstrap_root / "initial")
    teacher_complete = _is_artifact_complete(bootstrap_root / "teacher")

    producers_to_run: list[str] = []
    if not initial_complete:
        _assert_clean_bootstrap_target(bootstrap_root / "initial", "initial")
        if accuracy_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "initial-accuracy", "initial")
        if source_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "source", "initial")
        producers_to_run.append("initial")
    elif accuracy_enabled and not _is_artifact_complete(bootstrap_root / "initial-accuracy"):
        raise RuntimeError(f"Missing required accuracy artifact {bootstrap_root / 'initial-accuracy'}")
    if not teacher_complete:
        _assert_clean_bootstrap_target(bootstrap_root / "teacher", "teacher")
        if accuracy_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "teacher-accuracy", "teacher")
        producers_to_run.append("teacher")
    elif accuracy_enabled and not _is_artifact_complete(bootstrap_root / "teacher-accuracy"):
        raise RuntimeError(f"Missing required accuracy artifact {bootstrap_root / 'teacher-accuracy'}")
    if source_enabled and initial_complete and not _is_artifact_complete(bootstrap_root / "source"):
        _assert_clean_bootstrap_target(bootstrap_root / "source", "source")
        producers_to_run.append("source")

    bootstrap_tasks: list[dict[str, Any]] = []
    prev_id: int | None = None
    for producer in producers_to_run:
        tid = len(bootstrap_tasks)
        bootstrap_tasks.append(
            {
                "id": tid,
                "name": f"bootstrap_{producer}",
                "command": hq_launcher._wrap_gpu_guard(
                    [
                        py,
                        "-m",
                        "verl.trainer.evaluation.bootstrap",
                        "--config",
                        str(resolved_cfg_path),
                        "--producer",
                        producer,
                    ],
                    log_path=log_dir / f"bootstrap_{producer}.guard.log",
                    use_gpu_guard=use_gpu_guard,
                ),
                "cpus": 64,
                "gpus": 8,
                "deps": [prev_id] if prev_id is not None else [],
                "env": common_env,
                "log": str(log_dir / f"bootstrap_{producer}.log"),
                "priority": priority,
                "resources": {"cpus": 64, "gpus/nvidia": 8},
            }
        )
        prev_id = tid

    finalize_id = len(bootstrap_tasks)
    bootstrap_tasks.append(
        {
            "id": finalize_id,
            "name": "bootstrap_finalize",
            "command": [
                py,
                "-m",
                "verl.trainer.evaluation.bootstrap",
                "--config",
                str(resolved_cfg_path),
                "--producer",
                "finalize",
            ],
            "cpus": 12,
            "gpus": 0,
            "deps": [prev_id] if prev_id is not None else [],
            "env": cpu_env,
            "log": str(log_dir / "bootstrap_finalize.log"),
            "priority": priority,
            "resources": {"cpus": 12},
        }
    )

    offset = len(bootstrap_tasks)
    shifted_tasks = []
    for task in base_tasks:
        shifted = dict(task)
        shifted["id"] = int(task["id"]) + offset
        shifted_deps = [int(dep) + offset for dep in task.get("deps", ())]
        if task.get("name") == "train":
            shifted_deps = [finalize_id, *shifted_deps]
        shifted["deps"] = shifted_deps
        shifted_tasks.append(shifted)
    return [*bootstrap_tasks, *shifted_tasks]


def cmd_prepare_runs(args: argparse.Namespace) -> list[dict[str, Any]]:
    import yaml

    from examples.mirroropd.launchers import hq as hq_launcher

    mode = "tmp" if (args.tmp or args.diagnostic) else "formal"
    is_tmp = mode == "tmp"
    arms = select_p0_arms(args.arms)
    save_steps = sorted({int(x.strip()) for x in args.save_at.split(",") if x.strip()})
    suffix = f"-{args.run_suffix.strip()}" if args.run_suffix.strip() else ""
    resolved_hq_dir = Path(args.hq_dir).expanduser() if args.hq_dir else default_hq_dir()

    resume_from_arg = str(getattr(args, "resume_from", "") or "").strip() or None
    if resume_from_arg is not None and (len(arms) != 1 or not args.run_suffix.strip()):
        raise ValueError("--resume-from requires selecting a single arm via --arms and a non-empty --run-suffix")
    eval_bootstrap_arg = str(getattr(args, "eval_bootstrap", "") or "").strip() or None
    if eval_bootstrap_arg is not None and len(arms) != 1:
        raise ValueError("--eval-bootstrap requires selecting a single P0 arm via --arms <arm>")

    prepared = []
    seen_bootstraps: dict[Path, str] = {}
    for arm in arms:
        resolved_resume_hf = (
            _resolve_resume_fork_hf(resume_from_arg, require_exists=not args.dry_run) if resume_from_arg else None
        )
        if resolved_resume_hf is None and not args.dry_run and not Path(arm.init_hf_path).is_dir():
            raise FileNotFoundError(f"Init HF checkpoint missing for {arm.arm_key}: {arm.init_hf_path}")
        exp_name = f"{arm.exp_name}{suffix}"
        run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
        arm_cfg = build_p0_arm_config(
            arm,
            mode=mode,
            exp_name_override=exp_name,
            resume_from=resolved_resume_hf,
            teacher_path=args.teacher_model or None,
            train_file=args.train_file or None,
            total_updates=args.total_updates,
            save_steps=save_steps,
            ppo_epochs=args.ppo_epochs,
            overrides=args.override or (),
            eval_bootstrap=eval_bootstrap_arg,
            validate_distillation=True,
            validate_policy=True,
        )
        eval_cfg = arm_cfg.get("trainer", {}).get("evaluation")
        if isinstance(eval_cfg, Mapping) and eval_cfg.get("bootstrap"):
            resolved_boot = Path(str(eval_cfg["bootstrap"])).expanduser().resolve()
            if resolved_boot in seen_bootstraps:
                raise ValueError(f"Multiple arms share trainer.evaluation.bootstrap={resolved_boot}")
            seen_bootstraps[resolved_boot] = exp_name

        cfg_path = run_dir / "config.yaml"
        yaml_text = yaml.safe_dump(arm_cfg, sort_keys=False, allow_unicode=True)
        if not args.dry_run:
            if (run_dir / "TRAIN_COMPLETE").is_file():
                raise FileExistsError(f"Completed run already exists at {run_dir}; pass a fresh --run-suffix")
            if cfg_path.is_file() and cfg_path.read_text(encoding="utf-8") != yaml_text:
                raise FileExistsError(f"Immutable config conflict at {cfg_path}; pass a fresh --run-suffix")

        log_dir = run_dir / "logs" / "hq"
        tasks = build_p0_hq_tasks(
            exp_name, cfg_path, arm_cfg, mode=mode, use_gpu_guard=not args.no_gpu_guard, priority=args.priority
        )
        toml_text = hq_launcher.render_workflow_toml(exp_name, tasks, log_dir=log_dir)
        prepared.append((arm, exp_name, run_dir, arm_cfg, cfg_path, yaml_text, log_dir, tasks, toml_text))

    manifest: list[dict[str, Any]] = []
    sub_stamp = f"sub-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    for arm, exp_name, run_dir, arm_cfg, cfg_path, yaml_text, log_dir, tasks, toml_text in prepared:
        toml_path = run_dir / "workflow.toml"
        submitted_cmd = None
        if not args.dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            write_text_atomic(cfg_path, yaml_text)
            write_text_atomic(toml_path, toml_text)
            if args.submit:
                receipt_dir = log_dir / sub_stamp
                receipt_dir.mkdir(parents=True, exist_ok=True)
                submitted_cmd = hq_launcher.submit_workflow(
                    toml_path,
                    hq_dir=resolved_hq_dir,
                    dry_run=False,
                    tasks=tasks,
                    exp_name=exp_name,
                    receipt_dir=receipt_dir,
                )
        elif args.submit:
            submitted_cmd = hq_launcher.submit_workflow(toml_path, hq_dir=resolved_hq_dir, dry_run=True)

        norm_saves = list(arm_cfg["trainer"]["update_budget"]["save_at"])
        entry = {
            "arm_key": arm.arm_key,
            "exp_name": exp_name,
            "mode": mode,
            "objective_kind": arm.objective_kind,
            "init_hf_path": arm_cfg["actor_rollout_ref"]["model"]["path"],
            "continuation_mode": "fresh_fork" if resume_from_arg is not None else "fresh",
            "resume_from": resume_from_arg,
            "config_yaml": str(cfg_path),
            "workflow_toml": str(toml_path),
            "save_steps": norm_saves,
            "dry_run": bool(args.dry_run),
            "submitted": bool(args.submit and not args.dry_run),
            "submit_cmd": submitted_cmd,
        }
        manifest.append(entry)
        print(
            f"[prepare] {arm.arm_key:14s} mode={mode:6s} exp={exp_name:32s} -> {cfg_path} "
            f"| objective={arm.objective_kind:8s} | save_at={norm_saves} "
            f"| dry_run={entry['dry_run']} | submitted={entry['submitted']}"
        )

    if args.manifest_out and not args.dry_run:
        write_json_atomic(Path(args.manifest_out), {"arms": manifest})
    return manifest


def inspect_fsdp_adamw_preconditioner(
    fsdp_ckpt_dir: str | Path,
    directions_f32: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    *,
    dir_shm_map: Mapping[str, str | Path] | None = None,
    save_base_safetensors_path: Path | None = None,
    compute_device: str | torch.device = "cpu",
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> dict[str, Any]:
    """Audit FSDP2 AdamW preconditioner & directional alignment (strict key checks + ||u||_2 cosine norm)."""
    import torch

    from examples.mirroropd.research.backends import params

    if directions_f32 is None and dir_shm_map is None:
        raise ValueError("Provide either directions_f32 or dir_shm_map")

    root = Path(fsdp_ckpt_dir).expanduser()
    actor_dir = root / "actor" if (root / "actor").is_dir() else root
    dir_names = list(directions_f32.keys()) if directions_f32 is not None else list(dir_shm_map.keys())  # type: ignore[union-attr]

    resolved_tied = params._resolve_tie_policy(root, config=config, tie_word_embeddings=tie_word_embeddings)
    if resolved_tied is None and dir_names:
        if directions_f32 is not None:
            sample_keys = set(directions_f32[dir_names[0]].keys())
        else:
            from safetensors import safe_open

            assert dir_shm_map is not None
            with safe_open(str(dir_shm_map[dir_names[0]]), framework="pt", device="cpu") as fh:
                sample_keys = set(fh.keys())
        if params.EMBED_KEY in sample_keys and params.LM_HEAD_KEY not in sample_keys:
            resolved_tied = True
        elif params.EMBED_KEY in sample_keys and params.LM_HEAD_KEY in sample_keys:
            resolved_tied = False

    weights_f32 = params.load_state_dict_f32_cpu(root, config=config, tie_word_embeddings=resolved_tied)
    if save_base_safetensors_path is not None:
        save_state_dict_safetensors_compat(weights_f32, Path(save_base_safetensors_path), compute_hash=False)
    moments = params.load_fsdp_optimizer_moments(root, config=config, tie_word_embeddings=resolved_tied)

    dev = torch.device(compute_device)
    _z = lambda: torch.zeros((), dtype=torch.float64, device=dev)
    u_norm2_t = {dn: _z() for dn in dir_names}
    u_p_u_t = {dn: _z() for dn in dir_names}
    u_p_u_bb_t = {dn: _z() for dn in dir_names}
    u_p_u_emb_t = {dn: _z() for dn in dir_names}
    u_dot_pnm_t = {dn: _z() for dn in dir_names}
    u_dot_disp_t = {dn: _z() for dn in dir_names}
    u_dot_m_t = {dn: _z() for dn in dir_names}

    pnm_norm2_t, disp_norm2_t, m_norm2_t = _z(), _z(), _z()
    pnm_dot_m_t, disp_dot_m_t, p_bb_sum_t, p_emb_sum_t = _z(), _z(), _z(), _z()
    p_bb_cnt = p_emb_cnt = 0.0
    e45_p_mean_t: torch.Tensor | None = None
    e43_p_mean_t: torch.Tensor | None = None
    optim_keys = set(moments.exp_avg.keys())
    tied_dedup = params.EMBED_KEY in moments.exp_avg and params.LM_HEAD_KEY not in moments.exp_avg

    with contextlib.ExitStack() as stack, torch.no_grad():
        dir_handles: dict[str, tuple[Any, set[str]]] = {}
        if directions_f32 is None:
            from safetensors import safe_open

            assert dir_shm_map is not None
            for dn in dir_names:
                fh = stack.enter_context(safe_open(str(dir_shm_map[dn]), framework="pt", device="cpu"))
                dir_handles[dn] = (fh, set(fh.keys()))

        # P0-10 fix: strictly require every optimizer parameter key to exist in every direction (no silent continue!).
        for dn in dir_names:
            avail_keys = set(directions_f32[dn].keys()) if directions_f32 is not None else dir_handles[dn][1]
            missing = sorted(optim_keys - avail_keys)
            if missing:
                raise KeyError(f"Direction {dn!r} missing required optimizer key(s): {missing[:5]}")
            extra = sorted(avail_keys - optim_keys - ({params.LM_HEAD_KEY} if tied_dedup else set()))
            if extra:
                raise KeyError(f"Direction {dn!r} contains unexpected extra key(s): {extra[:5]}")

        for clean_k, exp_avg in moments.exp_avg.items():
            hp = moments.hparams[clean_k]
            step_num = moments.steps[clean_k]
            bc1 = 1.0 - (hp["beta1"] ** max(1, step_num))
            bc2 = 1.0 - (hp["beta2"] ** max(1, step_num))

            w64 = weights_f32[clean_k].to(device=dev, dtype=torch.float64)
            m64 = exp_avg.to(device=dev, dtype=torch.float64)
            v64 = moments.exp_avg_sq[clean_k].to(device=dev, dtype=torch.float64)
            p_diag = 1.0 / (torch.sqrt(v64 / bc2) + hp["eps"])

            m_hat = m64 / bc1
            precond_neg_m = -m_hat * p_diag
            full_disp = -hp["lr"] * (m_hat * p_diag + hp["weight_decay"] * w64)

            pnm_norm2_t.add_((precond_neg_m * precond_neg_m).sum())
            disp_norm2_t.add_((full_disp * full_disp).sum())
            m_norm2_t.add_((m_hat * m_hat).sum())
            pnm_dot_m_t.add_((precond_neg_m * (-m_hat)).sum())
            disp_dot_m_t.add_((full_disp * (-m_hat)).sum())

            mb, _ = params.classify_param_group(clean_k)
            if mb == "emb":
                p_emb_sum_t.add_(p_diag.sum())
                p_emb_cnt += float(p_diag.numel())
                if "embed_tokens" in clean_k and p_diag.ndim == 2 and p_diag.shape[0] > max(eos_primary_id, eos_alt_id):
                    e45_p_mean_t = p_diag[eos_primary_id].mean()
                    e43_p_mean_t = p_diag[eos_alt_id].mean()
            else:
                p_bb_sum_t.add_(p_diag.sum())
                p_bb_cnt += float(p_diag.numel())

            for dn in dir_names:
                u_t = (
                    directions_f32[dn][clean_k]
                    if directions_f32 is not None
                    else dir_handles[dn][0].get_tensor(clean_k)
                )
                if tuple(u_t.shape) != tuple(p_diag.shape):
                    raise RuntimeError(
                        f"Direction shape mismatch on {clean_k}: dir={tuple(u_t.shape)} vs optim={tuple(p_diag.shape)}"
                    )
                u64 = u_t.to(device=dev, dtype=torch.float64)
                u_norm2_t[dn].add_((u64 * u64).sum())
                val_upu = ((u64 * u64) * p_diag).sum()
                u_p_u_t[dn].add_(val_upu)
                (u_p_u_emb_t if mb == "emb" else u_p_u_bb_t)[dn].add_(val_upu)
                u_dot_pnm_t[dn].add_((u64 * precond_neg_m).sum())
                u_dot_disp_t[dn].add_((u64 * full_disp).sum())
                u_dot_m_t[dn].add_((u64 * (-m_hat)).sum())

    pnm_norm = math.sqrt(max(1e-30, float(pnm_norm2_t.item())))
    disp_norm = math.sqrt(max(1e-30, float(disp_norm2_t.item())))
    m_norm = math.sqrt(max(1e-30, float(m_norm2_t.item())))
    first_hp = next(iter(moments.hparams.values()))
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    by_dir_out: dict[str, dict[str, float]] = {}
    for dn in dir_names:
        u_n2 = float(u_norm2_t[dn].item())
        if not math.isfinite(u_n2) or u_n2 <= 0.0:
            raise ValueError(f"Direction {dn!r} has non-positive or non-finite squared norm: {u_n2}")
        u_norm = math.sqrt(u_n2)
        by_dir_out[dn] = {
            "u_norm": u_norm,
            "u_P_u": float(u_p_u_t[dn].item()),
            "u_P_u_backbone": float(u_p_u_bb_t[dn].item()),
            "u_P_u_emb": float(u_p_u_emb_t[dn].item()),
            "cos_preconditioned_neg_momentum_u": float(u_dot_pnm_t[dn].item()) / (pnm_norm * u_norm),
            "cos_idealized_post_update_adamw_direction_u": float(u_dot_disp_t[dn].item()) / (disp_norm * u_norm),
            "cos_neg_mhat_u": float(u_dot_m_t[dn].item()) / (m_norm * u_norm),
        }

    return {
        "ckpt_dir": str(root),
        "n_shards": len(list(actor_dir.glob("optim_world_size_*_rank_*.pt"))),
        "n_dedup_params": len(moments.exp_avg),
        "tied_lm_head_deduplicated": tied_dedup,
        "adam_step": int(moments.meta["adam_step"]),
        "mapping_mode": str(moments.meta["mapping_mode"]),
        "lr": float(first_hp["lr"]),
        "weight_decay": float(first_hp["weight_decay"]),
        "betas": [float(first_hp["beta1"]), float(first_hp["beta2"])],
        "eps": float(first_hp["eps"]),
        "cos_preconditioned_neg_momentum_vs_neg_mhat": float(pnm_dot_m_t.item()) / (pnm_norm * m_norm),
        "cos_idealized_post_update_adamw_direction_vs_neg_mhat": float(disp_dot_m_t.item()) / (disp_norm * m_norm),
        "preconditioned_neg_momentum_norm": pnm_norm,
        "idealized_post_update_adamw_direction_norm": disp_norm,
        "neg_mhat_norm": m_norm,
        "mean_p_diag_backbone": float(p_bb_sum_t.item()) / max(1.0, p_bb_cnt),
        "mean_p_diag_emb": float(p_emb_sum_t.item()) / max(1.0, p_emb_cnt),
        "mean_p_diag_e45": float(e45_p_mean_t.item()) if e45_p_mean_t is not None else None,
        "mean_p_diag_e43": float(e43_p_mean_t.item()) if e43_p_mean_t is not None else None,
        "by_direction": by_dir_out,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="P0 Early-OPD 4-arm preparation & interrupt-safe raw rollout analyzer")
    sub = p.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-runs", help="Generate policy-validated P0 4-arm configs & HQ workflows")
    p_prep.add_argument("--arms", default="all")
    p_prep.add_argument("--total-updates", type=int, default=48)
    p_prep.add_argument("--save-at", default="16,32,48")
    p_prep.add_argument("--ppo-epochs", type=int, default=16)
    p_prep.add_argument("--tmp", action="store_true")
    p_prep.add_argument("--diagnostic", action="store_true")
    p_prep.add_argument("--run-suffix", default="")
    p_prep.add_argument("--resume-from", default="")
    p_prep.add_argument("--teacher-model", default="")
    p_prep.add_argument("--train-file", default="")
    p_prep.add_argument("--eval-bootstrap", default="")
    p_prep.add_argument("--override", action="append", default=[])
    p_prep.add_argument("--no-gpu-guard", action="store_true")
    p_prep.add_argument("--priority", type=int, default=0)
    p_prep.add_argument("--hq-dir", default="")
    p_prep.add_argument("--submit", action="store_true")
    p_prep.add_argument("--dry-run", action="store_true")
    p_prep.add_argument("--manifest-out", default="")

    p_an = sub.add_parser("analyze-raw-rollouts", help="Interrupt-safe raw rollout UID & metrics parser")
    p_an.add_argument("--runs", nargs="*", default=[])
    p_an.add_argument("--tmp", action="store_true")
    p_an.add_argument("--max-outers", type=int, default=None)
    p_an.add_argument("--out-json", default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-runs":
        cmd_prepare_runs(args)
    else:
        cmd_analyze_raw_rollouts(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
