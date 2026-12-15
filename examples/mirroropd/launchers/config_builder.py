# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python experiment config composer and run policy validator."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers.presets import ALIASES, PRESETS, RETIRED_PRESETS, Budget, ModelPair, Preset


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(obj, DictConfig | ListConfig):
            return OmegaConf.to_container(obj, resolve=False)
    except ImportError:
        pass
    return obj


def _is_under(path_value: str | Path, root: Path) -> bool:
    try:
        Path(path_value).expanduser().resolve().relative_to(root.expanduser().resolve())
        return True
    except ValueError:
        return False


def validate_run_policy(
    config: Mapping[str, Any] | Any,
    mode: str = "formal",
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Enforce AGENTS.md logging, heldout KL, rollout saving, and path policies."""
    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported run policy mode: {mode!r}; expected 'formal' or 'tmp'")

    cfg = _to_plain(config)
    if not isinstance(cfg, Mapping):
        raise ValueError("config must be a mapping or DictConfig")

    trainer = cfg.get("trainer") or {}
    logger = trainer.get("logger")
    if isinstance(logger, str):
        loggers = [logger]
    elif isinstance(logger, Sequence):
        loggers = [str(item) for item in logger]
    else:
        loggers = []

    env_map = env or {}

    if mode == "tmp":
        if "swanlab" in loggers:
            raise ValueError("tmp/smoke runs must not use swanlab logger")
        if loggers != ["console"]:
            raise ValueError(f"tmp/smoke runs must use console logger only, got {loggers!r}")
        tmp_base = paths.tmp_root()
        output_candidates = [
            trainer.get("default_local_dir"),
            trainer.get("rollout_data_dir"),
            trainer.get("validation_data_dir"),
            (cfg.get("hydra") or {}).get("run", {}).get("dir") if isinstance(cfg.get("hydra"), Mapping) else None,
        ]
        for candidate in output_candidates:
            if candidate and not _is_under(candidate, tmp_base):
                raise ValueError(f"tmp/smoke output path {candidate!r} must be under {tmp_base}")
        return

    # mode == "formal"
    if "swanlab" not in loggers:
        raise ValueError(f"formal runs require 'swanlab' in trainer.logger, got {loggers!r}")
    swanlab_mode = str(env_map.get("SWANLAB_MODE") or cfg.get("swanlab_mode") or "cloud").strip().lower()
    if swanlab_mode != "cloud":
        raise ValueError(f"formal runs require SWANLAB_MODE=cloud, got {swanlab_mode!r}")

    rollout_dir = trainer.get("rollout_data_dir")
    if not rollout_dir:
        raise ValueError("formal runs require trainer.rollout_data_dir for raw unpadded rollout saving")
    if trainer.get("rollout_save_raw") is False or trainer.get("save_unpadded_rollouts") is False:
        raise ValueError("formal runs must preserve raw unpadded rollout tokens")

    tmp_base = paths.tmp_root()
    for key in ("default_local_dir", "rollout_data_dir"):
        val = trainer.get(key)
        if val and _is_under(val, tmp_base):
            raise ValueError(f"formal run {key}={val!r} must not write under tmp_root {tmp_base}")

    # The v1 agent loop archives every actual trajectory before filtering.
    if trainer.get("use_v1") is not True:
        raise ValueError("formal raw rollout saving requires trainer.use_v1=True")
    evaluation = trainer.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("formal runs require trainer.evaluation with fixed-bank RKL/FKL")
    target = evaluation.get("_target_", "")
    if target != "verl.trainer.evaluation.coordinator.EvaluationCoordinator" and not target.endswith(
        ".reuse_compare.PerInnerReadout"
    ):
        raise ValueError("formal heldout requires the RKL/FKL evaluation coordinator")
    if evaluation.get("heldout_cadence", "outer") != "outer":
        raise ValueError("formal runs forbid inner-update heldout reads by default")
    from verl.trainer.evaluation.config import EvaluationConfig

    options = {
        k: v
        for k, v in evaluation.items()
        if k
        not in {
            "_target_",
            "heldout_cadence",
            "compact_panel",
            "branch_start_update",
        }
    }
    parsed = EvaluationConfig.parse(options)
    banks = parsed.schedules["banks"]
    if not banks.due(0, 1) or banks.every != 1 or banks.start > 1:
        raise ValueError("formal heldout banks must run initially and every outer")


def defaults(env: dict[str, str], **values) -> None:
    """Match Bash ${NAME:-default}, including explicitly empty environment values."""
    for key, value in values.items():
        if value is not None and not env.get(key):
            env[key] = str(value)


def positive_steps(value: str) -> str:
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError("TOTAL_TRAINING_STEPS must be a positive integer")
    return value


def resolve_selector(selector: str) -> tuple[str, Preset | None, str | None]:
    if selector == "custom":
        return selector, None, None
    match = re.fullmatch(r"(E[0-9]+)(?:-valid-(student|teacher))?", selector)
    if not match:
        raise ValueError(f"Unknown preset: {selector}")
    if match[1] in RETIRED_PRESETS:
        raise ValueError("E69/E70 DeepSeekMath presets were withdrawn; use MiMo E71/E72/E73")
    name = ALIASES.get(match[1], match[1])
    preset = PRESETS.get(name)
    if preset is None or (match[2] and preset.pair is None):
        raise ValueError(f"Unsupported preset/validation selector: {selector}")
    return name, preset, match[2]


def model_defaults(env: dict[str, str], pair: ModelPair, role: str | None, root: Path) -> list[str]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from examples.mirroropd.assets.paths import available_model

    defaults(env, MODEL_ROOT=paths.model_root())
    for key, alias in (("STUDENT_MODEL", pair.student), ("TEACHER_MODEL", pair.teacher)):
        if not env.get(key):
            env[key] = str(available_model(alias, root=env["MODEL_ROOT"]))
    defaults(
        env,
        CONTINUOUS_TOKEN_MODEL_FAMILY=pair.family,
        MAX_PROMPT_LENGTH=4096 if role == "teacher" else pair.prompt,
        MAX_RESPONSE_LENGTH=pair.response,
        MAX_VAL_RESPONSE_LENGTH=31744,
        VAL_N=16,
        VAL_BATCH_SIZE="null",
        ROLLOUT_MAX_NUM_SEQS=pair.teacher_sequences if role == "teacher" else pair.student_sequences,
        ROLLOUT_GPU_MEMORY_UTILIZATION=(
            pair.teacher_memory_utilization if role == "teacher" else pair.student_memory_utilization
        ),
        SEED=42,
    )
    overrides = []
    if pair.family == "qwen3":
        thinking = "null" if pair.enable_thinking is None else str(pair.enable_thinking)
        overrides.append(f"+data.apply_chat_template_kwargs.enable_thinking={thinking}")
    if pair.stop_token is not None and role != "teacher":
        overrides.append(f"actor_rollout_ref.rollout.stop_token_ids=[{pair.stop_token}]")
    return overrides


def seed_overrides(env: dict[str, str]) -> list[str]:
    defaults(env, SEED=42)
    return [
        f"actor_rollout_ref.{field}={env['SEED']}"
        for field in ("actor.fsdp_config.seed", "actor.data_loader_seed", "rollout.seed")
    ]


def budget_overrides(env: dict[str, str], budget: Budget) -> list[str]:
    steps = positive_steps(env.get("TOTAL_TRAINING_STEPS") or str(budget.steps))
    defaults(
        env,
        TRAIN_BATCH_SIZE=64,
        PPO_EPOCHS=budget.reuse,
        TOTAL_EPOCHS=1,
        LEARNING_RATE=budget.lr,
        TEST_FREQ=steps if budget.test is None else budget.test,
        SAVE_FREQ=steps if budget.save is None else budget.save,
    )
    result = [
        f"trainer.total_training_steps={steps}",
        "actor_rollout_ref.actor.optim.lr_scheduler_type=constant",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=0",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0",
        "actor_rollout_ref.actor.checkpoint.async_save=False",
    ]
    if budget.initial_validation:
        result.append("trainer.val_before_train=True")
    if budget.keep is not None:
        result.append(f"trainer.max_actor_ckpt_to_keep={budget.keep}")
    if budget.align_seeds:
        result.extend(seed_overrides(env))
    if budget.original_data:
        result.extend(
            (
                "data.train_max_samples=-1",
                "algorithm.filter_groups.enable=False",
                "trainer.v1.sampler.sync_refill_failed_groups=False",
            )
        )
    return result


def method_options(args, env: dict[str, str], default_method: str) -> tuple[str, str, str]:
    method = args.method or env.get("EXPERIMENT_METHOD") or default_method
    method = "full_kl" if method == "full" else method
    if method not in ("sampled", "full_kl", "full_forward_kl", "full_sym_kl", "full_deadzone_smooth", "mdpo", "bpo"):
        raise ValueError(f"Unknown method: {method}")
    mirror = method in ("mdpo", "bpo")
    if not mirror and (args.kappa is not None or args.eta is not None):
        raise ValueError("--kappa/--eta require --method mdpo or bpo; full_kl fixes eta=1")
    if method != "sampled" and (args.advantage or args.policy_loss):
        raise ValueError("--advantage/--policy-loss apply only to legacy sampled")
    for field, key in (
        ("kappa", "MIRROR_KAPPA"),
        ("eta", "MIRROR_ETA"),
        ("advantage", "OPD_ADVANTAGE_SOURCE"),
        ("policy_loss", "OPD_POLICY_LOSS_MODE"),
    ):
        value = getattr(args, field)
        if value is not None:
            if not value:
                raise ValueError(f"Empty value for --{field.replace('_', '-')}")
            env[key] = value
    default_estimator = "sampled" if method == "sampled" else "full_vocab"
    if mirror:
        default_estimator = env.get("MIRROR_ESTIMATOR") or default_estimator
    estimator = args.estimator or default_estimator
    allowed = {
        "sampled": ("sampled",),
        "full_kl": ("full_vocab",),
        "full_forward_kl": ("full_vocab",),
        "full_sym_kl": ("full_vocab",),
        "full_deadzone_smooth": ("full_vocab",),
        "mdpo": ("sampled", "full_vocab"),
        "bpo": ("full_vocab",),
    }
    if estimator not in allowed[method]:
        raise ValueError(f"Unsupported method/estimator: {method}/{estimator}")
    if method == "sampled":
        if (env.get("OPD_ADVANTAGE_SOURCE") or "current") not in ("current", "rollout"):
            raise ValueError("Invalid sampled advantage")
        if (env.get("OPD_POLICY_LOSS_MODE") or "vanilla") not in ("vanilla", "token_is", "token_ppo", "reinforce"):
            raise ValueError("Invalid sampled policy loss")
    env["EXPERIMENT_METHOD"] = method
    if mirror:
        env["MIRROR_ESTIMATOR"] = estimator
        label = f"-{method}-{estimator}-k{env.get('MIRROR_KAPPA') or '0.5'}-eta{env.get('MIRROR_ETA') or '0.3'}"
    else:
        label = "" if method == default_method else f"-{method}"
    return method, estimator, label


@dataclass(frozen=True)
class LaunchPlan:
    entry: Path
    arguments: tuple[str, ...]
    environment: dict[str, str]

    @property
    def command(self) -> list[str]:
        return ["bash", str(self.entry), *self.arguments]


def build_plan(args, hydra: list[str], environment: dict[str, str], root: Path = paths.REPO_ROOT) -> LaunchPlan:
    name, preset, role = resolve_selector(args.preset)
    env = environment.copy()
    if preset:
        defaults(env, **dict(preset.environment))
    entry_dir = root / "examples/mirroropd"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    defaults(env, EXPERIMENT_NAME=f"math-opd-{name}-{stamp}")
    defaults(env, RUN_DIR=paths.model_dir(env["EXPERIMENT_NAME"]))
    defaults(env, CHECKPOINT_DIR=Path(env["RUN_DIR"]) / "ckpts", LOGGER="[console,swanlab]")
    for key in ("RAY_ADDRESS", "RAY_NAMESPACE", "RAY_JOB_ID"):
        env.pop(key, None)
    options = ["++rollout_model_resolver=examples.mirroropd.assets.paths.rollout_model_path"]
    prefix_options = []
    if preset and preset.rollout_arm:
        if role:
            raise ValueError(
                "Qwen source presets use their scientific readouts; independent model validation remains under E43"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from examples.mirroropd.launchers.qwen_prefix import options as prefix_defaults

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        defaults(env, EXPERIMENT_NAME=f"math-opd-{name}-{stamp}")
        defaults(env, RUN_DIR=paths.model_dir(env["EXPERIMENT_NAME"]))
        defaults(env, CHECKPOINT_DIR=Path(env["RUN_DIR"]) / "runtime")
        prefix_options = prefix_defaults(env, preset.rollout_arm, root)
    if preset and preset.evaluation_protocol in {"mimo", "bayesrl", "light_r1"}:
        if role:
            raise ValueError(
                "Stage-chain presets evaluate original models through their native bootstrap, not -valid selectors"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        defaults(env, EXPERIMENT_NAME=f"math-opd-{name}-{stamp}")
        defaults(env, RUN_DIR=paths.model_dir(env["EXPERIMENT_NAME"]))
        defaults(env, CHECKPOINT_DIR=Path(env["RUN_DIR"]) / "checkpoints")
        if preset.evaluation_protocol == "mimo":
            from examples.mirroropd.launchers.mimo import options as mimo_defaults

            prefix_options = mimo_defaults(env, name, root, default_outer=preset.budget.steps)
        else:
            from examples.mirroropd.launchers.stage_chains import options as stage_defaults

            prefix_options = stage_defaults(env, name, root, chain=preset.evaluation_protocol)
    if preset and preset.evaluation_protocol == "absorption":
        if role:
            raise ValueError("Absorption presets use bank RKL only; no independent accuracy selector")
        from examples.mirroropd.launchers.absorption import options as absorption_defaults

        prefix_options = absorption_defaults(env, name, root)
    protocol = model_defaults(env, preset.pair, role, root) if preset and preset.pair else []
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    if role:
        if any(
            getattr(args, k) is not None
            for k in ("method", "estimator", "kappa", "eta", "advantage", "policy_loss", "precision")
        ) or env.get("EXPERIMENT_METHOD"):
            raise ValueError("Independent validation does not accept method options")
        defaults(env, EXPERIMENT_NAME=f"math-opd-{name}-valid-{role}-{stamp}")
        return LaunchPlan(
            entry_dir / "run_math_validation_fsdp2.sh", tuple([role, *seed_overrides(env), *protocol, *hydra]), env
        )
    if preset:
        env["DOMAIN"] = "math"
        defaults(env, OPD_ADVANTAGE_SOURCE=preset.advantage, OPD_POLICY_LOSS_MODE=preset.policy)
        options.extend(budget_overrides(env, preset.budget))
        options.extend(preset.overrides)
    elif env.get("TOTAL_TRAINING_STEPS"):
        options.append(f"trainer.total_training_steps={positive_steps(env['TOTAL_TRAINING_STEPS'])}")
    default_method = preset.method if preset else "sampled"
    if preset and (args.method or env.get("EXPERIMENT_METHOD") or default_method) in ("mdpo", "bpo"):
        defaults(env, MIRROR_KAPPA=preset.kappa, MIRROR_ETA=preset.eta)
    method, estimator, label = method_options(args, env, default_method)
    precision = args.precision or env.get("TRAIN_PRECISION")
    if precision:
        if precision not in ("bf16", "fp16", "fp32", "bf16_fp32"):
            raise ValueError(f"Unknown TRAIN_PRECISION: {precision}")
        options.append(f"actor_rollout_ref.actor.fsdp_config.forward_precision={precision}")
        env["TRAIN_PRECISION"] = precision
        label += f"-{precision}"

    if name in ("E41", "E54") and (method == "full_kl" or (method == "mdpo" and estimator == "full_vocab")):
        defaults(env, FULL_KL_TERMINATION_TOKEN_IDS="[151643,151645]")
    if preset and (preset.method == "full_kl" or estimator == "full_vocab"):
        defaults(env, FULL_KL_BACKEND="precompute", FULL_KL_ASYNC_WRITE="True", FULL_KL_PREFETCH="True")
    defaults(env, EXPERIMENT_NAME=f"{env.get('DOMAIN') or 'math'}-opd-{name}{label}-{stamp}")
    return LaunchPlan(
        entry_dir / "launchers/_run_single_teacher_fsdp2.sh", tuple([*prefix_options, *options, *protocol, *hydra]), env
    )
