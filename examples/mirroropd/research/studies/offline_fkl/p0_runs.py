# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 Early-OPD 4-arm config builder, B1-I5 pair registry, raw rollout analyzer, and AdamW audit.

Pure-stdlib top-level (passes ``python3 -S -m ... --help``):
  1. B1-I5 ``PairSpec`` definitions & endpoint resolvers built exclusively via
     ``examples.mirroropd.paths`` and ``examples.mirroropd.assets.registry`` (zero hardcoded paths).
  2. ``prepare-runs``: composes clean policy-validated 4-arm P0 configs directly from canonical
     ``verl/trainer/config/ppo_trainer.yaml`` via ``examples.mirroropd.launchers.policy`` using
     ``pkg://verl.utils.reward_score.one_shot_opd:reward_func`` and
     ``examples.mirroropd.assets.registry.rollout_model_path``. Formal runs keep SwanLab cloud upload
     enabled; SwanLab is disabled only when ``--tmp`` or ``--diagnostic`` is explicitly requested.
  3. ``analyze-raw-rollouts``: interrupt- and restart-safe parser matching committed
     ``rollouts/<outer>.jsonl`` UID inventories (``f"{uid}_{session_id}_{output_index}"``) against
     ``rollouts/raw/outer-*/`` and segmenting ``metrics.jsonl`` at optimizer-step resets.
  4. ``inspect_fsdp_adamw_preconditioner``: delegates all FSDP2 shard loading, DTensor gathering,
     rank consistency checks, and tied-head deduplication to ``research.backends.params``.

Zero CUDA initialization or third-party imports occur at module import time.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import gzip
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
from examples.mirroropd.assets import registry
from examples.mirroropd.research.core.io import dump as write_json_atomic
from examples.mirroropd.research.core.io import write_text as write_text_atomic

if TYPE_CHECKING:
    import torch

EOS_PRIMARY_ID: int = 151645
EOS_ALT_ID: int = 151643
STOP_TOKEN_IDS: tuple[int, ...] = (EOS_ALT_ID, EOS_PRIMARY_ID)

INST_BASE_ALIAS: str = "Qwen3-1.7B"
RAW_BASE_ALIAS: str = "Qwen3-1.7B-Base"
TEACHER_ALIAS: str = "Qwen3-4B-Instruct-2507"

ROLLOUT_MODEL_RESOLVER: str = "examples.mirroropd.assets.registry.rollout_model_path"
CLEANED_DAPO_TRAIN_RELPATH: str = "runs/tim-aligned-full-vocab-50outer-20261122/questions/train.parquet"
CLEANED_MATH500_EVAL_RELPATH: str = "runs/tim-aligned-full-vocab-50outer-20261122/questions/MATH-500.parquet"
MATH_VAL_BENCHMARKS: tuple[str, ...] = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")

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


# ---------------------------------------------------------------------------
# Endpoint Path Resolvers (Zero Hardcoded Storage Paths)
# ---------------------------------------------------------------------------


def inst_base_model() -> Path:
    """Resolve the canonical Qwen3-1.7B instruct student checkpoint via the model registry."""
    return registry.available_model(INST_BASE_ALIAS)


def raw_base_model() -> Path:
    """Resolve the canonical Qwen3-1.7B-Base student checkpoint via the model registry."""
    return registry.available_model(RAW_BASE_ALIAS)


def teacher_model() -> Path:
    """Resolve the canonical Qwen3-4B-Instruct-2507 teacher checkpoint via the model registry."""
    return registry.available_model(TEACHER_ALIAS)


def checkpoint_hf_path(exp_name: str, step: str | int, *, tmp: bool = False) -> Path:
    """Resolve ``<store>/<exp_name>/ckpts/u<step>/hf`` via ``examples.mirroropd.paths``."""
    return paths.ckpt_dir(exp_name, step, tmp=tmp) / "hf"


def b3_weak_hf() -> Path:
    return checkpoint_hf_path("offline-full-fkl-qwen3-1.7b-base-4x-lr1e6", 160)


def b3_strong_hf() -> Path:
    return checkpoint_hf_path("offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", 160)


def default_train_parquet() -> Path:
    return paths.REPO_ROOT / CLEANED_DAPO_TRAIN_RELPATH


def default_eval_parquet() -> Path:
    return paths.REPO_ROOT / CLEANED_MATH500_EVAL_RELPATH


def default_val_parquets() -> list[Path]:
    return [paths.data_root() / "math" / bench / "test.parquet" for bench in MATH_VAL_BENCHMARKS]


def default_hq_dir() -> Path | None:
    """Resolve HQ server directory from ``HQ_SERVER_DIR`` or workspace cluster_tools state."""
    env_dir = os.environ.get("HQ_SERVER_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    state_root = paths.workspace_root() / "cluster_tools" / "state"
    if state_root.is_dir():
        candidates = sorted(p for p in state_root.glob("*/hq") if p.is_dir())
        if candidates:
            return candidates[0]
    return None


# ---------------------------------------------------------------------------
# B1-I5 PairSpec Registry & Selectors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairSpec:
    name: str
    family: str  # "base" or "inst"
    tier: str  # "stage1", "core", "case_study", or "exploratory"
    label_a: str
    path_a: str
    label_b: str
    path_b: str
    question: str


def default_pair_specs() -> list[PairSpec]:
    """All nine Base (B1-B4) and Inst (I1-I5) interpolation slices resolved dynamically via ``paths``."""
    return [
        PairSpec(
            name="B1_base_threshold_opd",
            family="base",
            tier="stage1",
            label_a="base_wk1e6_u160_opd_u160",
            path_a=str(checkpoint_hf_path("base-lr1e6-u160-to-opd-rkl", 160)),
            label_b="base_st1e5_u160_opd_u160",
            path_b=str(checkpoint_hf_path("base-lr1e5-u160-to-opd-rkl", 160)),
            question=(
                "Matched 160u Base OPD after 1e-6 vs 1e-5 warmup (d=0.298%): "
                "projected crossing + cross-policy feedback?"
            ),
        ),
        PairSpec(
            name="I1_inst_twarm_vs_s0warm",
            family="inst",
            tier="stage1",
            label_a="inst_twarm960_opd_u320",
            path_a=str(checkpoint_hf_path("inst-warmup-t-u960-to-opd-rkl-r16-u320", 320)),
            label_b="inst_s0warm960_opd_u320",
            path_b=str(checkpoint_hf_path("inst-warmup-s0-u960-to-opd-rkl-r16-u320", 320)),
            question="Matched 320u Inst OPD after T vs S0 960u warmup (d=0.573%, note 2.45x offline token ratio).",
        ),
        PairSpec(
            name="B3_base_preopd_warmup",
            family="base",
            tier="core",
            label_a="base_off1e6_u160",
            path_a=str(b3_weak_hf()),
            label_b="base_off1e5_u160",
            path_b=str(b3_strong_hf()),
            question="Pre-OPD Base warmups paired with B1 (d=0.285%): prospective online field before OPD.",
        ),
        PairSpec(
            name="B2_base_cold_vs_warm640",
            family="base",
            tier="core",
            label_a="base_cold_opd_u640",
            path_a=str(checkpoint_hf_path("base-u0-to-opd-rkl-r16-u640", 640)),
            label_b="base_warm960_opd_u640",
            path_b=str(checkpoint_hf_path("base-warmup-u960-to-opd-rkl-r16-u640", 640)),
            question="Long-horizon 640u Base endpoints (d=0.696%): macroscopic chord barrier & cross-policy feedback.",
        ),
        PairSpec(
            name="I3_inst_twarm_preopd_vs_s0warm_preopd",
            family="inst",
            tier="core",
            label_a="inst_twarm_off_u960",
            path_a=str(checkpoint_hf_path("offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", 960)),
            label_b="inst_s0warm_off_u960",
            path_b=str(checkpoint_hf_path("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", 960)),
            question="Pre-OPD Inst T vs S0 960u warmups paired with I1: prospective online field before OPD.",
        ),
        PairSpec(
            name="I2_inst_cold_vs_s0warm",
            family="inst",
            tier="core",
            label_a="inst_cold_opd_u160",
            path_a=str(checkpoint_hf_path("qwen-rkl-lr1e-6-baseline-20261214", 160)),
            label_b="inst_s0warm960_opd_u160",
            path_b=str(checkpoint_hf_path("inst-warmup-s0-u960-to-opd-rkl-r16-u320", 160)),
            question="Inst Cold vs S0-Warm at matched u160 (d=0.525%).",
        ),
        PairSpec(
            name="I5_inst_s0rkl_collapse_recovery",
            family="inst",
            tier="case_study",
            label_a="inst_s0rkl_1e5_u160_collapse",
            path_a=str(checkpoint_hf_path("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5", 160)),
            label_b="inst_s0rkl_1e5_u320_recover",
            path_b=str(checkpoint_hf_path("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5", 320)),
            question="Offline S0-RKL 1e-5 collapse->recovery (d=0.204%).",
        ),
        PairSpec(
            name="B4_base_cold640_vs_short1e5",
            family="base",
            tier="exploratory",
            label_a="base_cold_opd_u640",
            path_a=str(checkpoint_hf_path("base-u0-to-opd-rkl-r16-u640", 640)),
            label_b="base_st1e5_u160_opd_u160",
            path_b=str(checkpoint_hf_path("base-lr1e5-u160-to-opd-rkl", 160)),
            question="Exploratory (unmatched age): Cold 640u vs Short-1e5+OPD 160u.",
        ),
        PairSpec(
            name="I4_inst_off1e6_vs_s0warm_opd",
            family="inst",
            tier="exploratory",
            label_a="inst_off_s0_1e6_u160",
            path_a=str(checkpoint_hf_path("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", 160)),
            label_b="inst_s0warm960_opd_u320",
            path_b=str(checkpoint_hf_path("inst-warmup-s0-u960-to-opd-rkl-r16-u320", 320)),
            question="Exploratory (unmatched LR/objective/age).",
        ),
    ]


def select_pair_specs(tier: str = "stage1", explicit_pairs: str | None = None) -> list[PairSpec]:
    all_specs = default_pair_specs()
    by_name = {p.name: p for p in all_specs}
    if explicit_pairs:
        names = [x.strip() for x in explicit_pairs.split(",") if x.strip()]
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise ValueError(f"Unknown pair names: {unknown}. Valid: {sorted(by_name)}")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate pair names in --pairs: {names}")
        return [by_name[n] for n in names]
    if tier == "stage1":
        return [p for p in all_specs if p.tier == "stage1"]
    if tier == "core":
        return [p for p in all_specs if p.tier in ("stage1", "core")]
    if tier == "all":
        return all_specs
    raise ValueError(f"Unknown tier: {tier!r}. Expected 'stage1', 'core', or 'all'.")


def resolve_pair_endpoints(pair: PairSpec) -> tuple[Path, Path]:
    """Return resolved ``(path_a, path_b)`` paths for a ``PairSpec``."""
    return Path(pair.path_a).expanduser(), Path(pair.path_b).expanduser()


# ---------------------------------------------------------------------------
# Part 1: Clean Policy-Validated 4-Arm P0 Config & HQ Workflow Builder
# ---------------------------------------------------------------------------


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
    """Return the four P0 early-OPD causal intervention arm specs with dynamically resolved init paths."""
    weak_init = str(b3_weak_hf())
    strong_init = str(b3_strong_hf())
    return (
        P0ArmSpec(
            arm_key="weak_rkl",
            exp_name="p0-base-weak-rkl-u48",
            short_tag="p0wrkl",
            init_hf_path=weak_init,
            objective_kind="rkl",
            description="Exact 48u replay of B3 weak init RKL saving full u16/u32/u48 checkpoints",
        ),
        P0ArmSpec(
            arm_key="strong_rkl",
            exp_name="p0-base-strong-rkl-u48",
            short_tag="p0srkl",
            init_hf_path=strong_init,
            objective_kind="rkl",
            description="Exact 48u replay of B3 strong init RKL saving full u16/u32/u48 checkpoints",
        ),
        P0ArmSpec(
            arm_key="weak_fkl",
            exp_name="p0-base-weak-fkl-u48",
            short_tag="p0wfkl",
            init_hf_path=weak_init,
            objective_kind="fkl",
            description="Causal flip: B3 weak init trained with native online full_forward_kl",
        ),
        P0ArmSpec(
            arm_key="weak_term_rkl",
            exp_name="p0-base-weak-term-rkl-u48",
            short_tag="p0wtrm",
            init_hf_path=weak_init,
            objective_kind="term_rkl",
            description=(
                "Causal isolation: B3 weak init trained with native RKL + termination_token_ids=[151643,151645]"
            ),
        ),
    )


def select_p0_arms(spec: str = "all") -> list[P0ArmSpec]:
    arm_specs = default_p0_arm_specs()
    arm_map = {s.arm_key: s for s in arm_specs}
    if spec == "all":
        return list(arm_specs)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    out: list[P0ArmSpec] = []
    for name in names:
        if name not in arm_map:
            raise ValueError(f"Unknown P0 arm {name!r}; valid arms: {sorted(arm_map)}")
        out.append(arm_map[name])
    if not out:
        raise ValueError("Empty P0 arm selection")
    return out


@functools.lru_cache(maxsize=1)
def _base_ppo_trainer_config() -> dict[str, Any]:
    from examples.mirroropd.launchers import policy

    return policy.compose_training_config(paths.REPO_ROOT / "verl" / "trainer" / "config" / "ppo_trainer.yaml")


def _default_py_executable() -> str:
    """Return the stable shared project Python for immutable config serialization.

    Node-local managed virtualenv selection happens exclusively at execution time via
    ``launchers.train._maybe_rewrite_ray_py_executable`` on per-attempt launch configs,
    keeping ``config.yaml`` and ``train_complete_binding`` independent of submission-host
    managed-venv state.
    """
    from examples.mirroropd.launchers import runtime

    src_py = runtime.default_venv_src() / "bin" / "python"
    if src_py.is_file():
        return str(src_py)
    return sys.executable


@functools.lru_cache(maxsize=4)
def _cached_eval_panel_ids(dataset_path_str: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    del mtime_ns, size
    import pyarrow.parquet as pq

    table = pq.read_table(dataset_path_str, columns=["id"])
    return tuple(str(qid) for qid in table.column("id").to_pylist())


def _load_eval_panel_ids(dataset_path: Path) -> list[str]:
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Formal heldout evaluation parquet not found: {dataset_path}; "
            "provision the prepared panel parquet before preparing formal runs"
        )
    st = dataset_path.stat()
    panel_ids = list(_cached_eval_panel_ids(str(dataset_path), st.st_mtime_ns, st.st_size))
    if not panel_ids:
        raise ValueError(f"Formal heldout evaluation parquet contains no question IDs: {dataset_path}")
    return panel_ids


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
    resolved_bootstrap = (
        run_dir / "evaluation_bootstrap" if bootstrap_dir is None else Path(bootstrap_dir).expanduser().resolve()
    )
    dataset_path = default_eval_parquet()
    panel_ids = _load_eval_panel_ids(dataset_path)
    return {
        "_target_": policy.COORDINATOR_TARGET,
        "output": str(run_dir / "evaluation"),
        "bootstrap": str(resolved_bootstrap),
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
                "repetition_detection": {
                    "min_pattern_size": 16,
                    "max_pattern_size": 128,
                    "min_count": 8,
                },
            }
        },
        "source_enabled": False,
        "history_enabled": False,
        "accuracy_enabled": False,
        "final_export": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }


def _resolve_resume_fork_hf(
    resume_from: str | os.PathLike[str],
    *,
    require_exists: bool = False,
) -> str:
    """Resolve ``--resume-from <ckpt>`` to an HF model dir for fresh-fork continuation.

    Native ``EvaluationCoordinator`` strictly requires ``resume_mode='disable'`` and
    ``val_before_train=True``, so continuation from an earlier checkpoint forks cleanly from
    its exported HF weights as a fresh run.
    """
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
    raise ValueError(
        f"Fresh-fork continuation compatible with EvaluationCoordinator requires an exported HF checkpoint at "
        f"{hf_dir}; export {ckpt_dir} first via `examples.mirroropd.launchers.train export`"
    )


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
    """Compose a clean policy-validated P0 training config via ``launchers.policy`` (zero legacy templates).

    - Composes directly from canonical ``verl/trainer/config/ppo_trainer.yaml``.
    - Uses ``pkg://verl.utils.reward_score.one_shot_opd:reward_func`` and
      ``examples.mirroropd.assets.registry.rollout_model_path``.
    - Formal fresh & fresh-fork continuation runs set ``trainer.val_before_train=True`` and
      ``trainer.resume_mode='disable'`` to satisfy native ``EvaluationCoordinator`` preconditions.
    - Keeps SwanLab cloud upload enabled for ``mode='formal'``; disables SwanLab only in explicit
      ``mode='tmp'`` smoke/diagnostic runs.
    """
    from examples.mirroropd.launchers import policy
    from verl.workers.config.rollout import validate_repetition_detection

    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'formal' or 'tmp'")
    if init_hf_path is not None and resume_from is not None:
        raise ValueError("Specify either init_hf_path or resume_from, not both")
    if ppo_epochs <= 0:
        raise ValueError(f"ppo_epochs must be positive, got {ppo_epochs}")
    if total_updates <= 0 or total_updates % ppo_epochs != 0:
        raise ValueError(f"total_updates ({total_updates}) must be a positive multiple of ppo_epochs={ppo_epochs}")

    sorted_saves = sorted({int(s) for s in save_steps})
    if not sorted_saves or any(s <= 0 or s > total_updates or (s % ppo_epochs != 0) for s in sorted_saves):
        raise ValueError(
            f"All save_steps must be positive multiples of ppo_epochs={ppo_epochs} within [1, {total_updates}], "
            f"got {sorted_saves}"
        )
    if total_updates not in sorted_saves:
        sorted_saves.append(total_updates)

    is_tmp = mode == "tmp"
    exp_name = exp_name_override or arm.exp_name
    run_dir = paths.model_dir(exp_name, tmp=is_tmp).resolve()
    if resume_from is not None:
        resolved_init = _resolve_resume_fork_hf(resume_from)
    else:
        resolved_init = str(Path(init_hf_path).expanduser() if init_hf_path is not None else Path(arm.init_hf_path))
    resolved_teacher = str(Path(teacher_path).expanduser() if teacher_path is not None else teacher_model())
    resolved_train = str(Path(train_file).expanduser() if train_file is not None else default_train_parquet())

    cfg = copy.deepcopy(_base_ppo_trainer_config())
    cfg["hydra"] = {"run": {"dir": str(run_dir / "logs")}}
    cfg["rollout_model_resolver"] = ROLLOUT_MODEL_RESOLVER

    # Data
    data = cfg["data"]
    data["train_files"] = [resolved_train]
    data["val_files"] = [str(p) for p in default_val_parquets()]
    data["max_prompt_length"] = 4096
    data["max_response_length"] = 16384
    data["train_batch_size"] = 256
    data["return_raw_chat"] = True
    data["shuffle"] = True
    data["seed"] = 42
    data["filter_overlong_prompts"] = True
    data["truncation"] = "error"
    data["apply_chat_template_kwargs"] = {"enable_thinking": False}
    data["continuous_token"] = {"model_family": "qwen3"}

    # Actor + Model + Rollout
    actor_ref = cfg["actor_rollout_ref"]
    actor_ref["hybrid_engine"] = True
    model_cfg = actor_ref["model"]
    model_cfg["path"] = resolved_init
    model_cfg["use_remove_padding"] = True
    model_cfg["enable_gradient_checkpointing"] = True

    actor = actor_ref["actor"]
    actor["strategy"] = "fsdp2"
    actor["ppo_mini_batch_size"] = 256
    actor["ppo_micro_batch_size"] = None
    actor["ppo_micro_batch_size_per_gpu"] = 1
    actor["use_dynamic_bsz"] = True
    actor["ppo_max_token_len_per_gpu"] = 65536
    actor["ppo_epochs"] = int(ppo_epochs)
    actor["shuffle"] = False
    actor["data_loader_seed"] = 42
    actor["use_kl_loss"] = False
    actor["entropy_coeff"] = 0.0
    actor["calculate_entropy"] = False
    actor["use_torch_compile"] = False
    actor["grad_clip"] = 1.0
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
            "skip_tokenizer_init": True,
            "n": 1,
        }
    )
    rollout["engine_kwargs"]["vllm"] = {
        "attention_config": {"backend": "TRITON_ATTN"},
        "hf_overrides": {"head_dtype": "float32"},
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL", "custom_ops": ["all"]},
    }

    # Mainline pkg:// reward function (zero retired rewards/reward.py FQN)
    cfg["reward"]["custom_reward_function"] = {
        "path": policy.REWARD_PKG_PATH,
        "name": policy.REWARD_FUNC_NAME,
    }
    cfg["algorithm"]["adv_estimator"] = "grpo"
    cfg["algorithm"]["use_kl_in_reward"] = False

    # Distillation objective arm selection
    distill = cfg["distillation"]
    distill["enabled"] = True
    distill["execution_mode"] = "shared_sync"
    distill["nnodes"] = 0
    distill["n_gpus_per_node"] = 0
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
    dl["use_task_rewards"] = False
    dl["use_policy_gradient"] = False
    dl["policy_loss_mode"] = "vanilla"
    dl["advantage_source"] = "current"
    dl["full_vocab"].update(
        {
            "backend": "precompute_fused",
            "token_chunk_size": 1024,
            "vocab_chunk_size": 8192,
            "async_write": True,
            "prefetch": True,
            "forward_teacher_support": "equal",
            "termination_token_ids": [],
        }
    )
    if arm.objective_kind == "rkl":
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {
            "objective": "mdpo",
            "estimator": "full_vocab",
            "kappa": 0,
            "eta": 1,
            "diagnostics": False,
        }
        dl["full_vocab"]["termination_token_ids"] = []
    elif arm.objective_kind == "fkl":
        dl["loss_mode"] = "full_forward_kl"
        dl["mirror"] = None
        dl["full_vocab"]["termination_token_ids"] = []
    elif arm.objective_kind == "term_rkl":
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {
            "objective": "mdpo",
            "estimator": "full_vocab",
            "kappa": 0,
            "eta": 1,
            "diagnostics": False,
        }
        dl["full_vocab"]["termination_token_ids"] = [EOS_ALT_ID, EOS_PRIMARY_ID]
    else:
        raise ValueError(f"Unsupported objective_kind: {arm.objective_kind!r}")

    # Trainer schedule: preserve full FSDP2 model+optimizer+extra at every save step.
    # Native EvaluationCoordinator strictly requires val_before_train=True and resume_mode="disable".
    save_every = min(sorted_saves)
    eval_block = (
        None
        if is_tmp
        else _formal_evaluation_config(
            run_dir,
            bootstrap_dir=eval_bootstrap,
            seed=int(data["seed"]),
            custom=evaluation,
        )
    )
    tr = cfg["trainer"]
    tr.update(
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

    # Isolated Ray runtime_env & short unique socket dir (< 32 chars)
    short_hash = hashlib.sha256(exp_name.encode("utf-8")).hexdigest()[:6]
    cache_root = f"/tmp/mirroropd-{arm.short_tag}-{short_hash}"
    swanlab_mode = "disabled" if is_tmp else "cloud"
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
                "SWANLAB_MODE": swanlab_mode,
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

    if validate_distillation:
        from omegaconf import OmegaConf

        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.distillation import DistillationLossConfig

        parsed_dl = omega_conf_to_dataclass(
            OmegaConf.create(cfg["distillation"]["distillation_loss"]), DistillationLossConfig
        )
        if arm.objective_kind == "term_rkl":
            stop_ids = list(cfg["actor_rollout_ref"]["rollout"].get("stop_token_ids") or [])
            if not {EOS_ALT_ID, EOS_PRIMARY_ID} <= set(stop_ids):
                raise ValueError(f"rollout.stop_token_ids={stop_ids} does not cover termination_token_ids")
        _ = parsed_dl.loss_settings

    if validate_policy:
        env_check = {"SWANLAB_MODE": cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["SWANLAB_MODE"]}
        policy.validate_run_policy(cfg, mode=mode, env=env_check)
    return cfg


def _is_artifact_complete(artifact_dir: str | os.PathLike[str]) -> bool:
    manifest_path = Path(artifact_dir).expanduser() / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("schema_version") == 1 and payload.get("status") == "complete"


def _is_bootstrap_complete(bootstrap_dir: str | os.PathLike[str]) -> bool:
    return _is_artifact_complete(bootstrap_dir)


def _artifact_dir_has_entries(artifact_dir: Path) -> bool:
    if not artifact_dir.exists():
        return False
    if not artifact_dir.is_dir():
        return True
    return any(entry.name != ".writer.lock" for entry in artifact_dir.iterdir())


def _assert_clean_bootstrap_target(child_dir: Path, producer: str) -> None:
    if not _artifact_dir_has_entries(child_dir):
        return
    status = "unknown"
    manifest_path = child_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("status"), str):
                status = payload["status"]
        except (OSError, json.JSONDecodeError):
            status = "corrupt"
    raise RuntimeError(
        f"Cannot schedule bootstrap producer {producer!r}: target directory {child_dir} is already non-empty "
        f"(status={status!r}), which native ArtifactStore.create() rejects. Preserve or archive the interrupted "
        "artifact directory and either clean only that incomplete child or pass a fresh --eval-bootstrap root "
        "before resubmitting."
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
    """Build canonical bootstrap (formal when missing/partial) + train + CPU HF export DAG via ``launchers.hq``."""
    from examples.mirroropd.launchers import hq as hq_launcher

    if mode not in {"formal", "tmp"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'formal' or 'tmp'")
    normalized_saves = list(cfg["trainer"]["update_budget"]["save_at"])
    base_tasks = hq_launcher.build_workflow_tasks(
        exp_name=exp_name,
        steps=normalized_saves,
        mode="train_export",
        config_yaml=config_yaml,
        tmp=(mode == "tmp"),
        priority=priority,
        use_gpu_guard=use_gpu_guard,
        skip_completed=False,
    )
    if mode != "formal":
        return base_tasks

    eval_cfg = cfg.get("trainer", {}).get("evaluation")
    bootstrap_raw = eval_cfg.get("bootstrap") if isinstance(eval_cfg, Mapping) else None
    if not bootstrap_raw:
        return base_tasks
    bootstrap_root = Path(str(bootstrap_raw)).expanduser()
    if _is_artifact_complete(bootstrap_root):
        return base_tasks

    resolved_cfg_path = Path(config_yaml).expanduser().resolve()
    log_dir = paths.model_dir(exp_name, tmp=False) / "logs" / "hq"
    py = sys.executable
    common_env = hq_launcher._worker_environment()
    cpu_env = {**common_env, "CUDA_VISIBLE_DEVICES": ""}

    source_enabled = isinstance(eval_cfg, Mapping) and bool(eval_cfg.get("source_enabled", False))
    accuracy_enabled = isinstance(eval_cfg, Mapping) and bool(eval_cfg.get("accuracy_enabled", True))
    initial_complete = _is_artifact_complete(bootstrap_root / "initial")
    teacher_complete = _is_artifact_complete(bootstrap_root / "teacher")
    source_complete = _is_artifact_complete(bootstrap_root / "source")

    # Native `bootstrap --producer initial` ALREADY generates `source` when `source_enabled=True`
    # (see verl/trainer/evaluation/bootstrap.py:155-169). Only schedule a standalone `source`
    # producer when `initial` is already complete and `source` is still missing.
    producers_to_run: list[str] = []
    if not initial_complete:
        _assert_clean_bootstrap_target(bootstrap_root / "initial", "initial")
        if accuracy_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "initial-accuracy", "initial")
        if source_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "source", "initial")
        producers_to_run.append("initial")
    elif accuracy_enabled and not _is_artifact_complete(bootstrap_root / "initial-accuracy"):
        raise RuntimeError(
            f"Bootstrap child 'initial' is complete at {bootstrap_root / 'initial'}, but required "
            f"accuracy artifact {bootstrap_root / 'initial-accuracy'} is missing or incomplete; "
            "native finalize_bootstrap requires both to be complete. Preserve or archive the partial "
            "bootstrap root and retry from a clean root before allocating GPUs."
        )
    if not teacher_complete:
        _assert_clean_bootstrap_target(bootstrap_root / "teacher", "teacher")
        if accuracy_enabled:
            _assert_clean_bootstrap_target(bootstrap_root / "teacher-accuracy", "teacher")
        producers_to_run.append("teacher")
    elif accuracy_enabled and not _is_artifact_complete(bootstrap_root / "teacher-accuracy"):
        raise RuntimeError(
            f"Bootstrap child 'teacher' is complete at {bootstrap_root / 'teacher'}, but required "
            f"accuracy artifact {bootstrap_root / 'teacher-accuracy'} is missing or incomplete; "
            "native finalize_bootstrap requires both to be complete. Preserve or archive the partial "
            "bootstrap root and retry from a clean root before allocating GPUs."
        )
    if source_enabled and initial_complete and not source_complete:
        _assert_clean_bootstrap_target(bootstrap_root / "source", "source")
        producers_to_run.append("source")

    bootstrap_tasks: list[dict[str, Any]] = []
    prev_id: int | None = None
    for producer in producers_to_run:
        task_id = len(bootstrap_tasks)
        bootstrap_tasks.append(
            {
                "id": task_id,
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
        prev_id = task_id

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
    shifted_tasks: list[dict[str, Any]] = []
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

    resume_from_raw = str(getattr(args, "resume_from", "") or "").strip()
    resume_from_arg: str | None = resume_from_raw or None
    if resume_from_arg is not None:
        if len(arms) != 1:
            raise ValueError("--resume-from requires selecting a single P0 arm via --arms <arm>")
        if not args.run_suffix.strip():
            raise ValueError("--resume-from requires a non-empty --run-suffix for fresh-fork continuation")

    eval_bootstrap_raw = str(getattr(args, "eval_bootstrap", "") or "").strip()
    eval_bootstrap_arg: str | None = eval_bootstrap_raw or None
    if eval_bootstrap_arg is not None and len(arms) != 1:
        raise ValueError(
            "--eval-bootstrap requires selecting a single P0 arm via --arms <arm>; "
            "distinct arms have different initial model identities and cannot share one bootstrap root"
        )

    # Phase 1: Compose, validate policy, check cross-arm bootstrap collisions (including Hydra
    # --override), verify immutability, and preflight HQ task graphs BEFORE writing or submitting.
    prepared: list[tuple[P0ArmSpec, str, Path, dict[str, Any], Path, str, Path, list[dict[str, Any]], str]] = []
    seen_bootstraps: dict[Path, str] = {}
    for arm in arms:
        if resume_from_arg is not None:
            resolved_resume_hf = _resolve_resume_fork_hf(resume_from_arg, require_exists=not args.dry_run)
        else:
            resolved_resume_hf = None
            if not args.dry_run and not Path(arm.init_hf_path).is_dir():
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
                raise ValueError(
                    f"Multiple arms resolved to the same trainer.evaluation.bootstrap={resolved_boot} "
                    f"({seen_bootstraps[resolved_boot]!r} and {exp_name!r}); distinct arms have different "
                    "initial model identities and require separate bootstrap directories"
                )
            seen_bootstraps[resolved_boot] = exp_name

        cfg_path = run_dir / "config.yaml"
        yaml_text = yaml.safe_dump(arm_cfg, sort_keys=False, allow_unicode=True)
        if not args.dry_run:
            if (run_dir / "TRAIN_COMPLETE").is_file():
                raise FileExistsError(
                    f"Completed run already exists at {run_dir}; pass a fresh --run-suffix instead of mutating it"
                )
            if cfg_path.is_file() and cfg_path.read_text(encoding="utf-8") != yaml_text:
                raise FileExistsError(
                    f"Immutable config conflict at {cfg_path}; pass a fresh --run-suffix for changed settings"
                )

        log_dir = run_dir / "logs" / "hq"
        tasks = build_p0_hq_tasks(
            exp_name,
            cfg_path,
            arm_cfg,
            mode=mode,
            use_gpu_guard=not args.no_gpu_guard,
            priority=args.priority,
        )
        toml_text = hq_launcher.render_workflow_toml(exp_name, tasks, log_dir=log_dir)
        prepared.append((arm, exp_name, run_dir, arm_cfg, cfg_path, yaml_text, log_dir, tasks, toml_text))

    # Phase 2: Materialize configs/workflows and optionally submit to HQ.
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


# ---------------------------------------------------------------------------
# Part 2: Interrupt-Safe & Restart-Safe Raw Rollout & Metrics Analyzer
# ---------------------------------------------------------------------------


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Exact NumPy linear-interpolation percentile on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _load_committed_outer_uids(run_dir: Path, outer_idx: int) -> set[str] | None:
    """Read committed rollout UID inventory (``rollouts/<outer>.jsonl``) when present."""
    committed_path = run_dir / "rollouts" / f"{outer_idx}.jsonl"
    if not committed_path.is_file():
        return None
    uids: set[str] = set()
    with committed_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("uid", "id"):
                if row.get(key) is not None:
                    uids.add(str(row[key]))
                    break
    return uids if uids else None


def _segment_metrics_by_outer(metrics_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Segment ``metrics.jsonl`` cleanly by optimizer-event resets without pooling restarted executions.

    Distinguishes optimizer-update rows (carrying ``optim/actor/distillation_loss`` or
    ``optim/actor/loss``) from outer-summary rows, starts a new execution block whenever an
    optimizer step is non-increasing (``<= prev_opt_step``, catching step-1 restarts ``[1, 1, 2, ...]``),
    and selects the latest block with maximum optimizer-step coverage per outer so a 1-step
    interrupted restart never overwrites a completed 16-update outer.
    """
    if not metrics_path.is_file():
        return {}
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_opt_step: int | None = None
    with metrics_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            data = dict(row.get("data", row))
            is_opt_event = ("optim/actor/distillation_loss" in data) or ("optim/actor/loss" in data)
            step_val = data.get("step/optimizer", row.get("step"))
            step_i = int(step_val) if step_val is not None else None
            if is_opt_event and step_i is not None:
                if prev_opt_step is not None and step_i <= prev_opt_step:
                    if cur:
                        runs.append(cur)
                    cur = []
                prev_opt_step = step_i
                data["_opt_step"] = step_i
            cur.append(data)
    if cur:
        runs.append(cur)

    best_by_outer: dict[int, tuple[int, int, int, list[dict[str, Any]]]] = {}
    for block_idx, block in enumerate(runs):
        block_outers: dict[int, list[dict[str, Any]]] = {}
        for d in block:
            o_val = d.get("step/outer")
            if o_val is not None:
                block_outers.setdefault(int(o_val), []).append(d)
        for o_idx, rows in block_outers.items():
            opt_steps = [r["_opt_step"] for r in rows if "_opt_step" in r]
            if len(opt_steps) != len(set(opt_steps)):
                raise RuntimeError(f"Duplicate optimizer steps within single execution block for outer {o_idx}")
            has_summary = any(
                r.get("perf/timing/outer_step_seconds") is not None or r.get("rollout/response_length/mean") is not None
                for r in rows
            )
            score = (int(has_summary), len(opt_steps), block_idx)
            prev = best_by_outer.get(o_idx)
            if prev is None or score > (prev[0], prev[1], prev[2]):
                best_by_outer[o_idx] = (int(has_summary), len(opt_steps), block_idx, rows)
    return {o_idx: val[3] for o_idx, val in best_by_outer.items()}


def parse_run_raw_rollouts(
    run_dir: Path,
    max_outers: int | None = None,
    *,
    mtime_gap_seconds: float = 600.0,
) -> dict[str, Any]:
    """Parse ``rollouts/raw/outer-*`` + ``metrics.jsonl`` without pooling restarted executions.

    Selection priority per outer:
      1. Exact match against committed ``rollouts/<outer>.jsonl`` UID inventory via
         ``f"{uid}_{session_id}_{output_index}"`` (or raw ``uid``).
      2. If no committed jsonl exists: split ``mtime`` cluster gaps > ``mtime_gap_seconds``
         and select ONLY the latest execution block (deduplicating identical composite UIDs).
    """
    run_dir = Path(run_dir)
    raw_root = run_dir / "rollouts" / "raw"
    outer_metrics = _segment_metrics_by_outer(run_dir / "metrics.jsonl")

    outers_out: list[dict[str, Any]] = []
    if raw_root.is_dir():
        outer_dirs = sorted(d for d in raw_root.iterdir() if d.is_dir() and d.name.startswith("outer-"))
        if max_outers is not None:
            outer_dirs = outer_dirs[:max_outers]
        for odir in outer_dirs:
            outer_idx = int(odir.name.removeprefix("outer-"))
            files = sorted(odir.glob("*.json.gz"))
            if not files:
                continue

            committed_uids = _load_committed_outer_uids(run_dir, outer_idx)
            loaded_items: list[tuple[int, dict[str, Any]]] = []
            for fp in files:
                mtime = fp.stat().st_mtime_ns
                with gzip.open(fp, "rt", encoding="utf-8") as fh:
                    rec = json.load(fh)
                loaded_items.append((mtime, rec))

            selector = "all_single_execution"
            selected_recs: list[dict[str, Any]]
            if committed_uids is not None:
                matched: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in loaded_items:
                    raw_uid = str(rec.get("uid", ""))
                    full_uid = f"{raw_uid}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    key = full_uid if full_uid in committed_uids else (raw_uid if raw_uid in committed_uids else None)
                    if key is not None:
                        prev = matched.get(key)
                        if prev is None or mtime > prev[0]:
                            matched[key] = (mtime, rec)
                if len(matched) != len(committed_uids):
                    raise RuntimeError(
                        f"Committed rollout UID inventory mismatch in {odir}: "
                        f"matched {len(matched)}/{len(committed_uids)}"
                    )
                selected_recs = [v[1] for v in matched.values()]
                selector = "committed_jsonl_uid"
            else:
                loaded_items.sort(key=lambda x: x[0])
                clusters: list[list[tuple[int, dict[str, Any]]]] = [[loaded_items[0]]]
                gap_ns = int(mtime_gap_seconds * 1e9)
                for item in loaded_items[1:]:
                    if item[0] - clusters[-1][-1][0] > gap_ns:
                        clusters.append([item])
                    else:
                        clusters[-1].append(item)
                if len(clusters) > 1:
                    selector = f"latest_mtime_cluster({len(clusters)}_blocks)"
                latest = clusters[-1]
                by_uid: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in latest:
                    key = f"{rec.get('uid', '')}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    prev = by_uid.get(key)
                    if prev is None or mtime > prev[0]:
                        by_uid[key] = (mtime, rec)
                selected_recs = [v[1] for v in by_uid.values()]

            n_u = len(selected_recs)
            stop_45 = stop_43 = stop_other = rep_cnt = len_cnt = other_cnt = 0
            lengths: list[float] = []
            for rec in selected_recs:
                resp = rec.get("response_ids") or []
                lengths.append(float(len(resp)))
                fr = str(rec.get("finish_reason", "unknown"))
                if fr == "stop":
                    last_tok = int(resp[-1]) if resp else -1
                    if last_tok == EOS_PRIMARY_ID:
                        stop_45 += 1
                    elif last_tok == EOS_ALT_ID:
                        stop_43 += 1
                    else:
                        stop_other += 1
                elif fr == "repetition":
                    rep_cnt += 1
                elif fr == "length":
                    len_cnt += 1
                else:
                    other_cnt += 1
            sorted_lens = sorted(lengths)
            m_rows = outer_metrics.get(outer_idx, [])
            losses = [
                float(r["optim/actor/distillation_loss"])
                for r in m_rows
                if r.get("optim/actor/distillation_loss") is not None
            ]
            gnorms = [
                float(r["optim/actor/grad_norm_preclip"])
                for r in m_rows
                if r.get("optim/actor/grad_norm_preclip") is not None
            ]
            sec_vals = [
                float(r["perf/timing/outer_step_seconds"])
                for r in m_rows
                if r.get("perf/timing/outer_step_seconds") is not None
            ]
            outers_out.append(
                {
                    "outer": outer_idx,
                    "pre_filter_files": len(files),
                    "n_unique": n_u,
                    "filtered_out": len(files) - n_u,
                    "execution_selector": selector,
                    "stop_total": stop_45 + stop_43 + stop_other,
                    "stop_151645": stop_45,
                    "stop_151643": stop_43,
                    "stop_other": stop_other,
                    "repetition": rep_cnt,
                    "length_cap": len_cnt,
                    "other": other_cnt,
                    "stop_rate": (stop_45 + stop_43 + stop_other) / n_u,
                    "rep_rate": rep_cnt / n_u,
                    "cap_rate": len_cnt / n_u,
                    "median_len": _linear_percentile(sorted_lens, 50.0),
                    "mean_len": sum(sorted_lens) / n_u,
                    "p90_len": _linear_percentile(sorted_lens, 90.0),
                    "first_loss": losses[0] if losses else None,
                    "last_loss": losses[-1] if losses else None,
                    "mean_grad_norm": (sum(gnorms) / len(gnorms)) if gnorms else None,
                    "outer_seconds": sec_vals[-1] if sec_vals else None,
                }
            )
    return {"run_name": run_dir.name, "run_dir": str(run_dir), "outers": outers_out}


def cmd_analyze_raw_rollouts(args: argparse.Namespace) -> list[dict[str, Any]]:
    arm_specs = default_p0_arm_specs()
    run_paths = (
        [Path(p) for p in args.runs]
        if args.runs
        else [
            paths.model_dir("base-lr1e6-u160-to-opd-rkl"),
            paths.model_dir("base-lr1e5-u160-to-opd-rkl"),
            *(paths.model_dir(a.exp_name, tmp=args.tmp) for a in arm_specs),
        ]
    )
    results: list[dict[str, Any]] = []
    for rp in run_paths:
        if not rp.is_dir():
            print(f"[analyze] skip missing run dir: {rp}")
            continue
        res = parse_run_raw_rollouts(rp, max_outers=args.max_outers)
        results.append(res)
        print(f"\n=== {res['run_name']} ===")
        print(
            f"{'outer':>5s} {'N':>4s} {'stop':>11s} {'e45':>5s} {'e43':>5s} "
            f"{'rep':>11s} {'cap':>11s} {'medL':>7s} {'loss0->last':>17s}  selector"
        )
        for o in res["outers"]:
            n = o["n_unique"]
            lstr = f"{o['first_loss']:.4f}->{o['last_loss']:.4f}" if o["first_loss"] is not None else "n/a"
            filt = f" (-{o['filtered_out']})" if o["filtered_out"] else ""
            print(
                f"{o['outer']:5d} {n:4d} {o['stop_total']:3d}({o['stop_rate'] * 100:4.1f}%) "
                f"{o['stop_151645']:5d} {o['stop_151643']:5d} "
                f"{o['repetition']:3d}({o['rep_rate'] * 100:4.1f}%) "
                f"{o['length_cap']:3d}({o['cap_rate'] * 100:4.1f}%) "
                f"{o['median_len']:7.0f} {lstr:>17s}  {o['execution_selector']}{filt}"
            )
    if args.out_json:
        write_json_atomic(Path(args.out_json), {"runs": results})
    return results


# ---------------------------------------------------------------------------
# Part 3: FSDP2 AdamW Preconditioner Diagnostic (Delegated to backends.params)
# ---------------------------------------------------------------------------


def _has_config_json(root: Path) -> bool:
    return any(
        candidate.is_file()
        for candidate in (
            root / "config.json",
            root / "huggingface" / "config.json",
            root / "actor" / "huggingface" / "config.json",
        )
    )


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
    """Audit FSDP2 AdamW preconditioner & directional alignment by delegating to ``research.backends.params``."""
    import torch

    from examples.mirroropd.research.backends import params

    if directions_f32 is None and dir_shm_map is None:
        raise ValueError("Provide either directions_f32 or dir_shm_map")

    root = Path(fsdp_ckpt_dir).expanduser()
    actor_dir = root / "actor" if (root / "actor").is_dir() else root
    dir_names = list(directions_f32.keys()) if directions_f32 is not None else list(dir_shm_map.keys())  # type: ignore[union-attr]

    # Infer tying policy from supplied canonical direction keys ONLY when no config.json is present
    # and the caller did not pass tie_word_embeddings explicitly (params still checks raw equality).
    resolved_tied = tie_word_embeddings
    if resolved_tied is None and config is None and not _has_config_json(root) and dir_names:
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

    # Delegate all FSDP2 shard validation, DTensor gathering, rank agreement & tied dedup to params.
    weights_f32 = params.load_state_dict_f32_cpu(root, config=config, tie_word_embeddings=resolved_tied)
    if save_base_safetensors_path is not None:
        params.save_state_dict_safetensors_atomic(weights_f32, Path(save_base_safetensors_path))

    moments = params.load_fsdp_optimizer_moments(root, config=config, tie_word_embeddings=resolved_tied)

    dev = torch.device(compute_device)

    def _zero() -> torch.Tensor:
        return torch.zeros((), dtype=torch.float64, device=dev)

    u_p_u_t = {dn: _zero() for dn in dir_names}
    u_p_u_bb_t = {dn: _zero() for dn in dir_names}
    u_p_u_emb_t = {dn: _zero() for dn in dir_names}
    u_dot_pnm_t = {dn: _zero() for dn in dir_names}
    u_dot_disp_t = {dn: _zero() for dn in dir_names}
    u_dot_m_t = {dn: _zero() for dn in dir_names}

    pnm_norm2_t = _zero()
    disp_norm2_t = _zero()
    m_norm2_t = _zero()
    pnm_dot_m_t = _zero()
    disp_dot_m_t = _zero()
    p_bb_sum_t = _zero()
    p_emb_sum_t = _zero()
    p_bb_cnt = 0.0
    p_emb_cnt = 0.0
    e45_p_mean_t: torch.Tensor | None = None
    e43_p_mean_t: torch.Tensor | None = None

    with contextlib.ExitStack() as stack, torch.no_grad():
        dir_handles: dict[str, tuple[Any, set[str]]] = {}
        if directions_f32 is None:
            from safetensors import safe_open

            assert dir_shm_map is not None
            for dn in dir_names:
                fh = stack.enter_context(safe_open(str(dir_shm_map[dn]), framework="pt", device="cpu"))
                dir_handles[dn] = (fh, set(fh.keys()))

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
                if directions_f32 is not None:
                    u_t = directions_f32[dn].get(clean_k)
                else:
                    fh, fh_keys = dir_handles[dn]
                    u_t = fh.get_tensor(clean_k) if clean_k in fh_keys else None
                if u_t is None:
                    continue
                if tuple(u_t.shape) != tuple(p_diag.shape):
                    raise RuntimeError(
                        f"Direction shape mismatch on {clean_k}: dir={tuple(u_t.shape)} vs optim={tuple(p_diag.shape)}"
                    )
                u64 = u_t.to(device=dev, dtype=torch.float64)
                val_upu = ((u64 * u64) * p_diag).sum()
                u_p_u_t[dn].add_(val_upu)
                if mb == "emb":
                    u_p_u_emb_t[dn].add_(val_upu)
                else:
                    u_p_u_bb_t[dn].add_(val_upu)
                u_dot_pnm_t[dn].add_((u64 * precond_neg_m).sum())
                u_dot_disp_t[dn].add_((u64 * full_disp).sum())
                u_dot_m_t[dn].add_((u64 * (-m_hat)).sum())

    pnm_norm2 = float(pnm_norm2_t.item())
    disp_norm2 = float(disp_norm2_t.item())
    m_norm2 = float(m_norm2_t.item())
    pnm_dot_m = float(pnm_dot_m_t.item())
    disp_dot_m = float(disp_dot_m_t.item())
    p_bb_sum = float(p_bb_sum_t.item())
    p_emb_sum = float(p_emb_sum_t.item())
    e45_p_mean = float(e45_p_mean_t.item()) if e45_p_mean_t is not None else None
    e43_p_mean = float(e43_p_mean_t.item()) if e43_p_mean_t is not None else None
    u_p_u = {dn: float(u_p_u_t[dn].item()) for dn in dir_names}
    u_p_u_bb = {dn: float(u_p_u_bb_t[dn].item()) for dn in dir_names}
    u_p_u_emb = {dn: float(u_p_u_emb_t[dn].item()) for dn in dir_names}
    u_dot_pnm = {dn: float(u_dot_pnm_t[dn].item()) for dn in dir_names}
    u_dot_disp = {dn: float(u_dot_disp_t[dn].item()) for dn in dir_names}
    u_dot_m = {dn: float(u_dot_m_t[dn].item()) for dn in dir_names}

    first_hp = next(iter(moments.hparams.values()))
    n_shards = len(list(actor_dir.glob("optim_world_size_*_rank_*.pt")))
    tied_dedup = params.EMBED_KEY in moments.exp_avg and params.LM_HEAD_KEY not in moments.exp_avg
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    pnm_norm = math.sqrt(max(1e-30, pnm_norm2))
    disp_norm = math.sqrt(max(1e-30, disp_norm2))
    m_norm = math.sqrt(max(1e-30, m_norm2))
    return {
        "ckpt_dir": str(root),
        "n_shards": n_shards,
        "n_dedup_params": len(moments.exp_avg),
        "tied_lm_head_deduplicated": tied_dedup,
        "adam_step": int(moments.meta["adam_step"]),
        "mapping_mode": str(moments.meta["mapping_mode"]),
        "lr": float(first_hp["lr"]),
        "weight_decay": float(first_hp["weight_decay"]),
        "betas": [float(first_hp["beta1"]), float(first_hp["beta2"])],
        "eps": float(first_hp["eps"]),
        "cos_preconditioned_neg_momentum_vs_neg_mhat": pnm_dot_m / (pnm_norm * m_norm),
        "cos_idealized_post_update_adamw_direction_vs_neg_mhat": disp_dot_m / (disp_norm * m_norm),
        "preconditioned_neg_momentum_norm": pnm_norm,
        "idealized_post_update_adamw_direction_norm": disp_norm,
        "neg_mhat_norm": m_norm,
        "mean_p_diag_backbone": p_bb_sum / max(1.0, p_bb_cnt),
        "mean_p_diag_emb": p_emb_sum / max(1.0, p_emb_cnt),
        "mean_p_diag_e45": e45_p_mean,
        "mean_p_diag_e43": e43_p_mean,
        "by_direction": {
            dn: {
                "u_P_u": u_p_u[dn],
                "u_P_u_backbone": u_p_u_bb[dn],
                "u_P_u_emb": u_p_u_emb[dn],
                "cos_preconditioned_neg_momentum_u": u_dot_pnm[dn] / pnm_norm,
                "cos_idealized_post_update_adamw_direction_u": u_dot_disp[dn] / disp_norm,
                "cos_neg_mhat_u": u_dot_m[dn] / m_norm,
            }
            for dn in dir_names
        },
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="P0 Early-OPD 4-arm preparation & interrupt-safe raw rollout analyzer")
    sub = p.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-runs", help="Generate policy-validated P0 4-arm configs & HQ workflows")
    p_prep.add_argument(
        "--arms",
        default="all",
        help="all or comma-separated subset of weak_rkl,strong_rkl,weak_fkl,weak_term_rkl",
    )
    p_prep.add_argument("--total-updates", type=int, default=48)
    p_prep.add_argument("--save-at", default="16,32,48")
    p_prep.add_argument("--ppo-epochs", type=int, default=16)
    p_prep.add_argument("--tmp", action="store_true", help="Smoke/tmp run under tmp_root (disables SwanLab upload)")
    p_prep.add_argument(
        "--diagnostic",
        action="store_true",
        help="Explicit diagnostic run under tmp_root (disables SwanLab upload)",
    )
    p_prep.add_argument("--run-suffix", default="", help="Optional suffix for fresh experiment directories")
    p_prep.add_argument(
        "--resume-from",
        default="",
        help=(
            "Optional HF dir or exported FSDP checkpoint for fresh-fork continuation "
            "compatible with EvaluationCoordinator"
        ),
    )
    p_prep.add_argument("--teacher-model", default="", help="Optional override path for teacher model")
    p_prep.add_argument("--train-file", default="", help="Optional override path for training prompt parquet")
    p_prep.add_argument(
        "--eval-bootstrap",
        default="",
        help="Optional EvaluationCoordinator bootstrap directory (must be disjoint from run_dir/evaluation)",
    )
    p_prep.add_argument(
        "--override", action="append", default=[], help="Extra Hydra override passed to launchers.policy"
    )
    p_prep.add_argument("--no-gpu-guard", action="store_true")
    p_prep.add_argument("--priority", type=int, default=0)
    p_prep.add_argument("--hq-dir", default="", help="HQ server directory (default: HQ_SERVER_DIR or workspace state)")
    p_prep.add_argument("--submit", action="store_true")
    p_prep.add_argument("--dry-run", action="store_true")
    p_prep.add_argument("--manifest-out", default="")

    p_an = sub.add_parser("analyze-raw-rollouts", help="Interrupt-safe raw rollout UID & metrics parser")
    p_an.add_argument("--runs", nargs="*", default=[])
    p_an.add_argument("--tmp", action="store_true", help="Look up default P0 arm directories under tmp_root")
    p_an.add_argument("--max-outers", type=int, default=None)
    p_an.add_argument("--out-json", default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-runs":
        cmd_prepare_runs(args)
    elif args.command == "analyze-raw-rollouts":
        cmd_analyze_raw_rollouts(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
