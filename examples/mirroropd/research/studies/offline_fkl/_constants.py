# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical shared constants and endpoint resolvers for the ``offline_fkl`` study.

Pure-stdlib top-level (safe under ``python3 -S``; zero third-party or CUDA imports).
"""

from __future__ import annotations

from pathlib import Path

from examples.mirroropd import paths
from examples.mirroropd.assets import registry

EOS_PRIMARY_ID: int = 151645
EOS_ALT_ID: int = 151643
STOP_TOKEN_IDS: tuple[int, ...] = (EOS_ALT_ID, EOS_PRIMARY_ID)

REP_MIN_PATTERN: int = 16
REP_MAX_PATTERN: int = 128
REP_MIN_COUNT: int = 8

DEFAULT_TEACHER_ALIAS: str = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
DEFAULT_INST_STUDENT_ALIAS: str = "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_BASE_STUDENT_ALIAS: str = "Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1"

INST_BASE_ALIAS: str = "Qwen3-1.7B"
RAW_BASE_ALIAS: str = "Qwen3-1.7B-Base"
TEACHER_ALIAS: str = "Qwen3-4B-Instruct-2507"

DEFAULT_TAU_GRID: tuple[float, ...] = (0.0025, 0.005, 0.01, 0.02, 0.04)
FRESH_IEEE_LP_MAE_GATE: float = 5e-4
FRESH_IEEE_MT_OVER_L_GATE: float = 0.25

V4_SCHEMA: str = "native_operator_probe_v4"
GENERATION_CONTRACT_VERSION: str = "v2_verified_provenance"

ROLLOUT_MODEL_RESOLVER: str = "examples.mirroropd.assets.registry.rollout_model_path"
CLEANED_DAPO_TRAIN_RELPATH: str = "runs/tim-aligned-full-vocab-50outer-20261122/questions/train.parquet"
CLEANED_MATH500_EVAL_RELPATH: str = "runs/tim-aligned-full-vocab-50outer-20261122/questions/MATH-500.parquet"
MATH_VAL_BENCHMARKS: tuple[str, ...] = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")


def default_teacher_model_path() -> Path:
    return registry.available_model(DEFAULT_TEACHER_ALIAS)


def default_math500_parquet() -> Path:
    return paths.data_root() / "math" / "MATH-500" / "test.parquet"


def default_canonical_panel_path() -> Path:
    return paths.REPO_ROOT / "runs" / "opd-feature-propagation-20261208" / "panel.json.gz"


def default_bank_hidden_cache_root() -> Path:
    return paths.tmp_root() / "research-cache"


def inst_base_model() -> Path:
    """Resolve the canonical Qwen3-1.7B instruct student checkpoint via the model registry."""
    return registry.available_model(INST_BASE_ALIAS)


def raw_base_model() -> Path:
    """Resolve the canonical Qwen3-1.7B-Base student checkpoint via the model registry."""
    return registry.available_model(RAW_BASE_ALIAS)


def teacher_model() -> Path:
    """Resolve the canonical Qwen3-4B-Instruct-2507 teacher checkpoint via the model registry."""
    return registry.available_model(TEACHER_ALIAS)


__all__ = [
    "CLEANED_DAPO_TRAIN_RELPATH",
    "CLEANED_MATH500_EVAL_RELPATH",
    "DEFAULT_BASE_STUDENT_ALIAS",
    "DEFAULT_INST_STUDENT_ALIAS",
    "DEFAULT_TAU_GRID",
    "DEFAULT_TEACHER_ALIAS",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "FRESH_IEEE_LP_MAE_GATE",
    "FRESH_IEEE_MT_OVER_L_GATE",
    "GENERATION_CONTRACT_VERSION",
    "INST_BASE_ALIAS",
    "MATH_VAL_BENCHMARKS",
    "RAW_BASE_ALIAS",
    "REP_MAX_PATTERN",
    "REP_MIN_COUNT",
    "REP_MIN_PATTERN",
    "ROLLOUT_MODEL_RESOLVER",
    "STOP_TOKEN_IDS",
    "TEACHER_ALIAS",
    "V4_SCHEMA",
    "default_bank_hidden_cache_root",
    "default_canonical_panel_path",
    "default_math500_parquet",
    "default_teacher_model_path",
    "inst_base_model",
    "raw_base_model",
    "teacher_model",
]
