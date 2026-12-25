# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical shared constants and endpoint resolvers for the ``native_operators`` study.

Pure-stdlib top-level (safe under ``python3 -S``; zero third-party or CUDA imports).
"""

from __future__ import annotations

from pathlib import Path

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.launchers.policy import (
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    STOP_TOKEN_IDS,
)

DEFAULT_TEACHER_ALIAS: str = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
DEFAULT_INST_STUDENT_ALIAS: str = "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

INST_BASE_ALIAS: str = "Qwen3-1.7B"
RAW_BASE_ALIAS: str = "Qwen3-1.7B-Base"
TEACHER_ALIAS: str = "Qwen3-4B-Instruct-2507"

FRESH_IEEE_LP_MAE_GATE: float = 5e-4
FRESH_IEEE_MT_OVER_L_GATE: float = 0.25

V4_SCHEMA: str = "native_operator_probe_v4"
GENERATION_CONTRACT_VERSION: str = "v2_verified_provenance"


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
    "DEFAULT_INST_STUDENT_ALIAS",
    "DEFAULT_TEACHER_ALIAS",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "FRESH_IEEE_LP_MAE_GATE",
    "FRESH_IEEE_MT_OVER_L_GATE",
    "GENERATION_CONTRACT_VERSION",
    "INST_BASE_ALIAS",
    "RAW_BASE_ALIAS",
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
