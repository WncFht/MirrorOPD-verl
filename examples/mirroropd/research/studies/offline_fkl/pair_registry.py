# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""B1-I5 PairSpec registry and canonical endpoint path resolvers for ``offline_fkl``.

Pure-stdlib top-level (safe under ``python3 -S``; zero third-party or CUDA imports).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from examples.mirroropd import paths
from examples.mirroropd.research.studies.offline_fkl._constants import (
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
    inst_base_model,
    raw_base_model,
    teacher_model,
)

__all__ = [
    "CLEANED_DAPO_TRAIN_RELPATH",
    "CLEANED_MATH500_EVAL_RELPATH",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "INST_BASE_ALIAS",
    "MATH_VAL_BENCHMARKS",
    "PairSpec",
    "RAW_BASE_ALIAS",
    "ROLLOUT_MODEL_RESOLVER",
    "STOP_TOKEN_IDS",
    "TEACHER_ALIAS",
    "b3_strong_hf",
    "b3_weak_hf",
    "checkpoint_hf_path",
    "default_eval_parquet",
    "default_hq_dir",
    "default_pair_specs",
    "default_train_parquet",
    "default_val_parquets",
    "inst_base_model",
    "raw_base_model",
    "resolve_pair_endpoints",
    "select_pair_specs",
    "teacher_model",
]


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
    return Path(pair.path_a).expanduser(), Path(pair.path_b).expanduser()
