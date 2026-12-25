# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative specification for the P0 Early-OPD Base 4-arm causal replay study.

Pure-stdlib top-level (passes ``python3 -S``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from examples.mirroropd import paths
from examples.mirroropd.launchers.study_runner import OnlineArmSpec, StudyRunner, StudySpec

P0_ARM_KEYS: tuple[str, ...] = ("weak_rkl", "strong_rkl", "weak_fkl", "weak_term_rkl")


def b3_weak_hf() -> Path:
    return paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-base-4x-lr1e6", 160) / "hf"


def b3_strong_hf() -> Path:
    return paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", 160) / "hf"


STUDY = StudySpec(
    name="p0-base",
    description="P0 Early-OPD 4-arm Base causal replay (weak/strong RKL, weak FKL, weak term-RKL)",
    student_model_alias="Qwen3-1.7B-Base",
    teacher_model_alias="Qwen3-4B-Instruct-2507",
    analysis_subdir="p0_base",
    profile="tii_aligned",
    global_batch_size=256,
    max_prompt_tokens=4096,
    max_response_tokens=16384,
    enable_thinking=False,
    default_lr=1.0e-6,
    online_arms={
        "weak_rkl": OnlineArmSpec(
            key="weak_rkl",
            exp_name="p0-base-weak-rkl-u48",
            short_tag="p0wrkl",
            objective_kind="rkl",
            init_model_path=b3_weak_hf,
            total_updates=48,
            save_steps=(16, 32, 48),
            ppo_epochs=16,
            description="Exact 48u replay of B3 weak init RKL saving full u16/u32/u48 checkpoints",
        ),
        "strong_rkl": OnlineArmSpec(
            key="strong_rkl",
            exp_name="p0-base-strong-rkl-u48",
            short_tag="p0srkl",
            objective_kind="rkl",
            init_model_path=b3_strong_hf,
            total_updates=48,
            save_steps=(16, 32, 48),
            ppo_epochs=16,
            description="Exact 48u replay of B3 strong init RKL saving full u16/u32/u48 checkpoints",
        ),
        "weak_fkl": OnlineArmSpec(
            key="weak_fkl",
            exp_name="p0-base-weak-fkl-u48",
            short_tag="p0wfkl",
            objective_kind="fkl",
            init_model_path=b3_weak_hf,
            total_updates=48,
            save_steps=(16, 32, 48),
            ppo_epochs=16,
            description="Causal flip: B3 weak init trained with native online full_forward_kl",
        ),
        "weak_term_rkl": OnlineArmSpec(
            key="weak_term_rkl",
            exp_name="p0-base-weak-term-rkl-u48",
            short_tag="p0wtrm",
            objective_kind="term_rkl",
            init_model_path=b3_weak_hf,
            total_updates=48,
            save_steps=(16, 32, 48),
            ppo_epochs=16,
            description=(
                "Causal isolation: B3 weak init trained with native RKL + termination_token_ids=[151643,151645]"
            ),
        ),
    },
)

RUNNER = StudyRunner(STUDY)


def main(argv: Sequence[str] | None = None) -> int:
    return RUNNER.run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
