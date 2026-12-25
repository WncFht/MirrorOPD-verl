# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative specification for the Qwen3-1.7B <- Qwen3-30B-A3B-Thinking-2507 (S=1) study.

Compares Vanilla Online OPD (M0), Semi-OPD / Full-Offline RKL (M1), Offline-Warmup -> Online OPD
(M2), Online -> Offline reverse switch (M3), same-source restart controls (M0-R/M1-R), and
priority-ordered single-factor ablations (Rollout Source, LR, Loss).
Pure-stdlib top-level (passes ``python3 -S``).
"""

from __future__ import annotations

from collections.abc import Sequence

from examples.mirroropd.launchers.study_runner import (
    OfflineArmSpec,
    OnlineArmSpec,
    PoolSpec,
    StudyRunner,
    StudySpec,
)

TOTAL_STEPS = 220
SWITCH_STEP = 110
SAVE_EVERY = 22
FULL_SAVE_STEPS: tuple[int, ...] = tuple(range(SAVE_EVERY, TOTAL_STEPS + 1, SAVE_EVERY))
CONT_SAVE_STEPS: tuple[int, ...] = tuple(range(SAVE_EVERY, SWITCH_STEP + 1, SAVE_EVERY))
SWITCH_OFFLINE_SAVE_STEPS: tuple[int, ...] = tuple(range(SWITCH_STEP + SAVE_EVERY, TOTAL_STEPS + 1, SAVE_EVERY))
RESTART_CONTROL_STEPS = 32
RESTART_OFFLINE_SAVE_STEPS: tuple[int, ...] = (SWITCH_STEP + 11, SWITCH_STEP + 22, SWITCH_STEP + RESTART_CONTROL_STEPS)
RESTART_ONLINE_SAVE_STEPS: tuple[int, ...] = (11, 22, RESTART_CONTROL_STEPS)
TEACHER_THINK_SUFFIX_IDS: tuple[int, ...] = (151667, 198)  # <think>\n prefilled by Qwen3-30B-A3B-Thinking-2507

STUDY = StudySpec(
    name="t30b",
    description="Qwen3-1.7B <- Qwen3-30B-A3B-Thinking-2507 (Thinking, S=1) Offline/Online OPD study",
    student_model_alias="Qwen3-1.7B",
    teacher_model_alias="Qwen3-30B-A3B-Thinking-2507",
    analysis_subdir="thinking_30b",
    profile="native_fast",
    global_batch_size=128,
    max_prompt_tokens=2048,
    max_response_tokens=16384,
    enable_thinking=True,
    default_lr=1.0e-6,
    default_switch_step=SWITCH_STEP,
    swanlab_project="MirrorOPD",
    u0_eval_exp_name="t30b-qwen3-1p7b-u0",
    math_suite="math5_thinking_32k",
    math_curve_suite="math5_thinking_32k_curve",
    ood_suite="ood3_thinking_32k",
    eval_panel_size=64,
    eval_max_new_tokens=8192,
    shared_teacher_forward_prefetch=True,
    online_extra_env=(
        ("MIRROROPD_HIDDEN_CACHE_MAX_BYTES", "4294967296"),
        ("VLLM_USE_V2_MODEL_RUNNER", "1"),
    ),
    bootstrap_via_runtime=True,
    bootstrap_teacher_tp=2,
    offline_shard_teacher=True,
    offline_max_token_len_per_gpu=98304,
    pools={
        "s0": PoolSpec(
            source="s0",
            model_alias="Qwen3-1.7B",
            output_subdir="pool_s0_qwen3_1p7b_think_2x",
            samples_per_prompt=2,
            max_prompt_tokens=2048,
            max_response_tokens=16384,
            enable_thinking=True,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.95,
            compilation_mode=3,
        ),
        "t": PoolSpec(
            source="t",
            model_alias="Qwen3-30B-A3B-Thinking-2507",
            output_subdir="pool_t_qwen3_30b_a3b_think_2x",
            samples_per_prompt=2,
            max_prompt_tokens=2048,
            max_response_tokens=16384,
            enable_thinking=True,
            generation_prompt_suffix_ids=TEACHER_THINK_SUFFIX_IDS,
            tensor_parallel_size=2,
            gpu_memory_utilization=0.94,
            compilation_mode=0,
        ),
    },
    offline_arms={
        "m1_s0_rkl_1e6": OfflineArmSpec(
            "m1_s0_rkl_1e6",
            "t30b-m1-s0-rkl-1e6",
            "s0",
            "rkl",
            1e-6,
            90,
            "Core M1: Full-Vocab Semi-OPD (S0 + RKL + 1e-6, u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "m1_s0_sampled_rkl_1e6": OfflineArmSpec(
            "m1_s0_sampled_rkl_1e6",
            "t30b-m1-s0-sampled-rkl-1e6",
            "s0",
            "sampled_rkl",
            1e-6,
            88,
            "Core M1-Sampled: Sampled-Token Semi-OPD (S0 + sampled_rkl + 1e-6, u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "m3_opd_u110_to_s0_rkl_1e6": OfflineArmSpec(
            "m3_opd_u110_to_s0_rkl_1e6",
            "t30b-m3-opd-u110-to-s0-rkl-1e6",
            "s0",
            "rkl",
            1e-6,
            83,
            "Core M3: M0(Online RKL)@u110 -> Frozen S0 Full-RKL (1e-6, batches 111..220)",
            parent_online_key="m0_vanilla_opd",
            start_batch_idx=SWITCH_STEP,
            max_steps=TOTAL_STEPS,
            save_steps=SWITCH_OFFLINE_SAVE_STEPS,
            ood_steps=(TOTAL_STEPS,),
        ),
        "m1r_s0_rkl_1e6_u110_restart": OfflineArmSpec(
            "m1r_s0_rkl_1e6_u110_restart",
            "t30b-m1r-s0-rkl-1e6-u110-restart",
            "s0",
            "rkl",
            1e-6,
            81,
            "Control M1-R: M1(S0+RKL)@u110 HF -> same Frozen S0 pool (+32u fresh AdamW)",
            parent_offline_key="m1_s0_rkl_1e6",
            start_batch_idx=SWITCH_STEP,
            max_steps=SWITCH_STEP + RESTART_CONTROL_STEPS,
            save_steps=RESTART_OFFLINE_SAVE_STEPS,
            ood_steps=(),
            default_include_eval=False,
        ),
        "a1_t_rkl_1e6": OfflineArmSpec(
            "a1_t_rkl_1e6",
            "t30b-a1-t-rkl-1e6",
            "t",
            "rkl",
            1e-6,
            70,
            "Ablation 1 (Rollout): Teacher + RKL + 1e-6 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a2_s0_rkl_1e5": OfflineArmSpec(
            "a2_s0_rkl_1e5",
            "t30b-a2-s0-rkl-1e5",
            "s0",
            "rkl",
            1e-5,
            50,
            "Ablation 2 (LR): S0 + RKL + 1e-5 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a2_t_rkl_1e5": OfflineArmSpec(
            "a2_t_rkl_1e5",
            "t30b-a2-t-rkl-1e5",
            "t",
            "rkl",
            1e-5,
            45,
            "Ablation 2 (LR): Teacher + RKL + 1e-5 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a3_s0_fkl_1e6": OfflineArmSpec(
            "a3_s0_fkl_1e6",
            "t30b-a3-s0-fkl-1e6",
            "s0",
            "fkl",
            1e-6,
            30,
            "Ablation 3 (Loss): S0 + FKL + 1e-6 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a3_t_fkl_1e6": OfflineArmSpec(
            "a3_t_fkl_1e6",
            "t30b-a3-t-fkl-1e6",
            "t",
            "fkl",
            1e-6,
            25,
            "Ablation 3 (Loss): Teacher + FKL + 1e-6 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a3_s0_fkl_1e5": OfflineArmSpec(
            "a3_s0_fkl_1e5",
            "t30b-a3-s0-fkl-1e5",
            "s0",
            "fkl",
            1e-5,
            20,
            "Ablation 3 (Loss @ 1e-5): S0 + FKL + 1e-5 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
        "a3_t_fkl_1e5": OfflineArmSpec(
            "a3_t_fkl_1e5",
            "t30b-a3-t-fkl-1e5",
            "t",
            "fkl",
            1e-5,
            15,
            "Ablation 3 (Loss @ 1e-5): Teacher + FKL + 1e-5 (u0..u220)",
            save_steps=FULL_SAVE_STEPS,
            ood_steps=(SWITCH_STEP, TOTAL_STEPS),
        ),
    },
    online_arms={
        "m0_vanilla_opd": OnlineArmSpec(
            "m0_vanilla_opd",
            "t30b-m0-vanilla-opd-rkl-1e6",
            "t30m0",
            "Core M0: Vanilla Online Full-RKL OPD (S=1, B=128, 1e-6, u0..u220)",
            total_updates=TOTAL_STEPS,
            save_steps=FULL_SAVE_STEPS,
            data_seed=42,
            priority=95,
        ),
        "m2_s0_rkl_1e6_to_opd": OnlineArmSpec(
            "m2_s0_rkl_1e6_to_opd",
            "t30b-m2-s0-rkl-1e6-u110-to-opd",
            "t30m2",
            "Core M2: M1(S0+RKL+1e-6)@u110 -> Online Full-RKL OPD (1e-6, +110u)",
            parent_offline_key="m1_s0_rkl_1e6",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=85,
        ),
        "m0r_opd_u110_restart": OnlineArmSpec(
            "m0r_opd_u110_restart",
            "t30b-m0r-opd-rkl-1e6-u110-restart",
            "t30m0r",
            "Control M0-R: M0(Online RKL)@u110 HF -> Online Full-RKL OPD (+32u fresh AdamW)",
            parent_online_key="m0_vanilla_opd",
            total_updates=RESTART_CONTROL_STEPS,
            save_steps=RESTART_ONLINE_SAVE_STEPS,
            data_seed=43,
            priority=81,
            default_include_eval=False,
        ),
        "a1_t_rkl_1e6_to_opd": OnlineArmSpec(
            "a1_t_rkl_1e6_to_opd",
            "t30b-a1-t-rkl-1e6-u110-to-opd",
            "t30a1",
            "Ablation 1 (Rollout): A1(T+RKL+1e-6)@u110 -> Online Full-RKL OPD (+110u)",
            parent_offline_key="a1_t_rkl_1e6",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=65,
        ),
        "a2_s0_rkl_1e5_to_opd": OnlineArmSpec(
            "a2_s0_rkl_1e5_to_opd",
            "t30b-a2-s0-rkl-1e5-u110-to-opd",
            "t30a2s",
            "Ablation 2 (LR): A2(S0+RKL+1e-5)@u110 -> Online Full-RKL OPD (1e-6, +110u)",
            parent_offline_key="a2_s0_rkl_1e5",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=48,
        ),
        "a2_t_rkl_1e5_to_opd": OnlineArmSpec(
            "a2_t_rkl_1e5_to_opd",
            "t30b-a2-t-rkl-1e5-u110-to-opd",
            "t30a2t",
            "Ablation 2 (LR): A2(T+RKL+1e-5)@u110 -> Online Full-RKL OPD (1e-6, +110u)",
            parent_offline_key="a2_t_rkl_1e5",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=43,
        ),
        "a3_s0_fkl_1e6_to_opd": OnlineArmSpec(
            "a3_s0_fkl_1e6_to_opd",
            "t30b-a3-s0-fkl-1e6-u110-to-opd",
            "t30a3s",
            "Ablation 3 (Loss): A3(S0+FKL+1e-6)@u110 -> Online Full-RKL OPD (+110u)",
            parent_offline_key="a3_s0_fkl_1e6",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=28,
        ),
        "a3_t_fkl_1e6_to_opd": OnlineArmSpec(
            "a3_t_fkl_1e6_to_opd",
            "t30b-a3-t-fkl-1e6-u110-to-opd",
            "t30a3t",
            "Ablation 3 (Loss): A3(T+FKL+1e-6)@u110 -> Online Full-RKL OPD (+110u)",
            parent_offline_key="a3_t_fkl_1e6",
            total_updates=SWITCH_STEP,
            save_steps=CONT_SAVE_STEPS,
            data_seed=43,
            priority=23,
        ),
    },
)

RUNNER = StudyRunner(STUDY)
OFFLINE_ARMS = STUDY.offline_arms
ONLINE_ARMS = STUDY.online_arms


def main(argv: Sequence[str] | None = None) -> int:
    return RUNNER.run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
