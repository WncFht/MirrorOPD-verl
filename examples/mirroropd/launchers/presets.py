# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable experiment preset catalog and model/budget data tables."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelPair:
    student: str = "DeepSeek-R1-Distill-Qwen-1.5B"
    teacher: str = "JustRL-DeepSeek-1.5B"
    family: str = "deepseek"
    response: int = 7168
    prompt: int = 4096
    student_sequences: int = 128
    teacher_sequences: int = 64
    stop_token: int | None = None
    student_memory_utilization: float = 0.65
    teacher_memory_utilization: float = 0.65
    enable_thinking: bool | None = False


@dataclass(frozen=True)
class Budget:
    steps: int
    reuse: int
    test: int | None
    save: int | None
    initial_validation: bool = False
    keep: int | None = None
    align_seeds: bool = False
    original_data: bool = False
    lr: str | None = None


@dataclass(frozen=True)
class Preset:
    budget: Budget
    method: str = "sampled"
    advantage: str = "current"
    policy: str = "vanilla"
    pair: ModelPair | None = None
    kappa: str | None = None
    eta: str | None = None
    environment: tuple[tuple[str, str], ...] = ()
    rollout_arm: str | None = None
    evaluation_protocol: str | None = None
    overrides: tuple[str, ...] = ()


SHORT = Budget(32, 4, None, None)
LONG = Budget(200, 16, 50, 100)
MODEL = Budget(250, 1, 20, 100, initial_validation=True, keep=4, align_seeds=True, lr="1e-6")
DEFAULT_PAIR = ModelPair()
QWEN_BASE = ModelPair(
    student="Qwen3-1.7B-Base",
    teacher="Qwen3-8B",
    family="qwen3",
    prompt=1024,
    student_sequences=64,
    student_memory_utilization=0.8,
    teacher_sequences=64,
    stop_token=151645,
)
QWEN_CHAT = ModelPair(
    student="Qwen3-1.7B",
    teacher="Qwen3-4B-Instruct-2507",
    family="qwen3",
    response=4096,
    student_sequences=64,
    teacher_sequences=64,
)
# sampled / full / sampled-reuse16 / full-reuse16; one row owns each model protocol.
MODEL_MATRIX = (
    (15, 13, 33, 17, DEFAULT_PAIR),
    (23, 24, 34, 35, replace(DEFAULT_PAIR, response=15360)),
    (25, 26, 36, 37, replace(DEFAULT_PAIR, teacher="DeepSeek-R1-Distill-Qwen-7B", teacher_sequences=32)),
    (27, 28, 38, 39, QWEN_BASE),
    (29, 30, 40, 41, replace(QWEN_BASE, teacher="Qwen3-4B")),
    (31, 32, 42, 43, QWEN_CHAT),
)
ALIASES = {"E21": "E15", "E22": "E13"}
RETIRED_PRESETS = {"E69", "E70"}

MIRROR_COMPARISON_ENV = (
    ("VAL_N", "16"),
    ("FULL_KL_BACKEND", "precompute_fused"),
    ("FULL_KL_TOKEN_CHUNK", "128"),
    ("FULL_KL_ASYNC_WRITE", "True"),
    ("FULL_KL_PREFETCH", "True"),
    ("MIRROR_DIAGNOSTICS", "True"),
)
MIRROR_COMPARISON_METHODS = (
    (44, "full_kl", None, None),
    (45, "mdpo", "0", "0.3"),
    (46, "bpo", "0", "0.3"),
    (47, "mdpo", "0.5", "0.3"),
)

QWEN_MOE_LONG_METHODS = (
    (55, "mdpo", "0", "0.1"),
    (56, "mdpo", "0.5", "0.1"),
    (57, "mdpo", "1", "0.1"),
    (58, "full_kl", None, None),
)
QWEN_MOE_LONG_ENV = (
    ("STUDENT_GPUS", "8"),
    ("TEACHER_GPUS", "0"),
    ("DISTILLATION_EXECUTION_MODE", "shared_sync"),
    ("VAL_N", "16"),
    ("FULL_KL_BACKEND", "precompute"),
    ("FULL_KL_TOKEN_CHUNK", "512"),
    ("FULL_KL_ASYNC_WRITE", "True"),
    ("FULL_KL_PREFETCH", "True"),
    ("FULL_KL_TERMINATION_TOKEN_IDS", "[151643,151645]"),
    ("MIRROR_DIAGNOSTICS", "True"),
)

PRECISION_COMPARISONS = (
    (50, 51, "fp16", "FP16 + GradScaler"),
    (52, 53, "bf16_fp32", "BF16 GEMM / FP32 intermediates"),
)

SAMPLED_SIGNALS = (
    ("rollout", "token_ppo"),
    ("rollout", "token_is"),
    ("current", "token_ppo"),
    ("current", "token_is"),
    ("current", "reinforce"),
    ("rollout", "reinforce"),
)


def preset_catalog() -> dict[str, Preset]:
    presets: dict[str, Preset] = {}
    for i, (source, policy) in enumerate(SAMPLED_SIGNALS, 1):
        for offset, budget in ((0, SHORT), (6, LONG)):
            presets[f"E{i + offset}"] = Preset(budget, advantage=source, policy=policy)
    for sampled, full, sampled16, full16, pair in MODEL_MATRIX:
        for number, method, reuse in (
            (sampled, "sampled", 1),
            (full, "full_kl", 1),
            (sampled16, "sampled", 16),
            (full16, "full_kl", 16),
        ):
            presets[f"E{number}"] = Preset(replace(MODEL, reuse=reuse), method=method, pair=pair)
    for name in ("E41", "E43"):
        presets[name] = replace(
            presets[name],
            budget=replace(MODEL, reuse=16, steps=100, test=10, save=50, initial_validation=name == "E43"),
            pair=replace(presets[name].pair, response=7168, student_sequences=64, student_memory_utilization=0.8),
        )
    presets["E14"] = replace(presets["E13"], budget=replace(MODEL, lr="5e-7"))
    presets["E16"] = replace(presets["E13"], budget=replace(MODEL, reuse=4))
    for number, reuse, steps, test, save in ((18, 64, 64, 8, 16), (19, 32, 128, 16, 32), (20, 16, 256, 32, 64)):
        presets[f"E{number}"] = Preset(
            Budget(steps, reuse, test, save, keep=4, align_seeds=True, original_data=True, lr="1e-6"),
            method="full_kl",
        )
    for number, method, kappa, eta in MIRROR_COMPARISON_METHODS:
        presets[f"E{number}"] = Preset(
            replace(presets["E20"].budget, save=128),
            method=method,
            pair=DEFAULT_PAIR,
            kappa=kappa,
            eta=eta,
            environment=MIRROR_COMPARISON_ENV,
        )
    presets["E48"] = replace(
        presets["E20"],
        budget=replace(presets["E20"].budget, initial_validation=True),
        pair=replace(DEFAULT_PAIR, teacher="Polaris-7B-Preview", teacher_sequences=32),
    )
    presets["E49"] = replace(
        presets["E48"],
        method="full_forward_kl",
        environment=(("FULL_KL_BACKEND", "precompute_fused"), ("FULL_KL_FORWARD_TEACHER_SUPPORT", "student")),
    )
    for opd, mdpo, precision, _ in PRECISION_COMPARISONS:
        for number, base in ((opd, "E44"), (mdpo, "E45")):
            presets[f"E{number}"] = replace(
                presets[base], environment=(*presets[base].environment, ("TRAIN_PRECISION", precision))
            )
    presets["E54"] = replace(presets["E41"], pair=replace(presets["E41"].pair, teacher="Qwen3-30B-A3B-Instruct-2507"))
    for number, method, kappa, eta in QWEN_MOE_LONG_METHODS:
        presets[f"E{number}"] = Preset(
            replace(presets["E54"].budget, save=-1, keep=None),
            method=method,
            pair=replace(presets["E54"].pair, response=16384, enable_thinking=None),
            kappa=kappa,
            eta=eta,
            environment=QWEN_MOE_LONG_ENV,
        )
    for number, reference in enumerate(("E55", "E56", "E57", "E58"), start=59):
        environment = dict(presets[reference].environment)
        environment.update(FULL_KL_BACKEND="precompute_fused", TRAIN_PRECISION="bf16")
        presets[f"E{number}"] = replace(presets[reference], environment=tuple(environment.items()))
    for number, arm in ((63, "S"), (64, "S0"), (65, "T"), (66, "LM"), (67, "PM"), (68, "TM")):
        presets[f"E{number}"] = Preset(
            Budget(40, 16, -1, -1, initial_validation=True, align_seeds=True, original_data=True, lr="1e-6"),
            method="full_kl",
            pair=replace(QWEN_CHAT, response=7168, student_sequences=8),
            rollout_arm=arm,
        )
    for number, teacher in ((71, "MiMo-7B-RL"), (72, "MiMo-7B-RL-Zero"), (73, "MiMo-7B-SFT")):
        presets[f"E{number}"] = Preset(
            Budget(50, 32, -1, -1, initial_validation=True, align_seeds=True, original_data=True, lr="1e-6"),
            method="full_kl",
            pair=ModelPair(
                student="MiMo-7B-Base",
                teacher=teacher,
                family="qwen25",
                prompt=2048,
                response=7168,
                student_sequences=16,
                teacher_sequences=16,
            ),
            environment=(
                ("STUDENT_GPUS", "4"),
                ("TEACHER_GPUS", "0"),
                ("DISTILLATION_EXECUTION_MODE", "shared_sync"),
                ("TRAIN_BATCH_SIZE", "128"),
                ("MAX_VAL_RESPONSE_LENGTH", "24576"),
                ("FULL_KL_BACKEND", "precompute_fused"),
                ("FULL_KL_TOKEN_CHUNK", "256"),
                ("FULL_KL_TERMINATION_TOKEN_IDS", "[]"),
                ("MIRROR_DIAGNOSTICS", "False"),
            ),
            evaluation_protocol="mimo",
        )
    for number, student, teacher, chain, family in (
        (74, "Olmo3-Base-BayesProtocol", "Olmo3-C3PO-BayesProtocol", "bayesrl", "default"),
        (75, "Olmo3-Base-BayesProtocol", "Olmo3-SFT-BayesProtocol", "bayesrl", "default"),
        (76, "Qwen2.5-14B-R1Protocol", "Light-R1-14B-R1Protocol", "light_r1", "deepseek"),
        (77, "Qwen2.5-14B-R1Protocol", "R1-Distill-14B-R1Protocol", "light_r1", "deepseek"),
    ):
        presets[f"E{number}"] = replace(
            presets["E71"],
            pair=ModelPair(
                student=student,
                teacher=teacher,
                family=family,
                prompt=2048,
                response=7168,
                student_sequences=4 if chain == "light_r1" else 8,
                teacher_sequences=4 if chain == "light_r1" else 8,
            ),
            evaluation_protocol=chain,
        )
    for number, steps, reuse in ((71, 25, 32), (72, 20, 16), (73, 20, 16)):
        preset = presets[f"E{number}"]
        presets[f"E{number}"] = replace(preset, budget=replace(preset.budget, steps=steps, reuse=reuse))
    presets["E91"] = replace(
        presets["E72"],
        pair=replace(presets["E72"].pair, student="MiMo-7B-SFT"),
    )
    for number, arm in ((78, "S"), (79, "S0"), (80, "T")):
        presets[f"E{number}"] = Preset(
            Budget(100, 16, -1, -1, initial_validation=True, align_seeds=True, original_data=True, lr="1e-6"),
            method="full_kl",
            pair=replace(QWEN_CHAT, response=7168, student_sequences=16),
            rollout_arm=arm,
            environment=(("TRAIN_BATCH_SIZE", "128"), ("QWEN_PREFIX_PROTOCOL", "source_b128_v1")),
        )
    for number, steps in ((81, 25), (82, 100)):
        environment = dict(presets["E61"].environment)
        environment.update(
            STUDENT_GPUS="4",
            TRAIN_BATCH_SIZE="256",
            ROLLOUT_TP="1",
            VAL_BATCH_SIZE="null",
            TOTAL_EPOCHS="2" if number == 82 else "1",
        )
        presets[f"E{number}"] = replace(
            presets["E61"],
            budget=replace(presets["E61"].budget, steps=steps, test=5, initial_validation=False),
            pair=replace(presets["E61"].pair, student_sequences=64),
            environment=tuple(environment.items()),
        )
    for number, future, aggregation in ((83, "none", "seq-mean-token-mean"), (84, "mean", "token-mean")):
        environment = dict(presets["E82"].environment)
        if number == 84:
            environment["STUDENT_GPUS"] = "8"
            environment["VAL_N_PROFILE"] = "math4_rest16"
        presets[f"E{number}"] = replace(
            presets["E82"],
            budget=replace(presets["E82"].budget, test=20 if number == 84 else 5, save=25, keep=1),
            environment=tuple(environment.items()),
            overrides=(
                f"distillation.distillation_loss.full_vocab.future.mode={future}",
                "distillation.distillation_loss.full_vocab.future.gamma=1.0",
                f"actor_rollout_ref.actor.loss_agg_mode={aggregation}",
                "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]",
                "actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]",
                "+actor_rollout_ref.actor.checkpoint.preserve_hf_master_weights=True",
                "trainer.checkpoint_callback_class=examples.mirroropd.launchers.checkpoint.LatestTrainingState",
            ),
        )
    eight_gpu_ablation = (
        (85, "none", "token-sum", "aggregation: token-sum"),
        (86, "none", "seq-mean-token-sum", "aggregation: seq-mean-token-sum"),
        (87, "none", "seq-mean-token-sum-norm", "aggregation: seq-mean-token-sum-norm"),
        (88, "sum", "token-mean", "future: sum"),
        (89, "discounted_sum", "token-mean", "future: discounted-sum, gamma=.99"),
        (90, "discounted_mean", "token-mean", "future: discounted-mean, gamma=.99"),
    )
    for number, future, aggregation, _label in eight_gpu_ablation:
        environment = dict(presets["E82"].environment)
        environment["STUDENT_GPUS"] = "8"
        if number >= 87:
            environment["VAL_N_PROFILE"] = "math4_rest16"
        presets[f"E{number}"] = replace(
            presets["E82"],
            budget=replace(presets["E82"].budget, test=20, save=-1, keep=None),
            environment=tuple(environment.items()),
            overrides=(
                f"distillation.distillation_loss.full_vocab.future.mode={future}",
                "distillation.distillation_loss.full_vocab.future.gamma=0.99"
                if future.startswith("discounted_")
                else "distillation.distillation_loss.full_vocab.future.gamma=1.0",
                f"actor_rollout_ref.actor.loss_agg_mode={aggregation}",
            ),
        )
    for number, reference in ((92, "E89"), (93, "E90")):
        preset = presets[reference]
        presets[f"E{number}"] = replace(
            preset,
            overrides=tuple(
                "distillation.distillation_loss.full_vocab.future.gamma=0.95"
                if value.startswith("distillation.distillation_loss.full_vocab.future.gamma=")
                else value
                for value in preset.overrides
            ),
        )
    from examples.mirroropd.launchers.absorption import MUON_LR_PRESETS, OPTIMIZER_PROBES, PAIRS, SGD_LR_PRESETS

    for number, student, teacher, family, sequences, thinking in PAIRS:
        presets[f"E{number}"] = Preset(
            Budget(
                40,
                16,
                -1,
                -1,
                initial_validation=True,
                align_seeds=True,
                original_data=True,
                lr=str(
                    (SGD_LR_PRESETS | MUON_LR_PRESETS | {n: v[2] for n, v in OPTIMIZER_PROBES.items()}).get(
                        number, "1e-6"
                    )
                ),
            ),
            method="full_kl",
            pair=ModelPair(
                student=student,
                teacher=teacher,
                family=family,
                student_sequences=sequences,
                teacher_sequences=32,
                enable_thinking=thinking,
            ),
            evaluation_protocol="absorption",
            environment=(("STUDENT_GPUS", "4"), ("ABSORPTION_EXPERIMENT", f"E{number}")),
        )
    return presets


PRESETS = preset_catalog()
