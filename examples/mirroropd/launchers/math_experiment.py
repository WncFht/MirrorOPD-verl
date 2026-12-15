# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Standard-library experiment planner. No model imports, shell evaluation or training.

The public shell entry delegates here. Model/budget presets are data; planning
merges preset < environment < method options < forwarded Hydra overrides.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Direct script execution must establish the repository package before local imports.
_script = Path(__file__).resolve()
for _root in _script.parents:
    if (_root / "verl").is_dir() and (_root / "examples").is_dir():
        sys.path.insert(0, str(_root))
        break

from examples.mirroropd import paths  # noqa: E402
from examples.mirroropd.launchers.config_builder import (  # noqa: E402
    LaunchPlan,
    budget_overrides,
    build_plan,
    defaults,
    method_options,
    model_defaults,
    positive_steps,
    resolve_selector,
    seed_overrides,
)
from examples.mirroropd.launchers.presets import (  # noqa: E402
    ALIASES,
    DEFAULT_PAIR,
    LONG,
    MIRROR_COMPARISON_ENV,
    MIRROR_COMPARISON_METHODS,
    MODEL,
    MODEL_MATRIX,
    PRECISION_COMPARISONS,
    PRESETS,
    QWEN_BASE,
    QWEN_CHAT,
    QWEN_MOE_LONG_ENV,
    QWEN_MOE_LONG_METHODS,
    RETIRED_PRESETS,
    SAMPLED_SIGNALS,
    SHORT,
    Budget,
    ModelPair,
    Preset,
    preset_catalog,
)

__all__ = [
    "ALIASES",
    "Budget",
    "DEFAULT_PAIR",
    "LONG",
    "LaunchPlan",
    "MIRROR_COMPARISON_ENV",
    "MIRROR_COMPARISON_METHODS",
    "MODEL",
    "MODEL_MATRIX",
    "ModelPair",
    "PRECISION_COMPARISONS",
    "PRESETS",
    "Preset",
    "QWEN_BASE",
    "QWEN_CHAT",
    "QWEN_MOE_LONG_ENV",
    "QWEN_MOE_LONG_METHODS",
    "RETIRED_PRESETS",
    "SAMPLED_SIGNALS",
    "SHORT",
    "budget_overrides",
    "build_plan",
    "defaults",
    "list_presets",
    "main",
    "method_options",
    "model_defaults",
    "optimizer_overview",
    "parser",
    "positive_steps",
    "preset_catalog",
    "preset_overview",
    "resolve_selector",
    "seed_overrides",
]

ROOT = paths.REPO_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="run_math_opd_ablation_fsdp2.sh",
        description="One math experiment entry: model/budget preset + independent method.",
        epilog=", ".join(f"{alias}={name}" for alias, name in ALIASES.items())
        + ". Model presets accept -valid-student/-valid-teacher.\n"
        "Precedence: preset < environment < method options < final Hydra overrides.\n"
        "custom uses shared defaults without an E budget; DRY_RUN=1 prints the final command.\n"
        "Use --list-presets for the catalog; see examples/mirroropd/docs/settings/训练设置.md for protocols.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    result.add_argument("preset", nargs="?", help=f"E1–E{max(int(k[1:]) for k in PRESETS)} or custom")
    result.add_argument("--list-presets", action="store_true", help="list every preset without launching")
    result.add_argument(
        "--optimizer-matrix", action="store_true", help="Show pair/optimizer/LR/E-ID matrix without launching"
    )
    result.add_argument("--overview", action="store_true", help="show grouped comparison tables without launching")
    result.add_argument(
        "--precision",
        choices=("bf16", "fp16", "fp32", "bf16_fp32"),
        help="actor/anchor execution profile; teacher and rollout keep their own precision",
    )
    result.add_argument(
        "--method",
        choices=("sampled", "full_kl", "full", "full_forward_kl", "full_sym_kl", "full_deadzone_smooth", "mdpo", "bpo"),
    )
    result.add_argument("--estimator", choices=("sampled", "full_vocab"))
    result.add_argument("--kappa", help="MDPO/BPO target shape (preset default, otherwise 0.5)")
    result.add_argument("--eta", help="MDPO/BPO strength (preset default, otherwise 0.3); full_kl fixes eta=1")
    result.add_argument("--advantage", choices=("current", "rollout"), help="legacy sampled only")
    result.add_argument(
        "--policy-loss", choices=("vanilla", "token_is", "token_ppo", "reinforce"), help="legacy sampled only"
    )
    return result


def _aligned_table(headers, rows):
    table = [tuple(map(str, headers)), *(tuple(map(str, row)) for row in rows)]
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    return "\n".join(
        "  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip() for row in table
    )


def _short_model(name):
    return (
        name.replace("DeepSeek-R1-Distill-Qwen-", "R1-").replace("JustRL-DeepSeek-", "JustRL-").replace("Qwen3-", "Q3-")
    )


def _preset_ranges(numbers):
    groups = []
    for number in sorted(numbers):
        if groups and number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    return ",".join(f"E{g[0]}" if len(g) == 1 else f"E{g[0]}-E{g[-1]}" for g in groups)


def optimizer_overview() -> str:
    """Display pair × optimizer × LR cells from the executable catalog."""
    from examples.mirroropd.launchers.absorption import PAIRS, optimizer_matrix

    rows = optimizer_matrix()
    pairs = {row[0]: row for row in PAIRS}
    lrs = sorted({row["lr"] for row in rows})
    lines = [
        "优化器 LR 矩阵（预设配置，运行进度见 dashboard）",
        "E152–E173 为 E130–E151 的新 attempt，协议相同；旧编号保留，不能用旧编号推断正在运行。",
        "每格为 E 编号；括号内为旧 attempt。Muon 使用 match_rms_adamw，辅助 AdamW LR=1e-6。",
        "全部 WD=0、batch64/reuse16、40 outer；SGD 无动量。历史 E94–E123 AdamW LR=1e-6、WD=0.01。",
    ]
    matrix = []
    for pair in sorted({row["pair"] for row in rows}):
        for optimizer in ("SGD", "Muon", "AdamW"):
            arms = [row for row in rows if row["pair"] == pair and row["optimizer"] == optimizer]
            if not arms:
                continue
            cells = []
            for lr in lrs:
                matches = [row for row in arms if row["lr"] == lr]
                if not matches:
                    cells.append("—")
                    continue
                ids = {row["number"] for row in matches}
                cells.append(
                    ",".join(
                        f"E{row['number']}" + (f"(E{row['retry_of']})" if row["retry_of"] else "")
                        for row in matches
                        if row["number"] + 22 not in ids or row["number"] >= 152
                    )
                )
            matrix.append((f"E{pair}", optimizer, *cells))
    lines.append(_aligned_table(("Pair", "Optimizer", *(f"{lr:.0e}" for lr in lrs)), matrix))
    lines.append("师生配对（Student ← Teacher）")
    lines.append(
        _aligned_table(
            ("Pair", "Student", "Teacher"),
            [(f"E{pair}", pairs[pair][1], pairs[pair][2]) for pair in sorted({row["pair"] for row in rows})],
        )
    )
    lines.append("完整展开（可直接以 E 编号启动；辅助 LR 与 WD 分列）")
    lines.append(
        _aligned_table(
            ("Preset", "Pair", "Optimizer", "LR", "Aux LR", "WD", "Retry of"),
            [
                (
                    f"E{row['number']}",
                    f"E{row['pair']}",
                    row["optimizer"],
                    f"{row['lr']:.0e}",
                    f"{row['aux_lr']:.0e}" if row["aux_lr"] else "—",
                    row["wd"],
                    f"E{row['retry_of']}" if row["retry_of"] else "—",
                )
                for row in rows
            ],
        )
    )
    return "\n".join(lines)


def preset_overview() -> str:
    from examples.mirroropd.launchers.absorption import PAIRS

    """Compact human reference, shared by --overview and the public entry comment."""
    pairs = []
    for sampled, full, sampled16, full16, pair in MODEL_MATRIX:
        names = [f"E{i}" for i in (sampled, full, sampled16, full16)]
        # A selected arm may override the family's rollout cap.
        for cap in dict.fromkeys(PRESETS[name].pair.response for name in names):
            pairs.append(
                tuple(name if PRESETS[name].pair.response == cap else "-" for name in names)
                + (_short_model(pair.student), _short_model(pair.teacher), cap)
            )
    signals = [
        (f"E{i}", f"E{i + len(SAMPLED_SIGNALS)}", PRESETS[f"E{i}"].advantage, PRESETS[f"E{i}"].policy)
        for i in range(1, len(SAMPLED_SIGNALS) + 1)
    ]
    comparison = [
        (
            name,
            p.method,
            "full_vocab",
            p.kappa if p.kappa is not None else "-",
            p.eta or "1",
            _short_model(p.pair.student),
            _short_model(p.pair.teacher),
            dict(p.environment)["VAL_N"],
            dict(p.environment)["FULL_KL_BACKEND"],
            dict(p.environment)["FULL_KL_TOKEN_CHUNK"],
        )
        for number, *_ in MIRROR_COMPARISON_METHODS
        for name in (f"E{number}",)
        for p in (PRESETS[name],)
    ]
    grouped = {}
    for name, preset in sorted(PRESETS.items(), key=lambda item: int(item[0][1:])):
        grouped.setdefault(preset.budget, []).append(int(name[1:]))
    budgets = [
        (
            _preset_ranges(ids),
            b.reuse,
            b.steps,
            b.steps * b.reuse,
            b.lr or "shared",
            f"{b.steps if b.test is None else b.test}/{b.steps if b.save is None else b.save}",
            "yes" if b.initial_validation else "no",
        )
        for b, ids in grouped.items()
    ]
    # Read frequently compared settings from the catalog so the comment stays
    # aligned when an arm changes GPU count, future mode or validation budget.
    ablations = []
    for number in (*range(81, 91), 92, 93):
        name = f"E{number}"
        preset = PRESETS[name]
        env = dict(preset.environment)
        overrides = dict(value.split("=", 1) for value in preset.overrides)
        future_prefix = "distillation.distillation_loss.full_vocab.future."
        ablations.append(
            (
                name,
                env["STUDENT_GPUS"],
                overrides.get(future_prefix + "mode", "none"),
                overrides.get(future_prefix + "gamma", "1.0"),
                overrides.get("actor_rollout_ref.actor.loss_agg_mode", "token-mean"),
                preset.budget.test,
                "4/16" if env.get("VAL_N_PROFILE") == "math4_rest16" else "16/16",
                preset.budget.save,
            )
        )
    return "\n\n".join(
        [
            "用法与配置优先级\n"
            "  bash examples/mirroropd/run_math_opd_ablation_fsdp2.sh --help\n"
            "  bash examples/mirroropd/run_math_opd_ablation_fsdp2.sh --overview\n"
            "  bash examples/mirroropd/run_math_opd_ablation_fsdp2.sh --list-presets\n"
            "  DRY_RUN=1 bash examples/mirroropd/run_math_opd_ablation_fsdp2.sh E84\n"
            "  bash examples/mirroropd/run_math_opd_ablation_fsdp2.sh E84 -- trainer.test_freq=40\n"
            "优先级：编号预设 < 环境变量 < --method/--kappa/--eta 等选项 < 最后的 Hydra 覆盖。\n"
            "DRY_RUN=1 仅打印最终命令；-- 后的参数原样传给 Hydra。custom 使用公共默认值，不加载编号预算。\n"
            "本注释与 --overview 共用 launchers/math_experiment.py 的 preset_overview()；修改源后同步生成区。\n"
            "以下均为当前预设默认值；已启动实验以其 resolved config 为准。",
            "E94–E123：30组吸收动力学；E124/E125：SGD；E126–E129：同 E102 配对 Muon LR 扫描。"
            "四卡、batch64/reuse16、40 outer。\n"
            "训练和双固定bank均cap7168，每outer只读bank RKL，不测accuracy、不重新生成current heldout。\n"
            "保存outer1/2/3/4/8/12/20/30/40，9份FP32新增快照；ABSORPTION_ROOT指定新题单与bank。\n"
            + _aligned_table(
                ("Preset", "Student", "Teacher"),
                [(f"E{number}", student, teacher) for number, student, teacher, *_ in PAIRS if number <= 123],
            ),
            optimizer_overview(),
            "一、E81–E90 / E92–E93：Qwen Base 的聚合与 future reward 对照\n"
            "学生 Qwen3-1.7B-Base ← 教师 Qwen3-30B-A3B-Instruct-2507。\n"
            "共同训练：full-vocab MDPO kappa=1/eta=0.1，LR=1e-6；shared_sync。\n"
            "每 outer 抽取 256 题，rollout n=1，生成 256 条新回答；mini-batch=256，同批 reuse=16。\n"
            "E81 为 25 outer/400 次更新；E82–E90、E92/E93 为 100 outer/1600 次更新。\n"
            "执行：precompute_fused/chunk512、bf16；TP1，每引擎并发 64、显存利用率 0.8。\n"
            "长度：训练 prompt/response=1024/16384，验证 response cap=31744。\n"
            + _aligned_table(
                ("Preset", "GPUs", "Future", "Gamma", "Aggregation", "Valid every", "Val n M/rest", "Save every"),
                ablations,
            )
            + "\n表中 Valid/Save 均以 outer 为单位；Save=-1 表示不保存 checkpoint。\n"
            "验证：MATH-500、AMC23、AIME24/25/26；M/rest 表示 MATH-500/其余四集的每题回答数。\n"
            "16/16 每次 10080 条回答，4/16 每次 4080 条；各组均无初始验证。\n"
            "每 20 outer 验证对应 20/40/60/80/100，共 5 次；每 5 outer 的组也包含终点验证。\n"
            "训练与验证均默认开启 repetition stop：16–128 token 模式重复至少 8 次时提前停止。\n"
            "E83/E84 每 25 outer 保存完整训练状态，仅保留最新一份，另保留最终 HF 模型。\n"
            "E81/E82、E85–E90、E92/E93 不保存 checkpoint、最终模型或 optimizer。\n"
            "E85–E90、E92/E93 resume_mode=disable。\n"
            "本组未配置固定 bank RKL；训练 teacher RKL 读取当前训练前缀。\n"
            "实验解释见 docs/experiments/learning-signal/weighted-targets.md。",
            "二、E1–E53：算法、模型、长度与精度对照",
            "模型/长度对照：Sampled=legacy current+vanilla；Full=Full-KL（MDPO eta=1）。\n"
            + _aligned_table(("Sampled", "Full", "Sampled-r16", "Full-r16", "Student", "Teacher", "Train cap"), pairs),
            "模型缩写：R1=DeepSeek-R1-Distill-Qwen；Q3=Qwen3；JustRL=JustRL-DeepSeek。\n"
            + (
                f"E14 与 E13 同模型，LR={PRESETS['E14'].budget.lr}；"
                f"E16 与 E13 同模型，reuse={PRESETS['E16'].budget.reuse}。"
            ),
            "Sampled 算法对照：Short/Long 的预算见下表。\n"
            + _aligned_table(("Short", "Long", "Advantage", "Policy loss"), signals),
            "Mirror 正式对照：直接调用编号即可；prompt/response=4096/7168，验证 cap=31744。\n"
            + _aligned_table(
                ("Preset", "Method", "Estimator", "Kappa", "Eta", "Student", "Teacher", "Val n", "Backend", "Chunk"),
                comparison,
            )
            + "\nE44–E47：batch=64，seed=42，IO async/prefetch 开启；MDPO/BPO 开启诊断，Full-KL 沿用 endpoint 指标。",
            "E48：R1-1.5B student / Polaris-7B-Preview teacher；沿用 E20 Full-KL、reuse16 与预算，开启初始验证。\n"
            "Teacher FSDP token budget 沿用公共默认 32768；支持 E48-valid-student / E48-valid-teacher。\n"
            "E49：沿用 E48 模型、预算和验证；改为 full-vocab Forward KL，precompute_fused，"
            "teacher 支持显式条件化到 student 输出行。",
            "精度对照：复用 E44/E45 的模型、256 outer / reuse16 / save128，教师与 rollout 保持原配置。\n"
            + _aligned_table(
                ("Full-KL", "MDPO", "Actor/anchor precision"),
                [
                    ("E44", "E45", "BF16 baseline"),
                    *((f"E{opd}", f"E{mdpo}", label) for opd, mdpo, _, label in PRECISION_COMPARISONS),
                ],
            )
            + "\n--precision bf16|fp16|bf16_fp32 可覆盖预设；fp32 是较慢的 packed math attention 参考。",
            "三、E54–E62：Qwen Base 的 TOP-D 与执行后端对照",
            "E54：Qwen3-1.7B-Base ← Qwen3-30B-A3B-Instruct-2507；沿用 E41 的 100 outer/reuse16，无初始验证。",
            "E55–E58：同一 Base ← 30B-A3B-Instruct-2507 长程对照，从初始权重开始。\n"
            + _aligned_table(
                ("Preset", "Method", "Kappa", "Eta"),
                [(f"E{n}", method, kappa or "-", eta or "1") for n, method, kappa, eta in QWEN_MOE_LONG_METHODS],
            )
            + "\n统一 8 卡 shared_sync、batch64、reuse16、100 outer、LR=1e-6、train cap=16384；"
            "每 10 outer 验证五个数学 bench，val n=16、cap=31744，无初始验证。\n"
            "原生共同前缀 enable_thinking=null；EOS 合并 [151643,151645]；precompute/chunk512。\n"
            "不保存任何 checkpoint（save_freq=-1，包括最后一步）；E54 保留原 7k/旧前缀协议。",
            "E59–E62：分别沿用 E55–E58 的模型、目标和预算，改用已验收的 EOS precompute_fused/chunk512；"
            "actor/anchor 显式 bf16，完整诊断保留。旧 E55–E58 默认不变。",
            "四、E63–E68 / E78–E80：rollout 来源对照",
            "E63–E68：Qwen3-1.7B non-thinking ← Qwen3-4B-Instruct-2507，六种前缀。\n"
            + _aligned_table(
                ("Preset", "Rollout"),
                [
                    (f"E{n}", a)
                    for n, a in (
                        (63, "current"),
                        (64, "initial"),
                        (65, "teacher"),
                        (66, "logit fusion"),
                        (67, "probability fusion"),
                        (68, "batch fusion"),
                    )
                ],
            )
            + "\n默认每实验 8 卡；single 用 8 个 TP1，fusion 用 4 个 TP2；全局 batch64、40 outer/reuse16。"
            "fusion 每副本并发 16/每卡 KV24 GiB，current+ 评估并发 16/KV64 GiB；"
            "计算 token budget32768；shared_sync 保持已支持的参数/优化器卸载。\n"
            "采用 main 统一原生评估与连续调度；QWEN_EVAL_ROOT 指定新银行。旧 HF 评估不可混接；八卡性能须实测。",
            "E78–E80：Qwen3-1.7B non-thinking ← Qwen3-4B-Instruct-2507；current/initial/teacher。\n"
            "batch=mini-batch128，100 outer/reuse16，1600 次更新；默认 2 卡 TP1，可显式配置 1/2/4/8 卡。\n"
            "原生 bench0/50/100，MATH500 n4、AMC23 n16、AIME24/25/26 n32；source128 和双银行各 128，每 10 轮 RKL。",
            "五、E71–E77 / E91：教师训练阶段与学生初始化对照",
            "E69/E70 DeepSeekMath 预设已撤销；E71–E73 固定 MiMo-7B-Base student。\n"
            "E71=MiMo-7B-RL（SFT+RL）；E72=MiMo-7B-RL-Zero（直接 RL）；E73=MiMo-7B-SFT。\n"
            "默认 4 卡 shared_sync、batch128、LR=1e-6；训练题按顺序取用，无重复题目。\n"
            "E71：25 outer/reuse32/800 次更新/3200 题；E72/E73：20 outer/reuse16/320 次更新/2560 题。\n"
            "原生 32K：训练 prompt/response=2048/7168；公共 prompt8192，Math/Code/Science response24576，IF8192。\n"
            "source/history RKL 关闭；四域固定 bank 在 0/1/2 及每 5 outer 评分。\n"
            "完整 bench 在 0 与终点评测；预算超过 25 outer 时增加第 25 轮评测。\n"
            "MIMO_QUESTIONS 指定 prepared 题目，MIMO_BOOTSTRAP 指定对应 teacher 的新银行；"
            "关闭 MTP 推测解码与辅助训练；最终只导出 HF 模型并重载核对。\n"
            "完整设置见 docs/experiments/teacher-transfer/post-training-stages.md。",
            "E91：MiMo-7B-SFT student ← MiMo-7B-RL-Zero direct-RL teacher。\n"
            "复用 E72/E73 的 20 outer、reuse16、320 updates、batch128 设置，仅改变 student 初始化。\n"
            "E72 已覆盖同一 teacher 的 RL→Base。",
            "E74/E75：Olmo3 Base 学习 C3PO（SFT+RL）/IVON-SFT；E76/E77：Qwen2.5-14B Base 学习 Light-R1/R1-Distill。\n"
            "E76/E77 阶段不匹配：Light-R1 在 R1-Distill 之后额外做 3K SFT 再 GRPO，缺 RL 直接起点的 SFT-only 权重。\n"
            "四组使用明确登记的共同 SFT tokenizer 协议视图，原始参数不改；Light-R1 记录 7 个特殊 ID 的标签变化。\n"
            "14B 少于 4 卡时自动使用 FSDP2 逐层 CPU offload，保留 FP32 主权重和 AdamW；默认 4 卡使用阶段搬运。\n"
            "E74–E77 使用 batch128/reuse32/50 outer、训练 2048+7168、公共推理回答 24576/IF8192，关闭 source/history。\n"
            "STAGE_CHAIN_QUESTIONS 指定 prepared 题目，STAGE_CHAIN_BOOTSTRAP 指定独立银行；详见阶段链选型及接入验收。",
            "六、全部编号的预算与覆盖规则",
            "训练预算：Eval/Save 均按 outer step；Updates*=默认 batch==mini-batch 时的更新尝试数。\n"
            + _aligned_table(("Presets", "Reuse", "Outer", "Updates*", "LR", "Eval/Save", "Initial val"), budgets)
            + "\nEval=-1 关闭常规验证；原生 evaluation 协议的 bank/bench 仍按各组独立日程执行。\n"
            "Save=-1 关闭周期 checkpoint；原生协议的最终 HF 导出见各组说明。",
            "shared LR 继承公共 launcher；其余模型、资源、验证长度以最终配置为准。\n"
            + "编号别名："
            + "; ".join(f"{a}={b}" for a, b in ALIASES.items())
            + "。\n"
            + "E44–E47 沿用 E20 预算、每 128 outer 保存；"
            "其他探索可用 --method/--kappa/--eta 覆盖；custom 不加载编号预算。\n"
            + "model 预设可加 -valid-student/-valid-teacher，独立验证原始模型。",
            "E41/E54 Full-KL 与 full-vocab MDPO 默认对齐终止动作 [151643,151645]；"
            "FULL_KL_TERMINATION_TOKEN_IDS=[] 可恢复原始词表目标。",
        ]
    )


def list_presets() -> str:
    rows = ["Preset  Method    Reuse  Outer  Pair / signal"]
    for name, p in sorted(PRESETS.items(), key=lambda kv: int(kv[0][1:])):
        detail = (
            f"{p.pair.student} -> {p.pair.teacher}; cap={p.pair.response}" if p.pair else f"{p.advantage}/{p.policy}"
        )
        if p.rollout_arm:
            world = 2 if dict(p.environment).get("QWEN_PREFIX_PROTOCOL") == "source_b128_v1" else 8
            detail += f"; prefix={p.rollout_arm}; default={world} GPUs; scientific readouts"
        if p.kappa is not None:
            detail += f"; full_vocab kappa={p.kappa} eta={p.eta}"
        if p.environment:
            detail += "; " + " ".join(f"{key}={value}" for key, value in p.environment)
        rows.append(f"{name:<7} {p.method:<9} {p.budget.reuse:<6} {p.budget.steps:<6} {detail}")
    rows.append("Aliases: " + "; ".join(f"{a}={b}" for a, b in ALIASES.items()) + ". custom has no numbered budget.")
    return "\n".join(rows)


def main(argv=None):
    cli = parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    # A literal -- stops our parsing; keep every subsequent Hydra argument intact.
    end = argv.index("--") if "--" in argv else len(argv)
    args, hydra = cli.parse_known_args(argv[:end])
    hydra += argv[end + 1 :] if end < len(argv) else []
    if args.optimizer_matrix:
        print(optimizer_overview())
        return
    if args.overview:
        print(preset_overview())
        return
    if args.list_presets:
        print(list_presets())
        return
    if args.preset is None:
        if argv:
            cli.error("a preset or custom is required")
        cli.print_help()
        return
    try:
        plan = build_plan(args, hydra, dict(os.environ))
        if PRESETS.get(args.preset) and PRESETS[args.preset].rollout_arm:
            from examples.mirroropd.launchers.qwen_prefix import preflight

            preflight(plan.environment)
        if PRESETS.get(args.preset) and PRESETS[args.preset].evaluation_protocol == "absorption":
            from examples.mirroropd.launchers.absorption import preflight

            preflight(plan.environment)
        if PRESETS.get(args.preset) and PRESETS[args.preset].evaluation_protocol == "mimo":
            from examples.mirroropd.launchers.mimo import preflight

            preflight(plan.environment)
        elif PRESETS.get(args.preset) and PRESETS[args.preset].evaluation_protocol in {"bayesrl", "light_r1"}:
            from examples.mirroropd.launchers.stage_chains import preflight

            preflight(plan.environment)
    except ValueError as error:
        cli.error(str(error))
    if plan.environment.get("DRY_RUN") == "1" or plan.environment.get("CONFIG_ONLY") == "1":
        os.execvpe(plan.command[0], plan.command, plan.environment)
        return

    import subprocess

    import yaml

    from examples.mirroropd.launchers.train import run_train

    # Reuse the shell's parameter translation, then launch its composed config through
    # the canonical policy boundary. Hydra --cfg exits before trainer initialization.
    result = subprocess.run(
        plan.command,
        env={**plan.environment, "CONFIG_ONLY": "1"},
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    config = yaml.safe_load(result.stdout)
    run_train(plan.environment["EXPERIMENT_NAME"], config, env=plan.environment)


if __name__ == "__main__":
    main()
