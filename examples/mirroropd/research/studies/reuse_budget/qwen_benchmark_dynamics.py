# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Describe matched Qwen trajectories, question-cluster contrasts and termination mix."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from .qwen_accuracy_uncertainty import BENCHES, point

COLORS = {"rkl": "#cf6c32", "fkl": "#147d92"}
ROOT = Path(__file__).resolve().parents[5]
TRAINING = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"


def contrast(before, after):
    """Pair questions after averaging their entire checkpoint windows."""
    d = 100 * (after - before)
    half = float(student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return {
        "delta": float(d.mean()),
        "question_95": [float(d.mean() - half), float(d.mean() + half)],
        "question_changes_gt_5pp": [int((d > 5 + 1e-9).sum()), int((d < -5 - 1e-9).sum())],
        "largest_absolute_question_changes_pp": sorted(d.tolist(), key=abs, reverse=True)[:5],
    }


def load(series):
    result = {}
    reference = None
    for arm, tasks in series.items():
        result[arm] = {}
        for update, task in sorted(tasks.items()):
            p = point(task)
            identity = (p["identity"], p["ids"])
            if reference is not None and identity != reference:
                raise ValueError("Unmatched questions or protocols")
            reference = identity
            config = json.loads(Path(task["config"]).read_text())
            grouped = {b: [] for b in BENCHES}
            for line in (Path(config["output"]) / "scores.jsonl").read_text().splitlines():
                row = json.loads(line)
                grouped[row["dataset"]].append(row)
            features = {}
            for b, rows in grouped.items():
                score = np.array([r["score"] for r in rows])
                reasons = np.array([r["finish_reason"] for r in rows])
                features[b] = {
                    "accuracy": float(score.mean() * 100),
                    "length": float(np.mean([r["response_tokens"] for r in rows])),
                    "canonical_delta_pp": float(np.mean([r["canonical_score"] - r["score"] for r in rows]) * 100),
                    "reasons": {
                        reason: {
                            "fraction": float(np.mean(reasons == reason)),
                            "correct_contribution_pp": float(np.mean(score * (reasons == reason)) * 100),
                        }
                        for reason in ("stop", "length", "repetition")
                    },
                }
                if not set(reasons) <= {"stop", "length", "repetition"}:
                    raise ValueError("Unexpected termination reason")
                if not np.isclose(
                    sum(v["correct_contribution_pp"] for v in features[b]["reasons"].values()),
                    features[b]["accuracy"],
                ):
                    raise ValueError("Termination decomposition failed")
            result[arm][update] = {"point": p, "features": features, "label": task["label"]}
    return result


def window(rows, updates):
    result = {}
    for b in BENCHES:
        fs = [rows[u]["features"][b] for u in updates]
        result[b] = {
            "accuracy": float(np.mean([f["accuracy"] for f in fs])),
            "length": float(np.mean([f["length"] for f in fs])),
            "canonical_delta_pp": float(np.mean([f["canonical_delta_pp"] for f in fs])),
            "reasons": {
                reason: {
                    k: float(np.mean([f["reasons"][reason][k] for f in fs]))
                    for k in ("fraction", "correct_contribution_pp")
                }
                for reason in ("stop", "length", "repetition")
            },
        }
    return result


def question_window(rows, updates, b):
    return np.mean([rows[u]["point"]["matrices"][b].mean(1) for u in updates], axis=0)


def heldout():
    result = {}
    for arm in COLORS:
        records = [
            json.loads(line)
            for line in (TRAINING / f"qwen4bi-{arm}-full-b256-r16/metrics.jsonl").read_text().splitlines()
        ]
        rows = [r for r in records if "eval/rkl_256_64/public_initial/all/question_mean" in r["data"]]
        if [r["step"] for r in rows] != list(range(0, 961, 16)):
            raise ValueError("Expected initial and outer endpoint heldout only")
        result[arm] = {
            bank: {
                kl: [
                    {"update": r["step"], "value": r["data"][f"eval/{kl}_256_64/public_{bank}/all/question_mean"]}
                    for r in rows
                ]
                for kl in ("rkl", "fkl")
            }
            for bank in ("initial", "teacher")
        }
    return result


def analyze(series):
    rows = load(series)
    expected = set(range(16, 961, 16))
    if any(set(x) != expected for x in rows.values()):
        raise ValueError("Requires all 60 paired checkpoints")
    blocks = [list(range(start * 16, (start + 10) * 16, 16)) for start in range(1, 61, 10)]
    phases = {arm: [window(r, us) for us in blocks] for arm, r in rows.items()}
    contrasts = {}
    for width in (5, 10, 15, 20):
        early, late = sorted(expected)[:width], sorted(expected)[-width:]
        contrasts[width] = {
            arm: {b: contrast(question_window(r, early, b), question_window(r, late, b)) for b in BENCHES}
            for arm, r in rows.items()
        }
        contrasts[width]["late_fkl_minus_rkl"] = {
            b: contrast(question_window(rows["rkl"], late, b), question_window(rows["fkl"], late, b)) for b in BENCHES
        }
    payload = {
        "coverage": {arm: len(r) for arm, r in rows.items()},
        "phase_outer_ranges": [[us[0] // 16, us[-1] // 16] for us in blocks],
        "phases": phases,
        "contrasts_by_window_width": contrasts,
        "heldout": heldout(),
        "sources": {
            arm: {u: {k: task[k] for k in ("label", "config", "scores_sha256")} for u, task in tasks.items()}
            for arm, tasks in series.items()
        },
    }
    return rows, payload


def plots(rows, payload, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    for col, b in enumerate(BENCHES):
        for arm, r in rows.items():
            us = sorted(r)
            raw = [r[u]["features"][b]["accuracy"] for u in us]
            axes[0, col].plot(us, raw, color=COLORS[arm], alpha=0.25, lw=1)
            centers = [np.mean(bounds) * 16 for bounds in payload["phase_outer_ranges"]]
            phases = payload["phases"][arm]
            axes[0, col].plot(centers, [p[b]["accuracy"] for p in phases], "o-", color=COLORS[arm], label=arm.upper())
            axes[1, col].plot(
                us, [r[u]["features"][b]["length"] / 1000 for u in us], color=COLORS[arm], label=arm.upper()
            )
            for reason, style in (("repetition", "-"), ("length", "--")):
                axes[2, col].plot(
                    us,
                    [100 * r[u]["features"][b]["reasons"][reason]["fraction"] for u in us],
                    style,
                    color=COLORS[arm],
                    label=f"{arm.upper()} {reason}",
                )
        axes[0, col].set_title(b)
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            ax.set_xlabel("Applied updates")
        axes[0, col].set_ylabel("Accuracy (%)")
        axes[1, col].set_ylabel("Mean response tokens (thousands)")
        axes[2, col].set_ylabel("Termination fraction (%)")
        axes[0, col].legend()
        axes[2, col].legend(fontsize=8)
    fig.suptitle(
        "60 matched outer checkpoints: faint raw scores, solid 10-outer phase means\n"
        "Single training trajectory per objective; phase means are descriptive"
    )
    directory = output / "figures"
    directory.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(directory / f"qwen-b256-benchmark-dynamics.{ext}", dpi=170)
    plt.close(fig)


def report(series, output=None):
    if any(set(tasks) != set(range(16, 961, 16)) for tasks in series.values()):
        return []
    rows, payload = analyze(series)
    lines = [
        "### 跨 benchmark 的长期变化与停止行为",
        "",
        "除了局部锯齿，完整轨迹还呈现跨 benchmark 不同的阶段变化，需要分别判断其幅度与不确定性。"
        "下面事后按连续 10 个 outer 分为六段，每段对各 checkpoint 的 avg@n 等权平均；"
        "它是训练阶段的平均表现，不代表某个 checkpoint，也不是 10 个独立训练 seed。"
        "第一段已经是更新后的 u16–160，不是未训练模型。",
        "",
        "![分阶段准确率、回答长度与停止类型](figures/qwen-b256-benchmark-dynamics.png)",
        "",
        "| outer（updates） | RKL MATH | FKL MATH | RKL AMC | FKL AMC | RKL AIME | FKL AIME |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, (start, end) in enumerate(payload["phase_outer_ranges"]):
        cells = [f"{payload['phases'][a][idx][b]['accuracy']:.2f}%" for b in BENCHES for a in COLORS]
        lines.append(f"| {start}–{end}（{start * 16}–{end * 16}） | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| 比较（百分点） | MATH500 Δ [题目 95% 区间] | AMC23 Δ [题目 95% 区间] | AIME24 Δ [题目 95% 区间] |",
        "| --- | ---: | ---: | ---: |",
    ]
    contrasts = payload["contrasts_by_window_width"][10]
    for key, label in (("rkl", "RKL 末 10−首 10"), ("fkl", "FKL 末 10−首 10"), ("late_fkl_minus_rkl", "末 10 FKL−RKL")):
        cells = [
            f"{contrasts[key][b]['delta']:+.2f} "
            f"[{contrasts[key][b]['question_95'][0]:+.2f}, {contrasts[key][b]['question_95'][1]:+.2f}]"
            for b in BENCHES
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "区间以 source_id 配对：先在每道题内平均整个阶段，再对题目差值计算 t 区间，保留同题的整条时间轨迹，"
        "不把 checkpoint 当作独立重复，也不把 sample_index 当作共用随机数配对。"
        "区间描述题目抽样的推广不确定性，已含有限解码样本噪声；不涵盖重新训练的方差。"
        "这是事后探索，未校正多重比较，AMC/AIME 仅 40/30 道题。",
        "",
        "MATH500 上 FKL 的早期优势随后消失，两臂后期在约 86%–87% 平台；AMC23 上 FKL 保持较高水平，"
        "末段还有提高；AIME24 上 FKL 没有持续提升，后段低于 RKL。"
        "但 FKL 的 AIME24 首末段差很小，不能把它描述成明显、持续的绝对退化。"
        "RKL 的 AIME24 有小幅上升，是否推广到新题仍不确定。宏平均会把 AMC 的收益与 AIME 的代价抵消。",
        "",
        "窗口宽度敏感性：首末各取 5/10/15/20 个 outer 时，FKL 的 AMC23 变化与末段 FKL−RKL 的 AIME24 差值如下；"
        "这些是同一条轨迹的不同摘要，不是四次独立验证。",
        "",
        "| 窗口 outer 数 | FKL AMC 末−首（百分点） | 末段 AIME FKL−RKL（百分点） |",
        "| ---: | ---: | ---: |",
    ]
    for width, c in payload["contrasts_by_window_width"].items():
        lines.append(
            f"| {width} | {c['fkl']['AMC23']['delta']:+.2f} | {c['late_fkl_minus_rkl']['AIME24']['delta']:+.2f} |"
        )
    lines += [
        "",
        "逐题也存在收益与损失并存：末段 FKL−RKL 在 MATH500 上均值接近零，"
        "却不表示每道题都没有变化。下表按同题阶段均值相差超过 5 个百分点计数；"
        "阈值仅作描述，不是逐题显著性检验，计数仍含采样噪声。",
        "",
        "| 比较 | MATH 改善/下降题数 | AMC 改善/下降题数 | AIME 改善/下降题数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("rkl", "RKL 末−首"), ("fkl", "FKL 末−首"), ("late_fkl_minus_rkl", "末段 FKL−RKL")):
        cells = ["/".join(str(v) for v in contrasts[key][b]["question_changes_gt_5pp"]) for b in BENCHES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| 方法／benchmark | 首→末段平均长度（tokens） | repetition 比例 | length 比例 | "
        "正确分数中 stop/repetition/length 的末−首贡献（百分点） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in COLORS:
        for b in BENCHES:
            first, last = payload["phases"][arm][0][b], payload["phases"][arm][-1][b]
            contributions = [
                last["reasons"][reason]["correct_contribution_pp"] - first["reasons"][reason]["correct_contribution_pp"]
                for reason in ("stop", "repetition", "length")
            ]
            lines.append(
                f"| {arm.upper()}／{b} | {first['length']:.0f}→{last['length']:.0f} | "
                + " | ".join(
                    f"{100 * first['reasons'][reason]['fraction']:.2f}%→"
                    f"{100 * last['reasons'][reason]['fraction']:.2f}%"
                    for reason in ("repetition", "length")
                )
                + " | "
                + "/".join(f"{v:+.2f}" for v in contributions)
                + " |"
            )
    lines += [
        "",
        "贡献分解是恒等式 accuracy=ΣᵣP(reason=r)×accuracy_given_r，使用所有回答为分母；"
        "不把条件准确率直接相加。repetition 是服务端重复检测终止，length 是达到 token 上限，两者互斥；"
        "它们都不自动等于 score=0，检测前已产生正确答案的截断回答仍可能得分。"
        "因此停止类型只提供行为关联，不构成重复导致精度下降的因果证据。"
        "不同停止类别是模型生成后的选择，不能把仅正常停止的准确率当成控制变量后的方法效果。",
        "",
        "配置核对：训练 response_length/max_response_length 都是 16384，training_prefix_budget=null，"
        "1024 是 padding bucket，不能当作训练截断长度；本次评测 cap 为 24576。"
        "FKL 的 AIME24 首末段重复终止约 11%→33%，准确率仍约 32%–33%；RKL 后期重复和长度终止也增加，"
        "说明输出行为确实改变，但不是 FKL 独有，也不能把长回答直接解释成更深推理。"
        "FKL 的 AMC23 回答变短同时分数提高，反对“越长越好”的单一解释。",
        "",
        "首末阶段两套评分器的均值偏移变化也很小：FKL 的 AMC 主线收益为 +3.11 个百分点，"
        "canonical 收益为 +3.13；末段 AMC 的 FKL−RKL 从主线 +3.87 变成 canonical +3.84。"
        "因此现有双评分器复核不支持把这个主要趋势归因于评分器选择，仍不能排除两者共享的解析偏差。",
        "",
        "### KL 改善为什么不保证所有题型共同提高？",
        "",
        "训练优化 DAPO 上 student 生成历史的完整词表分布匹配，没有使用 benchmark 正确率作为 task reward。"
        "固定历史、固定温度的理论 logits 梯度分别是 FKL 的 p−q，和 RKL 的 "
        "pⱼ[log(pⱼ/qⱼ)−KL(p‖q)]，p 为 student、q 为 teacher。"
        "FKL 更直接补足 teacher 有概率而 student 低估的 token；RKL 按 student 概率对 log 比值居中，"
        "更关注已访问的高概率选择。这解释了两者会产生不同分布调整，却不推出 FKL 必然适合某种数学题。"
        "实际训练还涉及温度、token 聚合、优化器和每批 16 次复用；这些公式是局部目标几何，"
        "不包括离散 rollout 历史分布变化的梯度。",
        "",
        "AMC23 的提高与 AIME24 的平台可以由不同题型对解题路径和错误累积的敏感性不同产生；"
        "观测中 AIME24 的回答明显更长，也更常触发异常停止，支持它对整条生成链更敏感这一解释。"
        "但长度不是推理深度，尚不能识别究竟是关键步骤概率、教师局限、题目覆盖还是答案格式造成差异。"
        "在有限容量 student 上，减少某些分布差异也可能改变原有路径的概率，平均 KL 下降与末端正确率没有单调对应。",
        "",
        "| 方法 | 固定 initial256：RKL/FKL 初始→u960 | 固定 teacher64：RKL/FKL 初始→u960 |",
        "| --- | --- | --- |",
    ]
    for arm in COLORS:
        cells = []
        for bank in ("initial", "teacher"):
            cells.append(
                "；".join(
                    f"{kl.upper()} {payload['heldout'][arm][bank][kl][0]['value']:.4f}→"
                    f"{payload['heldout'][arm][bank][kl][-1]['value']:.4f}"
                    for kl in ("rkl", "fkl")
                )
            )
        lines.append(f"| {arm.upper()} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "两臂初始 heldout 相同，RKL 训练末端主要改善 RKL，FKL 训练末端主要改善 FKL，"
        "且 FKL 臂在 teacher64 上的 RKL 反而略高于初始；这直接展示了两个分布目标的取舍。"
        "teacher64 只有 64 条固定历史，不能当成各完整 benchmark 的能力测量，也不能由跨阶段相关性证明因果。"
        "逐题得分与终止分解还不足以断言灾难性遗忘、模式坍缩或过拟合；本次只完成约一次数据遍历，"
        "“长期”在此指这 960 次更新内部。",
        "",
        "后续若要识别机制，优先固定失败与改善题目，检查完整解题轨迹及教师在相同历史上的关键步骤；"
        "训练 seed 重复和较少预定 checkpoint 的独立解码 seed 才能分开训练方差与评测噪声。"
        "本次仅重分析已保存结果，没有增加生成、训练或 inner 评分。",
        "",
        "复算代码：[qwen_benchmark_dynamics.py](../../../../research/studies/reuse_budget/qwen_benchmark_dynamics.py)；"
        "[阶段统计、配对区间、窗口敏感性与原始分数摘要](data/qwen-b256-benchmark-dynamics.json)。",
        "",
    ]
    if output is not None:
        output = Path(output)
        from .loss_report_paths import replace_report_section

        context_page = output / "alignment-context.md"
        boundary = lines.index("### KL 改善为什么不保证所有题型共同提高？")
        context = "\n".join(lines[boundary:])
        context = context.replace("### KL 改善为什么不保证所有题型共同提高？", "## 分布目标与任务指标的解释边界", 1)
        replace_report_section(
            context_page,
            "objective-context",
            context,
        )
        (output / "data/qwen-b256-benchmark-dynamics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )
        plots(rows, payload, output)
    boundary = lines.index("### KL 改善为什么不保证所有题型共同提高？")
    lines = lines[:boundary] + [
        "任务得分与条件分布的关系见[评测解释边界]"
        "(alignment-context.md#分布目标与任务指标的解释边界)；"
        "机制实验见[Loss／gradient 专题](../../learning-signal/loss-gradient/README.md)。",
        "",
    ]
    return lines
