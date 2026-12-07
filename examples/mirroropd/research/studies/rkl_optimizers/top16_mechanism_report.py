# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit Top16 performance claims and same-rollout allocation without new generation."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
RUN = ROOT / "runs/prefix-budget-followup-20261201"
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
BENCHES = ("MATH-500", "AMC23", "AIME24")
METHODS = ("top16-match-r512", "budget512", "budget1024", "budget256", "full")


def load(path, evidence):
    evidence["input_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def main():
    evidence = dict(
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={},
        interpretation="Qwen pair only; historical single training seed; no newly generated answers",
        bootstrap="20000 paired question resamples within each benchmark, macro equal weights; percentile 95% CI",
        bootstrap_seed=20261203,
        selection=[],
        final={},
        differences={},
    )
    ref_all, top_all, cap_all = [], [], []
    for path in sorted((RUN / "qwen4bi-top16-match-r512/checkpoints/prefix-selections").glob("outer-*.json")):
        x = load(path, evidence)
        ref, top, generated = [
            np.asarray(v) for v in (x["matching"]["reference_lengths"], x["retained_lengths"], x["generated_lengths"])
        ]
        costs, refcosts = np.asarray(x["retained_costs"]), np.asarray(x["matching"]["reference_retained_costs"])
        low, high = 0, int(generated.max())
        while low < high:
            mid = (low + high) // 2
            if np.minimum(generated, mid).sum() < top.sum():
                low = mid + 1
            else:
                high = mid
        cap = min((max(0, low - 1), low), key=lambda n: (abs(np.minimum(generated, n).sum() - top.sum()), n))
        fixed = np.minimum(generated, cap)
        cap_all.extend(fixed)
        ref_all.extend(ref)
        top_all.extend(top)
        evidence["selection"].append(
            dict(
                fixed_cap=cap,
                fixed_cap_residual=int(fixed.sum() - top.sum()),
                fixed_cap_top16_jaccard=float(np.minimum(fixed, top).sum() / np.maximum(fixed, top).sum()),
                fixed_cap_reference_jaccard=float(np.minimum(fixed, ref).sum() / np.maximum(fixed, ref).sum()),
                fixed_cap_top16_mae=float(abs(fixed - top).mean()),
                outer=x["outer"],
                generated_tokens=int(generated.sum()),
                reference_tokens=int(ref.sum()),
                top16_tokens=int(top.sum()),
                reference_std=float(ref.std()),
                top16_std=float(top.std()),
                reference_full_rows=int((ref == generated).sum()),
                top16_full_rows=int((top == generated).sum()),
                reference_r_cost_sum=float(refcosts.sum()),
                top16_r_cost_sum=float(costs.sum()),
                reference_max_length=int(ref.max()),
                top16_max_length=int(top.max()),
                more_rows=int((top > ref).sum()),
                fewer_rows=int((top < ref).sum()),
                unchanged_rows=int((top == ref).sum()),
                mean_absolute_cut_difference=float(abs(top - ref).mean()),
                prefix_jaccard=float(np.minimum(top, ref).sum() / np.maximum(top, ref).sum()),
            )
        )
    if len(evidence["selection"]) != 10:
        raise ValueError("Need ten complete training selection records")
    scores = {}
    for method in METHODS:
        run = RUN / "qwen50-evaluations/checkpoints" / f"qwen4bi-{method}-u160/results"
        receipt = load(run / "complete.json", evidence)
        if receipt["responses"] != 3120 or receipt["scores"] != 3120:
            raise ValueError("Cannot compare incomplete checkpoints")
        metrics = load(run / "metrics.json", evidence)
        row = dict(
            accuracy={b: metrics[f"eval/accuracy/{b}/avg_at_n"] for b in BENCHES},
            length_cap_fraction={b: metrics[f"eval/accuracy/{b}/length_finish_fraction"] for b in BENCHES},
            generated_mean={b: metrics[f"eval/accuracy/{b}/response_tokens_mean"] for b in BENCHES},
        )
        row["macro"] = float(np.mean(list(row["accuracy"].values())))
        evidence["final"][method] = row
        path = run / "scores.jsonl"
        evidence["input_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        grouped = defaultdict(list)
        for line in path.read_text().splitlines():
            score = json.loads(line)
            grouped[(score["dataset"], score["source_id"])].append(float(score["score"]))
        if any(len(v) != (4 if k[0] == "MATH-500" else 16) for k, v in grouped.items()):
            raise ValueError("Missing repeats per question")
        scores[method] = {key: float(np.mean(v)) for key, v in grouped.items()}
    rng = np.random.default_rng(evidence["bootstrap_seed"])
    for method in METHODS[1:]:
        if scores[method].keys() != scores[METHODS[0]].keys():
            raise ValueError("Different question identities")
        sampled = np.zeros(20000)
        comparisons = {}
        for bench in BENCHES:
            keys = sorted(key for key in scores[method] if key[0] == bench)
            delta = np.array([scores[METHODS[0]][key] - scores[method][key] for key in keys])
            bootstrap = delta[rng.integers(0, len(keys), size=(20000, len(keys)))].mean(1)
            sampled += bootstrap / 3
            comparisons[bench] = dict(delta=float(delta.mean()), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist())
        comparisons["macro"] = dict(
            delta=evidence["final"][METHODS[0]]["macro"] - evidence["final"][method]["macro"],
            ci95=np.quantile(sampled, [0.025, 0.975]).tolist(),
        )
        evidence["differences"][method] = comparisons
    a, b, fixed = np.array(ref_all), np.array(top_all), np.array(cap_all)
    evidence["same_rollout_summary"] = dict(
        fixed_cap_top16_jaccard=float(np.minimum(fixed, b).sum() / np.maximum(fixed, b).sum()),
        fixed_cap_reference_jaccard=float(np.minimum(fixed, a).sum() / np.maximum(fixed, a).sum()),
        fixed_cap_top16_mae=float(abs(fixed - b).mean()),
        reference_tokens=int(a.sum()),
        top16_tokens=int(b.sum()),
        mean_absolute_cut_difference=float(abs(a - b).mean()),
        prefix_jaccard=float(np.minimum(a, b).sum() / np.maximum(a, b).sum()),
        narrower_outers=sum(x["top16_std"] < x["reference_std"] for x in evidence["selection"]),
        reference_full_rows=sum(x["reference_full_rows"] for x in evidence["selection"]),
        top16_full_rows=sum(x["top16_full_rows"] for x in evidence["selection"]),
        r_cost_ratio=sum(x["top16_r_cost_sum"] for x in evidence["selection"])
        / sum(x["reference_r_cost_sum"] for x in evidence["selection"]),
    )
    path = DOC / "data/top16-mechanism.json"
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    publish(evidence)
    print(json.dumps({key: evidence[key] for key in ("same_rollout_summary", "differences")}, indent=2))


def publish(evidence):
    rows = evidence["selection"]
    x = [r["outer"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    for field, label in (("reference_std", "Same-rollout R512"), ("top16_std", "Top16 matched R512")):
        axes[0].plot(x, [r[field] for r in rows], "o-", label=label)
    axes[0].set(
        title="Within-outer retained-length spread", xlabel="Training outer", ylabel="Standard deviation (tokens)"
    )
    for field, label in (("fixed_cap_top16_jaccard", "Fixed cap vs Top16"), ("prefix_jaccard", "R512 vs Top16")):
        axes[1].plot(x, [100 * r[field] for r in rows], "o-", label=label)
    axes[1].set(
        title="Same rollout, matched retained-token total", xlabel="Training outer", ylabel="Prefix-token Jaccard (%)"
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for suffix in ("png", "svg"):
        fig.savefig(DOC / "figures" / f"top16-mechanism.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    lines = [
        "## Top16 是否更好：表现核对与机制诊断",
        "",
        "**现有结果不支持 Top16 普遍优于其他方案。** 下表比较同一 Qwen pair、主线评分、"
        "update160 的完整 checkpoint；heldout 和数学准确率分别判断，不按各方法自己的最高点比较。",
        "",
        "| 方法 | MATH500 | AMC23 | AIME24 | Macro | AIME 长度上限截断率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        d = evidence["final"][method]
        lines.append(
            "| "
            + method
            + " | "
            + " | ".join(f"{d['accuracy'][b]:.2%}" for b in BENCHES)
            + f" | {d['macro']:.2%} | {d['length_cap_fraction']['AIME24']:.2%} |"
        )
    lines += [
        "",
        "Top16 最终 macro 比 R512 高 0.053 个百分点，比 R1024 高 0.045 个百分点，"
        "主要是不同 benchmark 的得失抵消。按题目配对、每个 benchmark 内重采样 20000 次，"
        "Top16−R512 macro 的 95% percentile bootstrap 区间约为 [−2.70,+2.82] 个百分点，"
        "Top16−R1024 为 [−2.29,+2.45]；现有评测不能区分这种微小端点差异。"
        "这个区间只反映固定已训练模型下的题目重采样，不覆盖训练 seed 的不确定性。",
        "",
        "最终两 bank heldout RKL（initial / teacher）分别为 Top16 0.27679 / 0.31173、"
        "R512 0.27580 / 0.31098、R1024 0.27377 / 0.30895；这项指标上 Top16 也没有领先。"
        "完整端点来自[同 outer 对照](reweight-outer-comparison.md#qwen4bi)。",
        "",
        "### 最直接的新证据：Top16 更接近等长度分配",
        "",
        "这里读取 Top16 正式训练的十份 selection 记录：同一条实际 rollout 同时保存了 Top16 mask"
        "和反事实 R512 mask，可以排除两条独立训练路径不同造成的混杂。另为每个 outer 拟合一个共享固定长度 L，"
        "使 sum min(完整长度,L) 尽量匹配该 outer Top16 的保留总量。"
        "固定 cap 每批总量残差不超过 25 tokens，不随机补删。"
        "这仍是离线 mask 对照，不是固定 cap 训练结果。",
        "",
        "| 同轨迹诊断 | 观测 |",
        "|---|---|",
        "| 全程 R512 目标 / Top16 保留 tokens | 1,138,157 / 1,138,156，仅差 1 token |",
        "| 每条保留长度标准差 | 十个 outer 全部是 Top16 更小 |",
        "| Top16 / R512 mask | Jaccard 82.98%；截点 MAE 330.9 tokens |",
        "| Top16 / 等量固定 cap mask | 合计 Jaccard 94.51%；每批范围 92.65%–96.70% |",
        "| Top16 保留位置上的累计 R 成本 | 比反事实 R512 合计高 5.19% |",
        "| 完整保留回答数 Top16 / 反事实 R512 | 170 / 184，不是 EOS 覆盖率 |",
        "",
        "![Top16 正式训练同轨迹分配与固定长度对照](figures/top16-mechanism.png)",
        "",
        "**首要候选解释是预算分配的均衡化，而不是已经发现了更可靠的 token。** "
        "Top16 每个不匹配位置只加 1；若不同回答的低重合事件率相近，预算 B 给出的截点就接近 B/事件率。"
        "R 的增量可大可小，少量大增量可能让部分回答很早截断，低增量路径则保留更长。"
        "本次 Top16 与等量固定 cap 的重合远高于其与 R512 的重合，支持先测试长度分配这个解释。"
        "它仍不是固定 cap，剩下的位置差异是否带来收益需要等量训练对照。",
        "",
        "### 其余机制：合理假设与反证",
        "",
        "**有界事件计数降低异常幅度的影响。** R 使用 teacher surprisal 的预期差，"
        "可能受极低 teacher 概率和少数大增量影响；Top16 只看排名集合是否过阈值，"
        "不会因某个位置代价很大就一次消耗很多预算。这可以保留一些 R512 提前排除的困难位置，"
        "但没有证明那些位置是正确推理。合计 R 成本高 5.19% 也说明它没有简单地选择更低 R 的 token。",
        "",
        "**高概率候选集合可能比全分布拟合更贴近下一步决策。** Top16 忽略集合外概率幅度差，"
        "可能保留部分尾部概率失配而主要候选仍一致的状态。这是概率几何解释，不是已测的语义或答案质量。"
        "排名边界也可能因极小 logit 变化而翻转，且集合一致时概率质量仍可能严重不同，"
        "所以 Top16 不是可靠性保证。",
        "",
        "**结束监督改善目前没有支持。** 反事实 R512 完整保留 184 条，Top16 只有 170 条；"
        "update160 的 AIME 长度上限截断率 Top16 41.25%，R512 34.17%。"
        "这些不能证明 EOS 的因果作用，但足以反对凭现有结果把 Top16 优势归因于更好保留结束状态。"
        "没有逐自然结束 token 的 mask 核对时，完整保留条数不能替代真实结束监督覆盖。",
        "",
        "**与软 R512 比较还混有目标归一化。** 历史软权重除以全部 response tokens，"
        "硬截断除以保留 tokens；同数值 B 不匹配权重总量或梯度尺度。"
        "不能把两者差异全归因于 Top16 信号，实际 Adam 更新还受方向、历史矩和 clipping 影响。",
        "",
        "### 最有判别力的后续对照",
        "",
        "1. Top16 对比每 outer 等总量固定 cap：检验收益是否主要来自均衡的长度分配。",
        "2. 原 R 对比有界／饱和 R 增量，分别校准相同保留量：检验大增量幅度是否导致不利的预算分配。",
        "3. 固定一个共同全量评分 rollout，比较 Top16 与 R 分歧位置的局部 KL、实际 token logprob、"
        "解题阶段和真实结束监督；若比较梯度效用，需独立 heldout 梯度／小步更新，不能从排名交集代替推导。",
        "",
        "所有训练对照需同初始化、相同 optimizer 更新数、fixed heldout 和相近监督量，"
        "报告准确率、长度与 cap；单纯降低 heldout RKL 不代表数学表现更好。本节未提交新训练。",
        "",
        "[逐 outer 记录、配对区间与来源 SHA256](data/top16-mechanism.json)。CPU 复算：",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-vllm028/bin/python -m "
        "examples.mirroropd.research.studies.rkl_optimizers.top16_mechanism_report",
        "```",
        "",
    ]
    path = DOC / "qwen-hard-budget.md"
    text = path.read_text()
    start, end = "<!-- top16-mechanism:start -->", "<!-- top16-mechanism:end -->"
    block = start + "\n" + "\n".join(lines) + "\n" + end + "\n\n"
    if start in text:
        text = text[: text.index(start)] + block + text[text.index(end) + len(end) :].lstrip("\n")
    else:
        text = text.replace("## Qwen 正式训练：截断率统计", block + "## Qwen 正式训练：截断率统计", 1)
    path.write_text(text)


if __name__ == "__main__":
    main()
