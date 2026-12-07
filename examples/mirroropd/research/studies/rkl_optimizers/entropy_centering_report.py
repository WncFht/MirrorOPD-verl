# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare raw teacher surprisal and entropy-centered P on identical saved paths."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runs/prefix-budget-followup-20261201"
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"


def cuts(paths, budget):
    """Exclude the first action whose inclusive accumulated cost exceeds budget."""
    return np.array([np.searchsorted(path, budget, side="right") for path in paths])


def calibrate(paths, target):
    low, high = 0.0, max(path[-1] for path in paths)
    for _ in range(64):
        mid = (low + high) / 2
        if cuts(paths, mid).sum() < target:
            low = mid
        else:
            high = mid
    return min((low, high), key=lambda value: abs(int(cuts(paths, value).sum()) - target))


def main():
    inputs = sorted((SOURCE / "topk-signal-priority/justrl-replay/rows").glob("*.npz"))
    groups = {"JustRL initial": [(p.stem, dict(np.load(p))) for p in inputs]}
    for outer in sorted((SOURCE / "qwen4bi-full5-signals-top16/checkpoints/prefix-statistics").glob("outer-*")):
        rows = []
        for path in sorted(outer.glob("*/statistics.parquet")):
            inputs.append(path)
            rows.extend(pq.read_table(path, columns=["id", "teacher_logprob", "entropy"]).to_pylist())
        groups[f"Qwen outer{int(outer.name.split('-')[-1])}"] = [(str(row["id"]), row) for row in rows]
    evidence = {
        "source": str(SOURCE.relative_to(ROOT)),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "definition": "S=sum(-log q(y)); P=sum(max(-log q(y)-H(q),0)); inclusive hard cuts, exclusive weights",
        "groups": {},
    }
    for name, rows in groups.items():
        assert len(rows) == (48 if name == "JustRL initial" else 64), name
        paths = {"S": [], "P": []}
        records = []
        for key, row in rows:
            nll = -np.asarray(row["teacher_logprob"], dtype=np.float64)
            entropy = np.asarray(row["entropy"], dtype=np.float64)
            assert len(nll) == len(entropy) and len(nll) > 0
            assert np.isfinite(nll).all() and np.isfinite(entropy).all()
            assert nll.min() > -1e-4 and entropy.min() > -1e-4
            cost = np.maximum(nll - entropy, 0)
            paths["S"].append(nll.cumsum())
            paths["P"].append(cost.cumsum())
            records.append(
                dict(
                    id=key,
                    length=len(nll),
                    surprisal_sum=float(nll.sum()),
                    entropy_sum=float(entropy.sum()),
                    p_sum=float(cost.sum()),
                    removed_sum=float(np.minimum(nll, entropy).sum()),
                    zero_cost_tokens=int((cost == 0).sum()),
                )
            )
        total = sum(row["length"] for row in records)
        aggregate = {
            key: sum(row[key] for row in records)
            for key in ("surprisal_sum", "entropy_sum", "p_sum", "removed_sum", "zero_cost_tokens")
        }
        aggregate["p_over_s"] = aggregate["p_sum"] / aggregate["surprisal_sum"]
        aggregate["zero_cost_fraction"] = aggregate["zero_cost_tokens"] / total
        aggregate["trajectory_p_over_s_quantiles"] = np.quantile(
            [row["p_sum"] / row["surprisal_sum"] for row in records], [0.1, 0.5, 0.9]
        ).tolist()
        budgets = {}
        for budget in (128, 512, 1024):
            cp, cs = cuts(paths["P"], budget), cuts(paths["S"], budget)
            assert (cs <= cp).all()
            matched_budget = calibrate(paths["S"], int(cp.sum()))
            matched = cuts(paths["S"], matched_budget)
            weights = {}
            for signal, arrays in paths.items():
                mass, terminal = [], []
                for path in arrays:
                    exclusive = np.r_[0.0, path[:-1]]
                    mass.append(float(np.exp(-exclusive / budget).sum()))
                    terminal.append(float(-exclusive[-1] / budget / np.log(10)))
                weights[signal] = dict(
                    mass_fraction=sum(mass) / total,
                    terminal_log10_quantiles=np.quantile(terminal, [0.1, 0.5, 0.9]).tolist(),
                )
            budgets[str(budget)] = dict(
                p_retained_fraction=float(cp.sum() / total),
                s_retained_fraction=float(cs.sum() / total),
                p_length_mean=float(cp.mean()),
                s_length_mean=float(cs.mean()),
                matched_s_budget=matched_budget,
                matched_token_residual=int(matched.sum() - cp.sum()),
                matched_cut_mae=float(np.abs(matched - cp).mean()),
                matched_cut_p90=float(np.quantile(np.abs(matched - cp), 0.9)),
                matched_rank_spearman=float(spearmanr(cp, matched).statistic),
                matched_symmetric_difference_fraction=float(np.abs(matched - cp).sum() / total),
                matched_cut_differences=(matched - cp).tolist(),
                p_cuts=cp.tolist(),
                s_cuts=cs.tolist(),
                matched_s_cuts=matched.tolist(),
                weights=weights,
            )
        evidence["groups"][name] = dict(
            tokens=total, responses=len(rows), aggregate=aggregate, budgets=budgets, trajectories=records
        )
    data = DOC / "data/entropy-centering.json"
    data.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), constrained_layout=True)
    for axrow, name in zip(axes, ("JustRL initial", "Qwen outer1", "Qwen outer5"), strict=True):
        group = evidence["groups"][name]
        rows, b = group["trajectories"], group["budgets"]["512"]
        for key, label in (("surprisal_sum", "Raw S"), ("p_sum", "Centered P")):
            xs = sorted(row[key] for row in rows)
            axrow[0].plot(xs, np.arange(1, len(xs) + 1) / len(xs), label=label)
        axrow[0].set(title=name, xlabel="Whole-response cumulative cost (nats)", ylabel="Trajectory ECDF")
        axrow[0].legend()
        axrow[1].scatter(b["p_cuts"], b["s_cuts"], label="Same B512", s=16)
        axrow[1].scatter(b["p_cuts"], b["matched_s_cuts"], label="S budget matched to P512", s=16)
        extent = max(b["p_cuts"] + b["matched_s_cuts"])
        axrow[1].plot([0, extent], [0, extent], color="gray", ls="--", lw=1)
        axrow[1].set(xlabel="Centered P retained tokens", ylabel="Raw S retained tokens")
        axrow[1].legend(fontsize=8)
        bs = [128, 512, 1024]
        for signal, label in (("S", "Raw S"), ("P", "Centered P")):
            axrow[2].plot(
                bs, [group["budgets"][str(v)]["weights"][signal]["mass_fraction"] for v in bs], marker="o", label=label
            )
        axrow[2].set(xlabel="B", ylabel="Total exclusive weight mass / valid tokens")
        axrow[2].legend()
        for ax in axrow:
            ax.grid(alpha=0.2)
            ax.margins(y=0.08)
    figure = DOC / "figures/entropy-centering.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    publish(evidence)
    print(
        json.dumps(
            {
                name: {"aggregate": g["aggregate"], "B512": g["budgets"]["512"]}
                for name, g in evidence["groups"].items()
            },
            indent=2,
        )
    )


def publish(evidence):
    """Refresh this comparison in its existing topic without duplicating prose."""
    lines = [
        "## P 减不减 entropy：真实同轨迹比较",
        "",
        "**同一个数值预算下，减 entropy 明显推迟截断、增加软权重总量；"
        "校准到相同硬保留量后，截点差距小得多，但并不完全相同。** "
        "使用本文已有的 JustRL 初始48条轨迹（424,364 tokens）与 Qwen full5 每批64条轨迹"
        "（五批共1,465,259 tokens）；不重新生成、不训练，不把它们写成当前 R512 软权重运行的轨迹。"
        "Qwen outer1–5 是分别在 update0/16/32/48/64 采到的新回答，不是同一批回答的纵向因果对照。",
        "",
        r"令 $s_i=-\log q_i(y_i)$，对比 $S_t=\sum_{i\le t}s_i$ 与 "
        r"$P_t=\sum_{i\le t}[s_i-H(q_i)]_+$。不对 token 成本取平均。"
        "硬截断均排除首次严格越界的 token；软权重均用当前位置之前的累计量。"
        "下列保留率是保留 tokens 总量/生成 tokens 总量，权重比例是权重总量/有效 tokens 数；"
        "它们是汇总比例，不是将累计信号替换成 token 均值。",
        "",
        "本节的等量目标是 P512，而前节相关性分析匹配 R512。两种目标保留量不同，对应的 S 预算与相关系数不能直接混用。",
        "",
        "### 相同 B512：实际影响有多大",
        "",
        "| 数据 | 全轨迹 P/S 成本比 | 不减 H 保留率 | 减 H 保留率 | 不减 H 训练均长 | "
        "减 H 训练均长 | 不减 H 权重总量比例 | 减 H 权重总量比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, g in evidence["groups"].items():
        b = g["budgets"]["512"]
        lines.append(
            f"| {name} | {100 * g['aggregate']['p_over_s']:.2f}% | "
            f"{100 * b['s_retained_fraction']:.2f}% | {100 * b['p_retained_fraction']:.2f}% | "
            f"{b['s_length_mean']:.0f} | {b['p_length_mean']:.0f} | "
            f"{100 * b['weights']['S']['mass_fraction']:.2f}% | {100 * b['weights']['P']['mass_fraction']:.2f}% |"
        )
    lines += [
        "",
        "JustRL 的 B512 硬保留量增加约2.25倍，软权重总量增加约2.13倍；"
        "Qwen 第5批对应约1.48倍和1.45倍。B1024 仍有明显差异：JustRL 硬保留率从15.54%变为34.14%，"
        "Qwen 第5批从34.78%变为50.89%。这些是同完整轨迹离线计算，不能据此声称数学准确率提高。",
        "",
        "### 相同保留总量：不只是换一个 B，但尺度解释了很多",
        "",
        "每批单独校准不减 entropy 的一个共享 S 预算，匹配该批 P512 的保留总量；"
        "不为每条回答单独调预算。逐回答截点绝对差保留多留/少留的差异，不用净差抵消。",
        "",
        "| 数据 | 匹配 P512 的 S 预算 | 逐回答截点平均绝对差 | 截点差 P90 | 截点 Spearman | mask 对称差/完整 tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, g in evidence["groups"].items():
        b = g["budgets"]["512"]
        lines.append(
            f"| {name} | {b['matched_s_budget']:.1f} | {b['matched_cut_mae']:.1f} | "
            f"{b['matched_cut_p90']:.1f} | {b['matched_rank_spearman']:.3f} | "
            f"{100 * b['matched_symmetric_difference_fraction']:.2f}% |"
        )
    lines += [
        "",
        "匹配残差：JustRL 与 Qwen 前四批为0，第5批为−1 token，保留数阶梯导致不强行补删。"
        "JustRL S≈1239 对齐 P512 后，每条截点平均相差105 tokens；Qwen 需要 S≈747–882，"
        "每条平均相差39–83 tokens。mask 对称差约占 P512 已保留总量的4.0–6.4%。"
        "这些数据表明分配高度相关，但不存在跨 pair、跨 batch 都正确的一个固定倍率；"
        "也没有验证两个信号的训练梯度或最终 performance 等价。",
        "",
        "### entropy 实际扣掉什么",
        "",
        r"逐位置有恒等式 $s_i-[s_i-H_i]_+=\min(s_i,H_i)$，因此 "
        r"$S_t-P_t=\sum_{i\le t}\min(s_i,H_i)$，不能写成 $\sum H_i$。"
        "取正操作使低于 teacher 自身平均 surprisal 的位置成本归零；JustRL 有80.80%的 token "
        "P 成本为0，Qwen 五批为84.28–86.33%。少数高 surprisal token 仍承担主要成本，"
        "所以成本下降幅度不能从归零 token 比例直接推算。JustRL 全轨迹 P/S=39.25%，"
        "Qwen 为59.43–66.29%。",
        "",
        "不减 H 时，teacher 自己的正常不确定性也会消耗预算；"
        "例如 q 在 K 个 token 上均匀，正常采样每步的 S 增量是 log K，而 P 增量为0。"
        "减 H 更接近衡量相对 teacher 当前不确定性的异常，但取正后 P 仍不是无偏失配："
        "一般分布即使 student=teacher，P 的期望通常仍大于0。R 额外扣除的是同一异常函数在 "
        "teacher 下的背景期望，再将预期差取正；这与 P 里减 entropy 是不同层次。",
        "",
        r"对指数权重，同一历史有 $w_t^S/w_t^P="
        r"\exp[-\sum_{i<t}\min(s_i,H_i)/B]$。"
        "差异沿 prefix 累积，尾部可以被进一步压低；全局归一化仅消除整批总尺度，"
        "不能恢复被改变的前后位置相对权重。是否应该移除 entropy，应同时匹配监督量和比较下游表现，"
        "不能直接删去 H 还沿用原 B512，再将结果全部归因于筛选质量。",
        "",
        "![真实轨迹成本、等预算与等量匹配截点、软权重总量，坐标自适应](figures/entropy-centering.png)",
        "",
        "图中每行依次为整条回答累计成本 ECDF、逐回答截点、软权重总量比例；"
        "JustRL、Qwen 第1/5批分别展示，全部五批和 B128/512/1024 见"
        "[逐回答结构化证据与输入 SHA256](data/entropy-centering.json)。"
        "图不将累计成本除以长度，不从0固定纵轴范围。",
        "",
        "CPU 复算：`.venv-vllm028/bin/python -m "
        "examples.mirroropd.research.studies.rkl_optimizers.entropy_centering_report`。",
        "",
    ]
    begin, end = "<!-- entropy-centering:start -->", "<!-- entropy-centering:end -->"
    path = DOC / "signal-comparison.md"
    text = path.read_text()
    if begin in text:
        start = text.index(begin)
        finish = text.index(end, start) + len(end)
        section = begin + "\n" + "\n".join(lines) + end
        text = text[:start] + section + text[finish:]
    else:
        section = begin + "\n" + "\n".join(lines) + end + "\n\n"
        text = text.replace("## 复算与证据", section + "## 复算与证据", 1)
    path.write_text(text)


if __name__ == "__main__":
    main()
