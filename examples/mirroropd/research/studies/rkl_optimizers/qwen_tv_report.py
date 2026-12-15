# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure full-vocabulary position TV from committed original-prompt replay readouts."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = OWNER / "data/onpolicy-tv"
FIG = OWNER / "figures/onpolicy-tv"
RUN = ROOT / "runs/qwen-b256-replayed-logratio"
THRESHOLDS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
EDGES = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.4, 1.000001])
LABELS = ("[0,.01)", "[.01,.05)", "[.05,.1)", "[.1,.2)", "[.2,.4)", "[.4,1]")
SELECTED = (0, 112, 464, 944)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def section():
    """Render the canonical report section from CPU aggregates, without rereading token shards."""
    if not (DATA / "summary.csv").exists():
        return ""
    summary = pd.read_csv(DATA / "summary.csv")
    thresholds = pd.read_csv(DATA / "thresholds.csv")
    lines = [
        "## 完整位置TV：分布差异与位置比例",
        "",
        "复用原题序回放全部20阶段、5120回答、31,072,163个有效位置，无新增生成或GPU forward。"
        "每位置TV=½Σ|p−q|，由已保存完整FKL logit梯度L1除以2精确恢复；"
        "这里不是采样action的概率差，也不是RKL/FKL各自目标。两臂均使用同一TV公式。"
        "沿用BF16 decoder/投影、FP32归一化读数；仅将不超过1e-6的数值越界裁回TV=1，数量见summary。"
        "所有位置等权；另列每题等权结果。"
        "位置并非独立样本，当前没有采样或训练seed置信区间。",
        "",
        "| 臂 | updates | token等权平均TV | 题等权平均TV | 中位数 | P90 | TV<.05 | TV≥.2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("rkl", "fkl"):
        for update in (0, 112, 944):
            r = summary[(summary.arm == arm) & (summary["update"] == update)].iloc[0]
            t = thresholds[(thresholds.arm == arm) & (thresholds["update"] == update)].set_index("threshold")
            lines.append(
                f"| {arm.upper()} | {update} | {r.mean_tv:.4f} | {r.question_mean_tv:.4f} | "
                f"{r.p50:.4f} | {r.p90:.4f} | {100 * t.loc[0.05, 'token_share']:.2f}% | "
                f"{100 * (1 - t.loc[0.2, 'token_share']):.2f}% |"
            )
    figures = [
        (
            "cdf",
            "TV累积分布",
            "两列为训练臂，曲线为u0/112/464/944；横轴完整位置TV，纵轴TV≤横轴值的位置比例。"
            "向左集中表示差异较小；横坐标.05/.1处的高度分别给出相应覆盖，"
            "不是词表候选比例，也不是题目正确率。CDF按token等权，无平滑。",
        ),
        (
            "bins",
            "TV区间的位置构成",
            "两列为训练臂，横轴批次生成前实际updates，纵轴位置百分比，每柱100%。"
            "颜色区间为[0,.01)、[.01,.05)、[.05,.1)、[.1,.2)、[.2,.4)、[.4,1]。"
            "这些是描述性分桶，不是论文A/B/C定义；TV小不保证极罕见分支的log-ratio也小。",
        ),
        (
            "thresholds",
            "TV阈值下的位置覆盖",
            "两行是RKL/FKL训练轨迹，六列阈值.01/.025/.05/.1/.2/.4。"
            "横轴开始updates，纵轴TV严格小于阈值的位置百分比；实线token等权，虚线题等权。"
            "两者差异揭示长回答权重，不能把任一阈值当作已证明的收敛标准。",
        ),
        (
            "trajectory",
            "TV均值与分位数",
            "两列为训练臂，横轴开始updates，纵轴TV；曲线是token均值、中位数、P90与P99。"
            "分位数描绘分布尾部，非均值置信区间。跨阶段题目和prefix同时改变，"
            "不能由曲线得到同一位置的学习速度或纯训练因果效应。",
        ),
        (
            "tv-rkl-gradient",
            "TV与RKL局部梯度的联合分布",
            "两行为训练臂，三列u0/112/944；横轴TV、纵轴完整RKL logit梯度L1，均为对数轴。"
            "颜色为每个六边格的位置数量、对数色阶、全图共享。"
            "虚线TV=.2和RKL梯度=.1只作定位参考，精确联合比例见summary.csv。"
            "零值仅为显示裁到1e-7，统计仍用原值。FKL梯度L1恒等于2TV，因此不画冗余联合图。",
        ),
    ]
    for name, title, caption in figures:
        lines += ["", f"![{title}](figures/onpolicy-tv/{name}.png)", "", caption]
    lines += ["", "### 从TV分布可以直接观察到什么", ""]
    for arm in ("rkl", "fkl"):
        d = summary[summary.arm == arm].set_index("update")
        a, b = d.loc[0], d.loc[944]
        t = thresholds[(thresholds.arm == arm) & (thresholds["update"] == 944)].set_index("threshold")
        lines += [
            f"{arm.upper()}：token均值{a.mean_tv:.4f}→{b.mean_tv:.4f}，"
            f"中位数{a.p50:.6f}→{b.p50:.6f}，P99从{a.p99:.4f}降到{b.p99:.4f}。"
            f"u944时TV<.01位置占{100 * t.loc[0.01, 'token_share']:.2f}%，"
            f"TV≥.2位置占{100 * b.high_tv_share:.2f}%；"
            f"TV≥.2且RKL梯度L1<.1的联合位置占{100 * b.high_tv_weak_rkl_share:.3f}%。",
            "",
        ]
    lines += [
        "两个终态的P90相近，但RKL有更多非常低TV的位置，FKL的P99更低。"
        "两臂在不同TV区间呈现不同排序，不能用单个均值宣称完整分布在所有位置全面改善。"
        "u0的中位数远小于均值，说明大量近乎一致的位置与少量大差异位置共存，"
        "均值不是典型位置的误差；后期也保持明显长尾。"
        "FKL轨迹自身FKL下降而TV均值未低于本次u0值并不矛盾：度量不同，且题目与访问prefix也变了。"
        "题等权均值也单独展示，均值差异并非仅由token总数决定；"
        "仍不能由本实验隔离题目难度、历史分布与条件模型变化。",
    ]
    from .qwen_tv_diagnostics import section as diagnostics_section

    lines += ["", diagnostics_section()]
    lines += [
        "",
        "### TV读数的解释边界",
        "",
        "TV用于衡量完整条件分布需要重新分配多少概率质量；TV=.1表示两分布相差的质量为.1，"
        "不是10%的候选错误，也不是90%任务正确率。"
        "若第一轴选择TV，FKL logit L1=2TV是同一个量，不能再称第二个独立梯度维度。"
        "完整词表极端log-ratio贡献Tε尚未保存，不能由TV或KL标量反推出；"
        "当前先按TV刻画位置，未把它冒称为完整的三类机制分类。",
        "",
        "[阶段统计与联合比例](data/onpolicy-tv/summary.csv) · "
        "[阈值比例](data/onpolicy-tv/thresholds.csv) · "
        "[完整CDF](data/onpolicy-tv/cdf.csv) · [来源](data/onpolicy-tv/sources.json)。"
        "复算：`.venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.qwen_tv_report`。",
    ]
    return "\n".join(lines)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plan = json.loads((RUN / "plan.json").read_text())
    rows, bins, thresholds, cdfs, receipts, clouds = [], [], [], [], {}, {}
    grid = np.linspace(0, 1, 1001)
    for model in plan["models"]:
        name = model["name"]
        receipt_path = RUN / name / "forward-complete.json"
        receipt = json.loads(receipt_path.read_text())
        receipts[name] = digest(receipt_path)
        tvs, grads, qmeans, qthresholds, qbins = [], [], [], [], []
        rounded_above_one = 0
        for path, expected in receipt["shards"].items():
            if digest(path) != expected:
                raise ValueError(f"Committed shard changed: {path}")
            d = pd.read_parquet(path, columns=["f_l1", "r_l1"])
            tv = d.f_l1.to_numpy(dtype=np.float64) / 2
            grad = d.r_l1.to_numpy(dtype=np.float64)
            if not np.isfinite(tv).all() or not np.isfinite(grad).all() or tv.min() < 0 or tv.max() > 1.000001:
                raise ValueError(f"Invalid TV/gradient: {path}")
            # FP32 normalization can put a theoretical TV=1 a few ulps above one.
            rounded_above_one += int((tv > 1).sum())
            tv = np.minimum(tv, 1)
            tvs.append(tv)
            grads.append(grad)
            qmeans.append(tv.mean())
            qthresholds.append([(tv < t).mean() for t in THRESHOLDS])
            qbins.append(np.histogram(tv, EDGES)[0] / len(tv))
        if len(tvs) != 256:
            raise ValueError(f"Incomplete model cohort: {name}")
        tv, grad = np.concatenate(tvs), np.concatenate(grads)
        ident = dict(arm=model["arm"], update=model["update"])
        row = ident | dict(
            rounded_above_one=rounded_above_one,
            responses=len(tvs),
            tokens=len(tv),
            mean_tv=tv.mean(),
            question_mean_tv=np.mean(qmeans),
            p50=np.quantile(tv, 0.5),
            p90=np.quantile(tv, 0.9),
            p99=np.quantile(tv, 0.99),
            high_tv_weak_rkl_share=((tv >= 0.2) & (grad < 0.1)).mean(),
            high_tv_share=(tv >= 0.2).mean(),
        )
        rows.append(row)
        hist = np.histogram(tv, EDGES)[0]
        for i, label in enumerate(LABELS):
            bins.append(
                ident | dict(bin=label, token_share=hist[i] / len(tv), question_share=np.mean(qbins, axis=0)[i])
            )
        for i, threshold in enumerate(THRESHOLDS):
            thresholds.append(
                ident
                | dict(
                    threshold=threshold,
                    token_share=(tv < threshold).mean(),
                    question_share=np.mean(qthresholds, axis=0)[i],
                )
            )
        sorted_tv = np.sort(tv)
        cdfs.extend(
            ident | dict(tv=x, cdf=y)
            for x, y in zip(grid, np.searchsorted(sorted_tv, grid, side="right") / len(tv), strict=True)
        )
        if model["update"] in (0, 112, 944):
            clouds[(model["arm"], model["update"])] = (tv, grad)
        print(name, f"mean TV={tv.mean():.5f}", flush=True)
    summary, binned, threshold_data, cdf = map(pd.DataFrame, (rows, bins, thresholds, cdfs))
    if len(summary) != 20 or summary.tokens.sum() != 31072163:
        raise ValueError("Incomplete replay coverage")
    if not np.allclose(binned.groupby(["arm", "update"])[["token_share", "question_share"]].sum(), 1):
        raise ValueError("TV bins do not partition positions")
    for name, frame in [("summary", summary), ("bins", binned), ("thresholds", threshold_data), ("cdf", cdf)]:
        frame.to_csv(DATA / f"{name}.csv", index=False)

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        for update in SELECTED:
            d = cdf[(cdf.arm == arm) & (cdf["update"] == update)]
            ax.plot(d.tv, 100 * d.cdf, label=f"u{update}")
        ax.set(
            title=arm.upper(),
            xlabel="Full-vocabulary position TV",
            ylabel="Positions with TV <= x (%)",
            xlim=(0, 1),
            ylim=(0, 100),
        )
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, "cdf")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        updates = sorted(summary.loc[summary.arm == arm, "update"])
        bottom = np.zeros(len(updates))
        for label, color in zip(LABELS, plt.cm.viridis(np.linspace(0.1, 0.9, len(LABELS))), strict=True):
            d = binned[(binned.arm == arm) & (binned.bin == label)].sort_values("update")
            values = 100 * d.token_share.to_numpy()
            ax.bar(range(len(updates)), values, bottom=bottom, label=label, color=color)
            bottom += values
        ax.set(
            title=arm.upper(),
            xticks=range(len(updates)),
            xticklabels=updates,
            xlabel="Pre-rollout optimizer updates",
            ylabel="Positions (%)",
            ylim=(0, 100),
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6)
    save(fig, "bins")
    fig, axes = plt.subplots(2, 6, figsize=(20, 7), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, threshold in enumerate(THRESHOLDS):
            d = threshold_data[(threshold_data.arm == arm) & (threshold_data.threshold == threshold)].sort_values(
                "update"
            )
            ax = axes[i, j]
            ax.plot(d["update"], 100 * d.token_share, "o-", label="Token equal")
            ax.plot(d["update"], 100 * d.question_share, "--", label="Question equal")
            ax.set(
                title=f"{arm.upper()}: TV < {threshold}",
                xlabel="Pre-rollout updates",
                ylabel="Positions (%)",
                ylim=(0, 100),
            )
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    save(fig, "thresholds")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        d = summary[summary.arm == arm].sort_values("update")
        for metric in ("mean_tv", "p50", "p90", "p99"):
            ax.plot(d["update"], d[metric], "o-", label=metric)
        ax.set(
            title=arm.upper(), xlabel="Pre-rollout optimizer updates", ylabel="Full-vocabulary position TV", ylim=(0, 1)
        )
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, "trajectory")
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, update in enumerate((0, 112, 944)):
            tv, grad = clouds[(arm, update)]
            ax = axes[i, j]
            artist = ax.hexbin(
                np.maximum(tv, 1e-7),
                np.maximum(grad, 1e-7),
                xscale="log",
                yscale="log",
                extent=(-7, 0, -7, 2),
                gridsize=55,
                mincnt=1,
                norm=LogNorm(vmin=1, vmax=200000),
            )
            ax.axvline(0.2, ls="--", color="red", lw=0.8)
            ax.axhline(0.1, ls="--", color="red", lw=0.8)
            ax.set(title=f"{arm.upper()} u{update}", xlabel="Position TV", ylabel="RKL logit-gradient L1")
    fig.colorbar(artist, ax=axes, label="Positions per hexagon (log scale)", shrink=0.8)
    save(fig, "tv-rkl-gradient")
    (DATA / "sources.json").write_text(
        json.dumps(
            dict(
                plan=str(RUN / "plan.json"),
                plan_sha256=digest(RUN / "plan.json"),
                receipts=receipts,
                definition="TV = f_l1 / 2; full-vocabulary unweighted softmax distributions at each response position",
                source_sha256=digest(__file__),
                thresholds=THRESHOLDS,
                response_weighting="token equal and question equal",
                no_new_forward=True,
            ),
            indent=2,
        )
        + "\n"
    )
    from .qwen_loss_report import main as publish

    publish()


if __name__ == "__main__":
    main()
