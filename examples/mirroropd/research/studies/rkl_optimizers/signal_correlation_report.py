# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-stratified correlations of equal-token cumulative-signal cuts."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..reuse_budget.prefix_signal_report import calibrate, cuts
from ..reuse_budget.topk_signal_report import groups

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runs/prefix-budget-followup-20261201"
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
SIGNALS = ("S", "P", "Z", "C", "R", "KL", "Top16")


def matrix(values, *, rank=False, groups_=None, lengths=None):
    """Correlate response observations; optionally remove checkpoint/length effects.

    Spearman ranks are computed within each checkpoint before demeaning in the
    stratified result. Partial Pearson removes group indicators and log length.
    Constant columns are undefined and encoded as null, never manufactured zero.
    """
    x = np.asarray(values, dtype=float).copy()
    if rank:
        if groups_ is None:
            x = np.apply_along_axis(rankdata, 0, x)
        else:
            for group in np.unique(groups_):
                at = np.asarray(groups_) == group
                x[at] = np.apply_along_axis(rankdata, 0, x[at])
    if groups_ is not None:
        design = np.column_stack([np.asarray(groups_) == group for group in np.unique(groups_)]).astype(float)
        if lengths is not None:
            design = np.column_stack((design, np.log(np.asarray(lengths))))
        x -= design @ np.linalg.lstsq(design, x, rcond=None)[0]
    centered = x - x.mean(0)
    norms = np.linalg.norm(centered, axis=0)
    denominator = norms[:, None] * norms[None, :]
    out = np.divide(
        centered.T @ centered, denominator, out=np.full(denominator.shape, np.nan), where=denominator > 1e-10
    )
    return [[float(v) if np.isfinite(v) else None for v in row] for row in out]


def correlations(values, labels, lengths):
    return dict(
        pearson=matrix(values),
        spearman=matrix(values, rank=True),
        within_checkpoint_pearson=matrix(values, groups_=labels),
        within_checkpoint_rank_correlation=matrix(values, rank=True, groups_=labels),
        partial_pearson_checkpoint_loglength=matrix(values, groups_=labels, lengths=lengths),
    )


def pairwise_masks(selected):
    """Compare actual retained position sets; each row is a distinct response."""
    x = np.asarray(selected, dtype=np.int64)
    intersection = np.minimum(x[:, :, None], x[:, None, :]).sum(0)
    union = np.maximum(x[:, :, None], x[:, None, :]).sum(0)
    return dict(
        prefix_jaccard=np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union > 0).tolist(),
        mean_absolute_cut_difference=np.abs(x[:, :, None] - x[:, None, :]).mean(0).tolist(),
    )


def save(fig, name):
    fig.savefig(DOC / "figures" / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(DOC / "figures" / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def heatmaps(results, metric, name):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    entries = [
        (
            key,
            (value["cumulative_total_correlations"] if metric == "cumulative_total" else value["hard"]["512"][metric])[
                "spearman"
            ],
        )
        for key, value in results["batches"].items()
    ]
    entries += [
        (
            "Qwen pooled (within checkpoint)",
            (
                results["pooled"]["Qwen"]["cumulative_total_correlations"]
                if metric == "cumulative_total"
                else results["pooled"]["Qwen"]["hard"]["512"][metric]
            )["within_checkpoint_rank_correlation"],
        ),
        (
            "All pairs (within group; descriptive)",
            (
                results["pooled"]["All"]["cumulative_total_correlations"]
                if metric == "cumulative_total"
                else results["pooled"]["All"]["hard"]["512"][metric]
            )["within_checkpoint_rank_correlation"],
        ),
    ]
    for ax, (label, values) in zip(axes.flat, entries, strict=True):
        values = np.array(values, dtype=float)
        image = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set(title=label, xticks=range(7), yticks=range(7), xticklabels=SIGNALS, yticklabels=SIGNALS)
        for i in range(7):
            for j in range(7):
                v = values[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}" if np.isfinite(v) else "NA",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.65 else "black",
                )
    fig.colorbar(image, ax=axes, shrink=0.7, label="Response-level rank correlation (fixed [-1,1] scale)")
    title = (
        "Full-path raw cumulative totals"
        if metric == "cumulative_total"
        else f"R512-matched hard cuts: {metric.replace('_', ' ')}"
    )
    fig.suptitle(title)
    save(fig, name)


def main():
    sources = [
        ("JustRL", SOURCE / "top16-signal-priority/justrl-replay"),
        ("Qwen", SOURCE / "qwen4bi-full5-signals-top16/checkpoints/prefix-statistics"),
    ]
    results = dict(
        signals=SIGNALS,
        batches={},
        pooled={},
        input_sha256={},
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol="Each checkpoint independently matches its same-rollout hard"
        " R128/R512/R1024 token total; nearest feasible shared nonnegative B; first"
        " strict crossing excluded",
        observation="one complete response; no token averaging in cumulative signals",
        pooling="Keep pair results primary; all-pair pool is descriptive. Within-checkpoint"
        " rank correlation ranks within groups then removes group means.",
    )
    for pair, source in sources:
        inputs = sorted(source.glob("rows/*.npz")) or sorted(source.glob("outer-*/*/statistics.parquet"))
        results["input_sha256"].update(
            {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        )
        for name, rows in groups(source):
            if len(rows) != (48 if pair == "JustRL" else 64):
                raise ValueError("Incomplete capture group")
            key = f"{pair} initial" if pair == "JustRL" else f"Qwen u{(int(name.split('-')[-1]) - 1) * 16:02d}"
            lengths, paths, endpoints = [], {s: [] for s in SIGNALS}, []
            for _, d in rows:
                nll = -np.asarray(d["teacher_logprob"], dtype=float)
                u = np.maximum(nll - d["entropy"], 0)
                increments = dict(
                    S=nll,
                    P=u,
                    Z=u - d["expected_teacher"],
                    C=np.maximum(u - d["expected_teacher"], 0),
                    R=np.maximum(d["expected_delta"], 0),
                    KL=np.maximum(d["rkl"], 0),
                    Top16=(d["topk_intersection_k16"] < 16 * 0.7).astype(float),
                )
                lengths.append(len(nll))
                endpoints.append([float(increments[s].sum()) for s in SIGNALS])
                for s in SIGNALS:
                    if not np.isfinite(increments[s]).all():
                        raise ValueError(f"Nonfinite cost: {key}/{s}")
                    paths[s].append(np.maximum.accumulate(np.cumsum(increments[s], dtype=float)))
            lengths = np.array(lengths)
            batch = dict(
                pair=pair,
                n=len(rows),
                ids=[i for i, _ in rows],
                lengths=lengths.tolist(),
                cumulative_totals=endpoints,
                cumulative_total_correlations=correlations(endpoints, [key] * len(rows), lengths),
                hard={},
            )
            for budget in (128, 512, 1024):
                reference = cuts(paths["R"], budget)
                target = int(reference.sum())
                matched, thresholds, residuals = [], {}, {}
                for s in SIGNALS:
                    threshold, selected = (float(budget), reference) if s == "R" else calibrate(paths[s], target)
                    matched.append(selected)
                    thresholds[s], residuals[s] = threshold, int(selected.sum()) - target
                selected = np.column_stack(matched)
                fraction = selected / lengths[:, None]
                delta = selected - reference[:, None]
                batch["hard"][str(budget)] = dict(
                    pairwise_masks=pairwise_masks(selected),
                    target_tokens=target,
                    target_fraction=target / int(lengths.sum()),
                    thresholds=thresholds,
                    residual_tokens=residuals,
                    cuts=selected.tolist(),
                    retained_fraction_values=fraction.tolist(),
                    retained_length=correlations(selected, [key] * len(rows), lengths),
                    retained_fraction=correlations(fraction, [key] * len(rows), lengths),
                    mae_from_R=dict(zip(SIGNALS, np.abs(delta).mean(0).tolist(), strict=True)),
                    prefix_jaccard_with_R={
                        s: float(
                            np.minimum(selected[:, i], reference).sum()
                            / max(1, np.maximum(selected[:, i], reference).sum())
                        )
                        for i, s in enumerate(SIGNALS)
                    },
                )
            results["batches"][key] = batch
    for pool in ("JustRL", "Qwen", "All"):
        batches = [(key, b) for key, b in results["batches"].items() if pool == "All" or b["pair"] == pool]
        labels = np.concatenate([[key] * b["n"] for key, b in batches])
        lengths = np.concatenate([b["lengths"] for _, b in batches])
        totals = np.concatenate([b["cumulative_totals"] for _, b in batches])
        data = dict(n=len(lengths), cumulative_total_correlations=correlations(totals, labels, lengths), hard={})
        for budget in ("128", "512", "1024"):
            selected = np.concatenate([b["hard"][budget]["cuts"] for _, b in batches])
            data["hard"][budget] = dict(
                pairwise_masks=pairwise_masks(selected),
                retained_length=correlations(selected, labels, lengths),
                retained_fraction=correlations(selected / lengths[:, None], labels, lengths),
            )
        results["pooled"][pool] = data
    (DOC / "data/signal-correlations.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    heatmaps(results, "retained_length", "signal-correlations-length")
    heatmaps(results, "retained_fraction", "signal-correlations-fraction")
    heatmaps(results, "cumulative_total", "signal-correlations-totals")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
    for ax, pair in zip(axes, ("JustRL", "Qwen"), strict=True):
        values = np.array(results["pooled"][pair]["hard"]["512"]["pairwise_masks"]["prefix_jaccard"])
        im = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
        ax.set(
            title=f"{pair}: actual retained-token overlap",
            xticks=range(7),
            yticks=range(7),
            xticklabels=SIGNALS,
            yticklabels=SIGNALS,
        )
        for i in range(7):
            for j in range(7):
                ax.text(
                    j,
                    i,
                    f"{100 * values[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if values[i, j] > 0.65 else "black",
                )
    fig.colorbar(im, ax=axes, label="Prefix-token Jaccard (fixed [0,1] scale)", shrink=0.8)
    save(fig, "signal-correlations-overlap")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, pair in enumerate(("JustRL", "Qwen")):
        for key, batch in results["batches"].items():
            if batch["pair"] != pair:
                continue
            selected = np.array(batch["hard"]["512"]["cuts"])
            for col, s in enumerate(("S", "P", "Top16")):
                axes[row, col].scatter(selected[:, 4], selected[:, SIGNALS.index(s)], s=15, alpha=0.7, label=key)
                axes[row, col].set(
                    xlabel="R512 retained tokens", ylabel=f"{s} matched retained tokens", title=f"{pair}: {s} vs R"
                )
        for ax in axes[row]:
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
            limits = [min(*ax.get_xlim(), *ax.get_ylim()), max(*ax.get_xlim(), *ax.get_ylim())]
            ax.plot(limits, limits, "--", color="gray", lw=0.7)
    save(fig, "signal-correlations-scatter")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    qwen = [b for b in results["batches"].values() if b["pair"] == "Qwen"]
    x = [0, 16, 32, 48, 64]
    for s in ("S", "P", "Z", "KL", "Top16"):
        index = SIGNALS.index(s)
        axes[0].plot(x, [b["hard"]["512"]["retained_length"]["spearman"][index][4] for b in qwen], "o-", label=s)
        axes[1].plot(x, [b["hard"]["512"]["retained_fraction"]["spearman"][index][4] for b in qwen], "o-", label=s)
        axes[2].plot(x, [b["hard"]["512"]["mae_from_R"][s] for b in qwen], "o-", label=s)
    for ax, title, unit in zip(
        axes,
        ("Retained length vs R", "Retained fraction vs R", "Cut disagreement vs R"),
        ("Spearman rho", "Spearman rho", "Mean absolute tokens"),
        strict=True,
    ):
        ax.set(title=title, xlabel="Student optimizer step before capture", ylabel=unit)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    save(fig, "signal-correlations-checkpoints")
    publish(results)
    for key, batch in results["batches"].items():
        hard = batch["hard"]["512"]
        print(
            key, "target", hard["target_fraction"], "S B", hard["thresholds"]["S"], "residuals", hard["residual_tokens"]
        )
        print(
            "rho length S/P/Z/KL/Top16 vsR",
            [hard["retained_length"]["spearman"][SIGNALS.index(s)][4] for s in ("S", "P", "Z", "KL", "Top16")],
        )


def publish(results):
    lines = [
        "## 等总保留量后的相关性：逐 checkpoint 与合并",
        "",
        "本节将每个信号分别校准到同批 R512 总量，比较逐回答截点；符号与匹配方法见前文。",
        "",
        "每个 capture batch 各自用同轨迹 R512 的 token 总量拟合共享非负阈值；128/1024 敏感性结果保存在 JSON。"
        "没有逐回答拟合或拆分并列事件，离散阈值的实际匹配残差也保留。统计单位是一条完整回答，信号在位置方向始终求和。",
        "",
        "### 各 checkpoint：哪些信号接近 R",
        "",
        "| 模型 / capture 前 update | n | R512 保留率 | S 匹配 B | ρ(S,R) 长度 | ρ(P,R) 长度 |"
        " ρ(Z,R) 长度 | ρ(KL,R) 长度 | ρ(Top16,R) 长度 | ρ(S,R) 保留比例 | S−R 截点 MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, batch in results["batches"].items():
        h = batch["hard"]["512"]
        rhos = [h["retained_length"]["spearman"][SIGNALS.index(s)][4] for s in ("S", "P", "Z", "KL", "Top16")]
        lines.append(
            f"| {key} | {batch['n']} | {h['target_fraction']:.2%} | {h['thresholds']['S']:.1f} | "
            + " | ".join(f"{r:.3f}" for r in rhos)
            + f" | {h['retained_fraction']['spearman'][0][4]:.3f} | {h['mae_from_R']['S']:.1f} |"
        )
    lines += [
        "",
        "### 合并时点：去除组间变化后还剩多少相关性",
        "",
        "| 合并范围 | n | S/R 长度 Pearson / Spearman | 组内 rank 相关 | 控制 checkpoint 与 log"
        " 完整长度的 partial Pearson | S/R 保留比例 Spearman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, pool in results["pooled"].items():
        a = pool["hard"]["512"]["retained_length"]
        b = pool["hard"]["512"]["retained_fraction"]
        lines.append(
            f"| {key} | {pool['n']} | {a['pearson'][0][4]:.3f} / {a['spearman'][0][4]:.3f} | "
            f"{a['within_checkpoint_rank_correlation'][0][4]:.3f} | "
            f"{a['partial_pearson_checkpoint_loglength'][0][4]:.3f} | {b['spearman'][0][4]:.3f} |"
        )

    lines += [
        "",
        "### 两两比较：排序接近是否意味着监督位置相同",
        "",
        "下表的 ρ 是各 checkpoint 内取秩再去组均值的相关性；Jaccard 和 MAE 使用实际 mask。"
        "Qwen 合并保持各批独立校准，Jaccard 按 token 集合汇总，MAE 按回答汇总。",
        "",
        "| 信号对 | JustRL 组内 ρ | JustRL Jaccard | JustRL MAE | Qwen 组内 ρ | Qwen Jaccard | Qwen MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for left, right in (("P", "C"), ("S", "P"), ("R", "KL"), ("Z", "R"), ("S", "R"), ("Top16", "R")):
        i, j = SIGNALS.index(left), SIGNALS.index(right)
        cells = []
        for pair in ("JustRL", "Qwen"):
            h = results["pooled"][pair]["hard"]["512"]
            rho = h["retained_length"]["within_checkpoint_rank_correlation"][i][j]
            overlap = h["pairwise_masks"]["prefix_jaccard"][i][j]
            mae = h["pairwise_masks"]["mean_absolute_cut_difference"][i][j]
            cells += [f"{rho:.3f}", f"{overlap:.2%}", f"{mae:.1f}"]
        lines.append(f"| {left} / {right} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "等总量后，Qwen 的 S/R 长度排序高度相关，但 update64 降到 0.810；P 和 KL 多数时点更接近 R。"
        "JustRL 的 S/R 长度相关仅 0.725，不能套用 Qwen 的结论。"
        "S/R 截点 MAE 在 Qwen 为 75–227 tokens，JustRL 为 555 tokens；高相关仍有分配差异。"
        "保留比例相关性更高，但共享完整长度分母本身也会制造相关，因此它不能单独作为去长度混杂的证据。",
        "",
        "组内 rank 相关先在各 checkpoint 内取秩再去组均值，合并仍按回答数加权。"
        "partial Pearson 是线性残差诊断，不证明因果。"
        "相关高不代表截点相同，因此同时保留 MAE 和 prefix Jaccard；完整回答长度限制可能造成共同饱和。没有把两个 pair"
        " 混为同一模型的训练轨迹，All 仅作描述。",
        "",
        "### 图解：先看截点，再看累计总量",
        "",
        "长度矩阵回答哪些规则会把相同回答排在前面；散点显示它们是否接近相同截点。",
        "",
        "![各 checkpoint 与组内合并的等量截断长度相关矩阵](figures/signal-correlations-length.png)",
        "",
        "![实际保留位置的 Jaccard 矩阵](figures/signal-correlations-overlap.png)",
        "",
        "Jaccard 直接比较同一回答的 token 位置集合，比相关系数更直接地衡量两套训练 mask 是否相同。",
        "",
        "![保留比例相关矩阵](figures/signal-correlations-fraction.png)",
        "",
        "完整累计终值可能主要反映回答长度；Qwen S/R 终值 Spearman 为 0.982–0.993，"
        "明显高于若干时点的截点相关。这不能代替对预算边界的比较。",
        "",
        "![完整回答累计终值的相关矩阵，未做截断](figures/signal-correlations-totals.png)",
        "",
        "![相同回答的截点散点](figures/signal-correlations-scatter.png)",
        "",
        "![Qwen 不同 checkpoint 的相关性与截点差异](figures/signal-correlations-checkpoints.png)",
        "",
        "现有逐 token 数据只覆盖 JustRL 初始 48 条回答和 Qwen 独立 full5 诊断的五批各 64 条。Qwen 的"
        " checkpoint 时点是采集前 update 0/16/32/48/64，不是这些 outer 更新后的 16/32/48/64/80。"
        "各批不是相同问题的重复测量，不能把趋势完全归因于模型更新，也不能由相关性推出最终数学准确率。",
        "",
        "[完整相关矩阵与逐回答截点](data/signal-correlations.json)另含累计终值 Pearson /"
        " Spearman、保留比例、去 checkpoint 均值、控制 log 长度、三档预算及全部匹配残差。复算：",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-vllm028/bin/python -m"
        " examples.mirroropd.research.studies.rkl_optimizers.signal_correlation_report",
        "```",
        "",
    ]
    path = DOC / "signal-comparison.md"
    text = path.read_text()
    start, end = "<!-- signal-correlations:start -->", "<!-- signal-correlations:end -->"
    block = start + "\n" + "\n".join(lines) + "\n" + end
    if start in text:
        text = text[: text.index(start)] + block + text[text.index(end) + len(end) :]
    else:
        text += "\n" + block + "\n"
    path.write_text(text)


if __name__ == "__main__":
    main()
