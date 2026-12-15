# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Reconcile all long-run heldout deciles and observed optimizer gradients."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER as REPORT
from ..reuse_budget.loss_report_paths import rebase_links

ROOT = Path(__file__).resolve().parents[5]
TRAIN = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
OWNER = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
OUT = OWNER / "data/prefix-alignment/longrun-plateau"
FIG = OWNER / "figures/prefix-alignment"
COLORS = {"rkl": "#cf6c32", "fkl": "#147d92"}
SOURCES = {}


def read(path):
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def snapshots():
    reference = read(ROOT / "runs/prefix-budget-longrun-sweep-20261130/shared/qwen4bi-heldout-256-64.json")[
        "reference_source_counts"
    ]
    result, deciles, totals = {}, [], []
    for arm in COLORS:
        root = TRAIN / f"qwen4bi-{arm}-full-b256-r16"
        result[arm] = {}
        for outer in range(61):
            path = root / f"evaluation-256-64/events/outer-{outer:03d}/rkl.parquet"
            manifest = read(path.with_name("manifest.json"))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest["files"][path.name]["sha256"]:
                raise ValueError("Committed heldout file digest mismatch")
            SOURCES[str(path)] = digest
            d = pd.read_parquet(path).sort_values("id").set_index("id")
            if outer and (not d.index.equals(result[arm][0].index) or not d.tokens.equals(result[arm][0].tokens)):
                raise ValueError("Fixed history population changed")
            for bank, g in d.groupby("bank"):
                n = g.groupby("dataset").size().to_dict()
                weights = np.array([reference[x] / (sum(reference.values()) * n[x]) for x in g.dataset])
                d.loc[g.index, "weight"] = weights
                counts = np.stack(g.rkl_position_count)
                for metric in ("rkl", "fkl"):
                    sums = np.stack(g[f"{metric}_position_sum"])
                    if not np.allclose(sums.sum(1), g[f"{metric}_sum"], rtol=1e-8, atol=1e-7):
                        raise ValueError("Position contributions do not sum to row loss")
                    contributions = np.sum(weights[:, None] * sums / g.tokens.to_numpy()[:, None], axis=0)
                    total = float(contributions.sum())
                    official = manifest["metadata"]["metrics"][f"eval/{metric}_256_64/{bank}/all/question_mean"]
                    if not np.isclose(total, official, atol=1e-10):
                        raise ValueError("Population-weighted mean disagrees with recorded metric")
                    totals.append(dict(arm=arm, update=outer * 16, bank=bank, metric=metric, mean=total))
                    for k in range(10):
                        token_fraction = float(np.sum(weights * counts[:, k] / g.tokens))
                        deciles.append(
                            dict(
                                arm=arm,
                                update=outer * 16,
                                bank=bank,
                                metric=metric,
                                decile=k + 1,
                                contribution=contributions[k],
                                loss_share=contributions[k] / total,
                                token_fraction=token_fraction,
                            )
                        )
            result[arm][outer * 16] = d
    if not result["rkl"][0].index.equals(result["fkl"][0].index):
        raise ValueError("Arms have different fixed banks")
    phases = []
    for arm, states in result.items():
        for start, end in ((0, 160), (160, 480), (480, 960)):
            before, after = states[start], states[end]
            for bank, g in before.groupby("bank"):
                other = after.loc[g.index]
                for metric in ("rkl", "fkl"):
                    delta = (
                        np.stack(other[f"{metric}_position_sum"]) - np.stack(g[f"{metric}_position_sum"])
                    ) / g.tokens.to_numpy()[:, None]
                    weighted = delta * g.weight.to_numpy()[:, None]
                    phases.append(
                        dict(
                            arm=arm,
                            bank=bank,
                            metric=metric,
                            start=start,
                            end=end,
                            gain=float(-np.minimum(weighted, 0).sum()),
                            harm=float(np.maximum(weighted, 0).sum()),
                            net_reduction=float(-weighted.sum()),
                        )
                    )
    return pd.DataFrame(totals), pd.DataFrame(deciles), pd.DataFrame(phases)


def training():
    updates, deciles, summaries = [], [], []
    for arm in COLORS:
        path = TRAIN / f"qwen4bi-{arm}-full-b256-r16/metrics.jsonl"
        raw = path.read_bytes()
        SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
        merged = {}
        for line in raw.splitlines():
            item = json.loads(line)
            merged.setdefault(item["step"], {}).update(item["data"])
        applied = {u: d for u, d in merged.items() if d.get("optim/actor/update_applied")}
        if set(applied) != set(range(1, 961)):
            raise ValueError("Expected 960 observed applied updates")
        prefix = "full_kl" if arm == "rkl" else "full_forward_kl"
        for u, d in applied.items():
            updates.append(
                dict(
                    arm=arm,
                    update=u,
                    outer=(u - 1) // 16 + 1,
                    inner=(u - 1) % 16 + 1,
                    loss=d["optim/actor/loss"],
                    grad_preclip=d["optim/actor/grad_norm_preclip"],
                    lr=d["optim/actor/lr"],
                )
            )
            sums = [d[f"distill/{prefix}_position/p{k * 10:02d}_{(k + 1) * 10:02d}/sum"] for k in range(10)]
            counts = [d[f"distill/{prefix}_position/p{k * 10:02d}_{(k + 1) * 10:02d}/token_count"] for k in range(10)]
            for k in range(10):
                deciles.append(
                    dict(
                        arm=arm,
                        update=u,
                        outer=(u - 1) // 16 + 1,
                        inner=(u - 1) % 16 + 1,
                        decile=k + 1,
                        contribution=sums[k] / sum(counts),
                        loss_share=sums[k] / sum(sums),
                    )
                )
        for lo, hi in ((1, 160), (161, 480), (481, 960)):
            ds = [d for u, d in applied.items() if lo <= u <= hi]
            summaries.append(
                dict(
                    arm=arm,
                    start=lo,
                    end=hi,
                    updates=len(ds),
                    loss_median=float(np.median([d["optim/actor/loss"] for d in ds])),
                    grad_median=float(np.median([d["optim/actor/grad_norm_preclip"] for d in ds])),
                    clip_fraction=float(np.mean([d["optim/actor/grad_norm_preclip"] > 1 for d in ds])),
                    lr_range=[min(d["optim/actor/lr"] for d in ds), max(d["optim/actor/lr"] for d in ds)],
                )
            )
    return pd.DataFrame(updates), pd.DataFrame(deciles), summaries


def figures(totals, deciles, updates):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, metric in enumerate(("rkl", "fkl")):
        for col, bank in enumerate(("public_initial", "public_teacher")):
            ax = axes[row, col]
            for arm in COLORS:
                d = totals[(totals.arm == arm) & (totals.metric == metric) & (totals.bank == bank)]
                ax.plot(d["update"], d["mean"], color=COLORS[arm], label=arm.upper())
            ax.set_title(f"{bank}: {metric.upper()}")
            ax.set_xlabel("Applied updates (outer endpoints only)")
            ax.legend()
            ax.grid(alpha=0.2)
    finish(fig, "qwen-b256-heldout-plateau")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for row, arm in enumerate(COLORS):
        for col, bank in enumerate(("public_initial", "public_teacher")):
            d = deciles[
                (deciles.arm == arm)
                & (deciles.metric == arm)
                & (deciles.bank == bank)
                & deciles["update"].isin([0, 160, 480, 960])
            ]
            matrix = d.pivot(index="update", columns="decile", values="loss_share") * 100
            ax = axes[row, col]
            heat = ax.imshow(matrix.to_numpy(), aspect="auto", vmin=0, vmax=18, cmap="YlOrRd")
            ax.set_yticks(range(4), matrix.index.tolist())
            ax.set_xticks(range(10), [f"{i * 10}-{i * 10 + 10}" for i in range(10)], rotation=40)
            ax.set_title(f"{arm.upper()} training: own {arm.upper()}, {bank}")
            ax.set_ylabel("Applied updates")
            ax.set_xlabel("Relative response position (%)")
            for i in range(4):
                for j in range(10):
                    ax.text(j, i, f"{matrix.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
            fig.colorbar(heat, ax=ax, label="Heldout loss share (%)")
    finish(fig, "qwen-b256-loss-positions")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    for col, arm in enumerate(COLORS):
        d = updates[updates.arm == arm].sort_values("update")
        ax = axes[col]
        ax.plot(d["update"], d.grad_preclip, color=COLORS[arm], alpha=0.3, lw=0.7)
        ax.plot(
            d["update"],
            d.grad_preclip.rolling(32, min_periods=1).median(),
            color=COLORS[arm],
            label="32-update rolling median",
        )
        ax.axhline(1, color="black", ls="--", label="clip threshold=1")
        ax.set_yscale("log")
        ax.set_title(f"{arm.upper()}: observed full actor parameter gradient norm")
        ax.set_xlabel("Applied updates")
        ax.set_ylabel("Pre-clip L2 norm")
        ax.legend()
        ax.grid(alpha=0.2)
    finish(fig, "qwen-b256-parameter-gradients")


def finish(fig, stem):
    import matplotlib.pyplot as plt

    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=170)
    plt.close(fig)


def render():
    OUT.mkdir(parents=True, exist_ok=True)
    totals, deciles, phases = snapshots()
    updates, train_deciles, summaries = training()
    for name, data in (
        ("heldout", totals),
        ("positions", deciles),
        ("phase-changes", phases),
        ("updates", updates),
        ("training-positions", train_deciles),
    ):
        data.to_csv(OUT / f"{name}.csv", index=False)
    figures(totals, deciles, updates)
    lines = [
        "### 完整 batch256 长跑：位置构成与真实参数梯度",
        "",
        "本节覆盖两臂各 60 outer／960 applied updates，补全旧 outer34 快照的进度限制。"
        "固定 initial256／teacher64 仅在初始与 outer 结束读取，训练梯度复用已记录的 1920 次更新。"
        "按保存的 reference_source_counts 做数据集 population 加权、题内先除实际 token 数；"
        "逐题×decile 的贡献精确加总回巡检的 question_mean，不与历史短跑的纯题目等权均值混用。",
        "",
        "![完整长跑双 KL](figures/prefix-alignment/qwen-b256-heldout-plateau.png)",
        "",
        "| 训练目标／bank | 自身 KL：u0→u160→u480→u960 | 0→160 降低／每100 updates | 480→960 降低／每100 updates |",
        "| --- | --- | ---: | ---: |",
    ]
    for arm in COLORS:
        for bank in ("public_initial", "public_teacher"):
            s = totals[(totals.arm == arm) & (totals.metric == arm) & (totals.bank == bank)].set_index("update")["mean"]
            values = "→".join(f"{s[u]:.4f}" for u in (0, 160, 480, 960))
            lines.append(
                f"| {arm.upper()}／{bank} | {values} | {(s[0] - s[160]) / 1.6:.4f} | {(s[480] - s[960]) / 4.8:.4f} |"
            )
    lines += [
        "",
        "后期属于下降速度显著减慢，尚未完全不动。比较的是相同固定历史；当前 rollout 上的训练 loss "
        "还会受每个 outer 换题、历史与长度变化影响，不能把跨 batch 的训练曲线视为同一经验目标的收敛曲线。",
        "",
        "![初期与后期的 loss 位置份额](figures/prefix-alignment/qwen-b256-loss-positions.png)",
        "",
        "位置为每条完整回答的相对 decile，不是绝对第 1–10 个 token。每格是该位置段占总体 loss 的比例；"
        "它没有把每题的前 10% 与后 10% 直接按长度池化。较高份额只说明 loss 集中，不等于该段产生同比例参数梯度。",
        "",
        "| 目标／bank／u960 | 前30% loss份额 | 后30% loss份额 | 最大 decile 与份额 |",
        "| --- | ---: | ---: | --- |",
    ]
    for arm in COLORS:
        for bank in ("public_initial", "public_teacher"):
            d = deciles[
                (deciles.arm == arm) & (deciles.metric == arm) & (deciles.bank == bank) & (deciles["update"] == 960)
            ]
            peak = d.loc[d.loss_share.idxmax()]
            lines.append(
                f"| {arm.upper()}／{bank} | {100 * d[d.decile <= 3].loss_share.sum():.2f}% | "
                f"{100 * d[d.decile >= 8].loss_share.sum():.2f}% | "
                f"{int(peak.decile - 1) * 10}–{int(peak.decile) * 10}%：{100 * peak.loss_share:.2f}% |"
            )
    lines += [
        "",
        "逐题×decile 的后期改善与退步分别计量如下。分桶内部还可能继续抵消，"
        "所以这是该分辨率下的 gross gain/harm，不是逐 token 的全部改善／退步量。",
        "",
        "| 目标／bank（u480→960，自身 KL） | 改善量 | 退步量 | 净降低 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for arm in COLORS:
        d = phases[(phases.arm == arm) & (phases.metric == arm) & (phases.start == 480)]
        for r in d.itertuples():
            lines.append(f"| {arm.upper()}／{r.bank} | {r.gain:.5f} | {r.harm:.5f} | {r.net_reduction:.5f} |")
    lines += [
        "",
        "![全部已记录的参数梯度范数](figures/prefix-alignment/qwen-b256-parameter-gradients.png)",
        "",
        "| 方法／updates | 训练 loss 中位数 | 参数梯度 pre-clip L2 中位数 | 范数>1 比例 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in summaries:
        lines.append(
            f"| {r['arm'].upper()}／{r['start']}–{r['end']} | {r['loss_median']:.4f} | "
            f"{r['grad_median']:.4f} | {100 * r['clip_fraction']:.2f}% |"
        )
    lines += [
        "",
        "学习率全程为 1e-6，grad_clip=1。日志记录的是实际参与更新的全 actor 参数梯度 pre-clip 范数，"
        "不是 heldout logits 梯度；两个目标尺度不同，不用范数大小给方法排名。"
        "后期范数仍非零、更新全部 applied，因此不能把平台统称为全网络梯度消失或没有执行更新。"
        "范数也没有方向信息，仍不能区分 Jacobian 抵消、Adam 预条件、训练与 heldout 覆盖不足，或有限容量。",
        "",
        "本节复算代码：[qwen_longrun_plateau.py](../../../../research/studies/rkl_optimizers/qwen_longrun_plateau.py)；"
        "[全部分位置贡献](data/prefix-alignment/longrun-plateau/positions.csv)、"
        "[逐题×decile 阶段变化](data/prefix-alignment/longrun-plateau/phase-changes.csv)、"
        "[实际参数梯度记录](data/prefix-alignment/longrun-plateau/updates.csv)。",
        "",
    ]
    token_path = OUT / "token-section.md"
    if token_path.exists():
        lines += [token_path.read_text(), ""]
    component_path = OUT / "component-section.md"
    if component_path.exists():
        lines += [component_path.read_text(), ""]
    from ..reuse_budget.loss_report_paths import report_input

    target = report_input("training.md")
    text = target.read_text()
    start, end = "<!-- longrun-plateau:complete -->", "<!-- /longrun-plateau:complete -->"
    section = start + "\n\n" + "\n".join(lines) + "\n" + end
    section = rebase_links(section, OWNER / "prefix-alignment.md", REPORT / "training.md")
    if start in text:
        before, tail = text.split(start, 1)
        _, after = tail.split(end, 1)
        text = before + section + after
    else:
        marker = "## 从现有归因走向机制检验"
        before, after = text.split(marker, 1)
        text = before + section + "\n\n" + marker + after
    target.write_text(text)
    from ..reuse_budget.loss_report_paths import annotate_figures

    annotate_figures(target)
    (OUT / "sources.json").write_text(
        json.dumps(
            {
                "inputs": SOURCES,
                "training_summary": summaries,
                "checks": [
                    "all122 committed file digests",
                    "all row sums",
                    "all244 population-weighted heldout metrics",
                    "all1920 applied updates",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    print("heldout, positions and actual gradients reconciled", flush=True)


if __name__ == "__main__":
    render()
