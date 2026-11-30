# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare completed nonzero-LR prefix pilots on their common full held-out batch."""

import argparse
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(sources, output):
    results = []
    identity = None
    for source in sources:
        result = json.loads(source.read_text())
        if not result.get("complete") or not result.get("weight_change_verified_all_ranks"):
            raise ValueError(f"Training run has no completed weight-change receipt: {source}")
        current = (
            result["source"],
            tuple(result["train_ids"]),
            tuple(result["heldout_ids"]),
            result["lr"],
            result["seed"],
        )
        if identity is None:
            identity = current
        if identity != current:
            raise ValueError("Compare only matched source, split, learning rate and seed")
        training = [r for r in result["records"] if r["phase"] == "train"]
        heldout = [r for r in result["records"] if r["phase"] == "heldout"]
        if len(training) != result["applied_updates"] or not heldout or heldout[0]["step"] != 0:
            raise ValueError("Missing initial held-out or applied-update coverage")
        cumulative = 0
        points = []
        for row in result["records"]:
            cumulative += row["seconds"]
            if row["phase"] == "heldout":
                points.append(dict(step=row["step"], seconds=cumulative, loss=row["loss"]))
        results.append(
            dict(
                source=str(source),
                rule=result["rule"],
                budget=result["budget"],
                retained_fraction=result["retained_tokens"] / result["full_tokens"],
                retained_tokens=result["retained_tokens"],
                full_tokens=result["full_tokens"],
                applied_updates=result["applied_updates"],
                initial_rkl=heldout[0]["loss"],
                final_rkl=heldout[-1]["loss"],
                relative_reduction=1 - heldout[-1]["loss"] / heldout[0]["loss"],
                train_seconds=sum(r["seconds"] for r in training),
                measured_update_readout_seconds=cumulative,
                points=points,
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    results.sort(key=lambda r: (-1 if r["rule"] == "full" else r["budget"], r["rule"] == "matched_fixed"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    colors = {128: "#4e79a7", 512: "#59a14f", 2048: "#e15759"}
    for row in results:
        full, fixed = row["rule"] == "full", row["rule"] == "matched_fixed"
        label = "Full" if full else f"Fixed ≈ R{row['budget']:g} tokens" if fixed else f"R budget {row['budget']:g}"
        color = "#303b4a" if full else colors.get(row["budget"], "#b07aa1")
        marker = "D" if fixed else "o"
        style = dict(label=label, color=color, marker=marker, linestyle="--" if fixed else "-")
        axes[0].plot([p["step"] for p in row["points"]], [p["loss"] for p in row["points"]], **style)
        axes[1].plot([p["seconds"] for p in row["points"]], [p["loss"] for p in row["points"]], **style)
        axes[2].scatter(
            row["retained_fraction"], row["relative_reduction"] * 100, label=label, color=color, marker=marker, s=70
        )
    axes[0].set(
        xlabel="Applied optimizer updates", ylabel="Common full-trajectory held-out RKL", title="Learning per update"
    )
    axes[1].set(xlabel="Update + readout wall time (s)", ylabel="Same held-out RKL", title="Learning per measured time")
    axes[2].set(
        xlabel="Retained training tokens / full tokens",
        ylabel="Held-out RKL reduction (%)",
        title="Signal vs shortening",
    )
    improvements = [r["relative_reduction"] * 100 for r in results]
    axes[2].set_ylim(min(0, min(improvements) * 1.15), max(1, max(improvements) * 1.15))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Frozen-batch pilot | nonzero LR | excludes original rollout and weight sync")
    fig.savefig(output / "prefix-training.png", dpi=180)
    plt.close(fig)
    report = dict(scope=__doc__, comparisons=results)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def publish(report, output, document, assets, name):
    """Publish one owned result block; leave other experiment writers untouched."""
    from examples.mirroropd.benchmarks.gpu_scheduling.campaign import canonical_block

    assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output / "prefix-training.png", assets / f"{name}.png")
    shutil.copy2(output / "summary.json", assets / f"{name}.json")
    relative = Path(os.path.relpath(assets, document.parent)).as_posix()
    begin, end = f"<!-- BEGIN {name.upper()} -->", f"<!-- END {name.upper()} -->"
    lines = [
        begin,
        "",
        "| 规则 | 预算 | 保留 token | 初始 / 最终共同 RKL | RKL 降幅 | 更新秒数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["comparisons"]:
        budget = "—" if row["rule"] == "full" else f"{row['budget']:g}"
        lines.append(
            f"| {row['rule']} | {budget} | {row['retained_tokens']}/{row['full_tokens']} "
            f"| {row['initial_rkl']:.5f} / {row['final_rkl']:.5f} "
            f"| {row['relative_reduction']:.2%} | {row['train_seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"![冻结 batch 截断训练对照]({relative}/{name}.png)",
            "",
            "**读图说明。** 同一初始权重、训练/留出 prompt 分区、学习率和 seed，"
            "全部运行已验证实际更新与八 rank 权重变化。左图按实际更新数比较共同完整轨迹 RKL，"
            "中图只计更新和共同 readout 秒数，右图比较保留量与 RKL 降幅；固定长度按总保留 token 匹配。"
            "计时排除原始生成、评分、冷初始化、保存和生产权重同步；曲线不代表完整训练吞吐。"
            f"单批次、单 seed 无置信区间，RKL 不等于任务准确率。[逐点数据]({relative}/{name}.json)。",
            "",
            end,
        ]
    )
    text = document.read_text()
    if (begin in text) != (end in text):
        raise ValueError("Unpaired training result markers")
    block = canonical_block("\n".join(lines), str(document.resolve()))
    if begin in text:
        before, rest = text.split(begin, 1)
        _, after = rest.split(end, 1)
        text = before + block + after
    else:
        raise ValueError("Insert the training block at its authored location before publishing")
    temporary = document.with_suffix(".training.tmp")
    temporary.write_text(text)
    temporary.replace(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--document", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--name", default="prefix-training-g1")
    args = parser.parse_args()
    report = analyze(args.source, args.output)
    if args.document:
        if args.assets is None:
            parser.error("--document requires --assets")
        publish(report, args.output, args.document, args.assets, args.name)


if __name__ == "__main__":
    main()
