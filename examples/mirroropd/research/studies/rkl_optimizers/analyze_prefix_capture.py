# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyze real Power25 weights, mass, ESS and same-scorer drift."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/power25-prefix-distribution"


def ess_fraction(logs):
    weights = np.exp(logs - np.max(logs))
    return float(weights.sum() ** 2 / (np.square(weights).sum() * len(weights)))


def analyze(root):
    figures = DOC / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for origin in (0, 160):
        run = root / f"power25_from{origin}"
        base = {}
        for inner in range(32):
            depth, logs, applied, calibrated, at512 = [], [], [], [], []
            folder = run / "prefix-traces" / f"before-update-{origin + inner:06d}"
            files = sorted(folder.glob("*.npz"))
            if len(files) != 64:
                raise ValueError(f"Incomplete batch: {folder}")
            for file in files:
                with np.load(file) as d:
                    log_weights = d["log_omega"].copy()
                    a = d["applied_weight_fp32"].astype(float)
                if inner == 0:
                    base[file.stem] = log_weights
                if not np.isfinite(log_weights).all() or not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite prefix capture: {file}")
                depth.append(np.arange(len(log_weights)))
                logs.append(log_weights)
                applied.append(a)
                calibrated.append(log_weights - base[file.stem])
                if len(log_weights) > 512:
                    at512.append(log_weights[512])
            depth, logs, applied, calibrated = map(np.concatenate, [depth, logs, applied, calibrated])
            row = dict(
                origin=origin,
                inner=inner,
                prefixes=len(logs),
                mean_response_length=len(logs) / 64,
                raw_log10_quantiles=np.quantile(logs / np.log(10), [0.1, 0.5, 0.9]).tolist(),
                calibrated_log10_quantiles=np.quantile(calibrated / np.log(10), [0.1, 0.5, 0.9]).tolist(),
                applied_mean=float(applied.mean()),
                applied_second_moment=float(np.square(applied).mean()),
                applied_ess_fraction=float(applied.sum() ** 2 / (np.square(applied).sum() * len(applied))),
                raw_ess_fraction=ess_fraction(logs),
                applied_zero_fraction=float(np.mean(applied == 0)),
                fraction_raw_below_001=float(np.mean(logs < np.log(0.01))),
                fraction_raw_above_1=float(np.mean(logs > 0)),
                unweighted_mean_depth=float(depth.mean()),
                weighted_mean_depth=float(np.sum(depth * applied) / applied.sum()),
                depth512_n=len(at512),
                depth512_raw_ess_fraction=ess_fraction(np.array(at512)),
                depth512_applied_ess_fraction=ess_fraction(np.array(at512) / 4),
            )
            rows.append(row)
        print(f"Analyzed origin{origin}", flush=True)
    (DOC / "summary.json").write_text(json.dumps(dict(rows=rows), indent=2) + "\n")
    aligned = all(r["applied_mean"] == 1 and r["raw_log10_quantiles"] == [0, 0, 0] for r in rows if r["inner"] == 0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), constrained_layout=True)
    for index, origin in enumerate((0, 160)):
        subset = [r for r in rows if r["origin"] == origin]
        x = [r["inner"] for r in subset]
        for key, color, label in [
            ("raw_log10_quantiles", "#2477b3", "Actual current / behavior"),
            ("calibrated_log10_quantiles", "#d98229", "Same-scorer current / inner0"),
        ]:
            q = np.array([r[key] for r in subset])
            axes[index, 0].plot(x, q[:, 1], color=color, label=label)
            axes[index, 0].fill_between(x, q[:, 0], q[:, 2], alpha=0.15, color=color)
        axes[index, 0].set(title=f"Origin{origin}: median and P10-P90", ylabel="Log10 prefix ratio")
        axes[index, 1].plot(x, [r["applied_mean"] for r in subset], label="Mean applied weight")
        axes[index, 1].plot(
            x,
            [r["weighted_mean_depth"] / r["unweighted_mean_depth"] for r in subset],
            label="Weighted / unweighted mean depth",
        )
        axes[index, 1].set(title="Applied mass and relative depth", ylabel="Ratio / mean weight")
        axes[index, 2].plot(x, [r["raw_ess_fraction"] for r in subset], label="Raw omega")
        axes[index, 2].plot(x, [r["applied_ess_fraction"] for r in subset], label="Applied omega^0.25")
        axes[index, 2].set(title="Observed-token pooled ESS / N", ylabel="ESS fraction", ylim=(0, 1.05))
    for ax in axes.flat:
        ax.set_xlabel("Inner (before update)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"weight-evolution.{ext}", dpi=180)
    plt.close(fig)
    for stem in ("raw-omega-ecdf", "prefix-scatter-origin0", "prefix-scatter-origin160"):
        for ext in ("png", "pdf"):
            shutil.copyfile(root / "figures" / f"{stem}.{ext}", figures / f"{stem}.{ext}")
    text = [
        "# Power25 的真实 prefix 权重分布",
        "",
        "## 实际设置",
        "",
        "Qwen3-1.7B 学生、Qwen3-4B-Instruct-2507 教师，full-vocab reverse KL。分别从初始模型与公共"
        "checkpoint160开始；160分支恢复原生optimizer。各新生成64条响应，固定这批rollout复用32次。"
        "Power alpha=0.25，不做batch normalization或clipping。每次更新核验initial256+teacher64；"
        "每分支实际应用32次更新、读出33个状态。此次是新采样诊断，不是历史rollout重现。",
        "",
        "prefix排除当前token，深度0为空前缀。原始比值 omega=exp(sum(log current−log behavior))，"
        "实际权重=omega^0.25。每分支2048个逐响应文件，记录原始log比值和实际FP32权重。",
        "",
        "## 分布、质量与深度",
        "",
        "![权重随inner变化](figures/weight-evolution.png)",
        "",
        "阴影为全部实际token-prefix的P10–P90，曲线为中位数；长回答贡献更多prefix，邻接prefix相关。"
        "同评分器比值由实际log omega减去该响应inner0的log omega得到，隔离后续参数更新的漂移；"
        "它不能替换训练实际使用的current/behavior权重。",
        "",
        (
            "本次采用修复后的GPU RoPE重建路径；两个起点的inner0逐prefix log omega均为0、实际权重全为1。"
            "因此实际比值与同评分器比值重合，后续变化不混入旧CPU-cache的初始评分失配。"
            "本页已替换为此次新采样结果，旧采集的原始证据仍保留；两次采样不同，不是训练效果的配对消融。"
            if aligned
            else "inner0不全为1说明采样/评分链路已存在差异，不能把所有衰减归因于训练；"
            "该历史采集受CPU RoPE缓存失配影响，不能替代修复后的新采样结果。"
        ),
        "",
        "| 起点 | Inner | 原始log10比值P10/中位/P90 | 实际权重均值 | 二阶矩 | Raw ESS/N | Applied ESS/N | "
        "未加权/加权平均prefix深度 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        if r["inner"] not in (0, 7, 15, 31):
            continue
        q = "/".join(f"{v:.2f}" for v in r["raw_log10_quantiles"])
        text.append(
            f"| {r['origin']} | {r['inner']} | {q} | {r['applied_mean']:.4f} | "
            f"{r['applied_second_moment']:.4f} | {r['raw_ess_fraction']:.4f} | "
            f"{r['applied_ess_fraction']:.4f} | {r['unweighted_mean_depth']:.0f}/{r['weighted_mean_depth']:.0f} |"
        )
    text += [
        "",
        "ESS=(sum w)^2/sum(w^2)，raw使用log域稳定计算的exp(log omega)，applied使用实际记录的FP32权重。"
        "表中是所有已观察token-prefix混合的描述性ESS/N，**不是固定时域ESS**，也不是独立轨迹数；"
        "固定时域ESS未在本报告构造。另存depth512的存活子集ESS/N与样本数，不能冒充完整固定时域分布。",
        "",
        "加权平均prefix深度=sum(depth×实际权重)/sum(实际权重)，未加权取相同有效token集合。"
        "它描述训练质量分配的位置，不是真实截断长度，也不等于有效梯度长度。均值下降表示公共质量因子"
        "下降，不保证AdamW参数更新按相同比例缩小。64条轨迹可能漏掉稀有尾部，不能用经验ESS证明估计可靠。",
        "",
        "## 散点与尾部",
        "",
        "![原始比值ECDF](figures/raw-omega-ecdf.png)",
        "",
        "![初始模型散点](figures/prefix-scatter-origin0.png)",
        "",
        "![checkpoint160散点](figures/prefix-scatter-origin160.png)",
        "",
    ]
    for origin in (0, 160):
        first, last = [r for r in rows if r["origin"] == origin and r["inner"] in (0, 31)]
        text += [
            f"起点{origin}：inner31原始omega<0.01的prefix占{last['fraction_raw_below_001']:.1%}，"
            f"omega>1占{last['fraction_raw_above_1']:.1%}；FP32实际权重为0的比例为"
            f"{last['applied_zero_fraction']:.3%}。平均实际权重{first['applied_mean']:.3f}→"
            f"{last['applied_mean']:.3f}，平均深度{first['weighted_mean_depth']:.0f}→"
            f"{last['weighted_mean_depth']:.0f}。",
            "",
        ]
    text += [
        "## 训练信号与共同银行",
        "",
        "| 起点 | Initial-bank RKL初→末 | Teacher-bank RKL初→末 | 未加权训练RKL初→末 | 梯度preclip范数初→末 |",
        "| --- | --- | --- | --- | --- |",
    ]
    rebounds = []
    for origin in (0, 160):
        run = root / f"power25_from{origin}"
        metrics = [json.loads(line)["data"] for line in (run / "metrics.jsonl").read_text().splitlines()]
        cells = []
        for key in [
            "eval/rkl_256_64/public_initial/all/question_mean",
            "eval/rkl_256_64/public_teacher/all/question_mean",
            "distill/teacher_rkl",
            "optim/actor/grad_norm_preclip",
        ]:
            values = [m[key] for m in metrics if key in m]
            cells.append(f"{values[0]:.5f}→{values[-1]:.5f}" if values else "未记录")
        text.append(f"| {origin} | {' | '.join(cells)} |")
        key = "eval/rkl_256_64/public_initial/all/question_mean"
        bank = [m for m in metrics if key in m]
        best = min(bank, key=lambda m: m[key])
        last = bank[-1]
        rebounds += [
            "",
            f"起点{origin}的initial-bank最低RKL为{best[key]:.5f}（update{int(best['step/optimizer'])}），"
            f"终点{int(last['step/optimizer'])}为{last[key]:.5f}，"
            f"较最低点回升{100 * (last[key] / best[key] - 1):.2f}%。",
            "",
        ]
    text += rebounds
    text += [
        "",
        "两分支均完成32次应用更新，无跳步，捕获的log比值与实际权重均有限。"
        "这批诊断不能用权重退化直接推导评估失败。Power25的衰减同时涉及质量和深度重新分配，"
        "即使全batch归一化去掉公共质量因子，加权平均深度和ESS仍保持不变。"
        "逐prefix证据与每分支33状态银行读出保存在原始运行目录。",
        "",
    ]
    text += [
        "两个起点的新rollout长度与题目/轨迹不同，不能把起点间差值全部归因于训练阶段。"
        "prefix权重描述current/behavior漂移，与teacher/current的停止信号是不同对象。",
        "",
        "## 复算",
        "",
        f"原始证据：仓库根目录 `{root.relative_to(ROOT)}`；本页 `summary.json` 为全部64个采集状态的派生统计。",
        "",
        "```bash",
        ".venv-tim/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.analyze_prefix_capture \\",
        f"  --root {root.relative_to(ROOT)}",
        "```",
        "",
    ]
    (DOC / "README.md").write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root.resolve())


if __name__ == "__main__":
    main()
