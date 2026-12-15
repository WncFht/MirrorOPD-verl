# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unbiased pass@k estimates from the saved, complete Qwen repeated evaluations."""

import itertools
import json
import math
from pathlib import Path

import numpy as np

from .qwen_accuracy_uncertainty import BENCHES, samples

KS = (1, 2, 4, 8, 16)
COLORS = {"rkl": "#cf6c32", "fkl": "#147d92"}


def estimator(correct, n, k):
    if not 1 <= k <= n:
        raise ValueError("pass@k requires 1 <= k <= saved repeats")
    correct = np.asarray(correct)
    if np.any(correct != correct.astype(int)) or np.any((correct < 0) | (correct > n)):
        raise ValueError("Invalid correct counts")
    return np.array([1 - (math.comb(n - int(c), k) / math.comb(n, k) if n - c >= k else 0) for c in correct])


def checks():
    # Check the estimator against exhaustive subsets, including mixed outcomes.
    for n in (4, 6):
        for c in range(n + 1):
            for k in range(1, n + 1):
                outcomes = [any(i < c for i in s) for s in itertools.combinations(range(n), k)]
                if not np.isclose(estimator([c], n, k)[0], np.mean(outcomes)):
                    raise AssertionError("Combination estimator disagrees with exhaustive subsets")


def analyze(series):
    checks()
    result = {a: {} for a in series}
    identity = None
    for arm, tasks in series.items():
        for u, task in sorted(tasks.items()):
            matrices, protocol, ids = samples(task["config"], task["scores_sha256"])
            if identity is not None and identity != (protocol, ids):
                raise ValueError("Unmatched question/protocol identity")
            identity = (protocol, ids)
            result[arm][u] = {}
            for b, x in matrices.items():
                n = x.shape[1]
                result[arm][u][b] = {k: float(100 * estimator(x.sum(1), n, k).mean()) for k in KS if k <= n}
                if not np.isclose(result[arm][u][b][1], 100 * x.mean()):
                    raise AssertionError("pass@1 must equal avg@n")
                if not np.isclose(result[arm][u][b][n], 100 * (x.sum(1) > 0).mean()):
                    raise AssertionError("pass@n must equal any-correct question fraction")
    return result


def plot(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stem, ks, benches in (
        ("qwen-b256-passk", (1, 2, 4), BENCHES),
        ("qwen-b256-passk-high", (8, 16), BENCHES[1:]),
    ):
        fig, axes = plt.subplots(
            len(ks), len(benches), figsize=(5 * len(benches), 3.2 * len(ks)), constrained_layout=True
        )
        for row, k in enumerate(ks):
            for col, b in enumerate(benches):
                ax = axes[row, col]
                for arm, points in data.items():
                    us = sorted(points)
                    ys = [points[u][b][k] for u in us]
                    ax.plot(us, ys, color=COLORS[arm], alpha=0.32, lw=1)
                    blocks = [us[i : i + 10] for i in range(0, len(us), 10)]
                    ax.plot(
                        [np.mean(s) for s in blocks],
                        [np.mean([points[u][b][k] for u in s]) for s in blocks],
                        "o-",
                        color=COLORS[arm],
                        label=arm.upper(),
                    )
                ax.set_title(f"{b}: pass@{k}")
                ax.set_xlabel("Applied updates")
                ax.set_ylabel("Pass probability (%)")
                ax.grid(alpha=0.2)
                ax.legend()
        fig.suptitle(
            "Saved samples: unbiased pass@k; faint raw scores, solid 10-outer means\n"
            "One training seed per method; no training-seed confidence band"
        )
        for ext in ("png", "svg", "pdf"):
            fig.savefig(output / "figures" / f"{stem}.{ext}", dpi=170)
        plt.close(fig)


def report(series, output=None):
    if any(set(t) != set(range(16, 961, 16)) for t in series.values()):
        return []
    data = analyze(series)
    lines = [
        "### Pass@k：多次采样的题目覆盖",
        "",
        "对每题 n 次已保存回答中 c 次正确，使用标准组合估计 "
        "pass@k=1−C(n−c,k)/C(n,k)，再对题目等权平均。"
        "k=1 等于前面的 avg@n；k=n 等于这批样本中至少成功一次的题目比例。"
        "MATH500 仅有 n=4，展示 k=1/2/4；AMC23、AIME24 有 n=16，另展示 k=8/16。"
        "不能由四次回答外推 MATH 的 pass@8/16，也不跨 checkpoint 合并回答当成同一个模型的更多采样。",
        "",
        "![Qwen pass@1、2、4](figures/qwen-b256-passk.png)",
        "",
        "![AMC23 与 AIME24 pass@8、16](figures/qwen-b256-passk-high.png)",
        "",
        "浅线为每个已完成 checkpoint，粗线为连续 10 个 outer 的均值。"
        "pass@k 衡量给定采样预算下至少成功一次的概率，不是多数投票，也不衡量错误答案能否被自动识别。"
        "组合估计的无偏含义依赖同题回答独立同分布；已有 seed 与服务端采样不能单独证明独立性。"
        "高 k 仍受题数和有限回答数限制，曲线没有跨训练 seed 的误差带。",
        "",
        "| Benchmark／k | RKL 首10→末10 | FKL 首10→末10 | u960 RKL | u960 FKL |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for b in BENCHES:
        for k in data["rkl"][960][b]:
            cells = []
            for a in COLORS:
                us = sorted(data[a])
                first = np.mean([data[a][u][b][k] for u in us[:10]])
                last = np.mean([data[a][u][b][k] for u in us[-10:]])
                cells.append(f"{first:.2f}%→{last:.2f}%")
            lines.append(
                f"| {b}／{k} | "
                + " | ".join(cells)
                + f" | {data['rkl'][960][b][k]:.2f}% | {data['fkl'][960][b][k]:.2f}% |"
            )
    lines += [
        "",
        "高 k 与 pass@1 若方向不同，说明单次成功概率与给定预算下的题目覆盖发生不同变化；"
        "仅凭这些二元正确性计数不能证明语义多样性增加或模式坍缩。"
        "首末段比较的是阶段表现，不是未训练模型与最终模型。",
        "",
        "复算：[qwen_passk.py](../../../../research/studies/reuse_budget/qwen_passk.py)；"
        "[全部 120 个 checkpoint 的 pass@k](data/qwen-b256-passk.json)。",
        "",
    ]
    if output is not None:
        output = Path(output)
        payload = {
            "checkpoints": data,
            "sources": {
                a: {u: {k: t[k] for k in ("config", "scores_sha256")} for u, t in tasks.items()}
                for a, tasks in series.items()
            },
            "formula": "mean_questions(1 - comb(n-c,k)/comb(n,k))",
        }
        (output / "data/qwen-b256-passk.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        plot(data, output)
    return lines
