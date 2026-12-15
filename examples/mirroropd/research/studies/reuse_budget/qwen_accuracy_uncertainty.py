# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate fixed-benchmark decoding noise from variation over benchmark questions."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

BENCHES = ("MATH-500", "AMC23", "AIME24")


@lru_cache(maxsize=128)
def samples(config_path, digest):
    config = json.loads(Path(config_path).read_text())
    raw = (Path(config["output"]) / "scores.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Score digest mismatch")
    grouped = {name: {} for name in BENCHES}
    for line in raw.splitlines():
        row = json.loads(line)
        bucket = grouped[row["dataset"]].setdefault(row["source_id"], {})
        if row["sample_index"] in bucket or row["score"] not in (0, 1):
            raise ValueError("Duplicate sample or nonbinary score")
        bucket[row["sample_index"]] = row["score"]
    result = {}
    for name in BENCHES:
        n = config["datasets"][name]["n"]
        ids = sorted(grouped[name])
        if len(ids) != {"MATH-500": 500, "AMC23": 40, "AIME24": 30}[name]:
            raise ValueError("Incomplete question coverage")
        if any(set(grouped[name][key]) != set(range(n)) for key in ids):
            raise ValueError("Incomplete repeat coverage")
        result[name] = np.array([[grouped[name][key][i] for i in range(n)] for key in ids], dtype=float)
    identity = (config["questions"]["sha256"], json.dumps(config["protocols"], sort_keys=True))
    return result, identity, {name: tuple(sorted(grouped[name])) for name in BENCHES}


def point(task):
    matrices, identity, ids = samples(task["config"], task["scores_sha256"])
    values, variances, cluster_vars = [], [], []
    for name in BENCHES:
        x = matrices[name]
        q, n = x.shape
        values.append(float(x.mean()))
        # Unbiased within-question estimate of p_i(1-p_i), not pooled p(1-p).
        variances.append(float(x.var(axis=1, ddof=1).sum() / (q * q * n)))
        cluster_vars.append(float(x.mean(axis=1).var(ddof=1) / q))
    return dict(
        mean=values + [sum(values) / 3],
        mc_var=variances + [sum(variances) / 9],
        question_var=cluster_vars + [sum(cluster_vars) / 9],
        matrices=matrices,
        identity=identity,
        ids=ids,
    )


def difference(a, b):
    if a["identity"] != b["identity"] or a["ids"] != b["ids"]:
        raise ValueError("Cannot compare unmatched questions/protocols")
    v, h = [], []
    for name in BENCHES:
        d = b["matrices"][name].mean(1) - a["matrices"][name].mean(1)
        v.append(float(d.var(ddof=1) / len(d)))
        h.append(float(student_t.ppf(0.975, len(d) - 1) * np.sqrt(v[-1])))
    macro_var = sum(v) / 9
    # Welch-Satterthwaite approximation across independently sampled datasets.
    df = macro_var**2 / sum((x / 9) ** 2 / (q - 1) for x, q in zip(v, (500, 40, 30), strict=True))
    return dict(
        delta=(100 * (np.array(b["mean"]) - a["mean"])).tolist(),
        mc_half=(196 * np.sqrt(np.array(a["mc_var"]) + b["mc_var"])).tolist(),
        question_half=[100 * x for x in h] + [float(100 * student_t.ppf(0.975, df) * np.sqrt(macro_var))],
    )


def analyze(series):
    points = {arm: {u: point(task) for u, task in tasks.items()} for arm, tasks in series.items()}
    pairs = {
        u: difference(points["rkl"][u], points["fkl"][u]) for u in sorted(points["rkl"].keys() & points["fkl"].keys())
    }
    adjacent = {}
    for arm, tasks in points.items():
        adjacent[arm] = {u: difference(tasks[u - 16], tasks[u]) for u in sorted(tasks) if u - 16 in tasks}
    return points, pairs, adjacent


def report(series, output=None):
    points, pairs, adjacent = analyze(series)
    flat = [p for arm in points.values() for p in arm.values()]
    lines = [
        "### 重复采样能压低多少波动？",
        "",
        "训练 batch256/reuse16 与评测重复数是两个概念。复用同一批 rollout 16 次不产生 16 倍独立样本；"
        "训练梯度的方差还取决于题目、回答长度、token 相关性和梯度大小，仅凭 batch256 无法给 KL loss 或梯度方差设上限。"
        "下面量化的是固定 checkpoint 的准确率评测噪声，不能当作不同训练 seed 的方差。",
        "",
        "对固定题集，记 Q 为题数、n 为每题回答数、sᵢ² 为同题二元 score 的无偏样本方差，"
        "估计 Var(avg@n)=Σᵢsᵢ²/(Q²n)。图中阴影为 ±1.96SE 的近似 95% 点区间，条件是假定同题采样独立。"
        "上排使用每个 checkpoint 自身的题内方差；下排相邻 checkpoint 差值及中排 FKL−RKL 的采样区间"
        "使用两端方差之和，假定两次评测采样独立。相同 seed 不能证明两次采样独立，或保证配对随机数有效。",
        "",
        "中排额外给出以 source_id 为单位的配对题目 t 区间：先算同题平均正确率差，再对题目差值估计 SE。"
        "这回答的是推广到同分布新题时的不确定性，与固定这批题重新采样的区间含义不同；"
        "其经验方差已含有限回答数的噪声，不再把采样方差重复加上。macro 对三个独立题集等权，方差除以 9。"
        "所有区间均为逐点近似区间，未作 60 次查看或择优 checkpoint 的多重比较校正；"
        "少题、极端概率和单次 seed 均限制推断。",
        "",
        "| 数据集 | Q×n | 当前题内估计 SE 中位数（范围，百分点） | 95% 采样半宽中位数 | "
        "Bernoulli 最坏正态半宽 | Hoeffding 95% 保守半宽 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary = {}
    for col, name in enumerate(BENCHES):
        x = flat[0]["matrices"][name]
        q, n = x.shape
        se = 100 * np.sqrt([p["mc_var"][col] for p in flat])
        worst = 98 / np.sqrt(q * n)
        bound = 100 * np.sqrt(np.log(40) / (2 * q * n))
        summary[name] = dict(
            q=q,
            n=n,
            se_median=float(np.median(se)),
            se_range=[float(se.min()), float(se.max())],
            normal_worst_half=float(worst),
            hoeffding_half=float(bound),
        )
        lines.append(
            f"| {name} | {q}×{n} | {np.median(se):.2f}（{se.min():.2f}–{se.max():.2f}） | "
            f"±{1.96 * np.median(se):.2f} | ±{worst:.2f} | ±{bound:.2f} |"
        )
    lines += [
        "",
        "最坏正态半宽使用 p(1−p)≤1/4，仅为正态近似；Hoeffding 半宽才是在独立、有界回答假设下的有限样本保守界。"
        "题目平均难度差异使 pooled Bernoulli 公式通常比固定题集的题内估计更保守；"
        "已观测到全对/全错的题，其题内方差估为零也不等于真实概率为 1/0。",
        "",
        "| 方法 | 指标 | 相邻 outer 差值 RMS（百分点） | 仅采样预测差值 RMS | 超出 ±1.96SE 的相邻数 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    dynamics = {}
    for arm, diffs in adjacent.items():
        dynamics[arm] = {}
        for col, name in enumerate((*BENCHES, "Macro")):
            ds = list(diffs.values())
            if not ds:
                continue
            actual = float(np.sqrt(np.mean([d["delta"][col] ** 2 for d in ds])))
            noise = float(np.sqrt(np.mean([(d["mc_half"][col] / 1.96) ** 2 for d in ds])))
            exceed = sum(abs(d["delta"][col]) > d["mc_half"][col] for d in ds)
            dynamics[arm][name] = dict(
                observed_rms=actual, predicted_sampling_rms=noise, exceed=exceed, comparisons=len(ds)
            )
            lines.append(f"| {arm.upper()} | {name} | {actual:.2f} | {noise:.2f} | {exceed}/{len(ds)} |")
    lines += [
        "",
        "RMS 只使用相隔 16 applied updates 且两端均完整的点，不跨缺口。预测 RMS 是无真实变化且两端采样独立时的参考，"
        "不从观测 RMS 中机械扣除噪声，也不把超区间点计数当全局显著性检验。真实 checkpoint 改变、"
        "解码噪声、训练 rollout 随机性及其交互都可能造成波动；单次训练轨迹不能识别各项因果贡献。",
        "",
        "![评测重复次数与固定题集采样精度](figures/qwen-b256-sampling-budget.png)",
        "",
        "预算图按当前每题方差的跨 checkpoint 中位数预测 SE∝1/√n，并画独立 Bernoulli 最坏正态半宽。"
        "这是增加回答数的方差投影，不是实际生成的新评测。重复数翻 4 倍，SE 才约减半；"
        "要让单点 95% 正态半宽在最坏情形下约为 ±1 个百分点，MATH500/AMC23/AIME24 "
        "分别需每题至少 20/241/321 次。若要求两模型差值同样精度且采样独立，约需每侧再翻倍。"
        "增加重复数只能降低解码噪声；要缩小新题推广的不确定性，还需要更多独立题目。",
        "",
        "复算代码：[qwen_accuracy_uncertainty.py](../../../../research/studies/reuse_budget/qwen_accuracy_uncertainty.py)。"
        "[结构化方差与逐点区间](data/qwen-b256-uncertainty.json)记录输入分数摘要及覆盖。",
        "",
    ]
    lines += (
        [
            "就这 120 个 checkpoint 的观测，AIME24 相邻变化 RMS：RKL 2.28、FKL 1.77 个百分点，"
            "采样噪声参考分别为 2.06、2.01 个百分点；宏平均观测 RMS 为 1.14/1.01，采样参考为 0.96/0.93。"
            "大部分锯齿的量级与评测噪声相容，不能据此认定训练能力在每个 outer 大起大落；"
            "FKL 的 AMC23 相邻 RMS（2.21）高于其采样参考（1.79），仍可能有真实动态或相关采样的影响。",
            "",
        ]
        if len(points["rkl"]) == len(points["fkl"]) == 60
        else []
    )
    # Balanced repartition of the saved answers checks the variance calculation
    # without claiming these partitions are newly generated independent trials.
    rng = np.random.default_rng(20261206)
    split = {}
    if pairs:
        u = max(pairs)
        lines += [
            "将最新配对 checkpoint 的同题已存回答随机均分为两半，重复 512 次，"
            "比较两半准确率差的 RMS 与解析值 2SE。这个 CPU 重分组实验只验证既有样本内的噪声量级，"
            "不检验新解码随机种子的独立性。",
            "",
            "| 方法／更新 | 数据集 | 两半差值 RMS（百分点） | 解析预测 2SE |",
            "| --- | --- | ---: | ---: |",
        ]
        for arm in points:
            p = points[arm][u]
            split[arm] = {}
            for col, name in enumerate(BENCHES):
                x = p["matrices"][name]
                draws = rng.permuted(np.broadcast_to(x, (512, *x.shape)), axis=2)
                half = x.shape[1] // 2
                delta = 100 * (draws[:, :, :half].mean(2) - draws[:, :, half:].mean(2)).mean(1)
                rms = float(np.sqrt(np.mean(delta**2)))
                expected = float(200 * np.sqrt(p["mc_var"][col]))
                split[arm][name] = dict(update=u, repeats=512, observed_rms=rms, predicted_rms=expected)
                lines.append(f"| {arm.upper()} u{u} | {name} | {rms:.2f} | {expected:.2f} |")
        lines += [""]
    if output is not None:
        plot(points, pairs, adjacent, summary, output)
        serial = {
            arm: {str(u): {k: p[k] for k in ("mean", "mc_var", "question_var")} for u, p in tasks.items()}
            for arm, tasks in points.items()
        }
        artifact = dict(
            method="Independent within-question MC SE; paired question t intervals",
            summary=summary,
            dynamics=dynamics,
            balanced_split=split,
            points=serial,
            paired=pairs,
            adjacent=adjacent,
            inputs={task["label"]: task["scores_sha256"] for tasks in series.values() for task in tasks.values()},
        )
        (output / "data/qwen-b256-uncertainty.json").write_text(json.dumps(artifact, indent=2) + "\n")
    return lines


def plot(points, pairs, adjacent, summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"rkl": "#ce6331", "fkl": "#147d92"}
    grid = np.arange(16, 961, 16)
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), layout="constrained")
    for col, name in enumerate((*BENCHES, "Equal-bench macro")):
        for arm, tasks in points.items():
            y = np.array([100 * tasks[u]["mean"][col] if u in tasks else np.nan for u in grid])
            h = np.array([196 * np.sqrt(tasks[u]["mc_var"][col]) if u in tasks else np.nan for u in grid])
            axes[0, col].plot(grid, y, "o-", ms=2.5, lw=1, color=colors[arm], label=arm.upper())
            axes[0, col].fill_between(grid, y - h, y + h, color=colors[arm], alpha=0.14)
            ds = adjacent[arm]
            ys = np.array([ds[u]["delta"][col] if u in ds else np.nan for u in grid])
            hs = np.array([ds[u]["mc_half"][col] if u in ds else np.nan for u in grid])
            axes[2, col].errorbar(
                grid + (-2 if arm == "rkl" else 2), ys, yerr=hs, fmt=".", ms=4, lw=0.7, alpha=0.8, color=colors[arm]
            )
        us = sorted(pairs)
        y = np.array([pairs[u]["delta"][col] for u in us])
        for key, offset, color, label in [
            ("question_half", -2, "#999999", "Paired questions: 95% t"),
            ("mc_half", 2, "#147d92", "Fixed questions: 95% MC"),
        ]:
            axes[1, col].errorbar(
                np.array(us) + offset,
                y,
                yerr=[pairs[u][key][col] for u in us],
                fmt=".",
                ms=3,
                lw=0.8,
                color=color,
                alpha=0.85,
                label=label,
            )
        axes[0, col].set_title(name)
        axes[2, col].set_xlabel("Applied optimizer updates")
        for row in range(3):
            ax = axes[row, col]
            ax.set_xlim(0, 976)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if row:
                ax.axhline(0, color="#555555", lw=0.8)
    axes[0, 0].set_ylabel("Accuracy (%)\nShade: 95% decoding MC interval")
    axes[1, 0].set_ylabel("FKL - RKL (pp)")
    axes[2, 0].set_ylabel("Adjacent outer change (pp)\nBars: 95% decoding MC interval")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=7)
    fig.suptitle(
        f"Qwen B256 / reuse16 | RKL {len(points['rkl'])}/60, FKL {len(points['fkl'])}/60 | "
        "Pointwise intervals, one training seed"
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output / "figures" / f"qwen-b256-960u-accuracy.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    ns = np.arange(1, 513)
    for ax, (name, s) in zip(axes, summary.items(), strict=True):
        ax.plot(ns, 1.96 * s["se_median"] * np.sqrt(s["n"] / ns), label="Empirical variance projection")
        ax.plot(ns, 98 / np.sqrt(s["q"] * ns), "--", label="Worst Bernoulli (normal)")
        ax.axvline(s["n"], color="#777777", ls=":", label=f"Current n={s['n']}")
        ax.axhline(1, color="#777777", lw=0.7)
        ax.set(xscale="log", xlabel="Responses per question", ylabel="95% half-width (pp)", title=name)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output / "figures" / f"qwen-b256-sampling-budget.{ext}", dpi=180)
    plt.close(fig)
