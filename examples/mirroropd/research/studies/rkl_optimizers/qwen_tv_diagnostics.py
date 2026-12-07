"""Decompose position TV changes by error size, sampled-action confidence, and position."""

import json

import numpy as np
import pandas as pd

from .qwen_tv_report import DATA, EDGES, LABELS, RUN, digest


def section():
    """Explain the observed mean changes using committed, additive decompositions."""
    if not (DATA / "decomposition.csv").exists():
        return ""
    d = pd.read_csv(DATA / "decomposition.csv")
    q = pd.read_csv(DATA / "question-diagnostics.csv")
    lines = [
        "### 为什么mean TV会升：早期恶化与终态加权效应分别看",
        "",
        "每个阶段都换题、换回答，因此以下是分布截面的精确代数分解，不是同一位置的退步迁移。"
        "u944是原outer60开始模型，不是u960；初始回答平均1767 tokens，后续约5700–7800，访问范围明显不同。",
        "",
        "| 臂 | updates | token均值 | 题均值 | token−题均值 | 前100位置题均值 | 平均长度 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("rkl", "fkl"):
        for update in (0, 16, 48, 944):
            x = q[(q.arm == arm) & (q["update"] == update)]
            token_mean = (x.length * x.mean_tv).sum() / x.length.sum()
            lines.append(
                f"| {arm.upper()} | {update} | {token_mean:.5f} | {x.mean_tv.mean():.5f} | "
                f"{token_mean - x.mean_tv.mean():+.5f} | {x.first100_tv.mean():.5f} | {x.length.mean():.1f} |"
            )
    lines += [
        "",
        "令每题长度为L、该题平均TV为μ，则token均值=题均值+Cov(L,μ)/E[L]，协方差按本批256题人口定义。"
        "FKL的u0→u944，题均值变化−.01095，长度加权项变化+.01445，净变化+.00349。"
        "因此终态相对初始略升的符号，在统计聚合层面完全由长度与题均值的关联项反转；"
        "这不等于证明长度增长是训练机制的唯一原因，也不证明同一批题已改善。"
        "u48的FKL题均值.17804仍高于初始.13602，前100位置均值.14317也高于.11911，"
        "故早期上升不能全部归因于更长回答或尾部位置；前100也会换题和prefix，并非固定历史因果对照。",
        "",
        "![token与题目加权的均值](figures/onpolicy-tv/mean-weighting.png)",
        "",
        "左右为RKL/FKL训练轨迹，横轴生成前updates，纵轴TV。实线token等权、虚线题等权；"
        "浅色横线分别是各自u0基线。两种权重的初始值不同，不应共用同一条基线。",
        "",
        "### 大误差在减轻，中等误差在增加：均值抵消的具体组成",
        "",
        "| FKL轨迹阶段 | TV<.01贡献 | .01≤TV<.4贡献 | TV≥.4贡献 | mean TV合计 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for update in (0, 16, 48, 944):
        z = d[(d.arm == "fkl") & (d["update"] == update) & (d.kind == "tv_bin")].set_index("group")
        low = z.loc["[0,.01)", "tv_contribution"]
        high = z.loc["[.4,1]", "tv_contribution"]
        medium = z.tv_contribution.sum() - low - high
        lines.append(f"| u{update} | {low:.5f} | {medium:.5f} | {high:.5f} | {low + medium + high:.5f} |")
    lines += [
        "",
        "贡献定义为该区间TV之和/全阶段位置数，各区间可精确加总回均值，不是各区间内部均值。"
        "u0→u944，TV≥.4的贡献降低约.03139，而.01≤TV<.4贡献增加约.03465，近乎抵消。"
        "大TV区间的FKL贡献则从约.34393降到.11827，占全部平均FKL净下降约99.2%；"
        "它说明KL改进集中在哪里，不代表已追踪到同一批位置从大TV迁移到中TV。",
        "",
        "![各TV区间对均值的绝对贡献](figures/onpolicy-tv/mean-contributions.png)",
        "",
        "左右为RKL/FKL训练轨迹，横轴生成前updates，纵轴各区间TV之和/全部位置数。"
        "同柱相加等于mean TV，颜色边界与位置比例图一致；没有归一化到100%。",
        "",
        "### 置信位置的混合发生变化，但尚不能称为熵或参数冲突归因",
        "",
        "按实际action的p(a)、q(a)是否超过.99分四组。FKL轨迹中，两者同时超过.99的位置比例"
        "从u0的60.38%降至u48的34.93%，u944恢复到41.95%；这种位置的TV必然小于.01。"
        "两者均不超过.99的位置比例则从30.28%变为52.79%、47.17%，"
        "但该组内部平均TV由.38306降至.32963、.26967。"
        "这说明组内条件均值下降与总体均值上升可以同时出现：更多权重落到差异较大的组。"
        "各组成员也在变化，不能解释成原本低TV的位置被训练破坏；"
        "action概率不是最大概率或完整熵，不能据此断言全模型熵必然上升。",
        "",
        "### KL下降而TV上升：数学允许，实际原因仍需受控验证",
        "",
        "固定教师q=(.98,.01,.01)，学生从(.99,.009999,.000001)变为(.96,.02,.02)："
        "FKL从.08216降到.00634，RKL从.01004降到.00793，TV却从.01升到.02。"
        "修复原本被严重漏掉的教师分支，可以显著降低log-ratio代价，同时其它分支的质量误差变大。"
        "这个例子只证明指标间不存在单调蕴含，不是一次FKL梯度步的模拟，也不是本组机制的证据。"
        "Pinsker只给TV≤sqrt(KL/2)的上界；上界降低不要求实际TV同步降低。",
        "",
        "历史batch64固定历史对照也观察到FKL下降同时TV升高，见"
        "[固定历史CPU复算](controls.md#qwen-forward-full下降的目标与退化的前缀)。"
        "它说明指标取舍不必依赖新rollout才出现，但不能直接替代当前batch256的同位置TV复算。"
        "目前最值得验证的解释是：少数昂贵log-ratio残差的修复、其它位置的连带变化、"
        "以及新访问状态的组成变化同时发生。要区分它们，需要同一冻结历史上的跨checkpoint评分，"
        "以及同起点冻结batch更新前后逐位置TV/KL和参数更新投影，不能仅凭截面比例认定共享参数冲突。",
        "",
        "[TV组成分解](data/onpolicy-tv/decomposition.csv) · "
        "[逐题长度、TV与前缀](data/onpolicy-tv/question-diagnostics.csv) · "
        "[诊断来源](data/onpolicy-tv/diagnostic-sources.json)。",
    ]
    return "\n".join(lines)


def plots(d, q):
    import matplotlib.pyplot as plt

    from .qwen_tv_report import FIG

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        x = q[q.arm == arm].copy()
        rows = []
        for update, z in x.groupby("update"):
            rows.append((update, (z.length * z.mean_tv).sum() / z.length.sum(), z.mean_tv.mean()))
        z = pd.DataFrame(rows, columns=["update", "token", "question"]).sort_values("update")
        for metric, style in [("token", "o-"), ("question", "s--")]:
            (line,) = ax.plot(z["update"], z[metric], style, label=f"{metric} equal")
            ax.axhline(z[metric].iloc[0], color=line.get_color(), alpha=0.35, lw=0.8)
        ax.set(title=arm.upper(), xlabel="Pre-rollout optimizer updates", ylabel="Mean position TV", ylim=(0, 0.21))
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, "mean-weighting")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        z = d[(d.arm == arm) & (d.kind == "tv_bin")]
        updates = sorted(z["update"].unique())
        bottom = np.zeros(len(updates))
        for label, color in zip(LABELS, plt.cm.viridis(np.linspace(0.1, 0.9, len(LABELS))), strict=True):
            values = z[z.group == label].set_index("update").loc[updates].tv_contribution.to_numpy()
            ax.bar(range(len(updates)), values, bottom=bottom, label=label, color=color)
            bottom += values
        ax.set(
            title=arm.upper(),
            xticks=range(len(updates)),
            xticklabels=updates,
            xlabel="Pre-rollout optimizer updates",
            ylabel="Contribution to mean TV",
            ylim=(0, 0.21),
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6)
    save(fig, "mean-contributions")


def main():
    plan = json.loads((RUN / "plan.json").read_text())
    rows, questions, sources = [], [], {}
    for model in plan["models"]:
        receipt_path = RUN / model["name"] / "forward-complete.json"
        receipt = json.loads(receipt_path.read_text())
        sources[model["name"]] = digest(receipt_path)
        buckets = {}

        def add(kind, group, tv, rkl, fkl, buckets=buckets):
            key = (kind, str(group))
            value = np.array([len(tv), tv.sum(), rkl.sum(), fkl.sum()], dtype=np.float64)
            buckets[key] = buckets.get(key, np.zeros(4)) + value

        for path, expected in receipt["shards"].items():
            if digest(path) != expected:
                raise ValueError(f"Committed shard changed: {path}")
            d = pd.read_parquet(path)
            tv = np.clip(d.f_l1.to_numpy(dtype=np.float64) / 2, 0, 1)
            rkl, fkl = d.rkl.to_numpy(), d.fkl.to_numpy()
            pa, qa = np.exp(d.action_logp.to_numpy()), np.exp(d.action_logq.to_numpy())
            length = len(d)
            questions.append(
                dict(
                    arm=model["arm"],
                    update=model["update"],
                    id=d.id.iloc[0],
                    length=length,
                    mean_tv=tv.mean(),
                    sum_tv=tv.sum(),
                    mean_rkl=rkl.mean(),
                    mean_fkl=fkl.mean(),
                    first100_tv=tv[:100].mean(),
                    first1000_tv=tv[:1000].mean(),
                    both_action_99=((pa > 0.99) & (qa > 0.99)).mean(),
                    finish_reason=d.finish_reason.iloc[0],
                )
            )
            add("all", "all", tv, rkl, fkl)
            labels = np.digitize(tv, EDGES[1:-1], right=False)
            for i, label in enumerate(LABELS):
                mask = labels == i
                add("tv_bin", label, tv[mask], rkl[mask], fkl[mask])
            for threshold in (0.9, 0.99):
                labels = np.select(
                    [(pa > threshold) & (qa > threshold), pa > threshold, qa > threshold],
                    ["both", "student_only", "teacher_only"],
                    default="neither",
                )
                for label in ("both", "student_only", "teacher_only", "neither"):
                    mask = labels == label
                    add(f"action_confidence_{threshold}", label, tv[mask], rkl[mask], fkl[mask])
            for label, low, high in [
                ("1-100", 0, 100),
                ("101-1000", 100, 1000),
                ("1001-4000", 1000, 4000),
                ("4001+", 4000, length),
            ]:
                add("absolute_position", label, tv[low:high], rkl[low:high], fkl[low:high])
            decile = np.minimum((10 * np.arange(length) / length).astype(int), 9)
            for i in range(10):
                mask = decile == i
                add("relative_position", i + 1, tv[mask], rkl[mask], fkl[mask])
        total = buckets[("all", "all")][0]
        for (kind, group), (count, tvsum, rsum, fsum) in buckets.items():
            rows.append(
                dict(
                    arm=model["arm"],
                    update=model["update"],
                    kind=kind,
                    group=group,
                    count=int(count),
                    position_share=count / total,
                    mean_tv=tvsum / count if count else np.nan,
                    tv_contribution=tvsum / total,
                    rkl_contribution=rsum / total,
                    fkl_contribution=fsum / total,
                )
            )
        print(model["name"], flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    d, q = pd.DataFrame(rows), pd.DataFrame(questions)
    for (arm, update, kind), group in d[d.kind != "all"].groupby(["arm", "update", "kind"]):
        expected = d[(d.arm == arm) & (d["update"] == update) & (d.kind == "all")].iloc[0]
        if not np.isclose(group.position_share.sum(), 1) or not np.isclose(
            group.tv_contribution.sum(), expected.tv_contribution
        ):
            raise ValueError(f"Partition mismatch: {arm}/{update}/{kind}")
    plots(d, q)
    d.to_csv(DATA / "decomposition.csv", index=False)
    q.to_csv(DATA / "question-diagnostics.csv", index=False)
    (DATA / "diagnostic-sources.json").write_text(
        json.dumps(
            dict(
                plan_sha256=digest(RUN / "plan.json"),
                receipts=sources,
                source_sha256=digest(__file__),
                confidence="Probability of the actual sampled action; not entropy or maximum vocabulary probability",
                aggregation="Each TV contribution uses all stage positions as its denominator",
            ),
            indent=2,
        )
        + "\n"
    )

    from .qwen_loss_report import main as publish

    publish()


if __name__ == "__main__":
    main()
