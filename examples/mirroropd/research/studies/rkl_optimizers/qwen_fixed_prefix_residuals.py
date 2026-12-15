# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Residual attribution on identical positions, with fixed confidence and alignment transitions."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, replace_report_section, report_input
from .qwen_fixed_prefix_report import table, weight
from .qwen_onpolicy_groups import ROOT, read, sha, write

RUN = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
DATA = OWNER / "data/fixed-prefix"
FIG = OWNER / "figures/fixed-prefix"
MEASURES = ("tv", "rkl", "fkl", "r_l1", "f_l1")
ALIGNMENTS = ("agree-agree", "agree-disagree", "disagree-agree", "disagree-disagree")


def read_tokens(name, number, receipt):
    path = RUN / name / "tokens" / f"{number:04d}.parquet"
    if sha(path) != receipt["shards"][str(path)]:
        raise ValueError("Committed residual input changed")
    return pd.read_parquet(path, columns=[*MEASURES, "top1_same", "q_top1_logq", "position", "token_id"])


def collect():
    pool = read(RUN / "pool.json")
    if sha(RUN / "pool.json") != read(RUN / "pool-complete.json")["sha256"]:
        raise ValueError("Frozen pool changed")
    names = ["initial"] + [f"{arm}-u{update:03d}" for arm in ("rkl", "fkl") for update in (400, 960)]
    receipts = {name: read(RUN / name / "score-complete.json") for name in names}
    buckets = {}
    for number, row in enumerate(pool):
        frames = {name: read_tokens(name, number, receipts[name]) for name in names}
        start = frames["initial"]
        n = len(start)
        if n != len(row["response_ids"]):
            raise ValueError("History length changed")
        for frame in frames.values():
            if not np.array_equal(frame.token_id, start.token_id):
                raise ValueError("Position identity changed")
            if not np.allclose(frame.q_top1_logq, start.q_top1_logq, atol=1e-7):
                raise ValueError("Teacher confidence changed across scoring states")
        confidence = np.exp(start.q_top1_logq.to_numpy())
        teacher = np.where(confidence >= 0.99, "q>=.99", np.where(confidence >= 0.9, ".9<=q<.99", "q<.9"))
        tv_start = np.digitize(start.tv.to_numpy(), [0.01, 0.1, 0.4])
        position = start.position.to_numpy()
        absolute = np.where(
            position <= 10, "1-10", np.where(position <= 100, "11-100", np.where(position <= 1000, "101-1000", "1001+"))
        )
        relative = np.minimum((np.arange(n) * 10 // n).astype(int), 9)
        for arm in ("rkl", "fkl"):
            mid, end = frames[f"{arm}-u400"], frames[f"{arm}-u960"]
            before = start.top1_same.to_numpy() > 0.5
            after = end.top1_same.to_numpy() > 0.5
            alignment = np.where(
                before,
                np.where(after, "agree-agree", "agree-disagree"),
                np.where(after, "disagree-agree", "disagree-disagree"),
            )
            partitions = dict(
                teacher_confidence=teacher,
                initial_tv=tv_start,
                alignment=alignment,
                absolute_position=absolute,
                relative_decile=relative,
            )
            w = weight(row, pool)
            for partition, labels in partitions.items():
                for label in np.unique(labels):
                    mask = labels == label
                    key = (arm, partition, str(label))
                    sums = buckets.setdefault(key, dict(mass=0.0, count=0))
                    sums["mass"] += float(w * mask.sum())
                    sums["count"] += int(mask.sum())
                    for metric in MEASURES:
                        a, m, b = (frame[metric].to_numpy() for frame in (start, mid, end))
                        for phase, values in (("initial", a), ("u400", m), ("u960", b)):
                            k = f"{phase}_{metric}"
                            sums[k] = sums.get(k, 0.0) + float(w * values[mask].sum())
                        delta = m - b
                        for field, values in (
                            ("late_gain", np.maximum(delta, 0)),
                            ("late_harm", np.maximum(-delta, 0)),
                        ):
                            k = f"{field}_{metric}"
                            sums[k] = sums.get(k, 0.0) + float(w * values[mask].sum())
            if number % 100 == 0:
                print("residuals", arm, number, "/", len(pool), flush=True)
    result = pd.DataFrame(
        [dict(arm=a, partition=p, label=label, **values) for (a, p, label), values in buckets.items()]
    )
    if not np.allclose(result.groupby(["arm", "partition"]).mass.sum(), 1):
        raise ValueError("Residual partitions do not reconcile")
    for metric in MEASURES:
        final = result.groupby(["arm", "partition"])[f"u960_{metric}"].sum().unstack(0)
        if not np.allclose(final.to_numpy(), np.broadcast_to(final.iloc[0].to_numpy(), final.shape)):
            raise ValueError("Residual contribution accounting failed")
    result.to_csv(DATA / "residual-attribution.csv", index=False)
    write(
        DATA / "residual-attribution-sources.json",
        dict(
            pool_sha256=sha(RUN / "pool.json"),
            score_receipts={n: sha(RUN / n / "score-complete.json") for n in names},
            code_sha256=sha(Path(__file__)),
            coordinates=[0, 400, 960],
            note=(
                "Confidence and initial-TV/positions fixed; alignment partition uses both endpoints and is descriptive"
            ),
        ),
    )
    return result


def plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, partition in enumerate(("teacher_confidence", "alignment", "initial_tv")):
            group = data[(data.arm == arm) & (data.partition == partition)].set_index("label")
            cols = ["mass", f"u960_{arm}", f"u960_{arm[0]}_l1"]
            fractions = group[cols].div(group[cols].sum()) * 100
            fractions.plot.bar(ax=axes[i, j])
            axes[i, j].set(
                title=f"{arm.upper()} / {partition}",
                ylabel="Share of all positions / own KL / own gradient (%)",
                xlabel="Position group",
                ylim=(0, 100),
            )
            axes[i, j].legend(["Position mass", "Residual own KL", "Residual own logit gradient"], fontsize=7)
            axes[i, j].tick_params(axis="x", rotation=35)
    fig.suptitle("Same fixed positions: residual concentration at u960; endpoint alignment groups are descriptive")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"residual-concentration.{ext}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("tv", "rkl", "fkl"), strict=True):
        for arm in ("rkl", "fkl"):
            part = data[(data.arm == arm) & (data.partition == "relative_decile")].copy()
            part["decile"] = part.label.astype(int) + 1
            part = part.sort_values("decile")
            ax.plot(part.decile, part[f"u960_{metric}"] / part.mass, "o-", label=arm.upper())
        ax.set(title=metric.upper(), xlabel="Response position decile", ylabel="Conditional mean within decile")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Same frozen responses, full valid lengths; source-family weights retained within each decile")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"residual-position.{ext}", dpi=170)
    plt.close(fig)


def cases():
    from transformers import AutoTokenizer

    plan = read(RUN / "plan.json")
    tokenizer = AutoTokenizer.from_pretrained(plan["scorers"][0]["model"]["path"], local_files_only=True)
    pool = read(RUN / "pool.json")
    data = pd.read_csv(DATA / "candidate-examples.csv")
    paragraphs = []
    for arm in ("rkl", "fkl"):
        positions = data[data.arm == arm].drop_duplicates(["history", "position"])
        masks = {
            "TV升而双KL降": (positions.endpoint_tv > positions.initial_tv + 0.001)
            & (positions.final_fkl < positions.initial_fkl - 0.001)
            & (positions.final_rkl < positions.initial_rkl - 0.001),
            "三项共同退化": (positions.endpoint_tv > positions.initial_tv + 0.001)
            & (positions.final_fkl > positions.initial_fkl + 0.001)
            & (positions.final_rkl > positions.initial_rkl + 0.001),
        }
        for label, mask in masks.items():
            subset = positions[mask]
            if subset.empty:
                continue
            chosen = subset.sort_values("endpoint_tv", ascending=False).iloc[0]
            row = pool[int(chosen.history)]
            position = int(chosen.position) - 1
            prefix = row["prompt_ids"] + row["response_ids"][:position]
            context = tokenizer.decode(prefix[-64:]).replace("````", "` ` ` `")
            question = tokenizer.decode(row["prompt_ids"]).replace("````", "` ` ` `")
            z = data[(data.arm == arm) & (data.history == chosen.history) & (data.position == chosen.position)].copy()
            z["difference"] = (z.final_p - z.q).abs()
            rows = []
            for _, candidate in z.sort_values("difference", ascending=False).head(3).iterrows():
                token = str(candidate.token).replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")
                rows.append(
                    [
                        token,
                        f"{candidate.q:.6g}",
                        f"{candidate.initial_p:.6g}",
                        f"{candidate.final_p:.6g}",
                        f"{candidate.initial_ell:+.3f}→{candidate.final_ell:+.3f}",
                    ]
                )
            paragraphs.append(
                f"#### {arm.upper()}：{label}，历史{int(chosen.history)}，回答位置{int(chosen.position)}\n\n"
                f"来源={row['source']}，题目={row['question']}；TV {chosen.initial_tv:.5f}→{chosen.endpoint_tv:.5f}，"
                f"RKL {chosen.initial_rkl:.5f}→{chosen.final_rkl:.5f}，"
                f"FKL {chosen.initial_fkl:.5f}→{chosen.final_fkl:.5f}。\n\n"
                f"题目与模板（截取前700字符）：\n\n````text\n{question[:700]}\n````\n\n"
                f"同一被评分位置之前的最后64个token；不包含当前位置和未来回答：\n\n````text\n{context}\n````\n\n"
                + table(["候选", "teacher q", "initial p", "u960 p", "ell变化"], rows)
            )
    return "\n\n".join(paragraphs)


def publish(data):
    rows = []
    details = []
    for arm in ("rkl", "fkl"):
        for partition in ("teacher_confidence", "alignment", "initial_tv"):
            group = data[(data.arm == arm) & (data.partition == partition)]
            own = group[f"u960_{arm}"].sum()
            gradient = group[f"u960_{arm[0]}_l1"].sum()
            for _, row in group.iterrows():
                rows.append(
                    [
                        arm.upper(),
                        partition,
                        row.label,
                        f"{100 * row.mass:.2f}%",
                        f"{100 * row[f'u960_{arm}'] / own:.2f}%",
                        f"{100 * row[f'u960_{arm[0]}_l1'] / gradient:.2f}%",
                    ]
                )
        group = data[(data.arm == arm) & (data.partition == "alignment")]
        mismatch = group[group.label.isin(["agree-disagree", "disagree-disagree"])]
        share = mismatch[f"u960_{arm}"].sum() / group[f"u960_{arm}"].sum()
        grad = mismatch[f"u960_{arm[0]}_l1"].sum() / group[f"u960_{arm[0]}_l1"].sum()
        new = group[group.label == "agree-disagree"].iloc[0]
        repaired = group[group.label == "disagree-agree"].iloc[0]
        details.append(
            f"- {arm.upper()}：终点top1分歧位置占{100 * mismatch.mass.sum():.2f}%，"
            f"承载{100 * share:.2f}%的自身KL和{100 * grad:.2f}%的自身logit梯度L1。"
            f"初始一致→终点分歧占{100 * new.mass:.2f}%，初始分歧→终点一致占{100 * repaired.mass:.2f}%。"
            "这区分了新产生的分歧与持续未修复的分歧，不能把全部剩余分歧都称为从初始遗留。"
        )
    early = []
    for arm in ("rkl", "fkl"):
        group = data[(data.arm == arm) & (data.partition == "relative_decile")]
        first = group[group.label == "0"].iloc[0]
        early.append(
            [
                arm.upper(),
                f"{100 * first.mass:.2f}%",
                f"{100 * first[f'u960_{arm}'] / group[f'u960_{arm}'].sum():.2f}%",
                f"{100 * first[f'u960_{arm[0]}_l1'] / group[f'u960_{arm[0]}_l1'].sum():.2f}%",
            ]
        )
    content = (
        """## 固定位置的残差与输出梯度究竟集中在哪里

本节复用initial、u400、u960的完整词表评分，无新增forward。teacher置信度是固定q的top1概率；初始TV分箱按同执行initial定义；绝对/相对回答位置来自冻结回答。to
p1迁移分类同时使用initial和u960，是事后描述性分组，不作因果处理组。自身梯度指完整词表输出logit梯度L1，不是参数梯度。

### 残差集中程度

"""
        + "\n".join(details)
        + "\n\n"
        + table(["臂", "分组依据", "类别", "位置质量", "终点自身KL份额", "终点自身logit梯度份额"], rows)
        + """

teacher_confidence中q>=.99、.9<=q<.99、q<.9分别表示高、中、低top1置信度；
initial_tv中0/1/2/3分别为初始TV<.01、[.01,.1)、[.1,.4)、>=.4。
alignment中前后agree/disagree指student/teacher top1一致与否，四格构成同一位置的完整迁移。
各分组内部位置质量、KL份额、梯度份额分别加总100%，不能把不同分组的行再次加总。

![固定位置残差与logit梯度集中程度](figures/fixed-prefix/residual-concentration.png)

横轴为位置类别；三柱分别为全池位置质量、全池终点自身KL份额、全池终点自身logit梯度份额，各自的分母不同且已标注。高loss贡献且高logit梯度贡献提示仍有输出概率修正信号；它不能证明参数空间一
定能同时拟合这些位置。位置少但贡献高的类别应优先查看具体prefix，不把其比例当成错误题目比例。

### 从这些分组能得出什么

**最初的大误差位置仍是主要残差，但并非完全没有学。** 初始TV≥.4的位置仅占14.09%，
却承载RKL臂74.01%、FKL臂68.23%的终点自身KL，以及58.93%/56.44%的
自身logit梯度。它们贡献u400→960净自身KL改善的约79.8%/67.9%。因此这批位
置同时是剩余问题和后期收益的主要来源；不能把“残差集中”说成“这一组完全停止更新”。初始
TV<.01的60.94%位置只承载1.14%/2.56%的终点自身KL，大多数本来接近的状态保
持了较低的绝对残差。

**top1分歧分解把持续分歧与新增分歧分开。** 持续分歧组占8.19%/8.11%，承载
61.66%/53.58%的自身KL；新增分歧组占2.03%/2.20%，另承载
12.87%/9.06%。RKL新增分歧组在u400→960还净恶化约.00287 nats，抵
消其他组改善；FKL该组同期几乎持平。这里“持续”只指初始与终点都分歧，不代表中间每一步都分歧。
修复分歧组则占约5%，多于新增分歧组，解释了为什么整体top1一致率仍提高。top1一致的位置仍
有概率形状和尾部残差，因此只强行对齐最大概率词不足以完成分布拟合。

**主要残差不能统称为teacher极尖锐导致。** q_max<.9的位置占22.27%，却承
载56.47%/68.06%的终点自身KL和62.89%/65.65%的自身logit梯度。
q_max≥.99的67.78%位置承载25.24%/14.09%的自身KL。高置信分歧确实可以
产生严重个例，但本池总体的最大残差贡献来自teacher仍分配较多候选质量的位置。这里低置信只表
示相对阈值<.9，并不等同于题目难、teacher错误或推理分支的语义分类。

这些分类有重叠：初始高TV、终点分歧、teacher低置信可能指向同一位置。表中每种分组各自完整
划分全池，不能把三个贡献率相加，也不能据此分别归因三个独立平台成因。

### 回答前部是否仍有残差

"""
        + table(["臂", "前10%位置质量", "终点自身KL份额", "终点自身logit梯度份额"], early)
        + """

相对decile以每条冻结回答自身的有效长度定义，完整覆盖短回答与长回答，不把最长回答截成一个公共前缀。四来源组等权使位置质量近似10%，轻微偏差来自整数分箱。份额是对全池贡献；条件均值见下图，不把两者混为一谈。

![回答位置上的剩余双KL与TV](figures/fixed-prefix/residual-position.png)

横轴回答长度十分位，纵轴为对应位置组的条件均值；每组先保留原全池权重，再除以该组质量。固定q的置信度、top1迁移与位置组都是关联描述；本实验没有控制文本功能或模型参数可达性，不据此把前部残差归因于某一种语法token。

前10%的自身KL份额RKL为13.71%、FKL为12.84%，都高于其10.04%的位置质量
，说明回答前部仍未完全拟合，残差密度约为全池平均的1.37/1.28倍。但它没有独占大部分
loss，约86%/87%的自身KL仍来自后90%位置。前10%的自身KL相对初始分别降低约
33.4%/43.8%，故“还有残差”与“已经显著改善”同时成立。其份额从初始
12.01%/10.51%升高，主要说明其他位置相对改善更快，不能把份额上升误读为前部绝对
loss上升。图中的前部高值是位置关联，不足以推出开场模板是主要瓶颈。

### 在真实prefix中读候选概率

下例从预选位置中按端点变化类型筛选，再取最终TV最高者，与上面的全位置比例分开。它们是有意选择的示例，不能估计类别频率。只显示当前位置之前的相同文本，所有checkpoint都在这个完全相同的pref
ix上比较。ell=log(q/p)，正值低估，负值高估；单个候选的ell不代表整个位置的TV。

"""
        + cases()
        + """

### 如何解释具体概率迁移

RKL的三角形例中，student仍把大部分质量给“ Base”，而teacher更偏好“
From”。student把后者从.000158提高到.03692，显著修复一个teacher高
概率、原来极端低估的词；同时“ Base”更偏离teacher、“Horizontal”变得更低
估，TV因此仍略升。双KL下降并没有要求每个候选概率都向teacher移动。这是固定prefix
上的真实概率迁移，而非换回答后产生的指标错位。

FKL的集合题在第10084位置，“ with”从.7025升至.8461，而teacher仅
.08268；与此同时“ —”从.03853升至.06668、“:”从.0000455升至
.000437。对teacher明显支持、student原来极低估的候选做乘法级修复，能降低对数
惩罚；但对“with”的过度质量进一步增加，TV仍恶化。不能仅凭一个正向候选或一个负向候选解释整
个位置，必须看全词表总量。

三项共同退化的例子也提醒我们区分分布拟合和数学错误：RKL例是“y”与“(y”的表达边界，FKL
例是右括号与带反引号的右括号。它们的teacher概率极尖锐，足以产生很大KL；但这些局部续写分
歧本身不能证明最终答案错误，也不能证明平台只由数学推理能力不足造成。

当前最明确的机制结论是：后期仍有输出修正信号，残差与收益都集中在少数最初高误差、终点分歧的位置；
总体变慢还伴随部分位置回退。要进一步判断为何参数无法同步修复，应在这些固定组做相同
checkpoint的局部参数拟合/梯度投影，并比较更新对其他固定组的影响。仅延长rollout
或继续读取同类均值，无法区分输出饱和、共享参数干涉与未见状态迁移不足。

[全部残差归因与后期gain/harm](data/fixed-prefix/residual-attribution.csv)、[输入与源码哈希](data/fixed-prefix/residua
l-attribution-sources.json)保留复算口径。实现见[固定位置残差分析](../../../../research/studies/rkl_optimizers/qwen_fix
ed_prefix_residuals.py)。这些例子能显示概率质量具体往哪里移动，不能仅凭teacher候选就判断推理对错或断言平台由参数梯度冲突导致。
"""
    )
    # Source prose may wrap for lint; rendered paragraphs and link targets remain continuous.
    lines, paragraph, fenced = [], [], False
    for line in content.splitlines():
        structural = not line or line.startswith(("#", "|", "- ", "![", "```"))
        if fenced or structural:
            if paragraph:
                lines.append("".join(paragraph))
                paragraph = []
            lines.append(line)
            if line.startswith("```"):
                fenced = not fenced
        else:
            paragraph.append(line)
    if paragraph:
        lines.append("".join(paragraph))
    content = "\n".join(lines)
    page = report_input("controls.md")
    start, end = "<!-- fixed-prefix-residuals:start -->", "<!-- fixed-prefix-residuals:end -->"
    text = page.read_text()
    if start not in text:
        anchor = "<!-- fixed-prefix-interpretation:end -->"
        if anchor not in text:
            raise ValueError("Publish the interpretation before residual details")
        page.write_text(text.replace(anchor, anchor + "\n\n" + start + "\n\n" + end, 1))
    replace_report_section(page, "fixed-prefix-residuals", content)
    write(
        RUN / "residuals-complete.json",
        dict(
            report=str(OWNER / "token-composition.md"),
            evidence_source=str(page),
            table_sha256=sha(DATA / "residual-attribution.csv"),
            source_sha256=sha(Path(__file__)),
        ),
    )


def main():
    data = collect()
    plot(data)
    while not (RUN / "insights-complete.json").exists():
        time.sleep(10)
    publish(data)
    print("Published fixed-prefix residual details", flush=True)


if __name__ == "__main__":
    main()
