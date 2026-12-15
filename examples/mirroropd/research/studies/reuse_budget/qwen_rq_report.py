# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile the five RQ owners from editable prose, committed analysis and routed evidence sources."""

import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from examples.mirroropd.paths import analysis_dir
from examples.mirroropd.research.studies.reuse_budget.loss_report_paths import OWNER, ROOT

TEMPLATES = Path(__file__).with_name("report_templates")
SOURCES = TEMPLATES / "rq-evidence"
DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"
RUN = analysis_dir("qwen_b256_rq_analysis")
PAGES = ("README.md", "training.md", "token-composition.md", "geometry.md", "controls.md")


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def headings(text, level=None):
    fence = None
    rows = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        opening = re.match(r"(`{3,}|~{3,})", stripped)
        if opening:
            token = opening.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        elif fence is None:
            match = re.match(r"(#{1,6}) (.+)", line)
            if match and (level is None or len(match.group(1)) == level):
                rows.append((offset, match.group(2)))
        offset += len(line)
    return rows


def sections(text, level):
    points = headings(text, level)
    return [
        (title, text[pos : points[i + 1][0] if i + 1 < len(points) else len(text)].strip())
        for i, (pos, title) in enumerate(points)
    ]


def marked(text, marker):
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def slug(text):
    return "".join("-" if c == " " else c for c in text.lower() if c in " _-" or unicodedata.category(c)[0] in "LMN")


def evidence():
    source = {name: (SOURCES / (name + ".in")).read_text() for name in PAGES}
    chunks = {name: [] for name in PAGES}
    routes = {}

    def add(target, origin, body):
        if not body.strip():
            return
        for _, title in headings(body):
            routes[f"{origin}#{slug(title)}"] = target
        chunks[target].append(body.strip())

    def group(target, title, description=""):
        chunks[target].append("## " + title + "\n\n" + description)

    def lower(body):
        for offset, _ in reversed(headings(body)):
            body = body[:offset] + "#" + body[offset:]
        return body

    group("training.md", "E1：完整固定池上的双目标转移", "30题、660历史、21状态；下列表与图属于同一完整固定池。")
    group(
        "token-composition.md",
        "E1：固定池的位置与词表残差",
        "位置总体为完整固定池；候选案例与词表迁移只用预选位置，分母就近标注。",
    )
    group(
        "geometry.md",
        "E1：完整固定池的放缓与输出信号",
        "先读取真实checkpoint的配对变化；独立输出干预在本页前部及后续控制中另列。",
    )
    controls = source["controls.md"]
    primary = marked(controls, "fixed-prefix-transitions")
    for title, body in sections(primary, 3):
        if title.startswith("实际"):
            target = "training.md"
        elif title.startswith("定义"):
            target = "geometry.md"
        elif title.startswith("平台"):
            target = "geometry.md"
        elif title.startswith(("FKL 与", "具体候选")):
            target = "token-composition.md"
        else:
            target = "training.md"
        add(target, "controls.md", body)
    insight = marked(controls, "fixed-prefix-interpretation")
    for title, body in sections(insight, 3):
        if title.startswith("7."):
            continue
        target = (
            "geometry.md"
            if title.startswith("4.")
            else ("token-composition.md" if title.startswith("5.") else "training.md")
        )
        add(target, "controls.md", body)
    add("token-composition.md", "controls.md", marked(controls, "fixed-prefix-residuals"))
    add("token-composition.md", "controls.md", marked(controls, "fixed-logratio"))
    historical = controls[controls.index("## 实际数据与可比范围") : controls.index("<!-- fixed-logratio:start -->")]
    for target in ("training.md", "token-composition.md", "geometry.md", "controls.md"):
        group(
            target,
            "历史条件对照：前缀、预算与目标干预",
            "以下各实验的模型坐标、bank、样本和精度单独定义，不与完整固定池混算。",
        )
    for title, body in sections(historical, 2):
        if title.startswith(("为什么具体", "RKL 与 forward")):
            target = "geometry.md"
        elif title.startswith("按 token 分组"):
            target = "token-composition.md"
        elif title.startswith(("后续对照", "复算与产物", "完整短前缀")):
            target = "controls.md"
        else:
            target = "training.md"
        add(target, "controls.md", lower(body))
    training = source["training.md"]
    start = "<!-- longrun-plateau:complete -->"
    end = "<!-- /longrun-plateau:complete -->"
    longrun = training.split(start, 1)[1].split(end, 1)[0]
    group(
        "training.md",
        "E2：原生batch256长跑与实际更新日志",
        "这是正式训练及原固定bank统计，不是新固定池的权重或测量执行。",
    )
    group(
        "token-composition.md",
        "E2：原固定bank的batch256逐位置审计",
        "完整panel与8条历史CPU子集分别标注；下面的组贡献不外推为660历史固定池。",
    )
    group("geometry.md", "E2：真实输出head的直接梯度证据", "冻结hidden，仅输出投影的直接分量；不含decoder或Adam。")
    longrun_sections = sections(longrun, 3)
    for title, body in longrun_sections:
        target = "training.md" if title.startswith("完整 batch256") else "token-composition.md"
        if title.startswith("共享输出"):
            target = "geometry.md"
        add(target, "training.md", body)
    historical = training[training.index("## 历史 batch64：证据范围") :]
    for target in ("training.md", "token-composition.md", "geometry.md", "controls.md"):
        group(target, "历史batch64的配对学习与直接拟合", "历史batch64/160updates，与当前batch256/960updates分开。")
    for title, body in sections(historical, 2):
        if "谁贡献" in title:
            target = "token-composition.md"
        elif "先分清" in title or "两层小实验" in title:
            target = "geometry.md"
        elif title.startswith(("从现有", "复算")):
            target = "controls.md"
        else:
            target = "training.md"
        add(target, "training.md", lower(body))
    group(
        "token-composition.md",
        "E3：原题序与benchmark访问历史上的分类",
        "这里每个checkpoint使用自己的新回答；没有把不同回答位置当成配对转移。",
    )
    group(
        "training.md",
        "E3：当前访问历史上的TV与构成变化",
        "原题序新rollout，不是固定prefix；用于对照总体权重和访问构成。",
    )
    composition = source["token-composition.md"]
    for title, body in sections(composition, 2):
        add(
            "training.md" if title.startswith("完整位置 TV") else "token-composition.md",
            "token-composition.md",
            lower(body),
        )
    geometry = source["geometry.md"]
    group(
        "geometry.md",
        "E3：18种目标与几何的历史控制",
        "24位置×3起点的完整词表独立logits，以及明确标注的二分类toy；不是新120历史实验。",
    )
    for _, body in sections(geometry, 2):
        add("geometry.md", "geometry.md", lower(body))
    overview = source["README.md"]
    protocol = overview[overview.index("## 测量协议与尚未完成的机制实验") :].split(
        "<!-- objective-context:start -->", 1
    )[0]
    group(
        "controls.md",
        "机制测量契约与未执行的参数对照",
        "下列完整VJP和真实参数分支仍未执行；已完成的新实验是RQ4的CPU控制，二者不混淆。",
    )
    add("controls.md", "README.md", lower(protocol))
    setting = overview.split("## 当前长跑的共同 setting", 1)[1].split("### 六种测量", 1)[0].strip()
    measure = overview.split("### 六种测量不能混为一条曲线", 1)[1].split("## 怎样读 loss", 1)[0].strip()
    # Compatibility for major anchors whose former wrapper headings are no longer duplicated.
    routes["controls.md#固定-prefix完整词表的-checkpoint-转移"] = "training.md"
    routes["controls.md#固定-prefix-实验能得出的结论"] = "training.md"
    routes["training.md#当前-batch256完整长跑位置残差与梯度"] = "training.md"
    for origin in ("README.md", "controls.md"):
        routes[f"{origin}#分布目标与任务指标的解释边界"] = "../../reuse-budget/checkpoint-accuracy/alignment-context.md"
    return chunks, routes, setting, measure


def new_results():
    d = pd.read_csv(DATA / "intervention-summary.csv")
    spans = json.loads((DATA / "span-summary.json").read_text())
    local = []
    trust = []
    for state in spans["states"]:
        base = d[(d.state == state) & (d.method == "baseline")].iloc[0]
        for method in ("unit_RKL", "unit_FKL", "unit_TV", "unit_LogRatio"):
            row = d[(d.state == state) & (d.method == method) & (d.budget == 1)].iloc[0]
            local.append(
                [
                    state,
                    method.removeprefix("unit_"),
                    *[f"{100 * (base[m] - row[m]) / base[m]:+.2f}%" for m in ("tv", "rkl", "fkl")],
                ]
            )
        for radius in (0.1, 0.3, 1):
            row = d[(d.state == state) & (d.method == "shared_crossfit") & (d.budget == radius)].iloc[0]
            trust.append(
                [state, radius, *[f"{100 * (base[m] - row[m]) / base[m]:+.2f}%" for m in ("tv", "rkl", "fkl")]]
            )
    local_text = (
        table(["起点", "等幅方向", "TV降低", "RKL降低", "FKL降低"], local)
        + "\n\n"
        + (
            "两个终点仍存在有效的局部方向：L2=1的FKL方向使RKL终点三项分别降低29.41%/30.88%/29.52%，"
            "使FKL终点降低40.16%/45.75%/45.89%。因此这批预选位置不支持‘末期所有局部方向已失效’。"
            "RKL方向对自身RKL更强，FKL方向对FKL和此处平均TV更强，但同一有限步仍可能损伤个别位置。"
            "LogRatio方向在同样全词表L2预算下仅带来约0.1%–0.4%的误差降低，说明绕过softmax不自动产生高概率质量上的有效修复；"
            "全词表尾部坐标会消耗位移。这里不是训练算法排名，也没有对各目标优化步长。"
        )
    )
    span_text = table(
        ["真实起点", "逐位置系数", "共同系数：全部题", "共同系数：题目留出"],
        [[s, *[f"{100 * v:.2f}%" for v in values]] for s, values in zip(spans["states"], spans["values"], strict=True)],
    )
    span_text += "\n\n" + table(["起点", "共同方向RMS上限", "TV降低", "RKL降低", "FKL降低"], trust)
    span_text += "\n\n" + (
        "**代理拟合与真实概率改善也必须分开。** RKL终点的共同系数留出解释率虽有64.88%，"
        "RMS上限1时TV/RKL反而恶化102.05%/413.03%；"
        "上限降到.1时三项都小幅改善，FKL降低8.43%。FKL终点上限.1时三项改善2.56%/6.76%/4.65%，"
        "上限1却三项一起退化。逐位置oracle也会过冲：RKL终点上限1时TV降低34.45%，RKL却恶化179.69%。"
        "所以高log-ratio代理解释率既不是KL拟合率，也不是可安全执行的更新。固定起点m只度量原分布质量附近的平方误差，"
        "有限步softmax会改变概率质量和敏感方向；大量尾部logit变化及少数异常位置可能越过这个代理的有效范围。"
        "这一负结果要求真正检查公共指标与位移尺度，不把高回归R²当作‘学会teacher’。"
    )
    span_text += "\n\n![共同修正的位移敏感性](figures/rq-mechanisms/span-step-sensitivity.png)\n\n" + (
        "横轴固定m加权RMS上限.1/.3/1，纵轴相对同一起点的误差降低。实线为题目留出的共同系数，虚线为逐位置oracle；"
        "每列一个共同指标，每行一个起点。共同修正的比例只依训练折确定，未在留出题上挑最佳尺度。"
        "两种方法的允许系数与缩放总体不同，曲线用于识别共享限制和过冲，不能只凭端点给实现成本排名。"
    )
    head = pd.read_csv(DATA / "head-first-order.csv")
    selected = head[
        (head.scope == "span")
        & (head["update"] == 960)
        & (head.intervention == "pooled")
        & (head.group == "all")
        & (head.arm == head.metric)
        & (head.harm_cosine_threshold == 1e-6)
    ]
    head_text = table(
        ["终点/自身目标", "bank", "受损位置质量", "受损位置自身KL份额"],
        [
            [r.state, r.bank, f"{100 * r.harmful_mass:.2f}%", f"{100 * r.harmful_loss_share:.2f}%"]
            for r in selected.itertuples()
        ],
    )
    head_text += "\n\n" + (
        "再按各bank初始状态RKL的未加权80%分位固定难组，在相同head方向Frobenius范数预算下，只用难组更新。"
        "RKL终点/initial bank自身RKL的难组一阶净收益从1.1235增至1.3987，"
        "其余组却从+0.5041变成−0.0914；FKL终点对应自身FKL难组收益从.9343增至1.1516，"
        "其余组从+.4185变为−.0541。数值是对单位head位移的一阶方向导数，不是实际执行一步后降低的nats。"
        "teacher bank的其余组仍保持正收益，因此‘训练难组必然伤害其余组’也不成立。"
        "原平均梯度在相同Frobenius范数下本来就是原平均目标的一阶最陡方向，"
        "这个比较不是寻找能超过它的平均收益，而是在量化优先修复难组时的组间代价。"
    )
    head_text += (
        "\n\n[完整head一阶干预](data/rq-mechanisms/head-first-order.csv)、"
        "[输入与范围](data/rq-mechanisms/head-first-order-sources.json)及"
        "[head分析代码](../../../../research/studies/rkl_optimizers/qwen_rq_head.py)保留两bank、两窗口、"
        "三种加权和五状态的全部结果。"
    )
    sensitivity = head[
        (head.scope == "span")
        & (head["update"] == 960)
        & (head.intervention == "pooled")
        & (head.group == "all")
        & (head.arm == head.metric)
    ]
    head_text += "\n\n### 附录：受损判定的cosine阈值\n\n"
    head_text += table(
        ["终点/自身目标", "bank", "cosine小于", "受损位置质量", "自身KL份额"],
        [
            [
                r.state,
                r.bank,
                f"−{r.harm_cosine_threshold:g}",
                f"{100 * r.harmful_mass:.2f}%",
                f"{100 * r.harmful_loss_share:.2f}%",
            ]
            for r in sensitivity.itertuples()
        ],
    )
    head_text += (
        "\n\n阈值排除近乎正交的微小负投影；不改变方向和真实导数。"
        "位置数量、KL份额和损伤幅度不是同一量，不能将所有负cosine都称为显著训练障碍。"
        "导数的gain/harm保留全部正负项，不随此分类阈值截断。"
    )
    return local_text, span_text, head_text


def rewrite_links(text, current, routes):
    def replace(match):
        dest = match.group(1)
        if "://" in dest or dest.startswith(("mailto:", "/")):
            return match.group(0)
        path, sep, anchor = dest.partition("#")
        target = (OWNER / current).parent / path if path else OWNER / current
        target = target.resolve()
        if target.parent != OWNER.resolve() or not sep:
            return match.group(0)
        key = f"{target.name}#{anchor}"
        if key not in routes:
            return match.group(0)
        name = routes[key]
        return "](" + ("" if name == current else name) + "#" + anchor + ")"

    return re.sub(r"\]\(([^\s)]+)\)", replace, text)


def render():
    chunks, routes, setting, measure = evidence()
    local, span, head = new_results()
    outputs = {}
    for name, template in zip(PAGES, ("overview", "training", "composition", "learnability", "design"), strict=True):
        text = (TEMPLATES / f"rq-{template}.md.in").read_text()
        values = dict(
            SETTING=setting,
            MEASUREMENT=measure,
            LOCAL_RESULTS=local,
            SPAN_RESULTS=span,
            HEAD_RESULTS=head,
            EVIDENCE="\n\n---\n\n## 实验记录与条件对照\n\n" + "\n\n".join(chunks[name]),
        )
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        if "{{" in text:
            raise ValueError(f"Unresolved RQ report template: {name}")
        outputs[name] = text
    # Preserve moved anchors explicitly; old wrappers point to the new relevant chapter.
    for key, target in routes.items():
        if target not in outputs:
            continue
        anchor = key.split("#", 1)[1]
        present = {slug(title) for _, title in headings(outputs[target])}
        if anchor not in present and f'id="{anchor}"' not in outputs[target]:
            first, rest = outputs[target].split("\n", 1)
            outputs[target] = first + f'\n\n<a id="{anchor}"></a>\n' + rest
    for name, text in outputs.items():
        (OWNER / name).write_text(rewrite_links(text, name, routes).strip() + "\n")
    (DATA / "document-routes.json").write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n")
    # Update inbound references across maintained docs, preserving links unrelated to this owner.
    for path in (ROOT / "examples/mirroropd/docs").rglob("*.md"):
        if path.parent == OWNER:
            continue
        text = path.read_text()

        def inbound(match, path=path):
            dest = match.group(1)
            if "://" in dest or dest.startswith(("#", "/")):
                return match.group(0)
            rel, sep, anchor = dest.partition("#")
            resolved = (path.parent / rel).resolve()
            if resolved.parent != OWNER.resolve() or not sep:
                return match.group(0)
            target = routes.get(f"{resolved.name}#{anchor}")
            if target is None:
                return match.group(0)
            return "](" + os.path.relpath(OWNER / target, path.parent) + "#" + anchor + ")"

        updated = re.sub(r"\]\(([^\s)]+)\)", inbound, text)
        if updated != text:
            path.write_text(updated)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "report-complete.json").write_text(
        json.dumps(dict(pages=list(outputs), experiment_complete=True), indent=2) + "\n"
    )


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finish(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    colors = dict(rkl="#3479a6", fkl="#e68b31")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    data = OWNER / "data/fixed-prefix"
    d = pd.read_csv(data / "balanced-means.csv")
    initial = d[d.scorer == "initial"].iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for j, metric in enumerate(("tv", "rkl", "fkl")):
        for arm in ("rkl", "fkl"):
            z = d[d.arm == arm].sort_values("update")
            x = np.r_[0, z["update"].to_numpy()]
            y = np.r_[initial[metric], z[metric].to_numpy()]
            axes[0, j].plot(
                x, 100 * (initial[metric] - y) / initial[metric], "o-", label=arm.upper(), color=colors[arm]
            )
            axes[1, j].plot(x[1:], -100 * np.diff(y) / np.diff(x), "o-", label=arm.upper(), color=colors[arm])
        axes[0, j].set(title=metric.upper(), ylabel="Reduction from initial (%)", xlabel="Actual updates")
        axes[1, j].set(ylabel="Net reduction / 100 updates", xlabel="Interval ending at update")
        for ax in axes[:, j]:
            ax.axhline(0, color="grey", lw=0.7)
            ax.legend()
            ax.grid(alpha=0.2)
    fig.suptitle("RQ2: identical full-history pool, four source families equally weighted")
    finish(fig, "training-dynamics")
    residual = pd.read_csv(data / "residual-attribution.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        z = residual[(residual.arm == arm) & (residual.partition == "initial_tv")].copy()
        z["label"] = z.label.astype(int)
        z = z.sort_values("label")
        cols = ["mass", f"u960_{arm}", f"u960_{arm[0]}_l1"]
        ratio = z[cols].div(z[cols].sum()) * 100
        for j, label in enumerate(("Position mass", "Own KL share", "Own logit-gradient share")):
            axes[0, i].bar(np.arange(4) + (j - 1) * 0.23, ratio.iloc[:, j], width=0.23, label=label)
        axes[0, i].set(
            title=arm.upper(),
            xticks=np.arange(4),
            xticklabels=["<.01", ".01–.1", ".1–.4", "≥.4"],
            xlabel="Fixed initial TV",
            ylabel="Share (%)",
        )
        axes[0, i].legend(fontsize=8)
    for i, arm in enumerate(("rkl", "fkl")):
        z = residual[(residual.arm == arm) & (residual.partition == "alignment")].set_index("label")
        ratio = 100 * z[f"u960_{arm}"] / z[f"u960_{arm}"].sum()
        order = ["agree-agree", "disagree-agree", "agree-disagree", "disagree-disagree"]
        axes[1, 0].bar(
            np.arange(4) + (i - 0.5) * 0.35, ratio.loc[order], width=0.35, label=arm.upper(), color=colors[arm]
        )
        z = residual[(residual.arm == arm) & (residual.partition == "relative_decile")]
        first = z[z.label == "0"].iloc[0]
        values = [
            100 * first[f"u960_{arm}"] / z[f"u960_{arm}"].sum(),
            100 * (1 - first[f"u960_{arm}"] / first[f"initial_{arm}"]),
        ]
        axes[1, 1].bar(np.arange(2) + (i - 0.5) * 0.35, values, width=0.35, label=arm.upper(), color=colors[arm])
    axes[1, 0].set(
        xticks=np.arange(4),
        xticklabels=["Agree to agree", "Repaired", "New mismatch", "Endpoint mismatch"],
        ylabel="Endpoint own KL share (%)",
    )
    axes[1, 1].set(
        xticks=np.arange(2),
        xticklabels=["Own KL share", "Own KL reduction from initial"],
        ylabel="First response decile (%)",
    )
    for ax in axes[1]:
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("RQ3: full-pool residuals; endpoint labels descriptive, not causal groups")
    finish(fig, "residual-anatomy")
    exp = pd.read_csv(DATA / "intervention-summary.csv")
    states = ["initial", "rkl-u960", "fkl-u960"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    for i, state in enumerate(states):
        base = exp[(exp.state == state) & (exp.method == "baseline")].iloc[0]
        for j, metric in enumerate(("tv", "rkl", "fkl")):
            for method, style in (("shared_crossfit", "-"), ("position_specific", "--")):
                z = exp[(exp.state == state) & (exp.method == method)].sort_values("budget")
                axes[i, j].plot(z.budget, 100 * (base[metric] - z[metric]) / base[metric], "o" + style, label=method)
            axes[i, j].axhline(0, color="grey", lw=0.7)
            axes[i, j].set(title=f"{state}: {metric.upper()}", xlabel="Fixed-mixture RMS cap", ylabel="Reduction (%)")
            axes[i, j].legend(fontsize=8)
            axes[i, j].grid(alpha=0.2)
    fig.suptitle("RQ4: surrogate log-ratio fit does not guarantee a safe finite probability update")
    finish(fig, "span-step-sensitivity")


if __name__ == "__main__":
    figures()
    render()
