# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish the shared loss/gradient report from committed readouts, without GPU work."""

import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, ROOT, refresh_rq_reports, report_input

TEMPLATE = Path(__file__).parents[1] / "reuse_budget/report_templates" / "token-composition.md.in"


def image(path, alt, caption):
    return f"![{alt}]({path})\n\n{caption}\n"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def main():
    template = TEMPLATE.read_text()
    bench = pd.read_csv(OWNER / "data/benchmark-logratio/summary.csv")
    states = pd.read_csv(OWNER / "data/benchmark-logratio/states.csv")
    primary = states[(states.epsilon == 0.8) & (states.gamma == 0.1)]
    coverage = table(
        ["数据", "训练臂", "完成checkpoint", "完成回答", "有效tokens"],
        [
            ["Benchmark", arm.upper(), d["update"].nunique(), d.questions.sum(), f"{d.tokens.sum():,}"]
            for arm, d in bench.groupby("arm")
        ],
    )
    categories, kl, early, lengths = [], [], [], []
    for (dataset, arm), d in bench.groupby(["dataset", "arm"]):
        d = d.sort_values("update")
        first, last = d.iloc[0], d.iloc[-1]
        z = primary[(primary.dataset == dataset) & (primary.arm == arm) & (primary["update"] == last["update"])]
        b = z[z.group == "B_weak"].iloc[0]
        c = z[z.group == "C_strong"].iloc[0]
        bs = z[z.group == "B_strong"].iloc[0]
        categories.append(
            [
                dataset,
                arm.upper(),
                f"{100 * b.token_share:.2f}% / {100 * b.loss_share:.2f}%",
                f"{100 * bs.token_share:.2f}% / {100 * bs.loss_share:.2f}%",
                f"{100 * c.token_share:.2f}% / {100 * c.loss_share:.2f}%",
            ]
        )
        kl.append(
            [
                dataset,
                arm.upper(),
                f"{first.mean_rkl:.4f} → {last.mean_rkl:.4f}",
                f"{first.mean_fkl:.4f} → {last.mean_fkl:.4f}",
            ]
        )
        early.append(
            [
                dataset,
                arm.upper(),
                f"{100 * first.early_loss_share:.2f}% → {100 * last.early_loss_share:.2f}%",
                f"{100 * first.early_gradient_share:.2f}% → {100 * last.early_gradient_share:.2f}%",
            ]
        )
        lengths.append(
            [
                dataset,
                arm.upper(),
                f"{first.mean_length:.1f} → {last.mean_length:.1f}",
                f"{int(first.capped)} → {int(last.capped)}",
            ]
        )
    values = dict(
        BENCH_CATEGORIES=table(["bench", "臂", "B弱：数量／loss", "B强：数量／loss", "C强：数量／loss"], categories)
        + "\n\n表中为u960，分母均为该bench／该臂。B_weak数量多，却只承载少量自身KL；"
        "B_strong与C_strong则承担大量残差。因此‘大多数token接近’不能推出‘剩余loss大多没梯度’。"
        "FKL与RKL的weak标签使用不同自身梯度，即使阈值相同，也不代表相同参数可训练性。",
        BENCH_KL=table(["bench", "臂", "RKL：u96→u960", "FKL：u96→u960"], kl)
        + "\n\n这六条自身访问分布的端点都显示双KL降低，仍不能据端点宣称中间过程单调。"
        "相同u960下RKL轨迹的RKL较低、FKL轨迹的FKL较低，符合目标方向的取舍；"
        "它们又与固定teacher64历史上FKL臂RKL略升的现象不同，表明历史来源是解释结论的必要条件。",
        BENCH_EARLY=table(["bench", "臂", "前10%自身loss份额：u96→u960", "前10%梯度份额：u96→u960"], early)
        + "\n\n后期前10%约承担11–13%的自身loss，通常略高于位置占比；"
        "它仍有残差，但没有承载大多数loss。前部份额略升可以与完整均值下降并存，"
        "可能只是后部下降更快，不能解读成前部绝对误差必然上升。",
        BENCH_LENGTH=table(["bench", "臂", "平均长度：u96→u960", "finish_reason=length条数"], lengths)
        + "\n\nAIME24明显长于MATH500，且FKL后期AIME24更长，说明合并bench的token均值会改变题型权重。"
        "这也是主图分bench展示、同时报告题等权构成的原因；不能由长度增长单独判断泛化或遗忘。",
    )
    thresholds = []
    replay_file = OWNER / "data/onpolicy-logratio/summary.csv"
    if replay_file.exists():
        sources = json.loads((OWNER / "data/onpolicy-logratio/sources.json").read_text())
        models = sources["plan"]["models"]
        expected = {0, 16, 48, 112, 176, 304, 464, 624, 784, 944}
        if len(models) != 20 or any("source_outer" not in model for model in models):
            raise ValueError("Canonical replay report requires the original shuffled-prompt plan")
        replay = pd.read_csv(replay_file)
        if len(replay) != 20 or any(set(d["update"]) != expected for _, d in replay.groupby("arm")):
            raise ValueError("Replay report requires all 20 committed stages; missing stages must not be imputed")
        for arm, d in replay.groupby("arm"):
            coverage += (
                "\n| "
                + " | ".join(
                    map(
                        str,
                        ["原题序重采样", arm.upper(), d["update"].nunique(), d.prompts.sum(), f"{d.tokens.sum():,}"],
                    )
                )
                + " |"
            )
        pieces = [
            "以下图R1–R3的两列分别为RKL、FKL轨迹，横轴是批次开始时实际updates，"
            "各点对应不同原训练批次；每点256题、全部有效位置参加统计。"
        ]
        for name, title, caption in [
            (
                "paper-abc",
                "R1：论文A/B/C数量比例",
                "纵轴为原始token百分比，弱／强梯度合并。"
                "A表示教师更偏好生成action，C表示学生更偏好；这是描述性分歧数量，不包含误差幅度。",
            ),
            (
                "composition-token_share",
                "R2：六类token比例",
                "纵轴为六类token百分比，每柱100%。B_weak的增减需与R3合看，不能把比例稳定当作每个位置不再变化。",
            ),
            (
                "composition-own_loss_share",
                "R3：六类完整自身KL份额",
                "纵轴为own_loss_share×100%。"
                "左臂分解RKL、右臂分解FKL；若weak类数量多而loss份额小，局部饱和不是多数残差的描述。",
            ),
        ]:
            pieces += [f"### 图{title}", image(f"figures/onpolicy-logratio/{name}.png", title, caption)]
        pieces += [
            "### 各类位置承担的局部梯度份额",
            image(
                "figures/onpolicy-logratio/composition-gradient_share.png",
                "原题序六类logit梯度份额",
                "两列分别为RKL与FKL训练轨迹；横轴是批次生成前updates，纵轴为百分比。"
                "分子为类内完整位置自身logit梯度L1之和，分母为本阶段全部位置该量之和。"
                "每柱100%，颜色沿用六类；这是独立logits空间的信号预算，不是参数或Adam更新份额。",
            ),
            "### 完整位置均值与覆盖",
            table(
                ["臂", "开始updates", "回答", "tokens", "平均长度", "RKL", "FKL", "达到cap"],
                [
                    [
                        r.arm.upper(),
                        r.update,
                        r.prompts,
                        r.tokens,
                        f"{r.mean_length:.1f}",
                        f"{r.mean_rkl:.4f}",
                        f"{r.mean_fkl:.4f}",
                        r.length_capped,
                    ]
                    for r in replay.itertuples()
                ],
            ),
        ]
        rs = pd.read_csv(OWNER / "data/onpolicy-logratio/states.csv")
        rs = rs[(rs.scope == "position_l1") & (rs.epsilon == 0.8) & (rs.gamma == 0.1)]
        own = []
        for arm, d in replay.groupby("arm"):
            d = d.sort_values("update")
            a, b = d.iloc[0], d.iloc[-1]
            z = rs[(rs.arm == arm) & (rs["update"] == b["update"])]
            weak = z[z.group.str.endswith("weak")]
            own.append(
                [
                    arm.upper(),
                    f"{a.mean_own_loss:.4f} → {b.mean_own_loss:.4f}",
                    f"{100 * weak.token_share.sum():.2f}%",
                    f"{100 * weak.own_loss_share.sum():.2f}%",
                ]
            )
        pieces += [
            table(["臂", "自身KL：u0→u944", "u944弱梯度数量份额", "u944弱梯度loss份额"], own),
            "上述均值同时混合模型变化、批次题目难度和访问prefix变化，不是对同一批token的拟合曲线。"
            "平台是否源自有信号但无法转成参数下降，仍需要固定batch的参数梯度和实际步投影。",
        ]
        pieces += [
            "u944的RKL臂C_weak仅占约0.62%位置，却承担约7.03%自身KL；"
            "FKL臂对应约0.30%位置、0.035%自身KL。"
            "因此局部弱信号不能解释全部平台，但RKL仍有少量高残差弱信号位置值得逐例追踪。"
            "两臂的弱梯度使用各自目标公式；这不是相同prefix下的因果干预。"
        ]
        early_file = OWNER / "data/onpolicy-logratio/early-position.csv"
        if early_file.exists():
            pieces += [
                "### 图R4：前10%位置的完整loss与logit梯度份额",
                image(
                    "figures/onpolicy-logratio/early-position.png",
                    "原题序前10%位置贡献",
                    "左图为自身KL份额，右图为自身logit梯度L1份额，纵轴均为百分比，横轴为开始updates。"
                    "每题前ceil(0.1×长度)位置进入分子，所有位置进入分母。"
                    "与benchmark图的0–1纵轴单位不同；10%是近似均匀密度参考，不是对齐目标。",
                ),
            ]
        values["REPLAY_RESULTS"] = "\n\n".join(pieces)
        values["REPLAY_SOURCES"] = (
            "[原题序覆盖与双KL](data/onpolicy-logratio/summary.csv) · "
            "[全部分类数值](data/onpolicy-logratio/states.csv) · "
            "[原题序输入指纹](data/onpolicy-logratio/sources.json)。"
        )
        for arm in ("rkl", "fkl"):
            for scope in ("position_l1", "coordinate_abs"):
                thresholds.append(
                    image(
                        f"figures/onpolicy-logratio/thresholds-{arm}-{scope}.png",
                        f"原题序 {arm} {scope}",
                        f"原题序回放、{arm.upper()}臂。"
                        + (
                            "G为整位置梯度L1，和主文定义一致。"
                            if scope == "position_l1"
                            else "G改为生成action单坐标的绝对梯度；尺度不同，不能与整位置L1共用弱梯度语义。"
                        )
                        + "格内横轴为该批生成前updates，纵轴为六类原始token比例。",
                    )
                )
    else:
        values["REPLAY_RESULTS"] = (
            "原题序回放尚未形成完整20阶段的已提交汇总，本节不使用部分RKL轨迹冒充两臂结果。"
            "完成全部forward后会按同一分类定义发布A/B/C、六类数量、六类KL份额和前10%贡献图。"
            "已有原训练与固定历史证据见[训练动态](training.md)。"
        )
        values["REPLAY_SOURCES"] = "原题序回放原始工件在仓库runs/qwen-b256-replayed-logratio/；未完成数据不补零。"
    for bench_name in ("MATH-500", "AMC23", "AIME24"):
        for arm in ("rkl", "fkl"):
            thresholds.append(
                image(
                    f"figures/benchmark-logratio/thresholds-{bench_name}-{arm}.png",
                    f"{bench_name} {arm}阈值扫描",
                    f"{bench_name}、{arm.upper()}轨迹、每题sample0；G使用整位置自身logit梯度L1。"
                    "每格六类重新划分，长回答仍有更高权重。上下格只改变梯度阈值，左右格只改变log-ratio阈值；"
                    "不能从某格的weak数量直接估计总体参数梯度。",
                )
            )
    from .qwen_tv_report import section as tv_section

    values.update(COVERAGE=coverage, THRESHOLDS="\n\n".join(thresholds), TV_RESULTS=tv_section())
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    if re.search(r"\{\{\w+\}\}", template):
        raise ValueError("Unresolved report template field")
    report_input("token-composition.md").write_text(template)
    refresh_rq_reports()
    subprocess.run(
        [
            "python3",
            str(ROOT / "examples/mirroropd/tools/maintenance/pipeline.py"),
            "format",
            str(OWNER / "token-composition.md"),
        ],
        cwd=ROOT,
        check=True,
    )
    print("Published consolidated token composition report")


if __name__ == "__main__":
    main()
