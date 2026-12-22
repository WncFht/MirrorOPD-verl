# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the Chinese review workbook from the released numerical summaries."""

import pandas as pd
from curves import inp, out, root
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def main():
    wb = Workbook()
    wb.remove(wb.active)

    def sheet(title, desc, d, wide=(), gaps=()):
        sh = wb.create_sheet(title)
        sh.sheet_view.showGridLines = False
        sh.sheet_properties.pageSetUpPr.fitToPage = True
        sh.sheet_properties.tabColor = "147D80"
        sh.freeze_panes = "C4"
        widths = []
        for i, c in enumerate(d.columns):
            size = max(13, len(c) + 3, 21 if i < 2 else 0)
            if c in wide:
                size = min(80, max(size, round(d[c].astype(str).str.len().quantile(0.96)) + 3))
            widths.append(size)
        sh.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(6, len(d.columns)))
        cell = sh.cell(1, 1, title + "    /    " + desc)
        cell.fill = PatternFill("solid", fgColor="16354D")
        cell.font = Font(name="Microsoft YaHei", size=12, color="FFFFFF", bold=True)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        sh.row_dimensions[1].height = 40
        sh.row_dimensions[3].height = 24
        for i, c in enumerate(d.columns, 1):
            sh.column_dimensions[get_column_letter(i)].width = widths[i - 1]
            v = sh.cell(3, i, c)
            v.font = Font(name="Calibri", bold=True, color="FFFFFF")
            v.fill = PatternFill("solid", fgColor="137579")
        alt = PatternFill("solid", fgColor="EEF6F8")
        for i, values in enumerate(d.itertuples(index=False, name=None), 4):
            for j, x in enumerate(values, 1):
                if pd.isna(x):
                    continue
                c = sh.cell(i, j, x)
                if isinstance(x, float):
                    c.number_format = (
                        "0.0000"
                        if d.columns[j - 1]
                        in [
                            "D",
                            "mean_cka_vs_u0",
                            "mean_cka_vs_teacher",
                            "init",
                            "teacher",
                            "rho",
                            "centered",
                            "pooled",
                        ]
                        else "0.00"
                    )
                if isinstance(x, str) and len(x) > widths[j - 1]:
                    c.alignment = Alignment(vertical="center", wrap_text=True)
                    sh.row_dimensions[i].height = max(sh.row_dimensions[i].height or 17, 29)
                if i % 2 == 0:
                    c.fill = alt
        sh.auto_filter.ref = f"A3:{get_column_letter(len(d.columns))}{len(d) + 3}"
        for g in gaps:
            c = get_column_letter(d.columns.get_loc(g) + 1)
            sh.conditional_formatting.add(
                f"{c}4:{c}{len(d) + 3}",
                ColorScaleRule(
                    start_type="num",
                    start_value=-6,
                    start_color="F6CEBA",
                    mid_type="num",
                    mid_value=0,
                    mid_color="FFFFFF",
                    end_type="num",
                    end_value=6,
                    end_color="93D7D0",
                ),
            )

    def table(key, folder=out):
        return pd.read_csv(folder / (key + ".csv"))

    p = table("panels")
    line = p.query("rule=='strict'")
    z = table("contrasts")
    s = table("screen")
    brief = [
        [
            "01 同学生换教师",
            "R1，u144–480 平均",
            "24K 时平均分差 9.81，pass@16 差 0.05。8K 时后者为 12.60。",
            "教师与来源",
        ],
        [
            "02 反例",
            "MiMo SFT，E93 减 E91",
            "24K 的 pass@16 差 7.71。扣去各自初始读出差后为 5.21，区间跨零。",
            "配对区间",
        ],
        ["03 交互", "当前学生来源与教师来源", "J 和 P 的 pass@4 分差对时限的响应相差 11.47 点。", "配对区间"],
        [
            "04 是否只重加权",
            "同题跨编号配对",
            "若只按最终成败加权，则 effect 应为零。R1 u480 在 8K 得 15.53。",
            "成功时间",
        ],
        [
            "05 同前缀",
            "C7 续写对 S7 续写",
            "固定两套前缀，续写者贡献 6.43 点。按适用样本占比折回全体约 0.90 点。",
            "交叉效应",
        ],
        ["06 平台与漂移", "Qwen 两个窗口", "u816–960 减 u176–320。均值可以很平，逐题成功概率仍在变化。", "逐题变化"],
        [
            "07 方法筛选",
            "24 条 u160 对 R",
            "字段 8 和 24 为 Math5，p32_24 为 Contest4。不同评价维度不能交换。",
            "同时区间",
        ],
        [
            "08 计分",
            "strict / prefix / grader",
            "自然结束且正确、截断文本重判、原始判分分开。avg 是所有槽均值，firstk 用前 k 个槽。",
            "多次尝试",
        ],
        ["09 成本", "allocation", "同一最大预算拆成三短对一长。实际消耗不同。", "分配预算"],
        [
            "10 证据",
            "协议与原始记录",
            "单位为百分数或百分点，长度为 token 或 K。题目配对区间不包括训练种子。",
            "实验出处",
        ],
    ]
    sheet(
        "阅读顺序",
        "2026-12-17 冻结的 CPU 复算。英文主稿中的对照可按键筛选。",
        pd.DataFrame(brief, columns=["问题", "比较", "读法", "工作表"]),
        ["比较", "读法"],
    )
    show = [
        "panel",
        "model",
        "group",
        "cap",
        "avg",
        "p2",
        "p4",
        "p8",
        "p16",
        "p32",
        "stop",
        "wrong",
        "unfinished",
        "tokens",
        "observed_hits",
    ]
    sheet(
        "教师与来源",
        "同一面板、同一任务集比较。31K 为 31744。",
        line[
            line.panel.isin(["novR", "fixed64", "sftMi", "baseMi", "online640", "longJ", "olm"])
            & line.cap.isin([8, 24, 31, 32])
        ][show],
        ["model"],
    )
    sheet(
        "配对区间",
        "gap 为左减右。8-full 是 8K 分差减原上限分差。band 为同一比较多格同时带。",
        z[
            z.panel.isin(["novR", "fixed64", "sftMi", "baseMi", "online640", "q32", "qwen3", "novQ", "just3"])
            & z.group.isin(["Math3", "Math5", "Contest4", "Contest2"])
            & z.metric.isin(["avg", "p4", "p16", "p32"])
            & z.cap.isin(["8", "24", "31", "8-full"])
        ],
        ["contrast"],
        ["gap"],
    )
    for name, key, desc in [
        ("成功时间", "invariance", "early 为两答均成功条件下的早答比例。timing 加 single 等于 gap。"),
        ("来源交互", "interactions", "J 减 P，再减教师来源下同一个差。normalized 为共同成功条件下的差。"),
        ("分配预算", "allocation", "最大 token 数一致，实际生成量见最后两列。"),
        ("覆盖交集", "overlap", "两边都曾答对的题数是 both。mix_adv 相对先随机选择模型再抽两次。"),
        ("交叉续写", "crossover", "每行固定前缀作者 writer 与续写者 reader。Y 为严格成功率。"),
        ("交叉效应", "handoff_effects", "Y 为严格成功率，population_mass 按原题目有效比例折回全体。"),
        ("存活选择", "survivors", "同一余量下从自己轨迹逐步切换到同一批前缀。"),
        ("分歧干预", "decisions", "teacher top1 替换 student top1。严格分救回与损伤分别统计。"),
        ("终止探针", "readers", "69 题，已知自然终止位置的实际停止概率。"),
        ("训练窗口", "windows", "每窗口十个读出。init 和 teacher 是反向 KL。"),
        ("逐题变化", "drift", "sq 为去对角二阶矩，单位为百分点平方。"),
        ("同时区间", "simultaneous", "24 个 u160 方案对 R。family 区间在 96 格上同时校正。"),
        ("迟答核算", "accounting", "early 加 converted 加 new 等于 strict。live 为 8K 时仍存活。"),
        ("非数学", "ood", "各领域原上限严格均分和原判。IFEval 8K，其余 24K。"),
    ]:
        sheet(
            name, desc, table(key), ["contrast", "model", "metric", "panel"], ["delta"] if key == "simultaneous" else []
        )
    sheet(
        "Qwen总览", "8、24 是 Math5 的生成上限。d_ 为相对 R 的差。", s, ["model"], ["d_8", "d_24", "d_p32_24", "d_ood3"]
    )
    sheet(
        "多次尝试",
        "首 k 样本均分是 firstk，pk 是按子集平均的 pass@k。缺少该采样数则留空。",
        line[
            line.panel.isin(["novR", "sftMi", "baseMi", "q32"])
            & line.group.isin(["Math5", "Contest2", "Contest4"])
            & line.cap.isin([4, 8, 12, 16, 24])
        ],
        ["model"],
    )
    for name, k, desc in [
        ("几何", "geometry-associations", "KL 吸收上的相关，不能充当 accuracy 预测验证。"),
        ("旧47条件", "repo_clean_47_conditions", "固定前缀库相对降幅，41 个 u320 和 6 个 u64。"),
        ("学习内容", "assignment", "五位同尺寸教师，120 种排列，越小的名次表示真实配对越突出。"),
        ("文献", "works", "阅读时的论文版本和证据位置。"),
        ("实验出处", "qmap", "100 个原始 Math5 评测档。其余协议见压缩包 sources.csv 和 rmap.csv。"),
    ]:
        sheet(
            name,
            desc,
            table(k, inp),
            [
                "teacher",
                "student",
                "run_id",
                "title",
                "location",
                "topic",
                "link",
                "source",
                "sha256",
                "model",
                "key",
                "metric",
                "question_panel",
            ],
        )
    if (out / "expanded.csv").exists():
        sheet("追加动量", "补入 AdamW .80 的 25 个方案共 100 个对照项。", table("expanded"), ["model"], ["delta"])
    tasks = pd.read_csv(out / "tasks.csv.gz")
    z = tasks[tasks.panel.isin(["sftMi", "baseMi", "longJ", "olm"]) & tasks.rule.eq("strict")]
    z = z[z.cap == z.groupby(["panel", "task"]).cap.transform("max")]
    sheet(
        "旧八项",
        "MiMo、Olmo 与 R1 旧八项评测按各自原始上限展示。",
        z[["panel", "model", "task", "cap", "n", "avg", "p4", "p10", "p16", "stop", "wrong", "unfinished"]],
        ["model", "task"],
    )
    wb.save(root / "review.xlsx")


if __name__ == "__main__":
    main()
