# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Extend the historical numerical workbook with the new contrasts and proposed designs."""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

NAVY = "19354C"
TEAL = "006E78"
AMBER = "995017"


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in ["W", "F"] else 1 for c in str(text))


def markdown_tables(path):
    raw = path.read_text()
    blocks = re.findall(r"(?m)(?:^\|.*\|\n)+", raw + "\n")
    for b in blocks:
        rows = [[i.strip() for i in row.strip("|").split("|")] for row in b.strip().splitlines()]
        yield pd.DataFrame(rows[2:], columns=rows[0])


def workbook(root):
    wb = load_workbook(root / "historical/review.xlsx")
    legacy = wb.sheetnames
    overview = []
    index = 0

    def add(title, note, df, design=False, custom=None, wide=False):
        nonlocal index
        sh = wb.create_sheet(title, index=index)
        index += 1
        sh.sheet_view.showGridLines = False
        sh.sheet_view.zoomScale = 88
        color = AMBER if design else TEAL
        sh.sheet_properties.pageSetUpPr.fitToPage = True
        sh.sheet_properties.tabColor = color
        sh.page_setup.orientation = "landscape"
        sh.page_setup.fitToWidth = 1
        sh.page_setup.fitToHeight = 0
        sh.freeze_panes = "C4" if len(df.columns) > 3 else "B4"
        sh.print_title_rows = "1:3"
        sh.merge_cells(start_row=1, end_row=1, start_column=1, end_column=len(df.columns))
        sh["A1"] = title + "    /    " + note
        sh["A1"].fill = PatternFill("solid", fgColor=NAVY)
        sh["A1"].font = Font(name="Microsoft YaHei", size=12, bold=True, color="FFFFFF")
        sh["A1"].alignment = Alignment(vertical="center", wrap_text=True, indent=1)
        sh.row_dimensions[1].height = 43
        sh.row_dimensions[2].height = 7
        sh.row_dimensions[3].height = 25
        for j, field in enumerate(df.columns, 1):
            c = sh.cell(3, j, field)
            c.fill = PatternFill("solid", fgColor=color)
            c.font = Font(name="Microsoft YaHei", color="FFFFFF", bold=True)
            c.alignment = Alignment(vertical="center", indent=1)
            colwidth = (
                custom[j - 1]
                if custom
                else max(
                    14, min(42, max([width(field), *[width(x) for x in df[field].head(90) if isinstance(x, str)]]) + 5)
                )
            )
            sh.column_dimensions[get_column_letter(j)].width = colwidth
        for i, row in enumerate(df.itertuples(index=False, name=None), 4):
            lines = 1
            for j, v in enumerate(row, 1):
                if pd.isna(v):
                    v = None
                c = sh.cell(i, j, v)
                if isinstance(v, float):
                    c.number_format = "0.0000;[Red](0.0000);0.0000"
                c.font = Font(name="Microsoft YaHei", size=10, color=NAVY, bold=(j == 1))
                c.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
                if i % 2 == 0:
                    c.fill = PatternFill("solid", fgColor="EAF3F5" if not design else "FCF2E7")
                if isinstance(v, str):
                    lines = max(
                        lines, 1 + int(width(v) / max(8, (sh.column_dimensions[get_column_letter(j)].width - 3) * 0.82))
                    )
            sh.row_dimensions[i].height = 18 * lines + 7 if wide or lines > 1 else 22
        sh.auto_filter.ref = f"A3:{get_column_letter(len(df.columns))}{len(df) + 3}"
        overview.append((title, "方案，未执行" if design else "历史数据复算", note))
        return sh

    core = [
        (
            "主要结果",
            "joined",
            "18 个终点。I、T 为初始、教师固定前缀的每位置反向 KL，单位为毫 nat。"
            "dev 为 u320，fast 与 win 为 u640 的 8K 与 31K 严格正确率。",
        ),
        (
            "来源交互复算",
            "interaction",
            "Polaris 减 JustRL，各自先算 arm 减教师来源。late 为晚成功，late4 为 pass@4 的晚增量。sim 对该组十项校正。",
        ),
        (
            "存活与转化",
            "late",
            "正数表示 arm 高于教师来源。"
            "W 为活到 8K，Q 为活着后的成功，wrong 只含 8K 后新增错误结束。Kextra 为额外 K 词元。",
        ),
        (
            "删一任务",
            "omissions",
            "interaction 是该任务自己的 pass@4 交互，leave_out 是去掉该任务后的其余任务等权交互。",
        ),
        (
            "六源选方",
            "selection",
            "winner 由 rule 选出。score 为其末点分，est 是相对固定当前来源的差。"
            "每轮重选，boot_retention 为保留同一选择的频率。",
        ),
        (
            "双库交换",
            "bank_trade",
            "教师来源减当前来源，单位为毫 nat。"
            "trade 是 64 题中初始库变差且教师库变好的题数。improve 是双库同时改善题数。",
        ),
        (
            "同题关联",
            "within_prompt",
            "同题教师来源减当前来源的前缀风险差与 u320 开发集准确率差的 Pearson 相关。4 次尝试，有较大抽样误差。",
        ),
        (
            "续写两组矩阵",
            "matrix",
            "固定每行前缀再给 8K。Y 为正确率，done 为正常停止，wrong 为错误停止，extra_tokens 为词元。"
            "uncredited 排除已有得分的前缀。",
        ),
        (
            "两组续写贡献",
            "handoff",
            "FKL 比 TC 和 TT，RKL 比 C7 和 S7。"
            "diagonal 为两者自续差。writer 加 solver 等于 diagonal。difference 为 solver 减 writer。",
        ),
        (
            "停笔上界15项",
            "oracle_grid",
            "主看 grid_lower 与 grid_upper。三种前缀乘五种控制器的同时带，est 是 C7 下估计减保留 S7 内容时的上估计。",
        ),
        (
            "停笔积分",
            "oracle",
            "SS、SC、CC 的第一字母代表非终止词分布，第二字母为停笔。low、high 是缺失判分两端，replay 是原采样。",
        ),
        ("前缀稳健性", "oracle_sensitivity", "按前缀作者与逐项删任务复核。删任务只列点估计。"),
        (
            "实际停笔互换",
            "hazard_cells",
            "给定 cut 后的采样值，区别于积分。C7 内容配 S7 停笔有较多无支持回退，不能对称解释。",
        ),
        ("不看判分的界", "stop_bound", "只换两个固定策略时，首停分布正部总量上界可能远高于净终止率差。"),
        ("逐任务六源", "source_tasks", "u320 和 u640 的题集不同。每题 4 答，按任务内题等权。"),
    ]
    for name, file, note in core:
        frame = pd.read_csv(root / "tables" / (file + ".csv"))
        if file == "joined":
            frame = frame[
                [
                    "pair",
                    "source",
                    "dev",
                    "fast",
                    "win",
                    "fast4",
                    "win4",
                    "W",
                    "Q",
                    "late",
                    "late4",
                    "Kextra",
                    "I80",
                    "T80",
                    "I320",
                    "T320",
                    "I640",
                    "T640",
                ]
            ]
        add(name, note, frame)
    designs = list(markdown_tables(root / "manuscript/experiments.md"))
    assert list(map(len, designs)) == [5, 6, 9]
    for df, (title, note, col) in zip(
        designs,
        [
            (
                "优先级与反证",
                "先检验同一学生上的来源和续写，再验证改变监督位置能否提高任务成绩。",
                [13, 39, 43, 43, 45],
            ),
            ("六组新训练", "B256，复用 16，u160，训练 16K。每个训练 2560 条新答。", [12, 23, 25, 92]),
            ("统一八项", "全部上限 32768。IFEval 另从同次生成回看 8192。与历史旧八项分开。", [26, 14, 20, 20, 83]),
        ],
        strict=True,
    ):
        if title == "统一八项":
            for colname in df.columns[1:4]:
                df[colname] = pd.to_numeric(df[colname], errors="coerce")
            assert df.iloc[:-1, 3].sum() == 10283
        add(title, note, df, True, col, True)
    costs = pd.DataFrame(
        [
            ["P0a", "原交互复现", 4, 3, 640, 64, 16, 30720, 151200, "5 个非零检查点各做 630 × 4，不含初始与独立题"],
            ["P1", "状态干预", 8, 3, 80, 64, 16, 7680, None, "新答数按标准批量折算，候选前缀与分支续写另计"],
            ["P2", "双向六组", 6, 3, 160, 256, 16, 46080, 226226, "18 个终点及 4 个原始模型各 10283 答"],
        ],
        columns=["组别", "实验", "条件", "种子", "步数", "批量", "复用", "新答", "评测答数", "不含额外干预"],
    )
    add(
        "计划预算",
        "各项独立核算。实际算力还取决于模型大小、生成长度与回放。",
        costs,
        True,
        [12, 20, 12, 12, 12, 12, 12, 13, 18, 52],
        True,
    )
    for key in legacy:
        t = wb[key]["A1"].value
        overview.append((key, "历史冻结表", str(t).split("/")[-1].strip()))
    index = 0
    hub = add(
        "索引",
        "2026-12-17    /    点击工作表名跳转。百分比与百分点需按列区分。历史冻结表使用独立重抽，正文区间以新表为准。",
        pd.DataFrame(overview, columns=["工作表", "状态", "如何读取"]),
        False,
        [30, 24, 108],
        True,
    )
    for i in range(4, hub.max_row + 1):
        cell = hub.cell(i, 1)
        cell.hyperlink = f"#'{cell.value}'!A1"
        cell.font = Font(name="Microsoft YaHei", color=TEAL, underline="single", bold=True, size=10)
    wb.active = 0
    wb.save(root / "review.xlsx")
    other = load_workbook(root / "review.xlsx", read_only=True)
    assert len(other.sheetnames) == len(legacy) + 20 and other["主要结果"].max_row == 21
    print("Workbook validated", len(other.sheetnames))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    workbook(parser.parse_args().root)
