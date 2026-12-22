# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Typeset dense tables from the computed results and a local citation ledger."""

import numpy as np
import pandas as pd
from curves import inp, out, root

paper = root / "paper"


def refs():
    extra = [
        ("codex", "Mark Chen et al.", "Evaluating Large Language Models Trained on Code", "2107.03374"),
        ("trpo", "John Schulman et al.", "Trust Region Policy Optimization", "1502.05477"),
        (
            "gkd",
            "Rishabh Agarwal et al.",
            "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes",
            "2306.13649",
        ),
        (
            "yue",
            "Yang Yue et al.",
            "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?",
            "2504.13837v5",
        ),
        (
            "yangstats",
            "Chen Yang",
            "When Pass@k Crossovers Are Real---and Why: Paired Inference and the Markov Kernel of RLVR",
            "2609.22547v3",
        ),
        (
            "synergy",
            "Emre Can Acikgoz et al.",
            "Understanding the Synergy between SFT, RLVR, and OPD in LLM Post-Training",
            "2609.31900v1",
        ),
        (
            "vanish",
            "Lei Zhao et al.",
            "Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals",
            "2610.11247v1",
        ),
        ("geometry", "Zhennan Shen et al.", "On the Geometry of On-Policy Distillation", "2606.07082v3"),
        ("topd", "Zhengpeng Xie et al.", "Trust Region Policy Distillation", "2607.04751v2"),
        ("eopd", "Woogyeol Jin et al.", "Entropy-Aware On-Policy Distillation of Language Models", "2603.07079v3"),
    ]
    for x in pd.read_csv(inp / "works.csv").itertuples():
        extra.append(
            (
                x.key,
                x.author.replace(" 等", " et al.").replace("、", ", "),
                x.title.replace("’", "'"),
                x.link.split("/")[-1],
            )
        )
    lines = [r"\begingroup\small\raggedright\begin{thebibliography}{99}\setlength{\itemsep}{3pt}"]
    for key, author, title, num in sorted(extra, key=lambda k: k[1]):
        title = title.rstrip(".")
        lines.append(
            r"\bibitem{"
            + key
            + "} "
            + author.rstrip(".")
            + ". "
            + title
            + ("" if title.endswith("?") else ".")
            + r" \href{https://arxiv.org/abs/"
            + num
            + "}{arXiv:"
            + num
            + "}."
        )
    lines.append(r"\end{thebibliography}\endgroup")
    (paper / "references.tex").write_text("\n".join(lines) + "\n")


def table(f, cols, rows, align, desc, size="small"):
    print(rf"\begin{{center}}\{size}\begin{{tabular}}{{{align}}}\toprule", file=f)
    print(" & ".join(cols) + r"\\\midrule", file=f)
    for row in rows:
        print(
            " & ".join([str(v) if isinstance(v, str) else ("---" if pd.isna(v) else f"{v:.2f}") for v in row]) + r"\\",
            file=f,
        )
    print(r"\bottomrule\end{tabular}\captionof{table}{" + desc + r"}\end{center}", file=f)


def typeset():
    p = pd.read_csv(out / "panels.csv").query("rule=='strict'")
    d = pd.read_csv(out / "screen.csv").set_index("model")
    q = p.query("panel=='q32' and cap==24 and group=='Math5'").set_index("model")
    z = pd.read_csv(out / "simultaneous.csv")
    with (paper / "appendix-tables.tex").open("w") as f:
        print(r"\topic{A wider comparison on fixed histories}", file=f)
        x = p.query("panel=='fixed64' and group=='Math5'").set_index(["model", "cap"])
        rows = []
        for a in [
            "justrl",
            "brorl",
            "nemotron",
            "deepscaler",
            "deepcoder",
            "r7",
            "polaris",
            "light",
            "skywork",
            "minimath",
        ]:
            student = a + "-64"
            rows.append(
                [
                    a,
                    x.loc[(a, 31), "avg"],
                    x.loc[(student, 8), "avg"],
                    x.loc[(student, 31), "avg"],
                    x.loc[(student, 8), "p4"],
                    x.loc[(student, 31), "p4"],
                    x.loc[(student, 31), "stop"],
                ]
            )
        table(
            f,
            ["Teacher", "T avg 31", "S avg 8", "S avg 31", "S pass4 8", "S pass4 31", "S stop 31"],
            rows,
            "lrrrrrr",
            r"Fixed64 Math5 percentages. T denotes the teacher, S its u64 student. The initial "
            r"student scores 44.66 at 31K. Teachers and students are evaluated separately.",
        )
        print(r"\subsection{Single-draw versus repeated success at different deadlines}", file=f)
        x = p.query("panel=='novR' and group=='Contest2'").set_index(["model", "cap"])
        rows = []
        for b in [2, 4, 7, 8, 12, 16, 20, 24]:
            rows.append(
                [str(b) + "K", *[x.loc[(m, b), k] for k in ["avg", "p4", "p8", "p16"] for m in ["J480", "P480"]]]
            )
        table(
            f,
            ["Cap", "J avg", "P avg", "J @4", "P @4", "J @8", "P @8", "J @16", "P @16"],
            rows,
            "lrrrrrrrr",
            r"Contest2 u480. The avg column is the mean over 16 draws. The other columns show oracle "
            r"pass rates. The very early floor is visible at 2K.",
        )
        print(r"\topic{Complete u160 simultaneous comparison}", file=f)
        print(
            r"The reference is R, B256 current RKL at $10^{-6}$. Each entry gives a difference in "
            r"percentage points. Intervals reported in the last column apply to the 24K average, "
            r"adjusted over the full four-outcome family. The file \file{simultaneous.csv} contains "
            r"all intervals. A positive estimate can be small relative to this uncertainty.",
            file=f,
        )
        rows = []
        for k, v in z.groupby("model", sort=False):
            t = v.set_index("metric")
            r = t.loc["24"]
            rows.append(
                [
                    r"\file{" + k + "}",
                    *[t.loc[m, "delta"] for m in ["8", "24", "p32_24", "ood3"]],
                    f"[{r.family_low:.2f}, {r.family_high:.2f}]",
                ]
            )
        table(
            f,
            ["Checkpoint", "8K", "24K", "pass@32", "OOD3", "Joint CI, 24K"],
            rows,
            "lrrrrr",
            r"The 24 alternatives evaluated on all four metrics. R and F with numerical suffixes "
            r"denote learning rates in units of one millionth. F10 and F100 are u160 readouts from "
            r"longer sweeps.",
            "footnotesize",
        )
        print(
            r"The shared multiplier is the bootstrap 95th percentile of the largest absolute centered "
            r"effect divided by its bootstrap standard deviation across 96 cells. All cells reuse "
            r"each question draw within task. For a bootstrap standard deviation of zero we apply a "
            r"numerical floor. A pointwise interval for the same estimand in another table can differ "
            r"slightly because the independent task resampling streams are indexed within each panel.",
            file=f,
        )
        print(
            r"\must{Selection.} The screen groups alternative u160 Qwen recipes with complete "
            r"auxiliary-domain linkage, separating the B64 teacher fork and the B64 current-only "
            r"branch. It includes schedule and optimizer changes. It is a retrospective family of "
            r"comparisons, not a matched factorial or a correction for every exploratory choice.",
            file=f,
        )
        for i, batch in enumerate(np.array_split(d.index.to_numpy(), 3)):
            print(r"\topic{Math5 evaluation ledger, part " + str(i + 1) + " of 3}", file=f)
            print(
                r"Each row is a recorded evaluation. Columns 4K through 24K are strict single-draw "
                r"percentages on Math5. The next column is Contest4 pass@32 at 24K. Stop is natural "
                r"completion on Math5 at 24K. OOD3 uses separate task deadlines. A dash indicates no "
                r"linked record.",
                file=f,
            )
            rows = []
            for k in batch:
                rows.append(
                    [
                        r"\file{" + k + "}",
                        *[d.loc[k, c] for c in ["4", "8", "16", "24", "p32_24"]],
                        q.loc[k, "stop"],
                        d.loc[k, "ood3"],
                    ]
                )
            table(
                f,
                ["Evaluation key", "4K", "8K", "16K", "24K", "@32", "Stop", "OOD3"],
                rows,
                "lrrrrrrr",
                r"Historical keys identify records, including repeated evaluations and unequal training "
                r"budgets. See the source map for weight identity.",
                "footnotesize",
            )


if __name__ == "__main__":
    typeset()
    refs()
