#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""S0 vs Current vs Teacher rollout source comparison (accuracy, length/failure, common-state RKL)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import DOCS, OUT_DIR, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS

    CAP_CSV = DOCS / "paper/data/opd-history/cap-audit/math5.csv"
    FR_CSV = DOCS / "experiments/rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv"

    m5 = pd.read_csv(CAP_CSV).set_index("key")
    fr = pd.read_csv(FR_CSV)

    # Selected unified Math5 rows (Qwen3-1.7B-Inst <- Qwen3-4B-Instruct-2507)
    # Plus Inst Offline Full-FKL 67K (from README Table 3.1, same Math5 24K protocol)
    arms = [
        (
            "S0 RKL 4K (r1 u60)",
            "S0",
            m5.loc["S4r1", "s8"],
            m5.loc["S4r1", "s24"],
            m5.loc["S4r1", "raw"],
            m5.loc["S4r1", "shared24"],
            m5.loc["S4r1", "tokens"] / 1000,
            m5.loc["S4r1", "length"],
            m5.loc["S4r1", "repeat"],
        ),
        (
            "S0 RKL 4K (r16 u160)",
            "S0",
            m5.loc["S4", "s8"],
            m5.loc["S4", "s24"],
            m5.loc["S4", "raw"],
            m5.loc["S4", "shared24"],
            m5.loc["S4", "tokens"] / 1000,
            m5.loc["S4", "length"],
            m5.loc["S4", "repeat"],
        ),
        (
            "S0 RKL 7K (u160)",
            "S0",
            m5.loc["S7", "s8"],
            m5.loc["S7", "s24"],
            m5.loc["S7", "raw"],
            m5.loc["S7", "shared24"],
            m5.loc["S7", "tokens"] / 1000,
            m5.loc["S7", "length"],
            m5.loc["S7", "repeat"],
        ),
        (
            "Cur RKL 7K (u160)",
            "Cur",
            m5.loc["C7", "s8"],
            m5.loc["C7", "s24"],
            m5.loc["C7", "raw"],
            m5.loc["C7", "shared24"],
            m5.loc["C7", "tokens"] / 1000,
            m5.loc["C7", "length"],
            m5.loc["C7", "repeat"],
        ),
        (
            "Cur RKL 16K (u160)",
            "Cur",
            m5.loc["oldR", "s8"],
            m5.loc["oldR", "s24"],
            m5.loc["oldR", "raw"],
            m5.loc["oldR", "shared24"],
            m5.loc["oldR", "tokens"] / 1000,
            m5.loc["oldR", "length"],
            m5.loc["oldR", "repeat"],
        ),
        (
            "Cur FKL 16K (u160)",
            "Cur",
            m5.loc["oldF", "s8"],
            m5.loc["oldF", "s24"],
            m5.loc["oldF", "raw"],
            m5.loc["oldF", "shared24"],
            m5.loc["oldF", "tokens"] / 1000,
            m5.loc["oldF", "length"],
            m5.loc["oldF", "repeat"],
        ),
        (
            "T FKL 320 (r16 u160)",
            "T",
            m5.loc["TtoT", "s8"],
            m5.loc["TtoT", "s24"],
            m5.loc["TtoT", "raw"],
            m5.loc["TtoT", "shared24"],
            m5.loc["TtoT", "tokens"] / 1000,
            m5.loc["TtoT", "length"],
            m5.loc["TtoT", "repeat"],
        ),
        ("T FKL 67K 1e-6 (u160)", "T", np.nan, 41.73, 41.97, np.nan, 7.296, 2.19, 5.30),
        ("T FKL 67K 1e-5 (u1058)", "T", np.nan, 39.17, 40.56, np.nan, 7.607, 8.04, 22.47),
    ]
    df_a = pd.DataFrame(arms, columns=["label", "src", "s8", "s24", "raw", "shared24", "len_k", "cap_pct", "rep_pct"])

    C_S0 = H["vorange"]
    C_CUR = H["vblue"]
    C_T = H["vcoral"]
    INK = N["vink"]
    src_color = {"S0": C_S0, "Cur": C_CUR, "T": C_T}

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    # ---------------- Panel A: Budget-dependent Math5 accuracy ----------------
    ax = axes[0]
    y = np.arange(len(df_a))
    colors = [src_color[s] for s in df_a["src"]]

    # Horizontal bars for s24K and markers for s8K / shared24
    ax.barh(
        y, df_a["s24"], height=0.56, color=colors, alpha=0.82, edgecolor=INK, linewidth=0.5, label="Strict 24K (s24K)"
    )
    for i, row in df_a.iterrows():
        if pd.notna(row["s8"]):
            ax.scatter(
                row["s8"],
                i,
                color="white",
                edgecolor=INK,
                s=34,
                zorder=5,
                marker="o",
                label="Strict 8K (s8K)" if i == 0 else None,
            )
        if pd.notna(row["shared24"]):
            ax.scatter(
                row["shared24"],
                i,
                color=INK,
                edgecolor="white",
                s=40,
                zorder=5,
                marker="D",
                label="Shared-24K pass@4" if i == 0 else None,
            )
        ax.text(row["s24"] + 0.5, i, f"{row['s24']:.1f}%", va="center", ha="left", fontsize=7.8, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(df_a["label"], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(32, 63.5)
    ax.set_xlabel("Math5 Accuracy (%)", fontsize=9.0)
    ax.set_title("(A) Math5 Accuracy Across Budgets", fontsize=10.0, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

    # ---------------- Panel B: Length vs s24K & failure modes ----------------
    ax = axes[1]
    markers = {"S0": "^", "Cur": "o", "T": "s"}
    offsets = {
        "S0 RKL 4K (r1 u60)": (-0.35, 0.8, "right"),
        "S0 RKL 4K (r16 u160)": (-0.4, -1.3, "right"),
        "S0 RKL 7K (u160)": (-0.4, 0.2, "right"),
        "Cur RKL 7K (u160)": (0.25, 0.9, "left"),
        "Cur RKL 16K (u160)": (-0.1, -1.6, "left"),
        "Cur FKL 16K (u160)": (0.4, -0.8, "left"),
        "T FKL 320 (r16 u160)": (0.35, -1.1, "left"),
        "T FKL 67K 1e-6 (u160)": (0.35, 0.9, "left"),
        "T FKL 67K 1e-5 (u1058)": (0.35, -0.3, "left"),
    }
    short_names = {
        "S0 RKL 4K (r1 u60)": "S0 4K r1 (Cap 32%)",
        "S0 RKL 4K (r16 u160)": "S0 4K r16 (Cap 33%)",
        "S0 RKL 7K (u160)": "S0 7K (Cap 31%)",
        "Cur RKL 7K (u160)": "Cur RKL 7K",
        "Cur RKL 16K (u160)": "Cur RKL 16K",
        "Cur FKL 16K (u160)": "Cur FKL 16K",
        "T FKL 320 (r16 u160)": "T 320 (Rep 6%)",
        "T FKL 67K 1e-6 (u160)": "T 67K 1e-6",
        "T FKL 67K 1e-5 (u1058)": "T 67K 1e-5 (Rep 22%)",
    }
    for src in ["S0", "Cur", "T"]:
        sub = df_a[df_a["src"] == src]
        ax.scatter(
            sub["len_k"],
            sub["s24"],
            s=58,
            color=src_color[src],
            marker=markers[src],
            edgecolor=INK,
            linewidth=0.6,
            label=f"Source: {src}",
            zorder=5,
        )
    for _, row in df_a.iterrows():
        dx, dy, ha = offsets[row["label"]]
        ax.text(
            row["len_k"] + dx, row["s24"] + dy, short_names[row["label"]], fontsize=7.3, ha=ha, va="center", color=INK
        )

    ax.axvspan(11.5, 13.8, color=C_S0, alpha=0.07)
    ax.text(12.65, 38.2, "High Cap% zone\n(31-33% cap)", fontsize=7.4, ha="center", color=C_S0, fontweight="bold")
    ax.set_xlim(5.2, 13.8)
    ax.set_ylim(37.2, 55.0)
    ax.set_xlabel("Mean Eval Response Length (K tokens)", fontsize=9.0)
    ax.set_ylabel("Math5 Strict 24K (s24K, %)", fontsize=9.0)
    ax.set_title("(B) Accuracy vs Eval Length & Failure Mode", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # ---------------- Panel C: Common-state RKL trajectories (640 updates) ----------------
    ax = axes[2]
    fr_m = fr[(fr["domain"] == "math") & (fr["arm"].isin(["S0", "S", "T"]))].copy()
    fr_m["u"] = fr_m["outer"] * 16

    style_map = {
        ("S0", "S0"): (C_S0, "-", "S0 train -> Init-Math"),
        ("S0", "Q"): (C_S0, "--", "S0 train -> Teach-Math"),
        ("S", "S0"): (C_CUR, "-", "Cur train -> Init-Math"),
        ("S", "Q"): (C_CUR, "--", "Cur train -> Teach-Math"),
        ("T", "S0"): (C_T, "-", "T train -> Init-Math"),
        ("T", "Q"): (C_T, "--", "T train -> Teach-Math"),
    }
    for (arm, bank), (col, ls, lab) in style_map.items():
        sub = fr_m[(fr_m["arm"] == arm) & (fr_m["bank"] == bank)].sort_values("u")
        ax.plot(
            sub["u"],
            sub["rkl"],
            color=col,
            linestyle=ls,
            linewidth=1.7,
            marker="o" if ls == "-" else "s",
            markersize=3.2,
            label=lab,
        )

    ax.set_xlabel("Optimizer Updates u (B=64, reuse=16, RKL)", fontsize=9.0)
    ax.set_ylabel("Common-State Math RKL (H1024)", fontsize=9.0)
    ax.set_title("(C) Fixed-Bank RKL (S0 vs Cur vs T)", fontsize=10.0, fontweight="bold")
    ax.set_ylim(0.22, 0.56)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92, ncol=1)

    fig.suptitle(
        "Data sources: cap-audit math5.csv (Inst <- 4B, n=630), offline-fkl-warmup "
        "README, and qwen-prefix-final-20261103 fixed-risk.csv.",
        y=0.01,
        fontsize=7.6,
        color=H["vgray"],
    )

    issues = fv.audit(fig, scoped_ignore=[("bar-baseline-truncated", "Panel A zoomed Math5 accuracy range 32-63.5%")])
    print("source_comparison_s0_t_current audit:", issues)

    fig.savefig(OUT_DIR / "source_comparison_s0_t_current.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "source_comparison_s0_t_current.pdf", bbox_inches="tight")
    print("Saved source_comparison_s0_t_current to", OUT_DIR)


if __name__ == "__main__":
    main()
