# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate publication-grade ablation figures for the 2026-12-18 MirrorOPD progress report.

Semantic & Geometry Ledger:
- Figure 1 (`fig_ablation_landscape.png`):
  - Panel (a): Grouped dot-and-stem comparison at u=160 (TOP-D at u=480, EOPD at u=144) across
    Loss/Divergence interventions (RKL, FKL, EOPD, RKL+TopQ, TV, TOP-D) and Optimizer interventions
    (RKL eps=1e-6, RKL beta1=0, RKL rst-m local, RKL rst-m global, FKL rst-m global, FKL->RKL sw@u80).
    - x-axis: Accuracy (%) on [30.5, 54.0].
    - Teal circle: Math5 strict@24K accuracy (%).
    - Orange square: OOD3 average accuracy (%).
    - Shaded band (vmist): Math5 plateau band [47%, 51%].
  - Panel (b): Learning-rate sweep at u=160 (B=256, reuse=16, 16K cap) on log-x axis [1e-6, 1e-4].
    - Teal solid circle: RKL Math5 strict@24K (%).
    - Teal dashed open circle: RKL OOD3 (%).
    - Coral solid triangle: FKL Math5 strict@24K (%).
    - Coral dashed open triangle: FKL OOD3 (%).
- Figure 2 (`fig_rollout_truncation_tradeoff.png`):
  - Panel (a): Dumbbell comparison of Math5 strict@8K (orange circle) vs strict@24K (teal circle)
    across Rollout sources (Current 16K, S0 4K, S0 7K, EMA 7K, Teacher, Teacher->Current) and
    Prefix truncation/weighting (Current 7K, R512-global, R512-soft, FixedCap) at u=160.
  - Panel (b): Scatter of Mean Response Length (K tokens, x-axis) vs 24K Truncation Rate Cap% (y-axis),
    colored by intervention family (Current = teal, Teacher/Switch = orange, Truncation/R512 = violet,
    S0/EMA = coral), annotated with OOD3 accuracy.

Data source: `docs/paper/experiment-tables.html` and
`docs/experiments/learning-signal/loss-gradient/lr-and-solutions.md`.
"""

import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/.agents/skills/figure-viz/assets/mpl")
import matplotlib

matplotlib.use("Agg")
import fvstyle as fv
import matplotlib.pyplot as plt

OUT_DIR = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "examples/mirroropd/docs/progress/figures/20261218"
)
os.makedirs(OUT_DIR, exist_ok=True)


def make_fig1():
    fv.apply_rc("paper")
    colors = fv.series_colors("paper", 6)
    c_teal, c_orange, c_coral = colors[0], colors[1], colors[2]
    c_ink = fv.NEUTRALS["vink"]
    c_mist = fv.NEUTRALS["vmist"]
    c_base = fv.NEUTRALS["baseline"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Loss & Optimizer interventions ---
    items = [
        ("RKL baseline (u160)", 48.39, 36.52, "loss"),
        ("FKL (B64, u160)", 49.97, 39.56, "loss"),
        ("EOPD (u144)", 48.22, 39.11, "loss"),
        ("RKL + TopQ-Rescue", 48.44, 39.10, "loss"),
        ("TV divergence (u160)", 47.34, 38.26, "loss"),
        ("TOP-D (u480)", 47.71, 36.25, "loss"),
        ("RKL (eps=1e-6)", 48.22, 38.75, "opt"),
        ("RKL (eps=1e-6, beta1=0)", 47.43, 37.04, "opt"),
        ("RKL (reset m, local)", 47.99, 38.26, "opt"),
        ("RKL (reset m, global)", 48.31, 37.25, "opt"),
        ("FKL (reset m, global)", 48.21, 38.41, "opt"),
        ("FKL->RKL (sw@u80)", 47.94, 38.99, "opt"),
    ]
    n = len(items)
    ys = np.array([(n - 1 - i) + (0.7 if it[3] == "loss" else 0.0) for i, it in enumerate(items)])
    math_vals = np.array([it[1] for it in items])
    ood_vals = np.array([it[2] for it in items])
    labels = [it[0] for it in items]

    ax1.axvspan(47.0, 51.0, color=c_mist, alpha=0.55, zorder=0, label="Math5 plateau band (47-51%)")
    ax1.axvline(48.39, color=c_teal, linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)
    ax1.axvline(36.52, color=c_orange, linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)

    ax1.axhline(5.85, color=c_base, linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.text(28.0, 11.9, "Loss / Divergence", fontsize=8.5, fontweight="bold", color=c_ink, va="bottom")
    ax1.text(28.0, 5.55, "Optimizer (AdamW)", fontsize=8.5, fontweight="bold", color=c_ink, va="top")

    for y, m, o in zip(ys, math_vals, ood_vals, strict=False):
        ax1.plot([o, m], [y, y], color=c_base, linewidth=1.1, alpha=0.55, zorder=2)

    ax1.scatter(math_vals, ys, color=c_teal, marker="o", s=46, zorder=4, label="Math5 strict-24K (%)")
    ax1.scatter(ood_vals, ys, color=c_orange, marker="s", s=42, zorder=4, label="OOD3 avg (%)")

    for y, m, o in zip(ys, math_vals, ood_vals, strict=False):
        ax1.text(m + 0.45, y, f"{m:.1f}", fontsize=7.5, color=c_teal, va="center", ha="left")
        ax1.text(o - 0.45, y, f"{o:.1f}", fontsize=7.5, color=c_orange, va="center", ha="right")

    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(27.2, 53.8)
    ax1.set_ylim(-0.8, 12.6)
    ax1.set_xlabel("Accuracy (%)")
    ax1.set_title("(a) Loss & Optimizer Interventions Stay in the Plateau", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=c_mist)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel (b): LR Sweep at u160 ---
    lr_rkl = np.array([1e-6, 2e-6, 3e-6, 5e-6, 1e-5, 2e-5])
    rkl_math = np.array([48.54, 47.47, 47.58, 47.42, 44.67, 42.30])
    rkl_ood = np.array([37.64, 38.87, 39.83, 36.80, 36.57, 35.08])

    lr_fkl = np.array([1e-6, 3e-6, 5e-6, 1e-5, 1e-4])
    fkl_math = np.array([48.14, 48.04, 45.97, 46.70, 35.78])
    fkl_ood = np.array([40.82, 37.19, 37.32, 34.71, 20.88])

    ax2.axhspan(47.0, 51.0, color=c_mist, alpha=0.55, zorder=0)
    ax2.plot(lr_rkl, rkl_math, color=c_teal, marker="o", linewidth=2.0, markersize=6, label="RKL: Math5 strict-24K")
    ax2.plot(
        lr_rkl,
        rkl_ood,
        color=c_teal,
        marker="o",
        markerfacecolor="white",
        linestyle="--",
        linewidth=1.6,
        markersize=5.5,
        label="RKL: OOD3",
    )
    ax2.plot(lr_fkl, fkl_math, color=c_coral, marker="^", linewidth=2.0, markersize=6.5, label="FKL: Math5 strict-24K")
    ax2.plot(
        lr_fkl,
        fkl_ood,
        color=c_coral,
        marker="^",
        markerfacecolor="white",
        linestyle="--",
        linewidth=1.6,
        markersize=6,
        label="FKL: OOD3",
    )

    ax2.annotate(
        "FKL 1e-4 (CKA=0.901)\nMath5 35.8%, OOD3 20.9%",
        xy=(1e-4, 20.88),
        xytext=(1.0e-5, 22.8),
        fontsize=7.8,
        color=c_coral,
        arrowprops=dict(arrowstyle="->", color=c_coral, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c_mist, alpha=0.92),
    )
    ax2.annotate(
        "RKL 2e-5 (Rep 15.5%)\nMath5 42.3%",
        xy=(2e-5, 42.30),
        xytext=(1.4e-5, 49.0),
        fontsize=7.8,
        color=c_teal,
        arrowprops=dict(arrowstyle="->", color=c_teal, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c_mist, alpha=0.92),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(7e-7, 1.5e-4)
    ax2.set_ylim(18, 54)
    ax2.set_xlabel("Learning Rate (log scale, B=256, reuse=16, u=160)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(
        "(b) Higher LR Degrades Both ID and OOD Without Breaking Plateau", fontsize=10.5, fontweight="bold", pad=8
    )
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=c_mist)
    ax2.grid(True, which="major", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(
        0.5,
        0.01,
        (
            "Qwen3-1.7B <- Qwen3-4B-Instruct-2507 (Math5 n=32/4 strict-24K; "
            "OOD3=LCBv5/GPQA-D/IFEval); shaded band marks 47-51% Math5 plateau"
        ),
        ha="center",
        fontsize=8,
        color=c_base,
    )

    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["text-overlap"])
    print("Fig1 audit:", problems)
    out_png = os.path.join(OUT_DIR, "fig_ablation_landscape.png")
    out_pdf = os.path.join(OUT_DIR, "fig_ablation_landscape.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print("Saved:", out_png)


def make_fig2():
    fv.apply_rc("paper")
    colors = fv.series_colors("paper", 6)
    c_teal, c_orange, c_coral, c_violet = colors[0], colors[1], colors[2], colors[3]
    c_mist = fv.NEUTRALS["vmist"]
    c_base = fv.NEUTRALS["baseline"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (label, s8k, s24k, mean_len_k, cap_pct, ood3, family)
    rows = [
        ("Current 16K (RKL base)", 44.15, 48.39, 5.999, 0.40, 36.52, "cur"),
        ("Current 7K cap (RKL)", 42.66, 50.79, 9.145, 7.24, 35.11, "trunc"),
        ("R512-global (B64/16K)", 42.82, 50.18, 10.277, 16.43, 34.08, "trunc"),
        ("R512-soft (B64/16K)", 40.87, 48.41, 10.890, 23.36, 33.88, "trunc"),
        ("FixedCap (B64/16K)", 40.46, 48.53, 11.591, 28.85, 33.49, "trunc"),
        ("S0 initial (4K)", 39.39, 50.66, 12.616, 33.22, 37.62, "s0"),
        ("S0 initial (7K)", 39.70, 50.25, 12.277, 30.92, 38.82, "s0"),
        ("EMA rollout (7K)", 39.67, 49.14, 11.161, 21.38, 37.65, "s0"),
        ("Teacher rollout (FKL)", 37.08, 41.59, 7.578, 2.67, 33.81, "teacher"),
        ("Teacher->Current (u80)", 41.49, 48.17, 7.046, 0.25, 38.33, "teacher"),
    ]

    ys = np.arange(len(rows))[::-1]
    s8 = np.array([r[1] for r in rows])
    s24 = np.array([r[2] for r in rows])
    labels = [r[0] for r in rows]

    # --- Panel (a): Dumbbell 8K vs 24K ---
    ax1.axvline(44.15, color=c_orange, linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.axvline(48.39, color=c_teal, linestyle=":", linewidth=1.1, alpha=0.8)

    for y, v8, v24 in zip(ys, s8, s24, strict=False):
        ax1.plot([v8, v24], [y, y], color=c_base, linewidth=2.0, alpha=0.65, zorder=2)

    ax1.scatter(s8, ys, color=c_orange, marker="o", s=52, zorder=4, label="Strict-8K accuracy (%)")
    ax1.scatter(s24, ys, color=c_teal, marker="o", s=52, zorder=4, label="Strict-24K accuracy (%)")

    for y, v8, v24 in zip(ys, s8, s24, strict=False):
        ax1.text(v8 - 0.38, y, f"{v8:.1f}", fontsize=7.5, color=c_orange, va="center", ha="right")
        ax1.text(v24 + 0.38, y, f"{v24:.1f}", fontsize=7.5, color=c_teal, va="center", ha="left")

    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(34.2, 53.6)
    ax1.set_ylim(-0.7, len(rows) - 0.3)
    ax1.set_xlabel("Math5 Strict Natural-Stop Accuracy (%)")
    ax1.set_title("(a) Short-Budget (8K) vs Long-Budget (24K) Tradeoff", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=c_mist)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel (b): Mean Length vs 24K Cap% scatter ---
    fam_style = {
        "cur": (c_teal, "o", "Current 16K baseline"),
        "teacher": (c_orange, "D", "Teacher / Teacher->Current"),
        "trunc": (c_violet, "^", "Train cap / R512 weighting"),
        "s0": (c_coral, "s", "Static / lagged student (S0 / EMA)"),
    }
    plotted = set()
    for r in rows:
        lbl, v8, v24, mlen, cap, ood, fam = r
        col, mk, flbl = fam_style[fam]
        kw = {"label": flbl} if fam not in plotted else {}
        plotted.add(fam)
        ax2.scatter(mlen, cap, color=col, marker=mk, s=70, zorder=4, **kw)

    ann_offsets = {
        "Current 16K (RKL base)": (0.25, 3.2, "Current 16K\nOOD3 36.5%"),
        "Teacher->Current (u80)": (0.45, -1.8, "T->C (OOD3 38.3%)"),
        "Teacher rollout (FKL)": (1.15, 0.3, "Teacher (OOD3 33.8%)"),
        "Current 7K cap (RKL)": (-1.9, 3.4, "Current 7K\nOOD3 35.1%"),
        "R512-global (B64/16K)": (-2.55, 1.5, "R512-global\nOOD3 34.1%"),
        "R512-soft (B64/16K)": (-2.6, 1.2, "R512-soft\nOOD3 33.9%"),
        "FixedCap (B64/16K)": (-2.45, 2.8, "FixedCap\nOOD3 33.5%"),
        "S0 initial (4K)": (-2.25, 2.5, "S0 4K (OOD3 37.6%)"),
        "S0 initial (7K)": (-0.35, -5.5, "S0 7K\nOOD3 38.8%"),
        "EMA rollout (7K)": (0.35, -2.5, "EMA 7K\nOOD3 37.7%"),
    }
    for r in rows:
        lbl, v8, v24, mlen, cap, ood, fam = r
        dx, dy, txt = ann_offsets[lbl]
        col = fam_style[fam][0]
        ax2.annotate(
            txt,
            xy=(mlen, cap),
            xytext=(mlen + dx, cap + dy),
            fontsize=7.3,
            color=col,
            arrowprops=dict(arrowstyle="-", color=c_base, lw=0.7, alpha=0.7),
        )

    ax2.set_xlim(5.2, 13.9)
    ax2.set_ylim(-3.0, 39.0)
    ax2.set_xlabel("Math5 Mean Output Length (K tokens)")
    ax2.set_ylabel("24K Truncation Rate Cap% (%)")
    ax2.set_title("(b) Hidden Cost of 24K Gains: 2x Length & High Truncation", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=c_mist)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(
        0.5,
        0.01,
        (
            "Qwen3-1.7B <- Qwen3-4B-Instruct-2507 (u=160, 24K eval); "
            "S0/EMA/truncation arms trade -1.3 to -4.8 pp at 8K and 16-33% Cap% "
            "for +0.8 to +2.4 pp at 24K"
        ),
        ha="center",
        fontsize=8,
        color=c_base,
    )

    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["text-overlap"])
    print("Fig2 audit:", problems)
    out_png = os.path.join(OUT_DIR, "fig_rollout_truncation_tradeoff.png")
    out_pdf = os.path.join(OUT_DIR, "fig_rollout_truncation_tradeoff.pdf")
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    print("Saved:", out_png)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
