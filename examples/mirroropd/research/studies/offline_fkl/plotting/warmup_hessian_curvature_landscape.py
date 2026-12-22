#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Redraw warmup_hessian_curvature_landscape with audited, accurate labels using fvstyle."""

import json

import matplotlib.pyplot as plt
import numpy as np

from . import OUT_DIR, STUDY, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS
    INK = N["vink"]

    DATA = json.loads((STUDY / "data/hessian_sharpness_results.json").read_text())

    short_label = {
        "Base_u0": "Base u0",
        "Base FKL-1e5 u960": "Base FKL-1e5\nu960",
        "Base Warm u960->RKL u320": "Base Warm\n-> RKL u320",
        "Base Cold u0->RKL u320": "Base Cold\n-> RKL u320",
        "Inst_u0": "Inst u0",
        "Inst Offline FKL u320": "Inst FKL-1e6\nu320",
        "Inst Cold RKL u160": "Inst Cold\n-> RKL u160",
    }

    order = [
        "Base_u0",
        "Base FKL-1e5 u960",
        "Base Warm u960->RKL u320",
        "Base Cold u0->RKL u320",
        "Inst_u0",
        "Inst Offline FKL u320",
        "Inst Cold RKL u160",
    ]
    by_name = {d["name"]: d for d in DATA}
    ordered = [by_name[k] for k in order]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.45), constrained_layout=True)

    # ---------------- Panel A: Dominant Signed Rayleigh Quotient ----------------
    ax = axes[0]
    y = np.arange(len(ordered))
    lams = [d["lambda_max"] for d in ordered]
    bar_cols = [H["vblue"] if v > 0 else H["vcoral"] for v in lams]
    bar_cols[2] = H["vteal"]  # Base Warm -> RKL

    ax.axvspan(-4000, 0, color=H["vcoral"], alpha=0.05)
    ax.axvspan(0, 2600, color=H["vblue"], alpha=0.05)
    ax.axvline(0, color=INK, linewidth=1.0)
    ax.barh(y, lams, height=0.58, color=bar_cols, alpha=0.86, edgecolor=INK, linewidth=0.55)

    for yi, v in zip(y, lams, strict=False):
        if v > 0:
            ax.text(v + 85, yi, f"+{v:.0f}", va="center", ha="left", fontsize=7.6, color=INK, fontweight="bold")
        else:
            ax.text(v - 85, yi, f"{v:.0f}", va="center", ha="right", fontsize=7.6, color=INK, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([short_label[d["name"]] for d in ordered], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-3950, 2550)
    ax.set_xlabel("Dominant Signed Rayleigh Quotient (18-step HVP)", fontsize=8.5)
    ax.set_title("(A) Dominant Curvature Sign (Short-Prefix NLL)", fontsize=9.8, fontweight="bold")
    ax.text(
        -2000,
        6.72,
        "Negative dominant direction\n(not sufficient for saddle/collapse)",
        ha="center",
        va="top",
        fontsize=7.0,
        color=H["vcoral"],
        fontweight="bold",
    )
    ax.text(
        1280,
        6.72,
        "Positive dominant\ndirection (not PSD proof)",
        ha="center",
        va="top",
        fontsize=7.0,
        color=H["vblue"],
        fontweight="bold",
    )
    ax.set_ylim(7.35, -0.55)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # ---------------- Panel B: SAM Sharpness vs Empirical Fisher Trace ----------------
    ax = axes[1]
    pts = {d["name"]: (d["sam_sharpness_0p05"], d["emp_fisher_trace"], d["lambda_max"]) for d in ordered}

    # Arrows showing training transitions
    arrows = [
        ("Base_u0", "Base FKL-1e5 u960", H["vblue"], "-"),
        ("Base FKL-1e5 u960", "Base Warm u960->RKL u320", H["vteal"], "-"),
        ("Base_u0", "Base Cold u0->RKL u320", H["vcoral"], "-"),
        ("Inst_u0", "Inst Offline FKL u320", H["vblue"], "--"),
        ("Inst_u0", "Inst Cold RKL u160", H["vcoral"], "--"),
    ]
    for src, dst, col, ls in arrows:
        x0, y0, _ = pts[src]
        x1, y1, _ = pts[dst]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.35, ls=ls, shrinkA=6, shrinkB=7, alpha=0.85),
        )

    mk_map = {
        "Base_u0": ("o", H["vblue"]),
        "Base FKL-1e5 u960": ("s", H["vblue"]),
        "Base Warm u960->RKL u320": ("D", H["vteal"]),
        "Base Cold u0->RKL u320": ("^", H["vcoral"]),
        "Inst_u0": ("o", H["vorange"]),
        "Inst Offline FKL u320": ("s", H["vorange"]),
        "Inst Cold RKL u160": ("v", H["vcoral"]),
    }
    lbl_offsets = {
        "Base_u0": (0.025, -16, "left"),
        "Base FKL-1e5 u960": (0.03, -8, "left"),
        "Base Warm u960->RKL u320": (-0.03, 12, "right"),
        "Base Cold u0->RKL u320": (-0.035, -10, "right"),
        "Inst_u0": (0.03, -12, "left"),
        "Inst Offline FKL u320": (0.03, 18, "left"),
        "Inst Cold RKL u160": (-0.035, 16, "right"),
    }
    lbl_text = {
        "Base_u0": "Base u0 (+1762)",
        "Base FKL-1e5 u960": "Base FKL u960 (+1725)",
        "Base Warm u960->RKL u320": "Base Warm->RKL (+1152)",
        "Base Cold u0->RKL u320": "Base Cold->RKL (-3086)\ns24K = 0.75%",
        "Inst_u0": "Inst u0 (-2093)",
        "Inst Offline FKL u320": "Inst FKL u320 (+804)",
        "Inst Cold RKL u160": "Inst Cold->RKL (-2948)\ns24K = 48.54%",
    }
    for name, (sx, fy, lam) in pts.items():
        mk, col = mk_map[name]
        ax.scatter(sx, fy, s=62, marker=mk, color=col, edgecolor=INK, linewidth=0.65, zorder=5)
        dx, dy, ha = lbl_offsets[name]
        ax.text(sx + dx, fy + dy, lbl_text[name], fontsize=7.0, ha=ha, va="center", color=INK)

    ax.set_xlim(0.13, 1.03)
    ax.set_ylim(50, 545)
    ax.set_xlabel("SAM Sharpness (rho = 0.05)", fontsize=8.5)
    ax.set_ylabel("Empirical Fisher Trace", fontsize=8.5)
    ax.set_title("(B) Fisher vs SAM: Same Curvature, 47.8 pp Gap", fontsize=9.8, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # ---------------- Panel C: Weight Displacement vs Hoyer Sparsity ----------------
    ax = axes[2]
    disp_rows = [
        ("Base FKL-1e5\nu960 vs u0", 0.703, 0.245, "s", H["vblue"], (-0.02, 0.035, "right")),
        ("Base Cold RKL\nu320 vs u0", 0.133, 0.378, "^", H["vcoral"], (0.03, -0.005, "left")),
        ("Base Warm RKL\n(u320 vs u960)", 0.105, 0.423, "D", H["vteal"], (0.03, 0.005, "left")),
        ("Inst FKL-1e6\nu160 vs u0", 0.052, 0.526, "o", H["vorange"], (0.03, 0.008, "left")),
        ("Inst FKL-1e6\nu320 vs u0", 0.080, 0.483, "o", H["vgold"], (0.03, -0.004, "left")),
    ]
    for lab, rx, hy, mk, col, (dx, dy, ha) in disp_rows:
        ax.scatter(rx, hy, s=68, marker=mk, color=col, edgecolor=INK, linewidth=0.65, zorder=5)
        ax.text(rx + dx, hy + dy, lab, fontsize=7.2, ha=ha, va="center", color=INK)

    ax.text(
        0.47,
        0.51,
        "High-sparsity small updates\n(Top10% Energy ~70%)",
        fontsize=7.2,
        ha="center",
        color=H["vorange"],
        fontweight="bold",
    )
    ax.text(
        0.50,
        0.21,
        "Dense larger displacement\n(Embedding rel_L2 = 1.14%)",
        fontsize=7.2,
        ha="center",
        color=H["vblue"],
        fontweight="bold",
    )

    ax.set_xlim(-0.02, 0.80)
    ax.set_ylim(0.18, 0.57)
    ax.set_xlabel("Relative Weight Displacement rel_L2 (%)", fontsize=8.5)
    ax.set_ylabel("Hoyer Sparsity (0 = dense, 1 = sparse)", fontsize=8.5)
    ax.set_title("(C) Weight Update Magnitude vs Sparsity", fontsize=9.8, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Probe: 16 P1 training teacher prefixes (max 384 resp tokens, "
        "6,108 tokens total; hessian_sharpness_results.json). Correlational diagnostic only.",
        y=-0.02,
        fontsize=7.4,
        color=H["vgray"],
    )

    issues = fv.audit(fig)
    print("warmup_hessian_curvature_landscape audit:", issues)
    fig.savefig(OUT_DIR / "warmup_hessian_curvature_landscape.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "warmup_hessian_curvature_landscape.pdf", bbox_inches="tight")
    print("Saved clean warmup_hessian_curvature_landscape to", OUT_DIR)


if __name__ == "__main__":
    main()
