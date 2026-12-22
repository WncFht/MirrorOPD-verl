#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""{FKL, RKL} x {Fixed S0, Fixed T, Current} gradient variance & B_noise.
Removes mismatched cross-model SFT-CE bar from the main 4B comparison and highlights the clean same-weight u0 pair.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import DOCS, OUT_DIR, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS

    COH = pd.read_csv(DOCS / "theory/data/outcome-response/coherence.csv").set_index("name")

    rows = [
        ("Fix S0\nRKL u0*", "RKL", COH.loc["axis5_u0_rkl_on_init"]),
        ("Fix S0\nRKL u160", "RKL", COH.loc["axis4_init_trained_u160_on_initial"]),
        ("Fix T\nRKL u160", "RKL", COH.loc["axis4_teach_trained_u160_on_teacher"]),
        ("Cur S\nRKL u160", "RKL", COH.loc["axis5_rkl_u160_cur"]),
        ("Cur S\nRKL u320", "RKL", COH.loc["axis5_rkl_u320_cur"]),
        ("Cur S\nRKL u960", "RKL", COH.loc["axis5_rkl_u960_cur"]),
        ("Fix S0\nFKL u0*", "FKL", COH.loc["axis5_u0_fkl_on_init"]),
        ("Cur S\nFKL u160", "FKL", COH.loc["axis5_fkl_u160_cur"]),
        ("Cur S\nFKL u320", "FKL", COH.loc["axis5_fkl_u320_cur"]),
        ("Cur S\nFKL u960", "FKL", COH.loc["axis5_fkl_u960_cur"]),
        ("Same\nJustRL u480", "Same", COH.loc["axis6_justrl_u480_cur"]),
    ]

    labels = [r[0] for r in rows]
    groups = [r[1] for r in rows]
    var_tr = np.array([r[2]["var_trace"] for r in rows])
    b_noise = np.array([r[2]["B_noise"] for r in rows])
    cos32 = np.array([r[2]["cos_32v32"] for r in rows])
    labels_b = [f"{lab}\nc={c:.2f}" for lab, c in zip(labels, cos32, strict=False)]

    col_map = {"RKL": H["vcoral"], "FKL": H["vblue"], "Same": H["vgreen"]}
    colors = [col_map[g] for g in groups]
    INK = N["vink"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.55), constrained_layout=True)
    x = np.arange(len(labels))

    # ---------------- Panel A: Gradient variance trace tr(Sigma) ----------------
    ax = axes[0]
    floor_a = 0.02
    ax.bar(x, var_tr - floor_a, bottom=floor_a, width=0.62, color=colors, alpha=0.86, edgecolor=INK, linewidth=0.55)
    ax.set_yscale("log")
    ax.set_ylim(floor_a, 35000)
    ax.axvline(5.5, color=H["vgray"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(9.5, color=H["vgray"], linestyle="--", linewidth=0.9, alpha=0.7)
    for xi, val in zip(x, var_tr, strict=False):
        txt = f"{val:.2f}" if val < 1 else f"{val:.0f}"
        ax.text(xi, val * 1.25, txt, ha="center", va="bottom", fontsize=7.3, color=INK)

    ax.text(2.5, 16000, "RKL (4B teacher): 628 - 3405", ha="center", fontsize=8.0, color=H["vcoral"], fontweight="bold")
    ax.text(7.5, 16000, "FKL (4B): 46 - 416", ha="center", fontsize=8.0, color=H["vblue"], fontweight="bold")
    ax.text(10.0, 0.35, "Realizable\n(0.06)", ha="center", fontsize=7.2, color=H["vgreen"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.1)
    ax.set_ylabel("Gradient Variance Trace tr(Sigma) [log]", fontsize=9.0)
    ax.set_title("(A) Gradient Variance: Fixed S0/T vs Current", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ---------------- Panel B: B_noise (bars) + split-half cosine in x-labels ----------------
    ax = axes[1]
    floor_b = 1.0
    ax.bar(x, b_noise - floor_b, bottom=floor_b, width=0.62, color=colors, alpha=0.84, edgecolor=INK, linewidth=0.55)
    ax.set_yscale("log")
    ax.set_ylim(floor_b, 1600)
    ax.axhline(256, color=INK, linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(7.5, 310, "Operating batch B = 256", ha="center", fontsize=7.8, color=INK, fontweight="bold")
    ax.axvline(5.5, color=H["vgray"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(9.5, color=H["vgray"], linestyle="--", linewidth=0.9, alpha=0.7)

    for xi, val in zip(x, b_noise, strict=False):
        txt = f"{val:.1f}" if val < 10 else f"{val:.0f}"
        ax.text(xi, val * 1.18, txt, ha="center", va="bottom", fontsize=7.3, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=6.8)
    ax.set_ylabel("Critical Batch Size B_noise [log]", fontsize=9.0)
    ax.set_title("(B) Critical Batch Size B_noise & Split-Half Cosine (c)", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Source: coherence.csv (n=64). *Same-weight/same-prefix u0 "
        "pair: FKL has 3.9x higher signal & 2.4x lower var (9.2x lower B_noise). Late Fix S0/T FKL missing.",
        y=-0.03,
        fontsize=7.3,
        color=H["vgray"],
    )

    issues = fv.audit(fig, scoped_ignore=[("bar-baseline-truncated", "Log-scale bars use positive floor")])
    print("fsl_fkl_rkl_rollout_noise_floor audit:", issues)
    fig.savefig(OUT_DIR / "fsl_fkl_rkl_rollout_noise_floor.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fsl_fkl_rkl_rollout_noise_floor.pdf", bbox_inches="tight")
    print("Saved clean fsl_fkl_rkl_rollout_noise_floor to", OUT_DIR)


if __name__ == "__main__":
    main()
