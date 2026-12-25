# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure 2: Complex Feedback Phase Map, Opposite-Sign eta_max(U) Scaling, and Psi Sign Flip.

Semantic & Geometry Ledger (figure-viz):
- Canvas: 1x3 full-width analytical multi-panel figure (10.5 x 3.85 in), fvstyle paper theme.
- Global consistent hue registry across ALL 3 panels (4 active hues + neutrals):
  * vteal   (#4F8FA5): Contractive mode (|k| < 1; k = -0.5, +0.5, Region B)
  * vorange (#EE995B): Negative overshooting mode (k = -2, Region C)
  * vviolet (#8A74B5): Rotational / skew mode (k = 3i, Region C)
  * vcoral  (#C95B5B): Runaway positive feedback (Re k > 1; k = 1.2, Region D)
  * Neutrals vink/vgray/vmist: axes, stationary baseline k=0, contours, thresholds.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.core.plotting import load_style

fv = load_style()

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def c_of_k(k: complex) -> float:
    return 2.0 * (1.0 - k.real) / (abs(1.0 - k) ** 2)


def eta_max_det(k: complex, U: int) -> float:
    c = c_of_k(k)
    if k.real >= 1.0:
        return 0.0
    if abs(k) < 1.0:
        if U % 2 == 0:
            return 2.0
        return min(2.0, 1.0 + (c - 1.0) ** (1.0 / U))
    return 1.0 - (1.0 - c) ** (1.0 / U)


def psi_det(one_minus_a: np.ndarray, k: complex) -> np.ndarray:
    a = 1.0 - one_minus_a
    return (2.0 * a * k.real + (1.0 - a) * (abs(k) ** 2)) / (1.0 + a)


def make_figure():
    fv.apply_rc("paper", font="serif", fontsize=9.2)

    c_teal = fv.HUES["vteal"]
    c_orange = fv.HUES["vorange"]
    c_violet = fv.HUES["vviolet"]
    c_coral = fv.HUES["vcoral"]
    c_ink = fv.NEUTRALS["vink"]
    c_gray = fv.NEUTRALS["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.95), dpi=300)

    # =========================================================================
    # Panel (a): Complex k-plane Phase Diagram
    # =========================================================================
    ax = axes[0]
    fv.apply_frame(ax, "closed")
    ax.set_xlim(-3.2, 2.05)
    ax.set_ylim(-3.6, 3.6)

    r_c = mpatches.Rectangle((-3.2, -3.6), 4.2, 7.2, facecolor=c_orange, alpha=0.10, edgecolor="none", zorder=0)
    r_d = mpatches.Rectangle((1.0, -3.6), 1.05, 7.2, facecolor=c_coral, alpha=0.16, edgecolor="none", zorder=0)
    circ_b = mpatches.Circle(
        (0.0, 0.0), 1.0, facecolor=c_teal, alpha=0.22, edgecolor=fv.EDGE["vteal_edge"], linewidth=1.4, zorder=2
    )
    fv.mark_neutral(r_c, r_d, circ_b)
    ax.add_patch(r_c)
    ax.add_patch(r_d)
    ax.add_patch(circ_b)

    # Exact level circles c(k) = const
    theta = np.linspace(0, 2 * np.pi, 400)
    for c_val, lbl_ang in [(0.8, 2.35), (0.5, 2.08), (0.2, 1.78)]:
        rad = 1.0 / c_val
        xc = 1.0 - rad
        cx = xc + rad * np.cos(theta)
        cy = rad * np.sin(theta)
        mask = (cx >= -3.2) & (cx <= 1.0) & (cy >= -3.6) & (cy <= 3.6)
        cx_m = np.where(mask, cx, np.nan)
        cy_m = np.where(mask, cy, np.nan)
        (ln,) = ax.plot(cx_m, cy_m, linestyle=":", color=c_gray, linewidth=0.95, zorder=1)
        fv.mark_neutral(ln)
        lx = xc + rad * np.cos(lbl_ang)
        ly = rad * np.sin(lbl_ang)
        if -3.0 < lx < 0.85 and -3.2 < ly < 3.2:
            ax.text(
                lx,
                ly + 0.16,
                f"$c={c_val:.1f}$",
                fontsize=7.6,
                color=c_gray,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.8),
            )

    l_re1 = ax.axvline(1.0, color=fv.EDGE["vcoral_edge"], linestyle="--", linewidth=1.3, zorder=3)
    l_ax0 = ax.axhline(0.0, color=c_gray, linestyle="-", linewidth=0.6, alpha=0.5, zorder=1)
    l_ay0 = ax.axvline(0.0, color=c_gray, linestyle="-", linewidth=0.6, alpha=0.5, zorder=1)
    fv.mark_neutral(l_re1, l_ax0, l_ay0)

    # Canonical points cleanly spaced away from Region B label
    pts = [
        (0.0, 0.0, c_ink, "o", "$0$", (0.17, -0.34)),
        (-0.5, 0.0, c_teal, "o", "$-0.5$", (-0.52, -0.38)),
        (0.5, 0.0, c_teal, "s", "$+0.5$", (0.52, -0.38)),
        (-2.0, 0.0, c_orange, "^", "$-2$", (-2.05, 0.36)),
        (0.0, 3.0, c_violet, "D", "$3i$", (0.40, 2.95)),
        (1.2, 0.0, c_coral, "X", "$1.2$", (1.48, -0.40)),
    ]
    for px, py, col, mk, lab, (tx, ty) in pts:
        sc = ax.scatter([px], [py], color=col, marker=mk, s=38, edgecolor=c_ink, linewidth=0.6, zorder=5)
        fv.mark_neutral(sc)
        ax.text(tx, ty, lab, fontsize=8.0, color=c_ink, ha="center", va="center", fontweight="bold", zorder=6)

    # Region labels cleanly placed with zero collision
    ax.text(
        0.0,
        0.56,
        "Region B\n$|k|<1$",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=fv.EDGE["vteal_edge"],
        zorder=5,
    )
    ax.text(
        -2.12,
        -2.55,
        "Region C\n$\\mathrm{Re}\\,k<1,\\ |k|>1$\n$\\eta_{\\max}\\propto 1/(ME)$",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=fv.EDGE["vorange_edge"],
        zorder=5,
    )
    ax.text(
        1.52,
        2.45,
        "Region D\n$\\mathrm{Re}\\,k>1$\n$\\eta_{\\max}=0$",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=fv.EDGE["vcoral_edge"],
        zorder=5,
    )

    ax.set_xlabel("Real part $\\mathrm{Re}\\,k$")
    ax.set_ylabel("Imaginary part $\\mathrm{Im}\\,k$")
    ax.set_title("(a) Complex $k$-Plane Stability Map", fontsize=9.6, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (b): Opposite-Sign eta_max^(0) * h vs U = ME
    # =========================================================================
    ax = axes[1]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    Us = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
    u_cont = np.geomspace(1, 64, 200)

    y_m05 = np.array([eta_max_det(-0.5, int(u)) for u in Us])
    y_m2 = np.array([eta_max_det(-2.0, int(u)) for u in Us])
    y_3i = np.array([eta_max_det(3.0j, int(u)) for u in Us])

    ax.plot(Us, y_m05, "-o", color=c_teal, markersize=4.0, linewidth=1.7, label="$k=-0.5$")
    ax.plot(Us, y_m2, "-^", color=c_orange, markersize=4.3, linewidth=1.7, label="$k=-2$")
    ax.plot(Us, y_3i, "-D", color=c_violet, markersize=3.8, linewidth=1.7, label="$k=3i$")

    (ln_a1,) = ax.plot(
        u_cont[u_cont >= 3],
        np.log(3.0) / u_cont[u_cont >= 3],
        "--",
        color=fv.EDGE["vorange_edge"],
        linewidth=1.1,
        alpha=0.85,
    )
    (ln_a2,) = ax.plot(
        u_cont[u_cont >= 3],
        -np.log(0.8) / u_cont[u_cont >= 3],
        "--",
        color=fv.EDGE["vviolet_edge"],
        linewidth=1.1,
        alpha=0.85,
    )
    ln_ref = ax.axhline(2.0, color=c_gray, linestyle=":", linewidth=1.1)
    fv.mark_neutral(ln_a1, ln_a2, ln_ref)

    ax.text(12.0, 2.25, "Frozen limit $\\eta h = 2$", fontsize=7.6, color=c_gray, ha="center", va="bottom")
    ax.text(26.0, 0.088, "$\\log 3 / U$", fontsize=7.8, color=fv.EDGE["vorange_edge"], ha="center", va="bottom")
    ax.text(26.0, 0.0048, "$-\\log 0.8 / U$", fontsize=7.8, color=fv.EDGE["vviolet_edge"], ha="center", va="top")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_ylim(0.0022, 4.0)
    ax.set_xlabel("Sync lag $U = ME$ (updates / sync)")
    ax.set_ylabel("First stability ceiling $\\eta_{\\max}^{(0)} h$")
    ax.set_title("(b) Opposite-Sign $U$-Scaling of $\\eta_{\\max}$", fontsize=9.6, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (c): Feedback Margin Ratio Psi(1-a, k) Sign Flip
    # =========================================================================
    ax = axes[2]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    s = np.linspace(0.0, 1.0, 300)
    psi_3i = psi_det(s, 3.0j)
    mask_3i = psi_3i <= 4.30

    ax.plot(s, psi_det(s, -0.5), "-", color=c_teal, linewidth=1.8, label="$k=-0.5$")
    ax.plot(s, psi_det(s, -2.0), "-", color=c_orange, linewidth=1.9, label="$k=-2$")
    ax.plot(s[mask_3i], psi_3i[mask_3i], "-", color=c_violet, linewidth=1.8, label="$k=3i$")
    ax.plot(s, psi_det(s, 1.2), "-", color=c_coral, linewidth=1.8, label="$k=1.2$")

    sp_danger = ax.axhspan(1.0, 4.35, facecolor=c_coral, alpha=0.10, edgecolor="none", zorder=0)
    ln_p1 = ax.axhline(1.0, color=fv.EDGE["vcoral_edge"], linestyle="--", linewidth=1.2, zorder=2)
    ln_p0 = ax.axhline(0.0, color=c_gray, linestyle=":", linewidth=1.0, zorder=2)
    fv.mark_neutral(sp_danger, ln_p1, ln_p0)

    sc1 = ax.scatter([2.0 / 3.0], [1.0], color=c_orange, edgecolor=c_ink, s=36, zorder=5)
    sc2 = ax.scatter([0.2], [1.0], color=c_violet, edgecolor=c_ink, s=36, zorder=5)
    fv.mark_neutral(sc1, sc2)

    ax.annotate(
        "Crosses $\\Psi=1$\nat $1-a=2/3$",
        xy=(2.0 / 3.0, 1.0),
        xytext=(0.66, 2.55),
        fontsize=7.6,
        color=fv.EDGE["vorange_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vorange_edge"], lw=0.95),
    )
    ax.text(
        0.45,
        -1.92,
        "Short sync stabilizes\n($\\Psi < 0$ for $k=-2$)",
        fontsize=7.4,
        color=fv.EDGE["vorange_edge"],
        ha="left",
    )
    ax.text(0.97, 3.98, "Unstable ($\\Psi>1$)", fontsize=7.6, color=fv.EDGE["vcoral_edge"], ha="right", va="top")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-2.3, 4.35)
    ax.set_xlabel("Inner contraction $1 - a = 1 - (1 - \\eta h)^U$")
    ax.set_ylabel("Feedback margin ratio $\\Psi = (R-R_0)/(1-R_0)$")
    ax.set_title("(c) Short- vs. Long-Sync Sign Flip of $\\Psi$", fontsize=9.6, fontweight="bold", pad=6)

    handles = [
        mpatches.Patch(facecolor=c_teal, edgecolor=fv.EDGE["vteal_edge"]),
        mpatches.Patch(facecolor=c_orange, edgecolor=fv.EDGE["vorange_edge"]),
        mpatches.Patch(facecolor=c_violet, edgecolor=fv.EDGE["vviolet_edge"]),
        mpatches.Patch(facecolor=c_coral, edgecolor=fv.EDGE["vcoral_edge"]),
    ]
    labels = [
        "Contractive ($|k|<1$, e.g. $-0.5$)",
        "Negative overshoot ($k=-2$)",
        "Rotational ($k=3i$)",
        "Runaway ($\\mathrm{Re}\\,k>1$, e.g. $1.2$)",
    ]

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=4,
        fontsize=8.3,
        frameon=False,
        columnspacing=1.2,
    )
    fig.text(
        0.5,
        0.010,
        "Exact analytical modal boundaries of $M_U = P^U + (I-P^U)\\mathcal{K}$ and feedback margin ratio $\\Psi$.",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=c_gray,
    )

    fig.tight_layout(rect=[0.0, 0.13, 1.0, 1.0])
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["legend-coverage", "text-overlaps-data", "print-fit"])
    print("Fig 2 audit:", problems)
    errors = [p for p in problems if fv.problem_severity(p) == "error"]
    assert not errors, f"Fig 2 audit errors: {errors}"

    fv.save(fig, "fig2_phase_diagram_complex_k", outdir=OUT_DIR, formats=["png", "pdf"])
    print("Saved Fig 2 cleanly.")


if __name__ == "__main__":
    make_figure()
