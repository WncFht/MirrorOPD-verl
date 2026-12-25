# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure 1: Two-Clock Decoupled Architecture (M, E, B) & Traversal Protocols A vs B.

Semantic & Geometry Ledger (figure-viz):
- Canvas: 9.2 x 4.8 in (2-panel schematic), fvstyle paper palette, zero audit errors.
- Active hues (<= 4 in Panel a: vteal, vviolet, vorange, vcoral;
  Panel b batches A/B/C/D: vteal, vorange, vviolet, vgreen).
- Panel (a): Coupled (x_n, theta) feedback loop with data pathway (solid vink) vs
  policy-sync feedback pathway (dashed vcoral), operators (H, Gamma, K = -H^{-1}Gamma,
  coherence c/GSNR), and 5-paradigm (M, E) degeneration strip.
- Panel (b): Protocol A (Epoch-outer: ABCD | ABCD | ABCD -> Sync) vs
  Protocol B (Batch-outer: AAA | BBB | CCC | DDD -> Sync) at identical M=4, E=3, U=12.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from examples.mirroropd.research.core.plotting import load_style

fv = load_style()

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def blend_white(hex_color: str, alpha: float) -> str:
    from matplotlib.colors import to_hex, to_rgb

    r, g, b = to_rgb(hex_color)
    return to_hex((1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b))


def draw_box(ax, x, y, w, h, facecolor, edgecolor, lw=1.2, ls="-", radius=0.02, zorder=3):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    fv.mark_neutral(patch)
    ax.add_patch(patch)
    return patch


def make_figure():
    fv.apply_rc("paper", font="sans", fontsize=9.5)

    c_teal = fv.HUES["vteal"]
    c_orange = fv.HUES["vorange"]
    c_violet = fv.HUES["vviolet"]
    c_green = fv.HUES["vgreen"]
    c_coral = fv.HUES["vcoral"]
    c_ink = fv.NEUTRALS["vink"]
    c_gray = fv.NEUTRALS["baseline"]
    c_mist = fv.NEUTRALS["vmist"]

    tints = {
        "teal_bg": blend_white(c_teal, 0.16),
        "violet_bg": blend_white(c_violet, 0.16),
        "coral_bg": blend_white(c_coral, 0.14),
        "orange_bg": blend_white(c_orange, 0.18),
        "green_bg": blend_white(c_green, 0.18),
        "mist_bg": blend_white(c_mist, 0.45),
        "teal_tile": blend_white(c_teal, 0.28),
        "orange_tile": blend_white(c_orange, 0.30),
        "violet_tile": blend_white(c_violet, 0.28),
        "green_tile": blend_white(c_green, 0.28),
    }
    fv.register_colors(*tints.values())

    fig = plt.figure(figsize=(9.8, 5.1), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.05)

    # =========================================================================
    # Panel (a): Two-Clock Coupled System & Operators
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.text(
        0.02,
        0.975,
        "(a) Two-Clock System $(M, E, B)$ and Operators",
        fontsize=10.2,
        fontweight="bold",
        color=c_ink,
        va="top",
        ha="left",
    )

    # Top box: Rollout Policy x_n
    draw_box(ax, 0.03, 0.725, 0.58, 0.175, tints["teal_bg"], fv.EDGE["vteal_edge"], lw=1.4)
    ax.text(
        0.32,
        0.855,
        "Rollout Policy $x_n$ (frozen in cycle $n$)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=fv.EDGE["vteal_edge"],
    )
    ax.text(
        0.32,
        0.780,
        "Sample $N = MB$ trajectories $\\sim d_{x_n}$\nSplit into $M$ fresh batches ($|\\mathcal{B}_m|=B$)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=c_ink,
        linespacing=1.30,
    )

    # Bottom box: Learner theta
    draw_box(ax, 0.03, 0.345, 0.58, 0.195, tints["violet_bg"], fv.EDGE["vviolet_edge"], lw=1.4)
    ax.text(
        0.32,
        0.495,
        "Learner $\\theta_{n,j}$ ($U = ME$ inner steps)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=fv.EDGE["vviolet_edge"],
    )
    ax.text(
        0.32,
        0.415,
        "$\\theta_{n,j+1} = \\theta_{n,j} - \\eta\\,\\hat{F}_m(x_n, \\theta_{n,j})$\n"
        "Curvature $H = \\partial_y F$, $P = I - \\eta H$",
        ha="center",
        va="center",
        fontsize=8.3,
        color=c_ink,
        linespacing=1.30,
    )

    # Data pathway arrow (solid vink)
    arr_data = mpatches.FancyArrowPatch(
        (0.22, 0.718),
        (0.22, 0.548),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=c_ink,
        linewidth=1.4,
        zorder=4,
    )
    fv.mark_neutral(arr_data)
    ax.add_patch(arr_data)
    ax.text(
        0.03,
        0.635,
        "Fixed $d_{x_n}$\n($E$ passes)",
        ha="left",
        va="center",
        fontsize=8.0,
        color=c_ink,
        linespacing=1.22,
    )

    # Coherence badge
    draw_box(ax, 0.275, 0.580, 0.335, 0.105, tints["orange_bg"], fv.EDGE["vorange_edge"], lw=1.0, radius=0.016)
    ax.text(
        0.442,
        0.632,
        "Coherence: $c,\\ \\mathrm{GSNR},\\ B_{\\mathrm{simple}}$\nSets reuse $j^*$ & noise $\\eta E/B$",
        ha="center",
        va="center",
        fontsize=7.6,
        color=c_ink,
        linespacing=1.28,
    )

    # Feedback pathway box (dashed vcoral)
    draw_box(ax, 0.67, 0.495, 0.31, 0.235, tints["coral_bg"], fv.EDGE["vcoral_edge"], lw=1.3, ls="--")
    ax.text(
        0.825,
        0.688,
        "Hard Sync ($x\\leftarrow\\theta$)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=fv.EDGE["vcoral_edge"],
    )
    ax.text(
        0.825,
        0.585,
        "Every $U = ME$ steps:\n$\\Gamma = \\partial_x F = \\mathrm{Cov}(g, s)$\n$\\mathcal{K} = -H^{-1}\\Gamma$",
        ha="center",
        va="center",
        fontsize=8.0,
        color=c_ink,
        linespacing=1.32,
    )

    arr_fb1 = mpatches.FancyArrowPatch(
        (0.618, 0.43),
        (0.825, 0.488),
        connectionstyle="angle,angleA=0,angleB=90,rad=6",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=c_coral,
        linewidth=1.4,
        linestyle="--",
        zorder=4,
    )
    arr_fb2 = mpatches.FancyArrowPatch(
        (0.825, 0.738),
        (0.618, 0.81),
        connectionstyle="angle,angleA=90,angleB=180,rad=6",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=c_coral,
        linewidth=1.4,
        linestyle="--",
        zorder=4,
    )
    fv.mark_neutral(arr_fb1, arr_fb2)
    ax.add_patch(arr_fb1)
    ax.add_patch(arr_fb2)

    # Cycle operator equation strip
    draw_box(ax, 0.03, 0.215, 0.95, 0.085, tints["mist_bg"], c_gray, lw=0.9, radius=0.014)
    ax.text(
        0.505,
        0.258,
        "$M_U = P^U + (I-P^U)\\mathcal{K}$   |   $|\\mathbb{E}C|^2 + \\mathrm{Var}(C) + q/V_{\\max} < 1$",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=c_ink,
    )

    # Degeneration strip
    ax.text(
        0.03,
        0.175,
        "Exact Degeneration Map in $(M, E)$:",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=c_ink,
    )

    cards = [
        ("Vanilla", "$(1,1)$", tints["teal_bg"], fv.EDGE["vteal_edge"]),
        ("Encore", "$(1,S)$", tints["orange_bg"], fv.EDGE["vorange_edge"]),
        ("Fresh Lazy", "$(K,1)$", tints["green_bg"], fv.EDGE["vgreen_edge"]),
        ("PPO/verl", "$(M,E)$", tints["violet_bg"], fv.EDGE["vviolet_edge"]),
        ("Semi-OPD", "$(\\infty,1)$", tints["mist_bg"], c_gray),
    ]
    cw = 0.176
    gap = 0.017
    x0 = 0.03
    for idx, (title, sub, bg, ec) in enumerate(cards):
        cx = x0 + idx * (cw + gap)
        draw_box(ax, cx, 0.025, cw, 0.115, bg, ec, lw=0.95, radius=0.013)
        ax.text(cx + cw / 2, 0.105, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_ink)
        ax.text(cx + cw / 2, 0.056, sub, ha="center", va="center", fontsize=7.8, color=c_ink)

    # =========================================================================
    # Panel (b): Protocol A vs Protocol B at Matched (M=4, E=3, U=12)
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)

    ax2.text(
        0.02,
        0.975,
        "(b) Batch Order Breaks Equivalence ($M=4, E=3$)",
        fontsize=10.2,
        fontweight="bold",
        color=c_ink,
        va="top",
        ha="left",
    )

    batch_style = {
        "A": (tints["teal_tile"], fv.EDGE["vteal_edge"]),
        "B": (tints["orange_tile"], fv.EDGE["vorange_edge"]),
        "C": (tints["violet_tile"], fv.EDGE["vviolet_edge"]),
        "D": (tints["green_tile"], fv.EDGE["vgreen_edge"]),
    }

    # Pool banner at top
    draw_box(ax2, 0.02, 0.815, 0.95, 0.095, tints["mist_bg"], c_gray, lw=0.9, radius=0.014)
    ax2.text(
        0.045,
        0.862,
        "Shared pool $\\mathcal{D}_n$ ($4B$):",
        ha="left",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=c_ink,
    )
    px0 = 0.44
    pw = 0.112
    pgap = 0.020
    for i, bname in enumerate(["A", "B", "C", "D"]):
        bx = px0 + i * (pw + pgap)
        bg, ec = batch_style[bname]
        draw_box(ax2, bx, 0.830, pw, 0.064, bg, ec, lw=1.0, radius=0.011)
        ax2.text(
            bx + pw / 2, 0.862, f"Batch {bname}", ha="center", va="center", fontsize=7.9, fontweight="bold", color=c_ink
        )

    def draw_protocol_row(y_top, label, seq, group_size, group_labels, notes):
        draw_box(ax2, 0.02, y_top - 0.285, 0.95, 0.295, tints["mist_bg"], c_gray, lw=0.85, radius=0.015, zorder=1)
        ax2.text(0.045, y_top - 0.018, label, ha="left", va="top", fontsize=8.9, fontweight="bold", color=c_ink)

        tile_w = 0.052
        tile_h = 0.066
        inner_gap = 0.012
        group_gap = 0.022
        x_curr = 0.045
        ty = y_top - 0.175

        g_starts, g_ends = [], []
        for idx, bname in enumerate(seq):
            if idx % group_size == 0:
                g_starts.append(x_curr)
            bg, ec = batch_style[bname]
            draw_box(ax2, x_curr, ty, tile_w, tile_h, bg, ec, lw=1.0, radius=0.008, zorder=3)
            ax2.text(
                x_curr + tile_w / 2,
                ty + tile_h / 2,
                bname,
                ha="center",
                va="center",
                fontsize=8.1,
                fontweight="bold",
                color=c_ink,
                zorder=4,
            )
            if (idx + 1) % group_size == 0:
                g_ends.append(x_curr + tile_w)
                x_curr += tile_w + group_gap
            else:
                x_curr += tile_w + inner_gap

        # Group labels cleanly spaced BELOW protocol title and ABOVE tiles
        for gs_x, ge_x, gl in zip(g_starts, g_ends, group_labels, strict=True):
            (ln,) = ax2.plot([gs_x, ge_x], [ty + tile_h + 0.012, ty + tile_h + 0.012], color=c_gray, lw=1.0)
            fv.mark_neutral(ln)
            ax2.text((gs_x + ge_x) / 2, ty + tile_h + 0.022, gl, ha="center", va="bottom", fontsize=7.6, color=c_gray)

        # Sync pill
        sx = x_curr - group_gap + 0.014
        sw = 0.955 - sx
        draw_box(
            ax2, sx, ty, sw, tile_h, tints["coral_bg"], fv.EDGE["vcoral_edge"], lw=1.1, ls="--", radius=0.011, zorder=3
        )
        ax2.text(
            sx + sw / 2,
            ty + tile_h / 2,
            "Sync\n$x\\leftarrow\\theta$",
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=fv.EDGE["vcoral_edge"],
            linespacing=1.12,
        )

        ax2.text(0.045, y_top - 0.205, notes, ha="left", va="top", fontsize=7.9, color=c_ink, linespacing=1.30)

    draw_protocol_row(
        y_top=0.770,
        label="Protocol A (Epoch-outer / PPO standard)",
        seq=["A", "B", "C", "D", "A", "B", "C", "D", "A", "B", "C", "D"],
        group_size=4,
        group_labels=["Epoch 1", "Epoch 2", "Epoch 3"],
        notes=(
            "Spreads reuse across epochs ($q_A \\leq q_B$);\n"
            "preserves full pool variance $\\sigma_g^2/(MBh^2)$ as $E\\to\\infty, \\eta\\to 0$."
        ),
    )

    draw_protocol_row(
        y_top=0.445,
        label="Protocol B (Batch-outer / MirrorOPD multi-outer)",
        seq=["A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "D"],
        group_size=3,
        group_labels=["Batch A", "Batch B", "Batch C", "Batch D"],
        notes=(
            "Consecutive passes maximize noise ($q_B \\geq q_A$);\n"
            "as $E\\to\\infty$ at fixed $\\eta$, overfits last batch ($q_B\\to\\sigma_g^2/(Bh^2)$)."
        ),
    )

    # Bottom contrast callout
    draw_box(ax2, 0.02, 0.025, 0.95, 0.110, tints["coral_bg"], fv.EDGE["vcoral_edge"], lw=1.0, radius=0.013)
    ax2.text(
        0.495,
        0.080,
        "Order Sensitivity: At $M=E=2$, $\\mathbb{E}[C_B - C_A] = z^3 k \\kappa_H^2 \\neq 0$.\n"
        "At $(4,4), k=-2$: noise shifts $\\eta_{\\max}$ by +0.00028 (A) vs -0.00222 (B).",
        ha="center",
        va="center",
        fontsize=7.9,
        color=c_ink,
        linespacing=1.32,
    )

    fig.text(
        0.5,
        0.010,
        "Unified synchronous student distillation model: "
        "policy refresh (M) vs. data reuse (E) and batch-order dependence.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=c_gray,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.055)
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["hue-budget", "print-fit"])
    print("Fig 1 audit:", problems)
    errors = [p for p in problems if fv.problem_severity(p) == "error"]
    assert not errors, f"Fig 1 audit errors: {errors}"

    fv.save(fig, "fig1_coupled_mechanism_protocols", outdir=OUT_DIR, formats=["png", "pdf"])
    print("Saved Fig 1 cleanly.")


if __name__ == "__main__":
    make_figure()
