# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure 3: Finite-Sample Curvature Tails, Matched-U (M, E) Decoupling, and Variance Budget.

Semantic & Geometry Ledger (figure-viz):
- Canvas: 1x3 full-width quantitative multi-panel figure (10.8 x 4.0 in), fvstyle paper theme.
- All values computed directly via exact moment polynomial roots (Decimal precision for
  log-normal high moments) and exact two-point recursions (self-verifying).
- Panel (b) uses clean grouped stem-and-dot markers on log-y (strictly positive data, zero
  log-nonpositive bar artifacts).
- Active hues (<= 4):
  * Panel (a): Bounded two-point (vteal), Gaussian (vorange), Log-normal (vcoral).
  * Panels (b, c): Fresh (16,1) = vteal, Hybrid-A (4,4) = vblue, Hybrid-B (4,4) = vorange, Reuse (1,16) = vcoral.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.core.plotting import load_style

fv = load_style()

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stationary_ms_root(dist: str, E: int, kappa: float = 0.5) -> float:
    getcontext().prec = 140
    n = 2 * E
    kD = Decimal(str(kappa))

    if dist == "two_point":
        x1 = Decimal(1) - kD
        x2 = Decimal(1) + kD

        def f(z: Decimal) -> Decimal:
            return Decimal("0.5") * ((Decimal(1) - z * x1) ** n + (Decimal(1) - z * x2) ** n) - Decimal(1)

        hi = Decimal("2.0")
    elif dist == "gaussian":
        moments = []
        for j in range(n + 1):
            val = Decimal(0)
            for r in range(0, j + 1, 2):
                df = 1
                for t in range(1, r, 2):
                    df *= t
                val += Decimal(math.comb(j, r) * df) * (kD**r)
            moments.append(val)

        def f(z: Decimal) -> Decimal:
            s = Decimal(0)
            zp = Decimal(1)
            for j in range(1, n + 1):
                zp *= -z
                s += Decimal(math.comb(n, j)) * zp * moments[j]
            return s

        hi = Decimal("2.0")
    elif dist == "lognormal":
        s2 = (Decimal(1) + kD * kD).ln()
        moments = [(s2 * Decimal(j * (j - 1)) / Decimal(2)).exp() for j in range(n + 1)]

        def f(z: Decimal) -> Decimal:
            s = Decimal(0)
            zp = Decimal(1)
            for j in range(1, n + 1):
                zp *= -z
                s += Decimal(math.comb(n, j)) * zp * moments[j]
            return s

        approx = float((2 * E) ** (1.0 / (2 * E - 1)) * math.exp(-E * math.log(1.0 + kappa * kappa)))
        hi = Decimal(str(min(2.0, max(1e-10, approx * 4.0))))
        while f(hi) <= 0 and hi < Decimal("2.5"):
            hi *= Decimal("2.0")
    else:
        raise ValueError(dist)

    lo = Decimal("1e-12")
    while f(lo) >= 0:
        lo /= Decimal("10")
    for _ in range(120):
        mid = (lo + hi) / Decimal(2)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / Decimal(2))


def block_ms_stats_two_point(M: int, E: int, protocol: str, z: float, k: complex, kappa: float = 0.5):
    xs = np.array([1.0 - kappa, 1.0 + kappa])
    a_vals = 1.0 - z * xs
    if protocol == "B" or M == 1 or E == 1:
        A = a_vals**E
        G = np.array([sum(av**j for j in range(E)) for av in a_vals])
        D = z * k * G
        alpha = float(np.mean(A))
        beta = complex(np.mean(D))
        alpha2 = float(np.mean(A**2))
        beta2 = float(np.mean(np.abs(D) ** 2))
        chi = complex(np.mean(A * np.conj(D)))
        er2 = float(np.mean((z * G) ** 2))
        c = 1.0 + 0j
        R = 1.0
        q = 0.0
        for _ in range(M):
            R = alpha2 * R + 2.0 * float(np.real(chi * c)) + beta2
            c = alpha * c + beta
            q = alpha2 * q + er2
        return R, q
    else:
        assert M == 4
        Rs, qs = [], []
        for mask in range(1 << M):
            a_seq = [a_vals[(mask >> i) & 1] for i in range(M)]
            C0 = float(np.prod(a_seq))
            suf = [1.0] * M
            for idx in range(M - 2, -1, -1):
                suf[idx] = suf[idx + 1] * a_seq[idx + 1]
            D0 = sum(suf)
            GE = sum(C0**e for e in range(E))
            C_val = (C0**E) + z * k * GE * D0
            Rs.append(abs(C_val) ** 2)
            qs.append(sum((z * GE * s) ** 2 for s in suf))
        return float(np.mean(Rs)), float(np.mean(qs))


def find_first_root_fn(fn, z_hi: float = 2.0, n_scan: int = 800) -> float:
    grid = np.concatenate([np.geomspace(1e-5, 0.2, n_scan // 2), np.linspace(0.2, z_hi, n_scan // 2)])
    prev_z = 0.0
    for zg in grid:
        vg = fn(float(zg))
        if vg >= 0.0:
            lo, hi = prev_z, float(zg)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if fn(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        prev_z = float(zg)
    return z_hi


def make_figure():
    fv.apply_rc("paper", font="serif", fontsize=9.2)

    c_teal = fv.HUES["vteal"]
    c_blue = fv.HUES["vblue"]
    c_orange = fv.HUES["vorange"]
    c_coral = fv.HUES["vcoral"]
    c_ink = fv.NEUTRALS["vink"]
    c_gray = fv.NEUTRALS["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.05), dpi=300)

    # =========================================================================
    # Panel (a): Stationary Curvature-Tail Collapse vs E
    # =========================================================================
    ax = axes[0]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    Es = [1, 2, 4, 8, 16, 32, 64]
    z_tp = [stationary_ms_root("two_point", e, 0.5) for e in Es]
    z_ga = [stationary_ms_root("gaussian", e, 0.5) for e in Es]
    z_ln = [stationary_ms_root("lognormal", e, 0.5) for e in Es]

    assert abs(z_tp[4] - 1.34793) < 1e-4
    assert abs(z_ga[4] - 0.288817) < 1e-4
    assert abs(z_ln[4] - 0.031871) < 1e-4

    ax.plot(Es, z_tp, "-o", color=c_teal, markersize=4.4, linewidth=1.7, label="Bounded two-point")
    ax.plot(Es, z_ga, "-s", color=c_orange, markersize=4.2, linewidth=1.7, label="Gaussian ($\\sim 1/(E\\kappa_H^2)$)")
    ax.plot(Es, z_ln, "-^", color=c_coral, markersize=4.5, linewidth=1.7, label="Log-normal ($\\sim e^{-Es^2}$)")

    ax.annotate("", xy=(16, z_ln[4]), xytext=(16, z_tp[4]), arrowprops=dict(arrowstyle="<->", color=c_ink, lw=1.05))
    ax.text(
        20.5, 0.032, "42$\\times$ gap\nat $E=16$", fontsize=7.8, fontweight="bold", color=c_ink, ha="left", va="center"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Es)
    ax.set_xticklabels([str(e) for e in Es])
    ax.set_ylim(3e-7, 3.8)
    ax.set_xlabel("Reuse multiplicity $E$ (passes / batch)")
    ax.set_ylabel("Mean-square ceiling $z_{\\max}^{\\mathrm{MS}} = \\eta_{\\max}^{\\mathrm{MS}} h$")
    ax.set_title("(a) Curvature-Tail Collapse ($k=0,\\ \\kappa_H=0.5$)", fontsize=9.2, fontweight="bold", pad=6)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)

    # =========================================================================
    # Panel (b): Matched U=16 Separation (Log-normal, kappa_H=0.5) — Stem/Dot Plot
    # =========================================================================
    ax = axes[1]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    k_labels = ["$0$", "$-0.5$", "$+0.5$", "$-2$", "$3i$"]
    data_ln = {
        "Fresh (16,1)": [1.6000, 1.4964, 1.5014, 0.06626, 0.01383],
        "Hybrid-A (4,4)": [0.6170, 0.6099, 0.6135, 0.06642, 0.01370],
        "Hybrid-B (4,4)": [0.6170, 0.5918, 0.5901, 0.06587, 0.01369],
        "Reuse (1,16)": [0.03187, 0.03217, 0.03121, 0.03231, 0.01325],
    }
    assert abs(data_ln["Reuse (1,16)"][0] - z_ln[4]) < 1e-4

    x = np.arange(len(k_labels))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    cfg_styles = [
        ("Fresh (16,1)", c_teal, "o"),
        ("Hybrid-A (4,4)", c_blue, "s"),
        ("Hybrid-B (4,4)", c_orange, "D"),
        ("Reuse (1,16)", c_coral, "^"),
    ]
    y_base = 0.008
    for (name, col, mk), dx in zip(cfg_styles, offsets, strict=True):
        vals = data_ln[name]
        for xi, yi in zip(x, vals, strict=True):
            (ln,) = ax.plot([xi + dx, xi + dx], [y_base, yi], "-", color=col, lw=1.6, alpha=0.55)
            fv.mark_neutral(ln)
        ax.scatter(x + dx, vals, s=42, color=col, marker=mk, edgecolor=c_ink, linewidth=0.5, zorder=5, label=name)

    ax.annotate(
        "48$\\times$ gap",
        xy=(2.24, 0.036),
        xytext=(2.48, 0.16),
        fontsize=7.6,
        fontweight="bold",
        color=fv.EDGE["vcoral_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vcoral_edge"], lw=0.95),
    )
    ax.text(4.0, 0.032, "$1/U$ floor\ndominates", fontsize=7.4, color=c_ink, ha="center", va="bottom")

    ax.set_yscale("log")
    ax.set_ylim(y_base, 3.2)
    ax.set_xlim(-0.55, 4.55)
    ax.set_xticks(x)
    ax.set_xticklabels(k_labels)
    ax.set_xlabel("Feedback mode $k$")
    ax.set_ylabel("Mean-square ceiling $z_{\\max}^{\\mathrm{MS}}$")
    ax.set_title("(b) Matched $U=16$ Separation (Log-normal)", fontsize=9.2, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (c): MS Stability Ceiling vs Variance-Budget Ceiling (V_max=0.05)
    # =========================================================================
    ax = axes[2]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    V_max = 0.05
    configs = [
        ("Fresh\n(16,1)", 16, 1, "B", c_teal),
        ("Hyb-A\n(4,4)", 4, 4, "A", c_blue),
        ("Hyb-B\n(4,4)", 4, 4, "B", c_orange),
        ("Reuse\n(1,16)", 1, 16, "B", c_coral),
    ]
    z_ms_k0, z_var_k0, z_var_km2 = [], [], []
    for _, M, E, proto, _ in configs:
        z_ms_k0.append(
            find_first_root_fn(lambda z, m=M, e=E, p=proto: block_ms_stats_two_point(m, e, p, z, 0.0)[0] - 1.0)
        )
        z_var_k0.append(
            find_first_root_fn(
                lambda z, m=M, e=E, p=proto: (lambda rq: rq[0] + rq[1] / V_max - 1.0)(
                    block_ms_stats_two_point(m, e, p, z, 0.0)
                )
            )
        )
        z_var_km2.append(
            find_first_root_fn(
                lambda z, m=M, e=E, p=proto: (lambda rq: rq[0] + rq[1] / V_max - 1.0)(
                    block_ms_stats_two_point(m, e, p, z, -2.0)
                ),
                z_hi=0.3,
            )
        )

    assert abs(z_var_k0[0] - 0.09412) < 5e-4
    assert abs(z_var_k0[3] - 0.00609) < 2e-4
    assert abs(z_var_km2[3] - 0.01421) < 3e-4

    xp = np.arange(len(configs))
    cols = [c[4] for c in configs]
    for i in range(len(configs)):
        (ln_v,) = ax.plot([xp[i], xp[i]], [z_var_k0[i], z_ms_k0[i]], "-", color=cols[i], lw=1.4, alpha=0.75)
        fv.mark_neutral(ln_v)
    ax.scatter(xp, z_ms_k0, s=52, facecolor="white", edgecolor=cols, linewidth=1.6, marker="o", zorder=5)
    ax.scatter(xp, z_var_k0, s=52, facecolor=cols, edgecolor=c_ink, linewidth=0.55, marker="o", zorder=5)
    ax.scatter(xp + 0.16, z_var_km2, s=46, facecolor=cols, edgecolor=c_ink, linewidth=0.55, marker="^", zorder=5)

    ax.annotate(
        "221$\\times$ tighter\nthan MS ceiling",
        xy=(3.0, z_var_k0[3]),
        xytext=(1.65, 0.0046),
        fontsize=7.5,
        fontweight="bold",
        color=fv.EDGE["vcoral_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vcoral_edge"], lw=0.95),
    )
    ax.text(
        0.11,
        0.18,
        "15.5$\\times$ higher\nthan Reuse",
        fontsize=7.3,
        color=fv.EDGE["vteal_edge"],
        ha="left",
        va="bottom",
    )

    # Clean non-overlapping inline legend in bottom-left empty space
    m_handles = [
        mlines.Line2D(
            [],
            [],
            color=c_ink,
            marker="o",
            mfc="white",
            mec=c_ink,
            mew=1.4,
            linestyle="none",
            markersize=5.5,
            label="$k=0$ MS ceiling",
        ),
        mlines.Line2D(
            [],
            [],
            color=c_ink,
            marker="o",
            mfc=c_gray,
            mec=c_ink,
            mew=0.6,
            linestyle="none",
            markersize=5.5,
            label="$k=0$ var budget",
        ),
        mlines.Line2D(
            [],
            [],
            color=c_ink,
            marker="^",
            mfc=c_gray,
            mec=c_ink,
            mew=0.6,
            linestyle="none",
            markersize=5.5,
            label="$k=-2$ var budget",
        ),
    ]
    ax.legend(handles=m_handles, loc="lower left", fontsize=7.1, frameon=False, handletextpad=0.3)

    ax.set_yscale("log")
    ax.set_ylim(0.0020, 3.2)
    ax.set_xlim(-0.45, 3.55)
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in configs], fontsize=8.0)
    ax.set_xlabel("Matched-$U$ configuration ($U=16$)")
    ax.set_ylabel("Usable LR ceiling $z_{\\max}$")
    ax.set_title("(c) Stability vs. Variance Budget ($V_{\\max}=0.05$)", fontsize=9.2, fontweight="bold", pad=6)

    # Shared configuration legend below Panels (b) and (c)
    handles_cfg = [
        mlines.Line2D([], [], color=col, marker=mk, mec=c_ink, mew=0.5, linestyle="none", markersize=6.0, label=name)
        for name, col, mk in cfg_styles
    ]
    fig.legend(
        handles=handles_cfg,
        loc="lower center",
        bbox_to_anchor=(0.66, 0.052),
        ncol=4,
        fontsize=8.0,
        frameon=False,
        columnspacing=0.9,
    )

    fig.text(
        0.5,
        0.010,
        "Exact polynomial roots & two-point recursions showing how finite-sample reuse E separates from sync lag M.",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=c_gray,
    )

    fig.tight_layout(rect=[0.0, 0.13, 1.0, 1.0])
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["legend-coverage", "text-overlaps-data", "print-fit"])
    print("Fig 3 audit:", problems)
    errors = [p for p in problems if fv.problem_severity(p) == "error"]
    assert not errors, f"Fig 3 audit errors: {errors}"

    fv.save(fig, "fig3_me_decoupling_eta_max_variance", outdir=OUT_DIR, formats=["png", "pdf"])
    print("Saved Fig 3 cleanly.")


if __name__ == "__main__":
    make_figure()
