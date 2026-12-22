# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate noise_floor explaining why the AdamW noise floor exponent gamma varies (1.0 -> 0.51 -> 0.34).

Semantic ledger:
- Panel A (Measured data): log-log plot of the three fitted steady-state noise floors
  Offline Full-FKL (1329*eta^1.0), Online Full-FKL (10.37*eta^0.511), and Online Full-RKL (3.29*eta^0.338)
  over eta in [1e-6, 1e-4], with measured points at 1e-6, 1e-5, and 1e-4.
- Panel B (Illustrative spectral washout mechanism): schematic log-log mode energy E_k ~ k^{-b} vs
  AdamW per-mode noise floor eta*s_k ~ eta*k^{-d} at two learning rates eta_1 < eta_2, illustrating
  how the shifting washout cutoff k_*(eta) ~ eta^{-1/(b-d)} produces gamma = (b-1)/(b-d) < 1.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import OUT_DIR, figure_style


def make_noise_floor() -> None:
    fv = figure_style()
    H, N = fv.HUES, fv.NEUTRALS
    theme = fv.apply_rc("paper")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.87, bottom=0.19, wspace=0.28)

    # Panel A: Measured noise floor scaling across three SNR regimes
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)

    eta_grid = np.geomspace(8e-7, 1.3e-4, 120)
    y_off = 1328.7 * eta_grid**1.0
    y_ofkl = 10.37 * eta_grid**0.511
    y_orkl = 3.29 * eta_grid**0.338

    ax.loglog(
        eta_grid,
        y_orkl,
        "-",
        color=H["vcoral"],
        lw=2.1,
        label=r"Online RKL (full): $3.29\,\eta^{0.338}$ (stable: $0.08$)",
    )
    ax.loglog(
        eta_grid,
        y_ofkl,
        "-",
        color=H["vteal"],
        lw=2.1,
        label=r"Online FKL (full): $10.37\,\eta^{0.511}$ (stable: $0.42$)",
    )
    ax.loglog(
        eta_grid, y_off, "-", color=H["vgreen"], lw=2.1, label=r"Offline FKL (preset $\gamma=1$): $1329\,\eta^{1.00}$"
    )

    # Measured anchor points from the joint FSL fits
    pts_off = np.array([1e-6, 1e-5])
    ax.scatter(pts_off, [0.0013, 0.0133], color=H["vgreen"], marker="^", s=44, zorder=5, edgecolor="white", lw=0.5)
    pts_ofkl = np.array([1e-6, 1e-5, 1e-4])
    ax.scatter(
        pts_ofkl, [0.0089, 0.0289, 0.0938], color=H["vteal"], marker="s", s=42, zorder=5, edgecolor="white", lw=0.5
    )
    pts_orkl = np.array([1e-6, 1e-5])
    ax.scatter(pts_orkl, [0.0309, 0.0673], color=H["vcoral"], marker="o", s=44, zorder=5, edgecolor="white", lw=0.5)
    # Extrapolated RKL @ 1e-4 (open marker)
    sc_ext = ax.scatter(
        [1e-4], [0.1465], facecolors="white", edgecolors=H["vcoral"], marker="o", s=44, lw=1.4, zorder=5
    )
    fv.mark_neutral(sc_ext)

    ax.annotate(
        r"$24\times$ gap at $10^{-6}$",
        xy=(1.05e-6, 0.006),
        xytext=(2.6e-6, 0.0022),
        arrowprops=dict(arrowstyle="->", color=N["vink"], lw=0.9),
        fontsize=7.8,
        color=N["vink"],
    )
    ax.text(1.5e-5, 0.125, r"slope $\gamma = 0.34$", color=H["vcoral"], fontsize=7.9)
    ax.text(2.2e-6, 0.024, r"slope $\gamma = 0.51$", color=H["vteal"], fontsize=7.9)
    ax.text(1.4e-5, 0.011, r"slope $\gamma = 1.00$", color=H["vgreen"], fontsize=7.9)

    ax.set_xlim(7e-7, 1.5e-4)
    ax.set_ylim(7e-4, 0.35)
    ax.set_xlabel(r"Learning rate $\eta$")
    ax.set_ylabel(r"Steady-state noise floor $\mathcal{N}(\eta)$ (nats)")
    ax.set_title("(A) Full-Sample Empirical Fits (Sensitive to Collapse)", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=N["vmist"], fontsize=7.2)

    # Panel B: Illustrative spectral washout mechanism (b=1.5, d=0 -> gamma=0.333)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)

    k = np.geomspace(1.0, 400.0, 200)
    b = 1.5
    d = 0.0
    E_sig = k ** (-b)
    n_lo = 0.008 * k ** (-d)
    n_hi = 0.045 * k ** (-d)
    k_lo = (0.008) ** (-1.0 / (b - d))
    k_hi = (0.045) ** (-1.0 / (b - d))

    ax.loglog(k, E_sig, "-", color=N["vink"], lw=2.0, label=r"Signal spectrum $E_k \propto k^{-b}$")
    ax.loglog(k, n_lo, "--", color=H["vteal"], lw=1.6, label=r"Small $\eta_1$: noise $\eta_1 s_k$ ($k_*$ far)")[0]
    ax.loglog(
        k, n_hi, "--", color=H["vcoral"], lw=1.6, label=r"Large $\eta_2$: noise $\eta_2 s_k$ ($k_*$ shifts left)"
    )[0]

    # Effective noise loss min(E_sig, eta*s_k) shaded for eta_2
    eff_hi = np.minimum(E_sig, n_hi)
    f1 = ax.fill_between(k, 1.2e-4, eff_hi, where=(k <= k_hi), color=H["vteal"], alpha=0.14)
    f2 = ax.fill_between(k, 1.2e-4, eff_hi, where=(k >= k_hi), color=H["vcoral"], alpha=0.18)
    fv.mark_neutral(f1)
    fv.mark_neutral(f2)

    v1 = ax.axvline(k_lo, ls=":", color=H["vteal"], lw=1.1)
    v2 = ax.axvline(k_hi, ls=":", color=H["vcoral"], lw=1.1)
    fv.mark_neutral(v1)
    fv.mark_neutral(v2)

    ax.text(1.25, 0.0022, "Resolved\n" + r"($k < k_*$)", color=H["vteal"], fontsize=7.6)
    ax.text(11.0, 0.00025, "Washed-out tail\n" + r"($k \geq k_*$, capped by $E_k$)", color=H["vcoral"], fontsize=7.6)
    ax.text(
        18.0,
        0.085,
        r"$\mathcal{N}(\eta) \asymp \eta^{\gamma},\;\gamma = \frac{b-1}{b-d}$"
        + "\n"
        + r"$d=0, b\approx 1.5 \Rightarrow \gamma \approx 0.33$",
        fontsize=7.7,
        color=N["vink"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=N["vmist"], alpha=0.92),
    )

    ax.set_xlim(1.0, 400.0)
    ax.set_ylim(1.2e-4, 2.2)
    ax.set_xlabel(r"Eigenmode index $k$ (illustrative)")
    ax.set_ylabel(r"Per-mode energy / noise level")
    ax.set_title("(B) Spectral Washout Mechanism (illustrative)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor=N["vmist"],
        fontsize=7.1,
    )

    fig.text(
        0.5,
        0.025,
        "Panel A: fitted noise floors from 4 offline FKL and 11 online "
        "OPD runs. Panel B: illustrative power-law spectral washout.",
        ha="center",
        fontsize=7.8,
        color=N["baseline"],
    )

    fig.canvas.draw()
    probs = fv.audit(fig)
    print("noise_floor audit:", probs)
    fig.savefig(OUT_DIR / "fsl_noise_floor_exponent.png", dpi=240)
    fig.savefig(OUT_DIR / "fsl_noise_floor_exponent.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_noise_floor()
    print("Saved noise_floor to", OUT_DIR)
