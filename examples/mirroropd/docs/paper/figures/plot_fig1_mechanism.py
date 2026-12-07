# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure 1: Three-panel exact analytical mechanism comparison for high-reuse OPD.

Semantic & Geometric Ledger (figure-viz audit)
----------------------------------------------
Claim: Under standard first-order optimization (AdamW, no parameter-space NGD),
RProx-Bhatt is the only scalar objective that simultaneously (a) preserves O(1)
missed-mode logit pull at low overlap, (b) starts smoothly at zero near alignment
without exploding on wrong-tail outliers, and (c) induces emergent aligned-selective
output-Fisher anchor stiffness.

Series Registry (4 active hue families + neutral gray/ink):
- RProx-Bhatt (Ours, alpha=0.5, lambda=1, eps=0.1) : vteal,   solid lw=1.65 (hero)
- Full-RKL / Prox-RKL (dashed in c)                 : vorange, solid lw=1.15 / dashed lw=1.15
- Full-FKL                                          : vcoral,  dashed lw=1.15
- Full-TV (BinaryOPD)                               : vviolet, dashdot lw=1.15
- Hellinger^2 (GeoSD, AdamW; unit-Fisher 4(1-C))    : vgray,   dotted lw=1.20
- Unanchored baseline kappa=0 (in c)                : baseline neutral gray, ls=(0,(1.2,1.6))

Panels (1x3 full-width slot, 5.50 in x 2.35 in):
- (a) Missed-mode logit pull |dL/dz_1| vs. student prob p_1 in [1e-5, 0.7] (log-log)
      on disjoint-background 3-class simplex p=(p_1, 1-p_1-1e-6, 1e-6), q=(0.8, 1e-6, 0.2-1e-6).
- (b) Cross-position logit gradient norm ||grad_z L||_2 vs. RKL(p||q) in [1e-4, 10] nats
      (log-x, linear-y) on wrong-tail 2-class path p=(0.5, 0.5), q=(1-delta, delta).
- (c) Emergent outer-start Fisher anchor stiffness kappa(d) vs. teacher discrepancy
      d = B(a, q) in [1e-4, 20] (log-x, linear-y), with shaded aligned zone d < 1e-2.
"""
# ruff: noqa: E402

import sys
from pathlib import Path

SKILL_SCRIPTS = Path(
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/antigravity/gemini/config/skills/figure-viz/scripts"
)
sys.path.insert(0, str(SKILL_SCRIPTS))
import fvlocate

fvlocate.ensure()

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

THEME = "paper"
FIGW = 5.50  # Standard full-width slot (zero downscale in print-fit)
FIGH = 2.35

COLORS = {
    "rprox": fv.HUES["vteal"],
    "rkl": fv.HUES["vorange"],
    "fkl": fv.HUES["vcoral"],
    "tv": fv.HUES["vviolet"],
    "h2": fv.HUES["vgray"],
}


def compute_panel_a():
    """Exact |dL/dz_1| on p=(p1, 1-p1-eta, eta), q=(0.8, eta, 0.2-eta), eta=1e-6."""
    eta = 1e-6
    p1 = np.geomspace(1e-5, 0.68, 240)
    q = np.array([0.8, eta, 0.2 - eta])
    out = {k: np.empty_like(p1) for k in ("rprox", "rkl", "fkl", "tv", "h2")}
    for i, x in enumerate(p1):
        p = np.array([x, 1.0 - x - eta, eta])
        c = float(np.sum(np.sqrt(p * q)))
        b = -4.0 * np.log(c)
        m = np.sqrt(p * q) / c
        lr = np.log(p / q)
        g_rkl = p * (lr - np.sum(p * lr))
        g_fkl = p - q
        g_h2 = 2.0 * c * (p - m)
        g_rprox = (2.0 / np.sqrt(2.0 * b + 0.01)) * (p - m)
        sgn = np.sign(p - q)
        g_tv = 2.0 * p * (sgn - np.sum(p * sgn))
        out["rprox"][i] = abs(g_rprox[0])
        out["rkl"][i] = abs(g_rkl[0])
        out["fkl"][i] = abs(g_fkl[0])
        out["tv"][i] = abs(g_tv[0])
        out["h2"][i] = abs(g_h2[0])
    return p1, out


def compute_panel_b():
    """Exact ||grad_z L||_2 on wrong-tail path p=(0.5, 0.5), q=(1-delta, delta)."""
    # Dense grid near delta=0.5 (RKL->1e-4) AND dense log grid down to delta=1e-10 (RKL->10.8).
    near_half = 0.5 - np.geomspace(2e-3, 0.48, 140)
    far_tail = np.geomspace(0.02, 1e-10, 180)
    delta = np.unique(np.concatenate([near_half, far_tail]))[::-1]
    p = np.array([0.5, 0.5])
    rkl_x = np.empty_like(delta)
    out = {k: np.empty_like(delta) for k in ("rprox", "rkl", "fkl", "tv", "h2")}
    for i, d in enumerate(delta):
        q = np.array([1.0 - d, d])
        c = float(np.sum(np.sqrt(p * q)))
        b = max(-4.0 * np.log(c), 0.0)
        m = np.sqrt(p * q) / c
        lr = np.log(p / q)
        rkl_x[i] = float(np.sum(p * lr))
        g_rkl = p * (lr - np.sum(p * lr))
        g_fkl = p - q
        g_h2 = 2.0 * c * (p - m)
        g_rprox = (2.0 / np.sqrt(2.0 * b + 0.01)) * (p - m)
        sgn = np.sign(p - q)
        g_tv = 2.0 * p * (sgn - np.sum(p * sgn))
        out["rprox"][i] = np.linalg.norm(g_rprox)
        out["rkl"][i] = np.linalg.norm(g_rkl)
        out["fkl"][i] = np.linalg.norm(g_fkl)
        out["tv"][i] = np.linalg.norm(g_tv)
        out["h2"][i] = np.linalg.norm(g_h2)
    mask = (rkl_x >= 1e-4) & (rkl_x <= 10.0)
    return rkl_x[mask], {k: v[mask] for k, v in out.items()}


def compute_panel_c():
    """Exact outer-start Fisher anchor stiffness kappa(d) for lambda=1, eps=0.1."""
    d = np.geomspace(1e-4, 20.0, 240)
    kappa_rprox = 1.0 / np.sqrt(2.0 * d + 0.01)
    kappa_uniform = np.ones_like(d)
    kappa_zero = np.zeros_like(d)
    return d, kappa_rprox, kappa_uniform, kappa_zero


def build_figure():
    fv.apply_rc(THEME, fontsize=7.4)
    plt.rcParams.update(
        {
            "axes.linewidth": 0.60,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
            "axes.titlepad": 4.5,
        }
    )

    p1, pa = compute_panel_a()
    rkl_x, pb = compute_panel_b()
    d_c, k_rprox, k_unif, k_zero = compute_panel_c()

    fig, axes = plt.subplots(1, 3, figsize=(FIGW, FIGH))

    # --- Panel (a): Missed-Mode Pull ---
    ax = axes[0]
    ax.axvspan(1e-5, 1e-2, color=fv.HUES["vteal"], alpha=0.07, lw=0, zorder=0)
    ax.plot(p1, pa["fkl"], color=COLORS["fkl"], ls="--", lw=1.1, zorder=2)
    ax.plot(p1, pa["rkl"], color=COLORS["rkl"], ls="-", lw=1.1, zorder=3)
    ax.plot(p1, pa["tv"], color=COLORS["tv"], ls="-.", lw=1.1, zorder=3)
    ax.plot(p1, pa["h2"], color=COLORS["h2"], ls=":", lw=1.2, zorder=3)
    ax.plot(p1, pa["rprox"], color=COLORS["rprox"], ls="-", lw=1.65, zorder=5)
    ax.text(
        1.6e-5,
        2.0,
        r"missed ($p_1<10^{-2}$)",
        fontsize=5.7,
        color=fv.NEUTRALS["vink"],
        va="bottom",
        ha="left",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 0.7)
    ax.set_ylim(2e-5, 12.0)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xticklabels([r"$10^{-5}$", "", r"$10^{-3}$", "", r"$10^{-1}$"])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"student $p(v^*)$ ($q(v^*)=0.8$)")
    ax.set_ylabel(r"pull $|\partial \mathcal{L}/\partial z_{v^*}|$")
    ax.set_title("(a) Missed-mode pull")

    # --- Panel (b): Wrong-Tail Outlier & Near-Alignment Chattering ---
    ax = axes[1]
    ax.plot(rkl_x, pb["fkl"], color=COLORS["fkl"], ls="--", lw=1.1, zorder=2)
    ax.plot(rkl_x, pb["h2"], color=COLORS["h2"], ls=":", lw=1.2, zorder=2)
    ax.plot(rkl_x, pb["rkl"], color=COLORS["rkl"], ls="-", lw=1.15, zorder=3)
    ax.plot(rkl_x, pb["tv"], color=COLORS["tv"], ls="-.", lw=1.15, zorder=3)
    ax.plot(rkl_x, pb["rprox"], color=COLORS["rprox"], ls="-", lw=1.65, zorder=5)
    ax.annotate(
        "RKL spikes",
        xy=(6.8, 5.4),
        xytext=(0.04, 6.2),
        fontsize=5.8,
        color=COLORS["rkl"],
        arrowprops=dict(arrowstyle="->", color=COLORS["rkl"], lw=0.65, shrinkA=0, shrinkB=2),
    )
    ax.annotate(
        "sign cliff",
        xy=(9e-4, 1.414),
        xytext=(2.5e-4, 3.1),
        fontsize=5.8,
        color=COLORS["tv"],
        arrowprops=dict(arrowstyle="->", color=COLORS["tv"], lw=0.65, shrinkA=0, shrinkB=2),
    )
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 10.0)
    ax.set_ylim(-0.3, 8.2)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_xticklabels([r"$10^{-4}$", "", r"$10^{-2}$", "", r"$10^{0}$", r"$10^{1}$"])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"wrong-tail $\mathrm{RKL}(p\Vert q)$")
    ax.set_ylabel(r"gradient norm $\Vert\nabla_z \mathcal{L}\Vert_2$")
    ax.set_title("(b) Outlier & near-zero")

    # --- Panel (c): Emergent Outer-Start Anchor Stiffness ---
    ax = axes[2]
    ax.axvspan(1e-4, 1e-2, color=fv.HUES["vteal"], alpha=0.07, lw=0, zorder=0)
    ax.plot(d_c, k_zero, color=fv.NEUTRALS["baseline"], ls=(0, (1.2, 1.6)), lw=1.0, zorder=2)
    ax.plot(d_c, k_unif, color=COLORS["rkl"], ls="--", lw=1.15, zorder=3)
    ax.plot(d_c, k_rprox, color=COLORS["rprox"], ls="-", lw=1.65, zorder=5)
    ax.annotate(
        "aligned lock\n($10\\times$)",
        xy=(4e-4, 9.6),
        xytext=(0.045, 7.7),
        fontsize=5.8,
        color=COLORS["rprox"],
        arrowprops=dict(arrowstyle="->", color=COLORS["rprox"], lw=0.65, shrinkA=0, shrinkB=2),
    )
    ax.text(
        14.5,
        1.55,
        r"uniform $\lambda$",
        fontsize=5.8,
        color=COLORS["rkl"],
        va="bottom",
        ha="right",
    )
    ax.text(
        1.8e-4,
        2.2,
        "aligned\n($d<10^{-2}$)",
        fontsize=5.8,
        color=fv.NEUTRALS["vink"],
        va="bottom",
        ha="left",
    )
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 20.0)
    ax.set_ylim(-0.5, 11.2)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_xticklabels([r"$10^{-4}$", "", r"$10^{-2}$", "", r"$10^{0}$", r"$10^{1}$"])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"outer discrepancy $d=B(a,q)$")
    ax.set_ylabel(r"anchor stiffness $\kappa(d)$")
    ax.set_title("(c) Emergent anchor stiffness")

    for ax in axes:
        fv.apply_frame(ax, "closed")
        fv.apply_grid(ax, "y-only")

    handles = [
        Line2D([], [], color=COLORS["rprox"], lw=1.65, ls="-", label="RProx-Bhatt (Ours)"),
        Line2D([], [], color=COLORS["rkl"], lw=1.1, ls="-", label="Full-RKL"),
        Line2D([], [], color=COLORS["rkl"], lw=1.15, ls="--", label="Prox-RKL / TOP-D"),
        Line2D([], [], color=COLORS["fkl"], lw=1.1, ls="--", label="Full-FKL"),
        Line2D([], [], color=COLORS["tv"], lw=1.15, ls="-.", label="Full-TV (BinaryOPD)"),
        Line2D([], [], color=COLORS["h2"], lw=1.2, ls=":", label=r"Hellinger$^2$ (AdamW)"),
        Line2D([], [], color=fv.NEUTRALS["baseline"], lw=1.0, ls=(0, (1.2, 1.6)), label="Unanchored (c)"),
        Patch(facecolor=fv.HUES["vteal"], alpha=0.14, lw=0, label="Regime band"),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        frameon=False,
        fontsize=5.9,
        columnspacing=0.85,
        handlelength=1.6,
        handletextpad=0.35,
    )
    fig.text(
        0.5,
        0.012,
        r"Exact FP64 analytical curves under first-order logit gradients (no NGD); RProx-Bhatt defaults: $\alpha=0.5, \lambda=1, \varepsilon=0.1$.",
        ha="center",
        va="bottom",
        fontsize=5.6,
        color=fv.HUES["vgray"],
    )
    fig.tight_layout(rect=[0.0, 0.21, 1.0, 0.99], w_pad=0.9)
    return fig


def main() -> int:
    outdir = Path(__file__).resolve().parent
    fig = build_figure()
    fig.canvas.draw()
    errs = 0
    for problem in fv.audit(fig):
        rule, _, msg = problem.partition(" ")
        sev = "ERR" if fv.RENDER_RULES.get(rule, "error") == "error" else "warn"
        errs += sev == "ERR"
        print(f"{sev} {rule}: {msg}")
    for ext in ("png", "pdf", "svg"):
        out = outdir / f"fig1-mechanism-comparison.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    print(f"Saved figures to {outdir}/fig1-mechanism-comparison.{{png,pdf,svg}} (errors={errs})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
