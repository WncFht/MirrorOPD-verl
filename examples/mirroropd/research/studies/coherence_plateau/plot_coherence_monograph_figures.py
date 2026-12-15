#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate all coherence & optimizer monograph figures (fig4–fig14) with unified self-explanatory notation.

Unified Notation Grammar:
  Loss(ε, momentum[, WU/noWU])[ + trajectory/truncation] @ u<steps>
Examples:
  - RKL(ε1e-8, β₁=0.9)           [standard baseline, keep momentum across outers]
  - RKL(ε1e-6, β₁=0.9)           [global ε=1e-6, keep momentum across outers; formerly mislabeled Arm 1B]
  - RKL(ε1e-5, β₁=0.9)           [global ε=1e-5, keep momentum]
  - RKL(ε1e-6, β₁=0.5)           [global ε=1e-6, half momentum]
  - RKL(ε1e-6, β₁=0.0)           [global ε=1e-6, zero momentum; formerly Arm 1A]
  - RKL(ε1e-8, rst-m, noWU)      [per-outer reset m_t, local-step bias correction; formerly P0-A / Arm 1C-A]
  - RKL(ε1e-8, rst-m, WU)        [per-outer reset m_t, global-step implicit warmup; formerly P0-B / Arm 1C-B]
  - RKL + R512-hard / R512-soft / FixedCap / Rational3
  - FKL(ε1e-8, β₁=0.9)           [full-vocab Forward KL]
"""

from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import REPO_ROOT, analyses_root, models_root

FIG_DIR = REPO_ROOT / "examples/mirroropd/docs/paper/figures/coherence-20261209"


def _resolve_analysis(rel: str) -> pathlib.Path:
    parts = pathlib.PurePosixPath(rel).parts
    name = re.sub(r"-20[0-9]{6}$", "", parts[0]).replace("-", "_")
    name = {"p0p5_single_outer_u0_fast": "p0p5_single_outer_u0"}.get(name, name)
    primary = analyses_root().joinpath(name, *parts[1:])
    if primary.exists():
        return primary
    raise FileNotFoundError(f"Missing migrated analysis artifact: {primary}")


def _resolve_model_eval(rel: str) -> pathlib.Path:
    """Resolve canonical paths and historical source receipts without reading runs/."""
    direct = models_root() / rel
    if direct.exists():
        return direct
    requested = pathlib.PurePosixPath(rel)
    matches = []
    for receipt in models_root().glob("*/evals/*/*/meta.json"):
        source = json.loads(receipt.read_text()).get("source_dir", "").removeprefix("runs/")
        suffix = rel.removeprefix(source + "/") if source else rel
        if source and suffix != rel:
            matches.append(receipt.parent / suffix.removeprefix("results/"))
    if len(matches) == 1:
        return matches[0]
    slug = next((part for part in reversed(requested.parts) if re.search(r"-u[0-9]+", part)), None)
    if slug:
        match = re.fullmatch(r"(.+)-u([0-9]+)(?:-(ood3|ood))?", slug)
        if match:
            name, update, ood = match.groups()
            aliases = {
                "arm-1b-b1-0.9-reset-outer": "arm1b",
                "arm-1a-b1-0.0": "arm1a",
                "baseline-eps1e-8": "baseline",
                "r512-excess-soft": "r512-soft",
                "fixedcap-match-r512": "fixedcap",
            }
            tail = requested.parts[requested.parts.index(slug) + 1 :]
            if tail and tail[0] == "results":
                tail = tail[1:]
            return models_root().joinpath(
                aliases.get(name, name), f"evals/u{int(update)}", "ood3" if ood else "math5_n32", *tail
            )
    if "u0-qwen3-1.7b" in requested.parts:
        return models_root() / "u0-qwen3-1.7b/evals/u0/math5_n32" / requested.name
    raise ValueError(f"Cannot resolve model evaluation: {rel}")


sys.path.insert(
    0,
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/antigravity/gemini/config/skills/figure-viz/assets/mpl",
)
try:
    import fvstyle as fv

    C_TEAL = fv.PALETTE["vteal"]
    C_ORANGE = fv.PALETTE["vorange"]
    C_CORAL = fv.PALETTE["vcoral"]
    C_VIOLET = fv.PALETTE["vviolet"]
    C_GREEN = fv.PALETTE["vgreen"]
    C_BLUE = fv.PALETTE["vblue"]
    C_GRAY = fv.PALETTE["vgray"]
    C_INK = fv.NEUTRALS["vink"]
except Exception:
    C_TEAL, C_ORANGE, C_CORAL, C_VIOLET, C_GREEN, C_BLUE, C_GRAY, C_INK = (
        "#1b7f79",
        "#d97724",
        "#c84b31",
        "#6c5ce7",
        "#2e8b57",
        "#2b6cb0",
        "#718096",
        "#1a202c",
    )


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_fig4_fig5() -> None:
    # ================= FIG 4: Global ε × β₁ 2D Ablation at u80 =================
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=180)
    arms = [
        "RKL(ε1e-8,\nβ₁=0.9)",
        "RKL(ε1e-6,\nβ₁=0.9)",
        "RKL(ε1e-5,\nβ₁=0.9)",
        "RKL(ε1e-6,\nβ₁=0.5)",
        "RKL(ε1e-6,\nβ₁=0.0)",
    ]
    x = np.arange(len(arms))

    ax = axes[0]
    m4 = [54.20, 52.85, 54.91, 53.28, 53.40]
    gpqa = [21.97, 18.69, 12.12, 24.87, 28.16]
    d7 = [47.00, 45.60, 45.22, 46.41, 46.61]
    w = 0.26
    b1 = ax.bar(x - w, m4, width=w, color=C_BLUE, label="Math4 Avg (%)")
    b2 = ax.bar(x, gpqa, width=w, color=C_TEAL, label="GPQA-Diamond (%)")
    b3 = ax.bar(x + w, d7, width=w, color=C_ORANGE, label="7D Avg (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.6,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color=C_INK,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.8)
    ax.set_ylim(0, 64)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) 7-Domain Accuracy at u80", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[1]
    u32_fkl = [0.4103, 0.3840, 0.3694, 0.3493, 0.3468]
    adam_d = [np.nan, 0.0007, 0.0026, 0.0008, 0.0027]
    ax.plot(x, u32_fkl, "o-", color=C_CORAL, lw=2.2, ms=6, label="u32 heldout fkl_i (overshoot)")
    ax.set_ylabel("u32 heldout fkl_i (lower = less overshoot)", color=C_CORAL)
    ax.tick_params(axis="y", labelcolor=C_CORAL)
    ax.set_ylim(0.33, 0.43)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.8)
    for xi, yi in zip(x, u32_fkl, strict=False):
        ax.text(xi, yi + 0.003, f"{yi:.4f}", ha="center", fontsize=7.5, color=C_CORAL)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(
        x[1:],
        [v * 1e3 for v in adam_d[1:]],
        width=0.38,
        alpha=0.35,
        color=C_TEAL,
        label="Real current D(M_eps) (x1e-3)",
    )
    ax2.set_ylabel("AdamW(M_eps) bb D (x1e-3)", color=C_TEAL)
    ax2.tick_params(axis="y", labelcolor=C_TEAL)
    ax2.set_ylim(0, 3.6)
    for xi, yi in zip(x[1:], adam_d[1:], strict=False):
        ax2.text(xi, yi * 1e3 + 0.08, f"{yi * 1e3:.2f}", ha="center", fontsize=8, fontweight="bold", color=C_TEAL)
    ax.set_title("(b) Overshoot Reduction & 3.9x Precond Coherence", fontsize=10, fontweight="bold")

    ax = axes[2]
    mid_d = [0.105, 0.095, 0.050, 0.1015, 0.1025]
    late_d = [0.1105, 0.080, 0.0335, 0.085, 0.086]
    ratio = [0.952, 1.194, 1.502, 1.195, 1.199]
    ax.bar(x - 0.17, mid_d, width=0.32, color=C_BLUE, label="Mid (L9-18) ||dW||/||W0|| (%)")
    ax.bar(x + 0.17, late_d, width=0.32, color=C_GRAY, label="Late (L19-27) ||dW||/||W0|| (%)")
    for xi, r_val in enumerate(ratio):
        ax.text(
            xi,
            max(mid_d[xi], late_d[xi]) + 0.006,
            f"{r_val:.2f}x",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=C_VIOLET,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.8)
    ax.set_ylim(0, 0.145)
    ax.set_ylabel("Relative Displacement (%)")
    ax.set_title("(c) Implicit Layerwise LR: mid/late Ratio", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(
        0.5,
        0.01,
        "Global ε × β₁ 2D ablation at u80 (Qwen3-1.7B <- 4B, B=256, reuse=16, lr=1e-6).",
        ha="center",
        fontsize=8,
        color=C_GRAY,
    )
    fig.savefig(FIG_DIR / "fig4_wave12_opt_ablation.png", dpi=180)
    plt.close(fig)

    # ================= FIG 5: 960u Lifecycle =================
    suite = json.loads(_resolve_analysis("grand-coherence-suite-20261209/results.json").read_text())
    acc_csv = REPO_ROOT / "examples/mirroropd/docs/experiments/reuse-budget/checkpoint-accuracy/data/accuracy.csv"
    acc_rows = {r["checkpoint"]: float(r["macro"]) for r in csv.DictReader(acc_csv.open())}

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=180)
    ax = axes[0]
    steps = [0, 16, 32, 80, 160, 320, 640, 960]
    rkl_d = [suite["axis5_u0_rkl_on_init"]["raw"]["backbone_28L"]["D"]] + [
        suite[f"axis5_rkl_u{u:03d}_cur"]["raw"]["backbone_28L"]["D"] for u in steps[1:]
    ]
    fkl_d = [suite["axis5_u0_fkl_on_init"]["raw"]["backbone_28L"]["D"]] + [
        suite[f"axis5_fkl_u{u:03d}_cur"]["raw"]["backbone_28L"]["D"] for u in steps[1:]
    ]
    ax.plot(steps, rkl_d, "o-", color=C_CORAL, lw=2.2, ms=5.5, label="RKL(ε1e-8, β₁=0.9)")
    ax.plot(steps, fkl_d, "s-", color=C_TEAL, lw=2.2, ms=5.5, label="FKL(ε1e-8, β₁=0.9)")
    ax.axhline(1.0 / 257.0, color=C_INK, ls=":", lw=1.3, label="B=256 noise floor (D=0.0039)")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 0.35)
    ax.set_xlabel("Optimizer Updates")
    ax.set_ylabel("Backbone 28L Coherence D_Q (log)")
    ax.set_title("(a) 960u Lifecycle: RKL Hits Floor at u320", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=False, loc="upper right")

    ax = axes[1]
    labels = [
        "Base->30B\nOPD (cur)",
        "JustRL\nu48 (cur)",
        "JustRL\nu480 (cur)",
        "Polaris\nu480 (cur)",
        "Qwen4B RKL\nu320 (cur)",
        "Qwen4B FKL\nu960 (cur)",
    ]
    keys = [
        "axis1_moe30b_base_opd_cur_rkl",
        "axis6_justrl_u48_cur",
        "axis6_justrl_u480_cur",
        "axis6_polaris_u480_cur",
        "axis5_rkl_u320_cur",
        "axis5_fkl_u960_cur",
    ]
    vals = [suite[k]["raw"]["backbone_28L"]["D"] for k in keys]
    cols = [C_GREEN, C_BLUE, C_BLUE, C_ORANGE, C_CORAL, C_TEAL]
    xp = np.arange(len(labels))
    bars = ax.bar(xp, vals, color=cols, width=0.58)
    ax.axhline(1.0 / 257.0, color=C_INK, ls=":", lw=1.3)
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 0.28)
    for b, v in zip(bars, vals, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5, color=C_INK
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Backbone D_Q (log)")
    ax.set_title("(b) Cross-Pair Late-Stage Coherence D_Q", fontsize=10, fontweight="bold")

    ax = axes[2]
    base_acc = acc_rows["base-qwen3-1.7b"]
    teach_acc = acc_rows["teacher-qwen3-4b-instruct-2507"]
    gap = teach_acc - base_acc
    for fam, pref, u0k, col, mk, leg in [
        ("rkl", "qwen4bi-rkl-full-b256-r16", "axis5_u0_rkl_on_init", C_CORAL, "o", "RKL(ε1e-8, β₁=0.9)"),
        ("fkl", "qwen4bi-fkl-full-b256-r16", "axis5_u0_fkl_on_init", C_TEAL, "s", "FKL(ε1e-8, β₁=0.9)"),
    ]:
        xs, ys = [], []
        for i in range(len(steps) - 1):
            u1, u2 = steps[i], steps[i + 1]
            jk = u0k if u1 == 0 else f"axis5_{fam}_u{u1:03d}_cur"
            c1 = "base-qwen3-1.7b" if u1 == 0 else f"{pref}-u{u1:03d}"
            c2 = f"{pref}-u{u2:03d}"
            xs.append(suite[jk]["raw"]["backbone_28L"]["D"])
            ys.append((acc_rows[c2] - acc_rows[c1]) / gap * 100.0)
        ax.scatter(xs, ys, color=col, marker=mk, s=48, label=f"{leg} (r=+0.43)")
    ax.axhline(0, color=C_GRAY, lw=1.0)
    ax.axvline(1.0 / 257.0, color=C_INK, ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("D_Q(t) at Stage Start (log)")
    ax.set_ylabel("Next-Stage Delta GapRecovery (pp)")
    ax.set_title("(c) D_Q is Necessary, Not Sufficient", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig5_lifecycle_960u_and_pairs.png", dpi=180)
    plt.close(fig)


def plot_fig6() -> None:
    data = json.loads(_resolve_analysis("batch-weighting-probe-256q-20261209/results.json").read_text())
    nodes = [
        ("full-rkl-eps1e-6-b1-0.9-u80", "RKL(ε1e-6, β₁=0.9) @u80"),
        ("full-rkl-eps1e-5-b1-0.9-u80", "RKL(ε1e-5, β₁=0.9) @u80"),
        ("full-rkl-eps1e-6-b1-0.0-u80", "RKL(ε1e-6, β₁=0.0) @u80"),
        ("full-rkl-baseline-u320", "RKL(ε1e-8, β₁=0.9) @u320"),
    ]
    schemes = ["globalnorm", "uniform", "R_soft", "R_hard", "fixed_cap_1790"]
    labels = ["globalnorm", "uniform", "R512-soft", "R512-hard", "FixedCap-1790"]
    colors = ["#2B6CB0", "#4A5568", "#2F855A", "#38A169", "#D69E2E"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=190, gridspec_kw={"width_ratios": [2.2, 1.3, 1.2]})
    ax = axes[0]
    x = np.arange(len(nodes))
    w = 0.15
    for j, (sc, lab, col) in enumerate(zip(schemes, labels, colors, strict=False)):
        vals = [data[nk]["schemes"][sc]["bb_D"] * 1000 for nk, _ in nodes]
        cis = [1.96 * data[nk]["schemes"][sc]["jk_se"] * 1000 for nk, _ in nodes]
        ax.bar(
            x + (j - 2) * w,
            vals,
            width=w,
            yerr=cis,
            capsize=2.5,
            color=col,
            alpha=0.9,
            label=lab,
            error_kw={"lw": 1.0},
        )
    ax.set_xticks(x)
    ax.set_xticklabels([nl for _, nl in nodes], fontsize=8.0, rotation=10)
    ax.set_ylabel("Backbone Coherence $D_Q$ ($\\times 10^{-3}$)", fontsize=10)
    ax.set_title("A. N=256 Full-Batch $D_Q$ ± 95% CI (4 RKL Nodes)", fontsize=10.5, fontweight="bold")
    ax.axhline(3.9, color="#C53030", ls=":", lw=1.2, label="Critical B_noise=256 (3.9e-3)")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.9)

    ax = axes[1]
    cmp_schemes = [("uniform", "uniform"), ("R_soft", "R512-soft"), ("R_hard", "R512-hard")]
    cmp_cols = ["#4A5568", "#2F855A", "#38A169"]
    y_pos = np.arange(len(nodes))
    for j, ((sc, slbl), col) in enumerate(zip(cmp_schemes, cmp_cols, strict=False)):
        deltas = [data[nk]["schemes"][sc]["delta_vs_globalnorm"]["delta"] * 1000 for nk, _ in nodes]
        cis = [1.96 * data[nk]["schemes"][sc]["delta_vs_globalnorm"]["se"] * 1000 for nk, _ in nodes]
        sigs = [data[nk]["schemes"][sc]["delta_vs_globalnorm"]["sig_95"] for nk, _ in nodes]
        offs = y_pos + (j - 1) * 0.22
        ax.errorbar(deltas, offs, xerr=cis, fmt="o", color=col, capsize=3, lw=1.5, ms=5.5, label=slbl)
        for d_v, c_v, y_v, sg in zip(deltas, cis, offs, sigs, strict=False):
            if sg:
                ax.text(
                    d_v + (c_v + 0.25 if d_v >= 0 else -c_v - 0.55),
                    y_v,
                    "*",
                    color=col,
                    fontsize=11,
                    fontweight="bold",
                    va="center",
                )
    ax.axvline(0.0, color="#1A202C", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([nl for _, nl in nodes], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Paired $\\Delta D_Q$ vs globalnorm ($\\times 10^{-3}$)", fontsize=9.5)
    ax.set_title("B. Paired 95% CI vs Train Default (* p<0.05)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    for nk, _ in nodes:
        for sc, mk, col in [
            ("globalnorm", "s", "#2B6CB0"),
            ("R_soft", "^", "#2F855A"),
            ("inv_delta_tok", "X", "#C53030"),
        ]:
            s = data[nk]["schemes"][sc]
            ax.scatter(
                s["bb_D"] * 1000,
                s["bb_signal_norm2"],
                marker=mk,
                s=75,
                color=col,
                alpha=0.85,
                edgecolors="white",
                lw=0.6,
            )
    ax.scatter([], [], marker="s", s=65, color="#2B6CB0", label="globalnorm (real)")
    ax.scatter([], [], marker="^", s=65, color="#2F855A", label="R512-soft (real)")
    ax.scatter([], [], marker="X", s=75, color="#C53030", label="inv_delta_tok (FAKE: sig2=0)")
    ax.annotate(
        "Fake-coherence trap:\nhigh D, ZERO signal!",
        xy=(38, 0.05),
        xytext=(18, 2.2),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.2),
        fontsize=8.5,
        color="#C53030",
        fontweight="bold",
    )
    ax.set_xlabel("Backbone $D_Q$ ($\\times 10^{-3}$)", fontsize=9.5)
    ax.set_ylabel("Shared Signal Energy $\\|\\hat\\mu\\|^2$ (sig2)", fontsize=9.5)
    ax.set_title("C. Anti-Gaming Check (All 4 Nodes)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_batch_weighting_microscopy.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_fig8_fig9() -> None:
    # ================= FIG 7: 3-Axis Plateau Dynamics =================
    dyn = json.loads(_resolve_analysis("plateau-dynamics-20261209/results.json").read_text())["qwen_timeseries_frozen"]
    ana = json.loads(_resolve_analysis("plateau-token-anatomy-3axis-20261209/results.json").read_text())

    steps = [0, 16, 32, 80, 160, 320, 640, 960]
    rkl_keys = ["u0", "rkl-u016", "rkl-u032", "rkl-u080", "rkl-u160", "rkl-u320", "rkl-u640", "rkl-u960"]
    fkl_keys = ["u0", "fkl-u016", "fkl-u032", "fkl-u080", "fkl-u160", "fkl-u320", "fkl-u640", "fkl-u960"]

    def get_c(k: str) -> dict:
        return dyn["u0"] if k == "u0" else dyn["checkpoints"][k]

    rkl_g0 = [get_c(k)["axis_G"]["G0_aligned"]["tok_pct"] for k in rkl_keys]
    fkl_g0 = [get_c(k)["axis_G"]["G0_aligned"]["tok_pct"] for k in fkl_keys]
    rkl_g2 = [get_c(k)["axis_G"]["G2_sharp_soft_cal"]["rkl_pct"] for k in rkl_keys]
    fkl_g2 = [get_c(k)["axis_G"]["G2_sharp_soft_cal"]["rkl_pct"] for k in fkl_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)
    ax1.plot(steps, rkl_g0, "-o", color="#1f77b4", lw=2.2, ms=5.5, label="RKL(ε1e-8, β₁=0.9): G0 Aligned (%)")
    ax1.plot(steps, fkl_g0, "-s", color="#d62728", lw=2.2, ms=5.5, label="FKL(ε1e-8, β₁=0.9): G0 Aligned (%)")
    ax1.plot(steps, rkl_g2, "--o", color="#1f77b4", lw=1.6, ms=4.5, alpha=0.75, label="RKL: G2 Softening RKL%")
    ax1.plot(steps, fkl_g2, "--s", color="#d62728", lw=1.6, ms=4.5, alpha=0.75, label="FKL: G2 Softening RKL%")
    ax1.axvline(32, color="#888888", ls=":", lw=1.2)
    ax1.annotate(
        "u032 FKL Entropy Shock\nG0: 66.7% -> 52.9%\nG2 RKL%: 16.3% -> 36.6%",
        xy=(32, 52.9),
        xytext=(150, 44),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        fontsize=8.5,
        color="#b01e1e",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#d62728", lw=0.8),
    )
    ax1.set_title("A. u0 -> u960 Dynamics (Fixed 64q Panel, 95,874 toks)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Optimizer Updates")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(5, 82)
    ax1.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

    qcur = ana["qwen_current_panel"]
    bars = [
        ("u0", qcur["u0"]),
        ("RKL(1e-8,\n0.9) u960", qcur["checkpoints"]["full-rkl-u960"]),
        ("FKL(1e-8,\n0.9) u960", qcur["checkpoints"]["full-fkl-u960"]),
        ("EOPD\nu320", qcur["checkpoints"]["eopd-u320"]),
        ("RProx-Bhatt\nu320", qcur["checkpoints"]["bhatt-u320"]),
        ("RKL(1e-6,\nβ₁=0) u160", qcur["checkpoints"]["arm1a-b1-0-u160"]),
        ("Polaris\nu480", ana["r1_polaris_u480"]["checkpoints"]["polaris-u480"]),
    ]
    labels = [b[0] for b in bars]
    g1 = np.array([b[1]["axis_G"]["G1_sharp_miss"]["rkl_pct"] for b in bars])
    g2 = np.array([b[1]["axis_G"]["G2_sharp_soft_cal"]["rkl_pct"] for b in bars])
    g3 = np.array([b[1]["axis_G"]["G3_multimodal_fork"]["rkl_pct"] for b in bars])
    g4 = np.array([b[1]["axis_G"]["G4_halluc_support"]["rkl_pct"] for b in bars])
    x = np.arange(len(labels))
    w = 0.62
    ax2.bar(x, g1, w, label="G1 Sharp Miss (~1.8% tok)", color="#d62728")
    ax2.bar(x, g2, w, bottom=g1, label="G2 Sharp-Soft Cal", color="#ff7f0e")
    ax2.bar(x, g3, w, bottom=g1 + g2, label="G3 Multimodal Fork (~18% tok)", color="#2ca02c")
    ax2.bar(x, g4, w, bottom=g1 + g2 + g3, label="G4 Halluc Support", color="#9467bd")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel("Share of Total Residual RKL (%)")
    ax2.set_title("B. Orthogonal Axis-G Residual RKL Breakdown", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.legend(fontsize=8.0, loc="upper right", ncol=2, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_plateau_3axis_dynamics.png")
    plt.close(fig)

    # ================= FIG 8: Token Signal Origin =================
    tok = json.loads(_resolve_analysis("token-coherence-probe-20261209/results.json").read_text())
    nodes = ["u0-initial", "b1-0.9-eps1e-6-u80", "arm1a-b1-0.0-u160", "full-rkl-baseline-u320"]
    nlabels = [
        "u0\nQwen3-1.7B",
        "RKL(ε1e-6,\nβ₁=0.9) u80",
        "RKL(ε1e-6,\nβ₁=0.0) u160",
        "RKL(ε1e-8,\nβ₁=0.9) u320",
    ]
    yt = np.array([100 * tok[n]["logit_origin"]["y_t"]["signal_proj_share"] for n in nodes])
    t16 = np.array([100 * tok[n]["logit_origin"]["top16_other"]["signal_proj_share"] for n in nodes])
    tail = np.array([100 * tok[n]["logit_origin"]["tail_150k"]["signal_proj_share"] for n in nodes])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), dpi=200)
    x = np.arange(len(nodes))
    ax1.bar(x, yt, 0.56, label="y_t (1 sampled token)", color="#1f77b4")
    ax1.bar(x, t16, 0.56, bottom=yt, label="Top-16 \\ {y_t} (15 competitors)", color="#ff7f0e")
    ax1.bar(x, tail, 0.56, bottom=yt + t16, label="Tail-150k (151,919 tokens)", color="#7f7f7f")
    for i in range(len(nodes)):
        ax1.text(i, yt[i] / 2, f"{yt[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax1.text(
            i,
            yt[i] + t16[i] / 2,
            f"{t16[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
        ax1.text(
            i, 101.5, f"Tail={tail[i]:.1f}%", ha="center", va="bottom", color="#333333", fontsize=8.5, fontweight="bold"
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(nlabels, fontsize=8.5)
    ax1.set_ylabel("Exact Backbone Signal Projection Share (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. Where Backbone OPD Signal Comes From (N=128)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="lower right", framealpha=0.92)

    dq_vals = [tok[n]["logit_origin"]["full"]["D_Q"] for n in nodes]
    dintra_vals = [tok[n]["intra_sequence"]["D_intra"]["mean"] for n in nodes]
    cos_b0_b4 = [tok[n]["bucket_cos_matrix"]["b0_0_512"]["b4_4k_8k"] for n in nodes]
    w = 0.26
    ax2.bar(x - w, dq_vals, w, label="Cross-Question D_Q", color="#1f77b4")
    ax2.bar(x, dintra_vals, w, label="Intra-Seq Block D_intra (256-tok)", color="#2ca02c")
    ax2.bar(x + w, cos_b0_b4, w, label="Cross-Depth cos(b0, b4)", color="#d62728")
    ax2.axhline(0, color="#333333", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nlabels, fontsize=8.5)
    ax2.set_ylabel("Coherence / Cosine")
    ax2.set_title("B. Cross-Question Collapse vs Intra-Seq Persistence", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right", framealpha=0.92)
    ax2.annotate(
        "u320: D_intra (+0.047)\nis 67x > D_Q (+0.0007)",
        xy=(3, 0.0472),
        xytext=(1.70, 0.14),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        fontsize=8.5,
        color="#1a6e1a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3fff3", ec="#2ca02c", lw=0.8),
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_token_signal_origin_and_depth.png")
    plt.close(fig)

    # ================= FIG 9: u160 Length-Cap Pareto + u80 ε × β₁ Control =================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=200)
    pts = [
        ("RKL(ε1e-8, β₁=0.9) u160", 0.88, 63.22, "#7f7f7f", "o"),
        ("RKL(ε1e-6, β₁=0.0) u160", 1.86, 64.22, "#1f77b4", "^"),
        ("RKL(ε1e-6, β₁=0.9) u160", 0.47, 64.74, "#d62728", "*"),
        ("RKL + FixedCap u160", 19.40, 63.82, "#8c564b", "s"),
        ("RKL + R512-soft u160", 16.24, 64.30, "#ff7f0e", "s"),
        ("RKL + R512-hard u160", 11.93, 66.00, "#2ca02c", "D"),
        ("RKL + Power0.25 u480", 8.36, 65.59, "#9467bd", "P"),
        ("RKL + Rational3 u480", 9.03, 68.09, "#e377c2", "D"),
    ]
    for name, cap, m3, col, mk in pts:
        sz = 160 if mk == "*" else 85
        ax1.scatter(cap, m3, c=col, marker=mk, s=sz, zorder=4, edgecolors="black", linewidths=0.7)
        dx, dy = (0.5, 0.18)
        if "FixedCap" in name:
            dx, dy = (-5.5, -0.45)
        elif "R512-soft" in name:
            dx, dy = (-4.8, 0.25)
        elif "ε1e-8" in name:
            dx, dy = (0.5, -0.35)
        elif "β₁=0.0" in name:
            dx, dy = (0.5, -0.25)
        ax1.annotate(
            name, (cap, m3), xytext=(cap + dx, m3 + dy), fontsize=8.0, fontweight="bold" if mk == "*" else "normal"
        )
    ax1.set_xlabel("Math3 Cap-Hit Rate (%)  [Lower = Better Stopping]")
    ax1.set_ylabel("Math3 Accuracy (%)")
    ax1.set_title("A. Math3 Accuracy vs Length-Cap Inflation", fontsize=11, fontweight="bold")
    ax1.set_xlim(-1, 22)
    ax1.set_ylim(62.5, 69.0)

    u80_names = [
        "RKL(ε1e-8,\nβ₁=0.9)",
        "RKL(ε1e-6,\nβ₁=0.9)",
        "RKL(ε1e-5,\nβ₁=0.9)",
        "RKL(ε1e-6,\nβ₁=0.5)",
        "RKL(ε1e-6,\nβ₁=0.0)",
    ]
    u80_7d = [47.00, 45.60, 45.22, 46.41, 46.61]
    u80_ood = [37.40, 35.93, 32.30, 37.24, 37.56]
    u80_gpqa = [21.97, 18.69, 12.12, 24.87, 28.16]
    x = np.arange(len(u80_names))
    w = 0.26
    ax2.bar(x - w, u80_7d, w, label="7D Macro Avg (%)", color="#1f77b4")
    ax2.bar(x, u80_ood, w, label="OOD3 Avg (%)", color="#2ca02c")
    ax2.bar(x + w, u80_gpqa, w, label="GPQA-Diamond (%)", color="#ff7f0e")
    for i in range(len(u80_names)):
        ax2.text(i - w, u80_7d[i] + 0.5, f"{u80_7d[i]:.1f}", ha="center", fontsize=7.5)
        ax2.text(i + w, u80_gpqa[i] + 0.5, f"{u80_gpqa[i]:.1f}", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(u80_names, fontsize=8.0)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 56)
    ax2.set_title("B. u80 Global ε × β₁ Control (7D / OOD3 / GPQA-D)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right", framealpha=0.92)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig9_momentum_u160_pareto.png")
    plt.close(fig)


def plot_fig10_fig11_fig12() -> None:
    # ================= FIG 10: Math3 Dynamics & Repetition Collapse =================
    steps = [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256, 288, 320]

    def load_curve(prefix: str) -> tuple[list[int], list[float], list[float]]:
        xs, m3s, reps = [0], [44.09], [0.0]
        for s in steps:
            p = _resolve_model_eval(
                f"qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/{prefix}-u{s:03d}/results/metrics.json"
            )
            if p.exists():
                d = json.loads(p.read_text())
                if all(f"eval/accuracy/{ds}/avg_at_n" in d for ds in ["MATH-500", "AMC23", "AIME24"]):
                    xs.append(s)
                    m3s.append(
                        float(
                            np.mean([d[f"eval/accuracy/{ds}/avg_at_n"] * 100 for ds in ["MATH-500", "AMC23", "AIME24"]])
                        )
                    )
                    reps.append(
                        float(
                            np.mean(
                                [
                                    d.get(f"eval/accuracy/{ds}/finish_reason/repetition_fraction", 0) * 100
                                    for ds in ["MATH-500", "AMC23", "AIME24"]
                                ]
                            )
                        )
                    )
        return xs, m3s, reps

    rkl_x, rkl_m3, rkl_rep = load_curve("qwen4bi-rkl-full-b256-r16")
    fkl_x, fkl_m3, fkl_rep = load_curve("qwen4bi-fkl-full-b256-r16")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=180)
    ax = axes[0]
    ax.plot(rkl_x, rkl_m3, "-o", color="#4C72B0", lw=2.0, ms=4, label="RKL(ε1e-8, β₁=0.9)")
    ax.plot(fkl_x, fkl_m3, "--s", color="#DD8452", lw=1.8, ms=4, alpha=0.85, label="FKL(ε1e-8, β₁=0.9)")
    ax.scatter([160], [64.74], color="#2CA02C", s=95, zorder=6, marker="*", label="RKL(ε1e-6, β₁=0.9) u160: 64.74%")
    ax.scatter([160], [64.22], color="#17BECF", s=55, zorder=5, marker="D", label="RKL(ε1e-6, β₁=0.0) u160: 64.22%")
    ax.scatter([160], [66.00], color="#9467BD", s=70, zorder=5, marker="^", label="RKL + R512-hard u160: 66.00%")
    ax.scatter([320], [66.63], color="#D62728", s=65, zorder=5, marker="P", label="EOPD u320 (Rep=12.2%): 66.63%")
    ax.scatter([320], [65.22], color="#8C564B", s=60, zorder=5, marker="X", label="RProx-FKL u320: 65.22%")
    ax.set_title("A. Math3 Accuracy Trajectory (u0 -> u320)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Parameter Updates (reuse=16)")
    ax.set_ylabel("Math3 Avg@k (%)")
    ax.set_ylim(58, 68.2)
    ax.set_xlim(10, 335)
    ax.legend(fontsize=7.2, loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[1]
    ax.plot(rkl_x, rkl_rep, "-o", color="#4C72B0", lw=2.0, ms=4, label="RKL(ε1e-8, β₁=0.9)")
    ax.plot(fkl_x, fkl_rep, "--s", color="#DD8452", lw=1.8, ms=4, label="FKL(ε1e-8, β₁=0.9)")
    ax.scatter([160], [0.91], color="#2CA02C", s=110, zorder=6, marker="*", label="RKL(ε1e-6, β₁=0.9) u160: 0.91%")
    ax.scatter([160], [1.59], color="#17BECF", s=55, zorder=5, marker="D", label="RKL(ε1e-6, β₁=0.0) u160: 1.59%")
    ax.scatter([160], [0.26], color="#9467BD", s=70, zorder=5, marker="^", label="RKL + R512-hard u160: 0.26%")
    ax.scatter([320], [12.18], color="#D62728", s=65, zorder=5, marker="P", label="EOPD u320: 12.18%")
    ax.scatter([320], [13.21], color="#8C564B", s=60, zorder=5, marker="X", label="RProx-FKL u320: 13.21%")
    ax.scatter([320], [3.57], color="#7F7F7F", s=60, zorder=5, marker="v", label="Dec-RProx-Bhatt u320: 3.57%")
    ax.set_title("B. Math3 Repetition Collapse (Rep%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Parameter Updates (reuse=16)")
    ax.set_ylabel("Repetition Finish Fraction (%)")
    ax.set_xlim(10, 335)
    ax.set_ylim(-0.5, 17.5)
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[2]
    labels = [
        "GPQA-D\n(Q=198)",
        "OOD3 Avg\n(3 sets)",
        "AIME24\n(Q=30)",
        "AMC23\n(Q=40)",
        "IFEval\n(Q=541)",
        "LCBv5\n(Q=279)",
        "AIME25\n(Q=30)",
    ]
    orig_m = [7.83, 2.23, 2.71, 0.94, -0.18, -0.97, -3.54]
    orig_lo = [4.04, 0.63, -1.67, -2.97, -2.77, -2.54, -7.29]
    orig_hi = [11.74, 3.85, 7.71, 5.00, 2.40, 0.61, -0.21]
    fast_m = [5.81, 1.79, 3.54, -1.72, 0.18, -0.65, -2.50]
    fast_lo = [2.53, 0.27, -1.25, -6.09, -2.59, -2.04, -7.08]
    fast_hi = [9.22, 3.31, 8.96, 2.81, 2.96, 0.72, 1.46]
    y = np.arange(len(labels))
    ax.axvline(0, color="#222222", lw=1.1, ls="--")
    ax.errorbar(
        orig_m,
        y + 0.14,
        xerr=[np.array(orig_m) - np.array(orig_lo), np.array(orig_hi) - np.array(orig_m)],
        fmt="o",
        color="#2CA02C",
        ecolor="#2CA02C",
        elinewidth=1.8,
        capsize=3.5,
        ms=5.5,
        label="1-GPU orig seed",
    )
    ax.errorbar(
        fast_m,
        y - 0.14,
        xerr=[np.array(fast_m) - np.array(fast_lo), np.array(fast_hi) - np.array(fast_m)],
        fmt="s",
        color="#1F77B4",
        ecolor="#1F77B4",
        elinewidth=1.5,
        capsize=3.0,
        ms=4.8,
        alpha=0.85,
        label="4-GPU bf16_fast parity",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("RKL(ε1e-6, β₁=0.9) - RKL(ε1e-8, β₁=0.9) @u160 (pp, 95% CI)")
    ax.set_title("C. Eval Infra Parity & Unseen-Vocab Damping Gain", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig10_dynamics_and_significance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ================= FIG 11: 7D Breakdown & Heatmap =================
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.15, 1.25]})
    ax = axes[0]
    metrics = ["Math3", "Math4", "OOD3", "GPQA-D", "7D Avg"]
    models_a = [
        ("RKL(ε1e-8, β₁=0.9) u80", [63.80, 54.20, 37.40, 21.97, 47.00], "#9BB7D4"),
        ("RKL(ε1e-8, β₁=0.9) u160", [63.22, 53.93, 36.52, 19.07, 46.47], "#4C72B0"),
        ("RKL + R512-hard u160", [66.00, 55.91, 34.08, 13.13, 46.55], "#9467BD"),
        ("RKL(ε1e-6, β₁=0.0) u160", [64.22, 53.79, 37.04, 23.11, 46.61], "#17BECF"),
        ("RKL(ε1e-6, β₁=0.9) u160", [64.74, 54.18, 38.75, 26.89, 47.57], "#2CA02C"),
    ]
    x = np.arange(len(metrics))
    w = 0.155
    for idx, (label, vals, color) in enumerate(models_a):
        bars = ax.bar(x + (idx - 2) * w, vals, width=w, label=label, color=color, edgecolor="white", linewidth=0.5)
        if "R512-hard" in label or "ε1e-6, β₁=0.9" in label:
            for b, v in zip(bars, vals, strict=False):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=color,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 74)
    ax.set_title("A. u160 7-Domain Breakdown (R512 OOD Drop vs ε Damping)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper right", frameon=True, framealpha=0.92)

    ax = axes[1]
    pts = [
        ("RKL(1e-8,0.9) u80", 4886, 47.00, 37.40, 0.05, -450, 0.14),
        ("RKL(1e-6,0.9) u80", 4814, 45.60, 35.93, 0.22, -450, -0.22),
        ("RKL(1e-5,0.9) u80", 5756, 45.22, 32.30, 0.59, 120, -0.08),
        ("RKL(1e-6,0.0) u80", 5220, 46.61, 37.56, 0.29, 120, 0.08),
        ("RKL(1e-8,0.9) u160", 5098, 46.47, 36.52, 5.27, 140, -0.22),
        ("RKL(1e-6,0.0) u160", 4952, 46.61, 37.04, 1.59, -560, -0.20),
        ("RKL(1e-6,0.9) u160", 4880, 47.57, 38.75, 0.91, -560, 0.14),
        ("RKL+R512-hard u160", 7847, 46.55, 34.08, 0.26, -900, 0.15),
        ("EOPD u320", 5410, 48.06, 37.37, 12.18, 200, -0.15),
        ("Prox-EOPD u320", 5421, 48.29, 37.46, 14.74, 200, 0.10),
        ("RProx-FKL u320", 5488, 48.10, 37.92, 13.21, 200, 0.00),
        ("Dec-Bhatt u320", 5161, 48.05, 38.02, 3.57, -750, 0.10),
    ]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    cs = [p[3] for p in pts]
    ss = [45 + 16 * p[4] for p in pts]
    sc = ax.scatter(
        xs, ys, c=cs, s=ss, cmap="viridis", vmin=32.0, vmax=39.0, edgecolors="#222222", linewidth=0.9, zorder=5
    )
    for name, xv, yv, _, rv, dx, dy in pts:
        fw = "bold" if "1e-6,0.9) u160" in name or "R512" in name else "normal"
        ax.annotate(
            f"{name}\n(R={rv:.1f}%)",
            (xv, yv),
            xytext=(xv + dx, yv + dy),
            fontsize=6.5,
            fontweight=fw,
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6) if abs(dx) > 300 else None,
        )
    cbar = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label("OOD3 Avg (%)", fontsize=8)
    ax.set_xlabel("Math3 Mean Response Length (tokens)")
    ax.set_ylabel("7-Domain Average Accuracy (%)")
    ax.set_xlim(4200, 8450)
    ax.set_ylim(44.8, 48.75)
    ax.set_title("B. 7D Avg vs Length (Color=OOD3, Size=Rep%)", fontsize=10.5, fontweight="bold")

    ax = axes[2]
    cols = ["M500", "AMC", "A24", "A25", "LCB", "GPQA", "IF", "7D"]
    base_row = np.array([85.40, 72.19, 32.08, 26.04, 22.11, 19.07, 68.39, 46.47])
    rows_c = [
        ("RKL(ε1e-8, β₁=0.9) u80", [86.35, 71.72, 33.33, 25.42, 19.25, 21.97, 70.98, 47.00]),
        ("RKL(ε1e-6, β₁=0.0) u80", [86.40, 69.69, 34.79, 22.71, 16.88, 28.16, 67.65, 46.61]),
        ("RKL(ε1e-6, β₁=0.0) u160", [86.15, 72.34, 34.17, 22.50, 19.43, 23.11, 68.58, 46.61]),
        ("RKL(ε1e-6, β₁=0.9) u160", [86.30, 73.12, 34.79, 22.50, 21.15, 26.89, 68.21, 47.57]),
        ("RKL + R512-hard u160", [86.85, 74.69, 36.46, 25.62, 19.43, 13.13, 69.69, 46.55]),
        ("EOPD u320", [87.35, 77.34, 35.21, 24.38, 25.66, 20.83, 65.62, 48.06]),
        ("Prox-EOPD u320", [86.55, 77.19, 36.04, 25.83, 23.87, 22.35, 66.17, 48.29]),
        ("RProx-FKL u320", [86.40, 74.69, 34.58, 27.29, 23.26, 24.87, 65.62, 48.10]),
        ("Dec-RProx-Bhatt u320", [86.80, 75.94, 33.54, 26.04, 23.26, 24.24, 66.54, 48.05]),
    ]
    mat = np.array([np.array(r[1]) - base_row for r in rows_c])
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-7.5, vmax=7.5, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(rows_c)))
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if abs(v) > 5.0 else "#111111"
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold" if j == 7 or abs(v) >= 4.0 else "normal",
                color=txt_col,
            )
    ax.set_title("C. Per-Benchmark Gain vs RKL(ε1e-8, β₁=0.9) u160 (pp)", fontsize=10.2, fontweight="bold")
    cbar2 = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar2.set_label("Delta vs RKL(ε1e-8, β₁=0.9) u160 (pp)", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig11_acc_ood_pareto_and_breakdown.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ================= FIG 12: Single-Outer Reuse Dynamics at u0 =================
    root12 = _resolve_analysis("p0p5-single-outer-u0-fast-20261210")
    specs = [
        ("unweighted_reset_m", "RKL(ε1e-8, rst-m) Unweighted", "#4C566A", "-", "o"),
        ("gspo_tim_on", "RKL + GSPO (TIM on)", "#88C0D0", "--", "s"),
        ("power25_tim_on", "RKL + Power0.25 (TIM on)", "#EBCB8B", "-", "^"),
        ("rational3_tim_on", "RKL + Rational3 (TIM on)", "#BF616A", "-", "D"),
        ("rational3_tim_off", "RKL + Rational3 (TIM off)", "#B48EAD", ":", "v"),
    ]
    data12 = {k: json.loads((root12 / f"{k}.json").read_text())["snapshots"] for k, *_ in specs}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)

    ax = axes[0]
    for k, label, color, ls, mk in specs:
        ax.plot(
            [s["inner"] for s in data12[k]],
            [s["heldout_teach_rkl"] for s in data12[k]],
            label=label,
            color=color,
            linestyle=ls,
            marker=mk,
            linewidth=2.1,
            markersize=5.5,
        )
    ax.set_title("A. Heldout Teacher-Support RKL (Lower = Better)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Inner Reuse Step (within Outer 1, u0 -> u16)", fontsize=10)
    ax.set_ylabel("Heldout Teacher RKL", fontsize=10)
    ax.set_xticks([0, 1, 2, 4, 8, 12, 16])
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")
    ax.annotate(
        "Rational3: 0.3528\n(-0.0107 vs Unweighted!)",
        xy=(16, 0.3528),
        xytext=(9.0, 0.354),
        arrowprops=dict(arrowstyle="->", color="#BF616A", lw=1.2),
        fontsize=8.5,
        color="#BF616A",
        fontweight="bold",
    )

    ax = axes[1]
    for k, label, color, ls, mk in specs:
        xs = [s["inner"] for s in data12[k] if s["mom_cos_out"] is not None]
        ys = [s["mom_cos_out"] for s in data12[k] if s["mom_cos_out"] is not None]
        ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.5)
    ax.axhline(0.0, color="#2E3440", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_title("B. Adam Moment Alignment cos(m_t, g_heldout)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Inner Reuse Step (within Outer 1, u0 -> u16)", fontsize=10)
    ax.set_ylabel("cos(m_t, g_out)", fontsize=10)
    ax.set_xticks([1, 2, 4, 8, 12, 16])
    ax.annotate(
        "Unweighted & GSPO flip\nNEGATIVE (-0.094) at reuse 16!",
        xy=(16, -0.0938),
        xytext=(7.2, 0.02),
        arrowprops=dict(arrowstyle="->", color="#4C566A", lw=1.2),
        fontsize=8.5,
        color="#2E3440",
        fontweight="bold",
    )

    ax = axes[2]
    for k, label, color, ls, mk in specs:
        ax.plot(
            [s["inner"] for s in data12[k]],
            [s["tok_ess_frac"] for s in data12[k]],
            label=label,
            color=color,
            linestyle=ls,
            marker=mk,
            linewidth=2.1,
            markersize=5.5,
        )
    ax.set_title("C. Effective Token Sample Size (tok_ESS_frac)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Inner Reuse Step (within Outer 1, u0 -> u16)", fontsize=10)
    ax.set_ylabel("tok_ESS / N_tokens", fontsize=10)
    ax.set_xticks([0, 1, 2, 4, 8, 12, 16])
    ax.set_ylim(-0.02, 1.08)
    ax.annotate(
        "TIM-off loses 8.4% ESS\n& 11.1% D_in at inner=0!",
        xy=(0, 0.916),
        xytext=(2.5, 0.72),
        arrowprops=dict(arrowstyle="->", color="#B48EAD", lw=1.2),
        fontsize=8.5,
        color="#7B4B94",
        fontweight="bold",
    )
    ax.annotate(
        "wDepth: 1251 -> 116 tok",
        xy=(16, 0.056),
        xytext=(8.5, 0.22),
        arrowprops=dict(arrowstyle="->", color="#BF616A", lw=1.2),
        fontsize=8.5,
        color="#BF616A",
        fontweight="bold",
    )
    fig.suptitle(
        "Single-Outer Reuse Dynamics at u0 (Qwen3-1.7B, B=256, reuse=16, RKL ε1e-8)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig12_p0p5_u0_single_outer_coherence.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig13_fig14() -> None:
    """Plot Math5 (n=32) + OOD3 CI & Displacement figures; auto-includes finished rst-m checkpoints!"""
    rng = np.random.default_rng(42)

    def eval_file(slug, filename="scores.jsonl"):
        return _resolve_model_eval(f"eval-math5-n32-20261210/{slug}/results/{filename}")

    m5_ds = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
    ood_ds = ["LCBv5", "GPQA-Diamond", "IFEval"]

    def load_q(sp: pathlib.Path, datasets: list[str]) -> dict[str, dict[str, list[float]]]:
        by_ds_q: dict[str, dict[str, list[float]]] = {ds: {} for ds in datasets}
        with sp.open() as fh:
            for line in fh:
                r = json.loads(line)
                ds = r.get("dataset")
                if ds in by_ds_q:
                    by_ds_q[ds].setdefault(r["source_id"], []).append(float(r.get("score", r.get("correct", 0.0))))
        return by_ds_q

    def rci(by_ds_q: dict[str, dict[str, list[float]]], datasets: list[str]) -> dict[str, tuple[float, float]]:
        out, var_sum = {}, 0.0
        for ds in datasets:
            qs = list(by_ds_q[ds].values())
            q_cnt = len(qs)
            means = np.array([np.mean(v) for v in qs])
            q_vars = np.array([np.var(v, ddof=1) / len(v) if len(v) > 1 else 0.0 for v in qs])
            se = float(np.sqrt(np.sum(q_vars)) / q_cnt * 100.0)
            out[ds] = (float(means.mean() * 100.0), 1.96 * se)
            var_sum += se**2
        out["AVG"] = (float(np.mean([out[ds][0] for ds in datasets])), float(1.96 * np.sqrt(var_sum) / len(datasets)))
        return out

    def p_diff(
        qa: dict[str, dict[str, list[float]]],
        qb: dict[str, dict[str, list[float]]],
        datasets: list[str],
    ) -> dict[str, tuple[float, float, float]]:
        out, boot_diffs = {}, []
        for ds in datasets:
            common = sorted(set(qa[ds]) & set(qb[ds]))
            diff = np.array([(np.mean(qa[ds][q]) - np.mean(qb[ds][q])) * 100.0 for q in common])
            idx = rng.integers(0, len(diff), size=(10000, len(diff)))
            b = diff[idx].mean(axis=1)
            out[ds] = (
                float(diff.mean()),
                float(0.5 * (np.percentile(b, 97.5) - np.percentile(b, 2.5))),
                float(np.mean(b > 0)),
            )
            boot_diffs.append(b)
        avg_b = np.mean(boot_diffs, axis=0)
        out["AVG"] = (
            float(avg_b.mean()),
            float(0.5 * (np.percentile(avg_b, 97.5) - np.percentile(avg_b, 2.5))),
            float(np.mean(avg_b > 0)),
        )
        return out

    candidates_m5 = [
        ("u0 Qwen3-1.7B", "u0-qwen3-1.7b", "#9AA5B1", 0.0),
        ("RKL(ε1e-6, β₁=0.9) u80", "arm1b-u80", "#D08770", 0.8630),
        ("RKL(ε1e-8, rst-m, WU) u80", "p0b-warmup-u80", "#E07A5F", 0.8791),
        ("RKL(ε1e-8, β₁=0.9) u80", "baseline-u80", "#88C0D0", 1.3243),
        ("RKL(ε1e-8, rst-m, noWU) u80", "p0a-local-bc-u80", "#3D85C6", 1.4273),
        ("EOPD(ε1e-8, β₁=0.9) u80", "eopd-u80", "#A3BE8C", 1.4150),
        ("FKL(ε1e-8, β₁=0.9) u80", "full-fkl-u80", "#5E81AC", 1.3245),
        ("RKL + R512-hard u80", "r512-globalnorm-u80", "#B48EAD", 1.2004),
        ("RKL(ε1e-6, β₁=0.0) u160", "arm1a-u160", "#EBCB8B", 1.4475),
        ("RKL(ε1e-6, β₁=0.9) u160", "arm1b-u160", "#BF616A", 1.4141),
        ("RKL(ε1e-8, rst-m, WU) u160", "p0b-warmup-u160", "#D95F02", 1.3876),
        ("RKL(ε1e-8, rst-m, WU) u240", "p0b-warmup-u240", "#1B9E77", 1.7162),
        ("RKL(ε1e-8, rst-m, noWU) u160", "p0a-local-bc-u160", "#2B8CBE", 2.1689),
        ("RKL(ε1e-8, β₁=0.9) u160", "baseline-u160", "#4C566A", 2.0426),
        ("RKL + R512-soft u160", "r512-soft-u160", "#C89F9C", 1.3787),
        ("RKL + FixedCap u160", "fixedcap-u160", "#8FBCBB", 1.7811),
        ("FKL(ε1e-8, β₁=0.9) u160", "full-fkl-u160", "#2E5B88", 2.1035),
        ("RKL + R512-hard u160", "r512-globalnorm-u160", "#7B4B94", 1.7832),
    ]
    models_m5 = [
        item for item in candidates_m5 if eval_file(item[1]).exists() and eval_file(item[1], "metrics.json").exists()
    ]

    q_m5 = {lbl: load_q(eval_file(slug), m5_ds) for lbl, slug, _, _ in models_m5}
    rc_m5 = {lbl: rci(q_m5[lbl], m5_ds) for lbl, _, _, _ in models_m5}

    # Sort non-u0 by Math5 AVG ascending for clean ranking chart
    non_u0 = sorted(models_m5[1:], key=lambda it: rc_m5[it[0]]["AVG"][0])
    base_lbl = "RKL(ε1e-8, β₁=0.9) u160"

    fig_h = max(6.2, 0.40 * len(non_u0) + 1.4)
    fig, axes = plt.subplots(1, 2, figsize=(17.4, fig_h), dpi=180)
    ax = axes[0]
    y = np.arange(len(non_u0))
    vals = [rc_m5[lbl]["AVG"][0] for lbl, _, _, _ in non_u0]
    errs = [rc_m5[lbl]["AVG"][1] for lbl, _, _, _ in non_u0]
    cols = [c for _, _, c, _ in non_u0]
    ax.barh(
        y,
        vals,
        xerr=errs,
        height=0.68,
        color=cols,
        edgecolor="#2E3440",
        linewidth=0.7,
        capsize=3.2,
        error_kw=dict(lw=1.1, ecolor="#2E3440"),
    )
    ax.axvline(rc_m5[base_lbl]["AVG"][0], color="#4C566A", linestyle="--", linewidth=1.3, label=f"{base_lbl} (48.63%)")
    for i, (lbl, slug, _, _) in enumerate(non_u0):
        m = json.loads(eval_file(slug, "metrics.json").read_text())
        rep = sum(m.get(f"eval/accuracy/{ds}/finish_reason/repetition_fraction", 0) for ds in m5_ds) / 5 * 100
        cap = sum(m.get(f"eval/accuracy/{ds}/finish_reason/length_fraction", 0) for ds in m5_ds) / 5 * 100
        ax.text(
            vals[i] + errs[i] + 0.14,
            y[i],
            f"{vals[i]:.2f}±{errs[i]:.2f}% (Cap {cap:.1f}%, Rep {rep:.1f}%)",
            va="center",
            fontsize=7.9,
            fontweight="bold",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _, _, _ in non_u0], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(44.5, 55.2)
    ax.set_xlabel("Math5 Avg Accuracy (%, ±Rollout 95% CI; u0 = 29.75±0.68%)", fontsize=9.8)
    ax.set_title(f"A. {len(models_m5)}-Model Math5 (n=32/4, cap=24K) Ranking", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.3, loc="lower right")

    ax = axes[1]
    ood_candidates = [
        (
            base_lbl,
            _resolve_model_eval(
                "qwen-full-rkl-opt-ablation-20261209/multidomain/baseline-eps1e-8-u160-ood/results/scores.jsonl"
            ),
        ),
        (
            "RKL(ε1e-6, β₁=0.9) u160",
            _resolve_model_eval(
                "qwen-full-rkl-momentum-u160-20261209/multidomain/arm-1b-b1-0.9-reset-outer-u160/results/scores.jsonl"
            ),
        ),
        (
            "RKL(ε1e-6, β₁=0.0) u160",
            _resolve_model_eval(
                "qwen-full-rkl-momentum-u160-20261209/multidomain/arm-1a-b1-0.0-u160/results/scores.jsonl"
            ),
        ),
        ("RKL(ε1e-8, rst-m, noWU) u80", eval_file("p0a-local-bc-u80-ood3")),
        ("RKL(ε1e-8, rst-m, noWU) u160", eval_file("p0a-local-bc-u160-ood3")),
        ("RKL(ε1e-8, rst-m, WU) u80", eval_file("p0b-warmup-u80-ood3")),
        ("RKL(ε1e-8, rst-m, WU) u160", eval_file("p0b-warmup-u160-ood3")),
        ("RKL(ε1e-8, rst-m, WU) u240", eval_file("p0b-warmup-u240-ood3")),
        (
            "RKL + Rational3 u480",
            _resolve_model_eval(
                "qwen-full-rkl-opt-ablation-20261209/multidomain/rational3-u480-ood/results/scores.jsonl"
            ),
        ),
        (
            "RKL + R512-hard u160",
            _resolve_model_eval(
                "qwen-full-rkl-opt-ablation-20261209/multidomain/r512-globalnorm-u160-ood/results/scores.jsonl"
            ),
        ),
        (
            "RKL + R512-soft u160",
            _resolve_model_eval(
                "qwen-full-rkl-opt-ablation-20261209/multidomain/r512-excess-soft-u160-ood/results/scores.jsonl"
            ),
        ),
        (
            "RKL + FixedCap u160",
            _resolve_model_eval(
                "qwen-full-rkl-opt-ablation-20261209/multidomain/fixedcap-match-r512-u160-ood/results/scores.jsonl"
            ),
        ),
    ]
    ood_specs = [(lbl, sp) for lbl, sp in ood_candidates if sp.exists() and (sp.parent / "metrics.json").exists()]
    ood_q = {lbl: load_q(sp, ood_ds) for lbl, sp in ood_specs}
    comp_m = [lbl for lbl, _ in ood_specs[1:]]
    y2 = np.arange(len(comp_m))
    gd, ge, od, oe = [], [], [], []
    for lbl in comp_m:
        pd = p_diff(ood_q[lbl], ood_q[base_lbl], ood_ds)
        gd.append(pd["GPQA-Diamond"][0])
        ge.append(pd["GPQA-Diamond"][1])
        od.append(pd["AVG"][0])
        oe.append(pd["AVG"][1])

    ax.axvline(0.0, color="#2E3440", linestyle="--", linewidth=1.2)
    ax.errorbar(
        gd,
        y2 - 0.14,
        xerr=ge,
        fmt="o",
        color="#BF616A",
        ecolor="#BF616A",
        elinewidth=1.9,
        capsize=3.5,
        markersize=6.5,
        label="Δ GPQA-Diamond (±95% paired CI)",
    )
    ax.errorbar(
        od,
        y2 + 0.14,
        xerr=oe,
        fmt="s",
        color="#5E81AC",
        ecolor="#5E81AC",
        elinewidth=1.9,
        capsize=3.5,
        markersize=6.0,
        label="Δ OOD3 Avg (±95% paired CI)",
    )
    for i in range(len(comp_m)):
        ax.text(
            gd[i] + (0.45 if gd[i] >= 0 else -0.45),
            y2[i] - 0.25,
            f"{gd[i]:+.1f}±{ge[i]:.1f}",
            fontsize=7.8,
            color="#BF616A",
            fontweight="bold",
            ha="left" if gd[i] >= 0 else "right",
        )
        ax.text(
            od[i] + (0.45 if od[i] >= 0 else -0.45),
            y2[i] + 0.28,
            f"{od[i]:+.1f}±{oe[i]:.1f}",
            fontsize=7.8,
            color="#5E81AC",
            fontweight="bold",
            ha="left" if od[i] >= 0 else "right",
        )
    ax.set_yticks(y2)
    ax.set_yticklabels(comp_m, fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-12.5, 14.8)
    ax.set_xlabel(f"Paired Difference vs {base_lbl} (pp, ±95% Question-Level CI)", fontsize=9.8)
    ax.set_title("B. OOD3 & GPQA-D Paired Significance (±95% CI)", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.3, loc="lower right")

    fig.suptitle(
        "Math5 (n=32) & OOD3 Paired Significance with Self-Explanatory Notation", fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig13_math5_n32_and_ood_ci.png", bbox_inches="tight")
    plt.close(fig)

    # ================= FIG 14: Parameter Displacement ||Δθ|| vs Math5 & GPQA-D =================
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.4), dpi=180)
    ax = axes[0]
    for lbl, _, c, dtheta in non_u0:
        val, err = rc_m5[lbl]["AVG"]
        ax.errorbar(
            dtheta,
            val,
            yerr=err,
            fmt="o",
            color=c,
            markersize=8.0,
            capsize=3.2,
            markeredgecolor="#2E3440",
            elinewidth=1.1,
        )
        ax.annotate(lbl, (dtheta, val), xytext=(5, 4), textcoords="offset points", fontsize=7.6, fontweight="bold")

    traj_specs = [
        (["RKL(ε1e-6, β₁=0.9) u80", "RKL(ε1e-6, β₁=0.9) u160"], "#BF616A", "RKL(ε1e-6, β₁=0.9)"),
        (["RKL(ε1e-8, β₁=0.9) u80", "RKL(ε1e-8, β₁=0.9) u160"], "#4C566A", "RKL(ε1e-8, β₁=0.9)"),
        (["FKL(ε1e-8, β₁=0.9) u80", "FKL(ε1e-8, β₁=0.9) u160"], "#2E5B88", "FKL(ε1e-8, β₁=0.9)"),
        (
            ["RKL(ε1e-8, rst-m, noWU) u80", "RKL(ε1e-8, rst-m, noWU) u160"],
            "#2B8CBE",
            "RKL(ε1e-8, rst-m, noWU)",
        ),
        (
            ["RKL(ε1e-8, rst-m, WU) u80", "RKL(ε1e-8, rst-m, WU) u160", "RKL(ε1e-8, rst-m, WU) u240"],
            "#1B9E77",
            "RKL(ε1e-8, rst-m, WU)",
        ),
    ]
    dtheta_map = {lbl: dt for lbl, _, _, dt in models_m5}
    for seq, col, t_lbl in traj_specs:
        present = [s for s in seq if s in rc_m5]
        if len(present) >= 2:
            ax.plot(
                [dtheta_map[s] for s in present],
                [rc_m5[s]["AVG"][0] for s in present],
                "--",
                color=col,
                lw=1.4,
                label=t_lbl,
            )
    ax.set_xlabel("Actual L2 Parameter Displacement from u0: ||θ - θ_0||_2", fontsize=10)
    ax.set_ylabel("Math5 (n=32) Avg Accuracy (%, ±95% CI)", fontsize=10)
    ax.set_title("A. Math5 (n=32) vs Parameter Displacement ||Δθ||", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")

    ax = axes[1]
    gpqa_pts = [
        ("RKL(ε1e-5, β₁=0.9) u80", 0.3536, 12.12, "#9AA5B1"),
        ("RKL(ε1e-6, β₁=0.9) u80", 0.8725, 18.69, "#D08770"),
        ("RKL(ε1e-6, β₁=0.5) u80", 0.9418, 24.87, "#EBCB8B"),
        ("RKL(ε1e-6, β₁=0.0) u80", 0.9568, 28.16, "#A3BE8C"),
        ("RKL(ε1e-8, β₁=0.9) u80", 1.3243, 21.97, "#88C0D0"),
        ("RKL(ε1e-6, β₁=0.9) u160", 1.4141, 26.89, "#BF616A"),
        ("RKL(ε1e-6, β₁=0.0) u160", 1.4475, 23.11, "#EBCB8B"),
        ("RKL + R512-soft u160", 1.3787, 13.76, "#C89F9C"),
        ("RKL + R512-hard u160", 1.7832, 13.13, "#7B4B94"),
        ("RKL + FixedCap u160", 1.7811, 13.01, "#8FBCBB"),
        ("RKL(ε1e-8, β₁=0.9) u160", 2.0426, 19.07, "#4C566A"),
        ("RKL + Rational3 u480", 2.1677, 15.53, "#5E81AC"),
    ]
    for lbl, slug, col, dt in [
        ("RKL(ε1e-8, rst-m, noWU) u80", "p0a-local-bc-u80-ood3", "#3D85C6", 1.4273),
        ("RKL(ε1e-8, rst-m, noWU) u160", "p0a-local-bc-u160-ood3", "#2B8CBE", 2.1689),
        ("RKL(ε1e-8, rst-m, WU) u80", "p0b-warmup-u80-ood3", "#E07A5F", 0.8791),
        ("RKL(ε1e-8, rst-m, WU) u160", "p0b-warmup-u160-ood3", "#D95F02", 1.3876),
        ("RKL(ε1e-8, rst-m, WU) u240", "p0b-warmup-u240-ood3", "#1B9E77", 1.7162),
    ]:
        mp = eval_file(slug, "metrics.json")
        if mp.exists():
            m = json.loads(mp.read_text())
            if "eval/accuracy/GPQA-Diamond/avg_at_n" in m:
                gpqa_pts.append((lbl, dt, m["eval/accuracy/GPQA-Diamond/avg_at_n"] * 100.0, col))

    for lbl, dt, gp, c in gpqa_pts:
        ax.scatter(dt, gp, s=78, color=c, edgecolors="#2E3440", zorder=4)
        ax.annotate(lbl, (dt, gp), xytext=(5, 3), textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax.set_xlabel("Actual L2 Parameter Displacement from u0: ||θ - θ_0||_2", fontsize=10)
    ax.set_ylabel("GPQA-Diamond Accuracy (%)", fontsize=10)
    ax.set_title("B. OOD Science (GPQA-D) vs Parameter Displacement ||Δθ||", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "Parameter Displacement ||Δθ|| Explains Step-Size Braking vs Truncation OOD Collapse",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig14_displacement_vs_accuracy_and_ood.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_rc()
    plot_fig4_fig5()
    plot_fig6()
    plot_fig7_fig8_fig9()
    plot_fig10_fig11_fig12()
    plot_fig13_fig14()
    print("Successfully regenerated fig4–fig14 in", FIG_DIR)


if __name__ == "__main__":
    main()
