# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis: Under AdamW, classical SGD intrinsic time t = eta * u over-shifts higher learning
  rates upward (creating an apparent stratification), whereas rescaling to the effective
  AdamW clock t_eff = u * sqrt(eta / 1e-6) collapses stable LR trajectories onto a single
  power-law master curve L ~ A * (t_eff / 80)^(-alpha) across both online OPD (Full-FKL,
  Full-RKL) and stationary offline Full-FKL (Inst S_0).
- Semantic objects:
  - Series color = learning rate eta (consistent across all panels: 1e-6 vteal, 2e-6 vblue,
    3e-6 vorange, 5e-6 vcoral, 1e-5 vviolet; power-law fit dashed vink).
  - Row 1: Online Full-FKL held-out public_initial KL (u in [16, 160], plus 1e-6 up to u960).
  - Row 2: Online Full-RKL held-out public_initial KL (u in [16, 160], plus 1e-6 up to u960).
  - Row 3: Stationary Offline Full-FKL on Inst S_0 (67K unique rollouts, reuse=1, 16-step
    pre-update bin means, 1e-6 vs 1e-5).
  - Columns: Col 1 = raw update step u; Col 2 = SGD intrinsic time eta * u;
    Col 3 = AdamW effective clock u * sqrt(eta / 1e-6) with 2-parameter power-law fit.
- Geometry: 3x3 equal-size log-log grid, shared y-limits within each row, zero overlapping
  annotations, audited via fv.audit(fig).
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import REPO_ROOT, store_root

from . import OUT_DIR, figure_style

STORE = store_root()
RUNS_960 = REPO_ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"


def load_online_heldout(path, metric_key, u_min=16, u_max=960):
    pts = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d = r.get("data", r)
            u = d.get("step/update", r.get("step"))
            if u is None:
                continue
            u = int(round(float(u)))
            if u < u_min or u > u_max:
                continue
            val = d.get(metric_key)
            if val is not None and np.isfinite(val) and val > 0:
                pts[u] = float(val)
    xs = np.array(sorted(pts.keys()), dtype=float)
    ys = np.array([pts[int(x)] for x in xs], dtype=float)
    return xs, ys


def load_offline_binned(path, bin_size=16, u_min=16, u_max=1056):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            step = r.get("step")
            val = r.get("train_fkl")
            if step is not None and val is not None and np.isfinite(val) and val > 0:
                # pre-update step u = step - 1
                u = int(step) - 1
                if u >= 1:
                    rows.append((u, float(val)))
    rows.sort(key=lambda t: t[0])
    xs, ys = [], []
    for start in range(u_min, u_max, bin_size):
        chunk = [v for (u, v) in rows if start <= u < start + bin_size]
        if len(chunk) >= bin_size // 2:
            xs.append(start + (bin_size - 1) / 2.0)
            ys.append(float(np.mean(chunk)))
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def fit_power_law(curves, power_eta=0.5, u_fit_min=32, u_fit_max=160):
    t_all, y_all = [], []
    for lr, xs, ys in curves:
        mask = (xs >= u_fit_min) & (xs <= u_fit_max)
        if np.any(mask):
            t_all.append(xs[mask] * ((lr / 1e-6) ** power_eta))
            y_all.append(ys[mask])
    t_all = np.concatenate(t_all)
    y_all = np.concatenate(y_all)
    lx = np.log(t_all / 80.0)
    ly = np.log(y_all)
    slope, intercept = np.polyfit(lx, ly, 1)
    alpha = -slope
    A = float(np.exp(intercept))
    pred = A * ((t_all / 80.0) ** (-alpha))
    ss_res = float(np.sum((y_all - pred) ** 2))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    mape = float(np.mean(np.abs(y_all - pred) / y_all) * 100.0)
    return A, alpha, r2, mape


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    cols = fv.series_colors("paper", 4)
    # 4 hue families (vteal, vorange, vcoral, vviolet) + lighter shade of vteal for 2e-6
    lr_colors = {
        1e-6: cols[0],
        2e-6: "#6AB3B8",
        3e-6: cols[1],
        5e-6: cols[2],
        1e-5: cols[3],
    }
    lr_labels = {
        1e-6: "1e-6",
        2e-6: "2e-6",
        3e-6: "3e-6",
        5e-6: "5e-6",
        1e-5: "1e-5",
    }

    fkl_key = "eval/fkl_256_64/public_initial/all/question_mean"
    rkl_key = "eval/rkl_256_64/public_initial/all/question_mean"

    fkl_curves = [
        (1e-6, *load_online_heldout(f"{RUNS_960}/qwen4bi-fkl-full-b256-r16/metrics.jsonl", fkl_key, 16, 960)),
        (3e-6, *load_online_heldout(f"{STORE}/models/qwen-fkl-lr3e-6-u160-20261214/metrics.jsonl", fkl_key, 16, 160)),
        (5e-6, *load_online_heldout(f"{STORE}/models/qwen-fkl-lr5e-6-u160-20261215/metrics.jsonl", fkl_key, 16, 160)),
        (1e-5, *load_online_heldout(f"{STORE}/models/qwen-fkl-lr1e5-u240-20261214/metrics.jsonl", fkl_key, 16, 240)),
    ]

    rkl_curves = [
        (1e-6, *load_online_heldout(f"{RUNS_960}/qwen4bi-rkl-full-b256-r16/metrics.jsonl", rkl_key, 16, 960)),
        (2e-6, *load_online_heldout(f"{STORE}/models/qwen-rkl-lr2e6-u160-20261214-v2/metrics.jsonl", rkl_key, 16, 160)),
        (3e-6, *load_online_heldout(f"{STORE}/models/qwen-rkl-lr3e-6-u160-20261214/metrics.jsonl", rkl_key, 16, 160)),
        (5e-6, *load_online_heldout(f"{STORE}/models/qwen-rkl-lr5e-6-u160-20261215/metrics.jsonl", rkl_key, 16, 160)),
    ]

    off_s0_curves = [
        (
            1e-6,
            *load_offline_binned(
                f"{STORE}/models/offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6/metrics.jsonl", 16, 16, 1056
            ),
        ),
        (
            1e-5,
            *load_offline_binned(
                f"{STORE}/models/offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5/metrics.jsonl", 16, 16, 1056
            ),
        ),
    ]

    rows_spec = [
        ("Online Full-FKL\n(held-out KL)", fkl_curves, (32, 160), (0.145, 0.275)),
        ("Online Full-RKL\n(held-out KL)", rkl_curves, (32, 160), (0.215, 0.370)),
        ("Stationary Offline FKL\n(Inst S0, train KL)", off_s0_curves, (32, 1056), (0.115, 0.360)),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11.2, 8.6), constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.87, bottom=0.11, wspace=0.18, hspace=0.30)

    col_titles = [
        r"(a) Raw updates $u$",
        r"(b) SGD time $\eta u$ (stratifies)",
        r"(c) AdamW clock $u\sqrt{\eta/10^{-6}}$ (collapses)",
    ]

    for r_idx, (row_label, curves, fit_win, ylim) in enumerate(rows_spec):
        # Compute fit metrics for both eta*u (p=1.0) and u*sqrt(eta) (p=0.5)
        A1, a1, r2_1, mape_1 = fit_power_law(curves, power_eta=1.0, u_fit_min=fit_win[0], u_fit_max=fit_win[1])
        A05, a05, r2_05, mape_05 = fit_power_law(curves, power_eta=0.5, u_fit_min=fit_win[0], u_fit_max=fit_win[1])
        print(
            f"[Row {r_idx}] {row_label.replace(chr(10), ' ')} | "
            f"p=1.0 (eta*u): A={A1:.4f}, alpha={a1:.4f}, R2={r2_1:.4f}, MAPE={mape_1:.2f}% | "
            f"p=0.5 (u*sqrt(eta)): A={A05:.4f}, alpha={a05:.4f}, R2={r2_05:.4f}, MAPE={mape_05:.2f}%"
        )

        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8)

            all_x = []
            for lr, xs, ys in curves:
                if c_idx == 0:
                    tx = xs
                elif c_idx == 1:
                    tx = xs * (lr / 1e-6)
                else:
                    tx = xs * np.sqrt(lr / 1e-6)
                all_x.append(tx)
                is_offline = r_idx == 2
                ax.plot(
                    tx,
                    ys,
                    color=lr_colors[lr],
                    lw=1.7 if not is_offline else 1.5,
                    marker="o" if not is_offline else None,
                    ms=3.2,
                    alpha=0.92,
                    label=f"lr={lr_labels[lr]}",
                )

            if c_idx == 2:
                x_cat = np.concatenate(all_x)
                x_grid = np.geomspace(np.min(x_cat), np.max(x_cat), 120)
                y_fit = A05 * ((x_grid / 80.0) ** (-a05))
                ax.plot(
                    x_grid,
                    y_fit,
                    color=fv.NEUTRALS["vink"],
                    ls="--",
                    lw=1.5,
                    zorder=5,
                    label=r"fit: $A(t/80)^{-\alpha}$",
                )
                ax.text(
                    0.04,
                    0.08,
                    f"$A={A05:.3f},\\ \\alpha={a05:.3f}$\n$R^2={r2_05:.3f}$, MAPE={mape_05:.2f}%",
                    transform=ax.transAxes,
                    fontsize=8.0,
                    color=fv.NEUTRALS["vink"],
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=fv.NEUTRALS["vmist"], alpha=0.92),
                )
            elif c_idx == 1:
                ax.text(
                    0.04,
                    0.08,
                    f"power-law $R^2={r2_1:.3f}$\nMAPE={mape_1:.2f}%",
                    transform=ax.transAxes,
                    fontsize=8.0,
                    color=fv.NEUTRALS["baseline"],
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=fv.NEUTRALS["vmist"], alpha=0.92),
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            from matplotlib.ticker import FormatStrFormatter, NullFormatter

            y_ticks_map = {
                0: [0.16, 0.18, 0.20, 0.22, 0.25],
                1: [0.22, 0.25, 0.28, 0.32, 0.36],
                2: [0.12, 0.16, 0.20, 0.25, 0.32],
            }
            ax.set_yticks(y_ticks_map[r_idx])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", ls=":", lw=0.6, color=fv.NEUTRALS["vmist"], alpha=0.9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold")
            else:
                ax.tick_params(axis="y", which="both", labelleft=False)

            if r_idx == 2:
                if c_idx == 0:
                    ax.set_xlabel(r"Update step $u$", fontsize=9.2)
                elif c_idx == 1:
                    ax.set_xlabel(r"Scaled SGD time $u \cdot (\eta / 10^{-6})$", fontsize=9.2)
                else:
                    ax.set_xlabel(r"AdamW clock $u \cdot \sqrt{\eta / 10^{-6}}$", fontsize=9.2)

    # Single shared legend at top
    handles = [
        plt.Line2D([0], [0], color=lr_colors[lr], lw=2.0, marker="o", ms=4, label=f"lr = {lr_labels[lr]}")
        for lr in [1e-6, 2e-6, 3e-6, 5e-6, 1e-5]
    ] + [
        plt.Line2D(
            [0],
            [0],
            color=fv.NEUTRALS["vink"],
            lw=1.6,
            ls="--",
            label=r"2-param fit $A(t_{\mathrm{eff}}/80)^{-\alpha}$",
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.965),
        ncol=6,
        frameon=False,
        fontsize=8.8,
        columnspacing=1.2,
    )

    fig.text(
        0.54,
        0.02,
        "Qwen3-1.7B <- Qwen3-4B-Instruct-2507 (AdamW, log-log). Replacing "
        "SGD time eta*u with AdamW clock u*sqrt(eta/1e-6) collapses stable LR curves onto a single power law.",
        ha="center",
        fontsize=8.0,
        color=fv.NEUTRALS["baseline"],
    )

    fig.canvas.draw()
    problems = fv.audit(fig)
    print(f"fv.audit found {len(problems)} items:")
    for pr in problems:
        print(" ", pr)

    png_path = os.path.join(OUT_DIR, "lr_intrinsic_time_eta_vs_sqrt_eta.png")
    pdf_path = os.path.join(OUT_DIR, "lr_intrinsic_time_eta_vs_sqrt_eta.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
