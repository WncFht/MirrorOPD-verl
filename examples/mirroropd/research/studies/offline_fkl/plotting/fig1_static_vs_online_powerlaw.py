# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 1 of 6): Establish the core scaling laws separating stationary and non-stationary OPD
  in cumulative LR time tau = sum(eta_s) and identify rollout reuse S and intrinsic clock gamma*:
  (a) Static Offline Pools (Base T-FKL 1e-6 [true D_F], Inst S0-FKL 1e-6, Inst S0-RKL 1e-6,
      T30B M1 S0-RKL 1e-6) normalized to each curve's initial bin (first bin at u>=16; M0 normalized
      to its initial 10-step window mean): token KL (dashed) and batch sequence KL (solid) overlap
      identically (E[T]=const, alpha_tok==alpha_seq to <=0.005), contrasted with T30B M0 Online true
      sequence KL rising above 1.0x due to runaway 16K truncation.
  (b) Controlled rollout reuse sweep S from shared u480 checkpoint (tau=4.8e-4..6.4e-4, lr=1e-6,
      @frozen): reducing S steepens alpha 1.8x (S=8 +0.06 -> S=2 +0.09 -> Online S=1 +0.11 vs
      Offline S=1 +0.21), while single-batch S=inf rebounds (alpha=-0.22).
  (c) Base W=160 -> OPD (lr=1e-6, post-handoff Delta_tau): S=16 reuse sawtooth masks the smooth
      on-policy power law (R2=0.57 vs S=1 alpha=0.41, R2=0.93); @frozen slopes compared on the
      matched Delta_tau in [1.6e-5, 4.8e-5] window.
  (d) Unified-RKL clock exponent gamma* in t = eta^gamma * u: static offline FKL tracks near linear
      LR time (Base gamma*=0.82, Inst 0.72), Online FKL stays at 0.72, Semi-OPD at 0.61, whereas
      non-stationary Online RKL compresses to gamma*=0.42 (LR-dependent non-stationary noise floor).
- Semantics: 4 semantic hues (fvstyle paper palette: vteal, vorange, vcoral, vviolet) + neutral gray/mist.
- Geometry: 2x2 grid, figsize=(8.1, 7.35), audited with fv.audit(fig) == [].
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.core.plotting import apply_paper_style, format_axes, save_figure, style_ax
from examples.mirroropd.research.studies.offline_fkl.plotting import OUT_DIR, run_figure_cli
from examples.mirroropd.research.studies.offline_fkl.plotting._data import (
    collapse_clock_curve,
    fit_powerlaw,
    load_offline_tau_binned,
    load_offline_u_binned,
    load_verl_run_rkl,
    models_root,
    outer_scaling_csv,
    reuse_curves_csv,
)


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")
    models = models_root()

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 7.35), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.896, bottom=0.132, wspace=0.31, hspace=0.42)

    # (a) Static Offline Pools (Token -- == Seq —) vs. Online Breakdown on tau
    ax = axes[0, 0]
    static_specs = (
        ("Base T-FKL 1e-6 (true D_F)", "offline-full-fkl-qwen3-1.7b-base-4x-lr1e6", "train_fkl", 16, theme.teal),
        ("Inst S0-FKL 1e-6 (S0 pool)", "offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", "train_fkl", 16, theme.orange),
        (
            "Inst S0-RKL 1e-6 (S0 pool)",
            "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6",
            "train_rkl_diag",
            16,
            theme.violet,
        ),
        ("T30B M1 S0-RKL (S0 pool)", "t30b-m1-s0-rkl-1e6", "train_rkl_diag", 5, theme.coral),
    )
    for lbl, rname, key, bs, col in static_specs:
        btau, bt, bseq = load_offline_tau_binned(rname, key, bin_size=bs, u_min=16)
        a_t, _, _ = fit_powerlaw(btau, bt, x_min=1.6e-5)
        a_s, _, _ = fit_powerlaw(btau, bseq, x_min=1.6e-5)
        ax.plot(btau, bt / bt[0], color=col, ls="--", lw=1.7, alpha=0.95)
        ax.plot(btau, bseq / bseq[0], color=col, ls="-", lw=2.0, alpha=0.80, label=f"{lbl}: α={a_t:.2f}/{a_s:.2f}")

    m0_rkl_d: dict[int, float] = {}
    m0_len_d: dict[int, float] = {}
    for line in (models / "t30b-m0-vanilla-opd-rkl-1e6" / "metrics.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line).get("data", {})
        u = d.get("step/update", d.get("step/optimizer"))
        if u is None:
            continue
        ui = int(u)
        if d.get("distill/teacher_rkl") is not None:
            m0_rkl_d[ui] = float(d["distill/teacher_rkl"])
        if d.get("rollout/response_length/mean") is not None:
            m0_len_d[ui] = float(d["rollout/response_length/mean"])
    ks = sorted(set(m0_rkl_d) & set(m0_len_d))
    m0_t = np.asarray(ks, float) * 1e-6
    m0_s = np.asarray([m0_rkl_d[k] * m0_len_d[k] for k in ks], float)
    w = 11
    m0_xt = m0_t[w // 2 : -(w // 2)]
    m0_xs = np.convolve(m0_s, np.ones(w) / w, mode="valid")
    m_16 = m0_xt >= 1.6e-5
    m0_norm = m0_xs[m_16] / np.mean(m0_s[:10])
    ax.plot(m0_xt[m_16], m0_norm, color=theme.gray, ls="-", lw=2.1, label=f"T30B M0 Online seq (→{m0_norm[-1]:.2f}×↑)")

    ax.axhline(1.0, color=theme.gray, ls=":", lw=0.8, alpha=0.7)
    format_axes(
        ax,
        xlim=(1.4e-5, 1.25e-3),
        ylim=(0.32, 1.32),
        xticks=[1.6e-5, 6.4e-5, 2.5e-4, 1.0e-3],
        xlabels=["1.6e-5", "6.4e-5", "2.5e-4", "1e-3"],
        yticks=[0.36, 0.50, 0.70, 1.00, 1.25],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.5)
    ax.set_ylabel("Normalized KL  L(τ) / L(τ_0) (log)", fontsize=8.8)
    ax.set_title("(a) Static Pools: Token (--) == Seq (—) vs. M0 Rise", fontsize=8.6, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="lower left", labelspacing=0.18)
    style_ax(ax, theme)

    # (b) Controlled Reuse Sweep S from shared u480 (tau = 4.8e-4..6.4e-4)
    ax = axes[0, 1]
    by_run: dict[str, list[tuple[float, float]]] = {}
    for r in csv.DictReader(reuse_curves_csv().open(encoding="utf-8")):
        by_run.setdefault(r["run"], []).append((float(r["update"]) * 1e-6, float(r["initial256_rkl"])))

    for run, col, ls, lw, name in (
        ("long480", theme.coral, "-", 1.9, "Online S=∞ (single batch)"),
        ("fork8", theme.orange, "-", 1.9, "Online S=8"),
        ("reuse2", theme.violet, "-", 1.9, "Online S=2"),
        ("online", theme.teal, "-", 2.1, "Online S=1"),
        ("initial_rollout", theme.teal, "--", 1.8, "Offline S=1"),
    ):
        pts = sorted(by_run[run])
        xs = np.asarray([p[0] for p in pts])
        ys = np.asarray([p[1] for p in pts])
        alpha, _, _ = fit_powerlaw(xs, ys, x_min=4.81e-4)
        ax.plot(xs, ys, color=col, ls=ls, lw=lw, label=f"{name} (α={alpha:+.2f})")

    format_axes(
        ax,
        xlim=(4.76e-4, 6.50e-4),
        ylim=(0.210, 0.264),
        xticks=[4.8e-4, 5.2e-4, 5.6e-4, 6.0e-4, 6.4e-4],
        xlabels=["4.8e-4", "5.2e-4", "5.6e-4", "6.0e-4", "6.4e-4"],
        yticks=[0.212, 0.228, 0.244, 0.260],
        yfmt="%.3f",
    )
    ax.set_xlabel("Cumulative LR time τ from u480 (log; lr=1e-6)", fontsize=8.5)
    ax.set_ylabel("Inst Frozen @initial RKL (nats, log)", fontsize=8.8)
    ax.set_title("(b) Reuse Sweep S: S=1 Steepens 1.8× vs. S=8", fontsize=8.6, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="lower left", labelspacing=0.22)
    style_ax(ax, theme)

    # (c) Base W=160 -> OPD: S=16 Sawtooth Masks On-Policy Power Law (Delta_tau)
    ax = axes[1, 0]
    b3_s1 = load_verl_run_rkl(models / "exp2-b3-a0p00-wd0-s1-u48-s1")
    b3_r16 = load_verl_run_rkl(models / "exp2-b3-a0p00-wd0-r16-u160-s1")

    a_s1_tr, _, r2_s1_tr = fit_powerlaw(b3_s1["train"][0] * 1e-6, b3_s1["train"][1], x_min=4e-6)
    _, _, r2_r16_tr = fit_powerlaw(b3_r16["train"][0] * 1e-6, b3_r16["train"][1], x_min=1.6e-5)
    a_s1_in, _, r2_s1_in = fit_powerlaw(b3_s1["init"][0] * 1e-6, b3_s1["init"][1], x_min=1.6e-5, x_max=4.8e-5)
    a_r16_in, _, _ = fit_powerlaw(b3_r16["init"][0] * 1e-6, b3_r16["init"][1], x_min=1.6e-5, x_max=4.8e-5)

    x, y = b3_r16["train"][0] * 1e-6, b3_r16["train"][1]
    ax.plot(
        x[x >= 4e-6],
        y[x >= 4e-6],
        color=theme.orange,
        lw=1.1,
        alpha=0.85,
        label=f"S=16 @on-policy (R²={r2_r16_tr:.2f})",
    )
    x, y = b3_r16["init"][0] * 1e-6, b3_r16["init"][1]
    ax.plot(
        x[x >= 1.6e-5],
        y[x >= 1.6e-5],
        color=theme.orange,
        ls="--",
        lw=2.0,
        marker="o",
        ms=3.0,
        label=f"S=16 @frozen (α={a_r16_in:.2f}, 16–48u)",
    )
    x, y = b3_s1["train"][0] * 1e-6, b3_s1["train"][1]
    ax.plot(
        x[x >= 4e-6],
        y[x >= 4e-6],
        color=theme.teal,
        lw=2.0,
        label=f"S=1 @on-policy (α={a_s1_tr:.2f}, R²={r2_s1_tr:.2f})",
    )
    x, y = b3_s1["init"][0] * 1e-6, b3_s1["init"][1]
    ax.plot(x[x >= 4e-6], y[x >= 4e-6], color=theme.violet, lw=1.9, label=f"S=1 @frozen (α={a_s1_in:.2f}, 16–48u)")

    format_axes(
        ax,
        xlim=(3.5e-6, 1.8e-4),
        ylim=(0.28, 1.55),
        xticks=[4e-6, 1.6e-5, 4.8e-5, 1.6e-4],
        xlabels=["4e-6", "1.6e-5", "4.8e-5", "1.6e-4"],
        yticks=[0.30, 0.45, 0.68, 1.00, 1.45],
        yfmt="%.2f",
    )
    ax.set_xlabel("Post-handoff LR time Δτ = η · u (log; lr=1e-6)", fontsize=8.5)
    ax.set_ylabel("Base (W=160) RKL (nats, log)", fontsize=8.8)
    ax.set_title("(c) Base S=1 vs. S=16: Reuse Sawtooth Masks Power Law", fontsize=8.5, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.22)
    style_ax(ax, theme)

    # (d) Unified-RKL Clock Exponent gamma* in t = eta^gamma * u
    ax = axes[1, 1]
    gammas = np.linspace(0.30, 1.15, 86)
    outer_rows = list(csv.DictReader(outer_scaling_csv().open(encoding="utf-8")))

    def _outer_lr_group(run_lrs: list[tuple[str, float]], col: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
        out = []
        for rname, lr in run_lrs:
            pts = sorted((float(r["u"]), float(r[col])) for r in outer_rows if r["run"] == rname and r.get(col))
            ux = np.asarray([p[0] for p in pts], float)
            uy = np.asarray([p[1] for p in pts], float)
            mask = ux >= 32
            out.append((lr, ux[mask], uy[mask]))
        return out

    bw1_u, bw1_y = load_offline_u_binned("offline-full-fkl-qwen3-1.7b-base-4x-lr1e6", "train_rkl_diag")
    bw5_u, bw5_y = load_offline_u_binned("offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", "train_rkl_diag")
    is0f1_u, is0f1_y = load_offline_u_binned("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", "train_rkl_diag")
    is0f5_u, is0f5_y = load_offline_u_binned("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", "train_rkl_diag")
    isemi1_u, isemi1_y = load_offline_u_binned("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6", "train_rkl_diag")
    isemi5_u, isemi5_y = load_offline_u_binned("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5", "train_rkl_diag")

    regimes = (
        ("Base Off-FKL [train RKL]", [(1e-6, bw1_u, bw1_y), (1e-5, bw5_u, bw5_y)], theme.teal, "-", 2.1),
        ("Inst Off-FKL [train RKL]", [(1e-6, is0f1_u, is0f1_y), (1e-5, is0f5_u, is0f5_y)], theme.orange, "--", 1.8),
        (
            "Inst Online FKL [@frozen]",
            _outer_lr_group([("F1", 1e-6), ("F3", 3e-6), ("F5", 5e-6), ("F10", 1e-5)], "rinitial"),
            theme.orange,
            "-",
            1.9,
        ),
        ("Inst Semi-OPD [train RKL]", [(1e-6, isemi1_u, isemi1_y), (1e-5, isemi5_u, isemi5_y)], theme.violet, "-", 1.9),
        (
            "Inst Online RKL [@frozen]",
            _outer_lr_group([("R1", 1e-6), ("R2", 2e-6), ("R3", 3e-6), ("R5", 5e-6), ("R10", 1e-5)], "initial"),
            theme.coral,
            "-",
            2.1,
        ),
    )

    ax.axvline(0.5, color=theme.gray, ls="--", lw=1.0, alpha=0.8)
    ax.axvline(1.0, color=theme.gray, ls=":", lw=1.1, alpha=0.85)
    ax.text(0.515, 0.55, "√η·u", fontsize=8.3, color=theme.gray, ha="left", va="bottom")
    ax.text(1.015, 0.55, "η·u", fontsize=8.3, color=theme.gray, ha="left", va="bottom")

    for name, slist, col, ls, lw in regimes:
        err_arr, g_star, min_err = collapse_clock_curve(slist, gammas)
        ax.plot(gammas, err_arr, color=col, ls=ls, lw=lw, label=f"{name} (γ*={g_star:.2f})")
        ax.scatter([g_star], [min_err], color=col, s=26, zorder=5)

    format_axes(
        ax,
        log_x=False,
        log_y=False,
        xlim=(0.28, 1.18),
        ylim=(0.35, 13.8),
        xticks=[0.3, 0.5, 0.7, 0.9, 1.1],
        yticks=[1, 3, 6, 9, 12],
    )
    ax.set_xlabel("Clock exponent γ in t = η^γ · u (unified RKL)", fontsize=8.5)
    ax.set_ylabel("Joint power-law log-RMS (%)", fontsize=8.8)
    ax.set_title("(d) Unified-RKL Clock γ*: Online RKL Compresses", fontsize=8.6, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    fig.suptitle(
        "Fig 1. Stationary vs. Non-Stationary Power Laws: Sequence KL, Reuse S, and Clock γ*",
        fontsize=10.5,
        fontweight="bold",
        y=0.962,
    )
    caption = (
        "Top: (a) Static pools share identical token & batch-sequence power laws (E[T]=const) "
        "while T30B M0 climbs; (b) S=1 steepens α 1.8× vs. S=8.\n"
        "Bottom: (c) S=16 reuse sawtooth hides smooth Base on-policy power law; "
        "(d) Online RKL compresses intrinsic clock γ* to 0.42 via LR noise floor."
    )
    dest = (out_dir or OUT_DIR) / "fig1_static_vs_online_powerlaw"
    return save_figure(fig, dest, caption, caption_size=8.2, caption_y=0.012, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 1: Stationary vs. non-stationary power laws", argv)


if __name__ == "__main__":
    raise SystemExit(main())
