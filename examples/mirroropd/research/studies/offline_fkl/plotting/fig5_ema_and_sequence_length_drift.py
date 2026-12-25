# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 5 of 6): Controlled 4-arm rollout-EMA sweep on Qwen3-1.7B <- Qwen3-4B-Inst (matched
  B=256, cap=7168, lr=1e-6, S=16, seed=42, Full-RKL; S0 lambda=0, EMA lambda=0.05, EMA lambda=0.15,
  Current lambda=1) plotted on unified cumulative LR time tau = sum(eta_s):
  (a)-(b) On frozen @initial and @teacher banks, EMA interpolates smoothly between S0 and Current.
  (c) Per-token live rollout RKL looks strictly power-law on all 4 arms (alpha=0.10-0.12), hiding length drift.
  (d) Trajectory-sum RKL ~= E[T]*E[ell_R] exposes the +131% outer-2 jump on Current (679->1566->1279 nats,
      7K cap 44%), which EMA only delays while static S0 drops monotonically (677->416, 0% cap).
- Semantics: 4 semantic hues (fvstyle paper palette: vviolet=S0, vorange=EMA 0.05, vcoral=EMA 0.15, vteal=Current).
- Geometry: 2x2 grid, figsize=(8.1, 6.95), audited with fv.audit(fig) == [].
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

from examples.mirroropd.research.core.plotting import apply_paper_style, format_axes, save_figure, style_ax
from examples.mirroropd.research.studies.offline_fkl.plotting import OUT_DIR, run_figure_cli
from examples.mirroropd.research.studies.offline_fkl.plotting._data import (
    fit_powerlaw,
    load_ema_run,
    models_root,
    runs_root,
)


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")
    models, runs = models_root(), runs_root()

    specs = (
        (
            "S0 (λ=0)",
            runs / "qwen-ema-sweep-u240-20261212" / "rkl-s0-7k-u240" / "metrics.jsonl",
            theme.violet,
            "-",
            2.1,
            "o",
        ),
        (
            "EMA λ=0.05",
            runs / "qwen-ema-sweep-u240-20261212" / "rkl-ema-tau0p05-u240" / "metrics.jsonl",
            theme.orange,
            "-",
            2.0,
            "s",
        ),
        (
            "EMA λ=0.15",
            runs / "qwen-ema-sweep-u240-20261212" / "rkl-ema-tau0p15-u240" / "metrics.jsonl",
            theme.coral,
            "--",
            2.0,
            "^",
        ),
        ("Current (λ=1)", models / "rkl-current-7k-u160" / "metrics.jsonl", theme.teal, "-", 2.2, "D"),
    )
    data = [(short_l, load_ema_run(p), col, ls, lw, mk) for short_l, p, col, ls, lw, mk in specs]

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.95), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.895, bottom=0.142, wspace=0.31, hspace=0.42)

    # (a) @initial frozen bank
    ax = axes[0, 0]
    for short_l, d, col, ls, lw, mk in data:
        t, y = d["init"]
        m = t >= 1.6e-5
        a, _, _ = fit_powerlaw(t, y, x_min=1.6e-5, x_max=1.6e-4)
        ax.plot(
            t[m],
            y[m],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.2,
            markevery=[0, -1],
            label=f"{short_l}: α={a:.2f} (→{y[-1]:.4f})",
        )
    format_axes(
        ax,
        xlim=(1.4e-5, 2.65e-4),
        ylim=(0.244, 0.398),
        xticks=[1.6e-5, 3.2e-5, 6.4e-5, 1.28e-4, 2.4e-4],
        xlabels=["1.6e-5", "3.2e-5", "6.4e-5", "1.3e-4", "2.4e-4"],
        yticks=[0.25, 0.28, 0.32, 0.38],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.5)
    ax.set_ylabel("Frozen @initial RKL (nats, log)", fontsize=8.8)
    ax.set_title("(a) @initial Bank: EMA Interpolates S0 → Current", fontsize=8.8, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    # (b) @teacher frozen bank
    ax = axes[0, 1]
    for short_l, d, col, ls, lw, mk in data:
        t, y = d["tea"]
        m = t >= 1.6e-5
        a, _, _ = fit_powerlaw(t, y, x_min=1.6e-5, x_max=1.6e-4)
        ax.plot(
            t[m],
            y[m],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.2,
            markevery=[0, -1],
            label=f"{short_l}: α={a:.2f} (→{y[-1]:.4f})",
        )
    format_axes(
        ax,
        xlim=(1.4e-5, 2.65e-4),
        ylim=(0.280, 0.498),
        xticks=[1.6e-5, 3.2e-5, 6.4e-5, 1.28e-4, 2.4e-4],
        xlabels=["1.6e-5", "3.2e-5", "6.4e-5", "1.3e-4", "2.4e-4"],
        yticks=[0.29, 0.34, 0.40, 0.48],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.5)
    ax.set_ylabel("Frozen @teacher RKL (nats, log)", fontsize=8.8)
    ax.set_title("(b) @teacher Bank: Current Lowest; EMA Catches Up", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    # (c) Per-Token Live Rollout RKL
    ax = axes[1, 0]
    for short_l, d, col, ls, lw, mk in data:
        t, y = d["first_rkl"]
        m = t >= 1.6e-5
        a, _, r2 = fit_powerlaw(t, y, x_min=1.6e-5, x_max=1.44e-4)
        ax.plot(
            t[m],
            y[m],
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.2,
            markevery=[0, -1],
            label=f"{short_l}: α={a:.2f}, R²={r2:.2f}",
        )
    format_axes(
        ax,
        xlim=(1.4e-5, 2.55e-4),
        ylim=(0.210, 0.430),
        xticks=[1.6e-5, 3.2e-5, 6.4e-5, 1.28e-4, 2.24e-4],
        xlabels=["1.6e-5", "3.2e-5", "6.4e-5", "1.3e-4", "2.2e-4"],
        yticks=[0.22, 0.27, 0.33, 0.40],
        yfmt="%.2f",
    )
    ax.set_xlabel("Pre-update LR time τ = η · u_pre (log)", fontsize=8.5)
    ax.set_ylabel("Per-token rollout RKL (nats, log)", fontsize=8.8)
    ax.set_title("(c) Per-Token RKL: Looks Power-Law (Hides Length!)", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    # (d) Trajectory-Sum RKL (linear tau to show tau=0 jump)
    ax = axes[1, 1]
    for short_l, d, col, ls, lw, mk in data:
        t, y = d["seq_kl"]
        tr_last = float(d["trunc"][1][-1]) * 100.0
        tag = " (D_KL)" if "Current" in short_l else ""
        ax.plot(
            t,
            y,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=3.4,
            markevery=[0, 1, -1],
            label=f"{short_l}{tag}: {y[0]:.0f}→{y[-1]:.0f} (cap {tr_last:.0f}%)",
        )
    ax.axhline(678.7, color=theme.gray, ls=":", lw=0.9, alpha=0.8)
    format_axes(
        ax,
        log_x=False,
        log_y=False,
        xlim=(-6e-6, 2.38e-4),
        ylim=(340, 2320),
        xticks=[0.0, 5.6e-5, 1.12e-4, 1.68e-4, 2.24e-4],
        xlabels=["0", "5.6e-5", "1.1e-4", "1.7e-4", "2.2e-4"],
        yticks=[400, 800, 1200, 1600, 2000],
    )
    ax.set_xlabel("Pre-update LR time τ = η · u_pre (linear; starts at 0)", fontsize=8.5)
    ax.set_ylabel("Trajectory-sum RKL ≈ E[T]·E[ℓ_R] (nats)", fontsize=8.8)
    ax.set_title("(d) Sequence RKL: Current Jumps +131%; EMA Delays", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.18)
    style_ax(ax, theme)

    fig.suptitle(
        "Fig 5. EMA Rollout Interpolation & Per-Token Illusion vs. Sequence-Level Length Drift",
        fontsize=10.5,
        fontweight="bold",
        y=0.962,
    )
    caption = (
        "Matched Qwen3-1.7B ← 4B-Inst (B=256, cap=7168, lr=1e-6, S=16, Full-RKL); "
        "EMA updates θ_roll ← (1−λ)θ_roll + λθ.\n"
        "Only Current (λ=1) samples directly from P_θ, so Panel (d) estimates "
        "true sequence D_KL(P_θ||Q) for Current (rollout-batch sum for S0/EMA)."
    )
    dest = (out_dir or OUT_DIR) / "fig5_ema_and_sequence_length_drift"
    return save_figure(fig, dest, caption, caption_size=8.1, caption_y=0.012, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 5: EMA rollout interpolation and sequence-level length drift", argv)


if __name__ == "__main__":
    raise SystemExit(main())
