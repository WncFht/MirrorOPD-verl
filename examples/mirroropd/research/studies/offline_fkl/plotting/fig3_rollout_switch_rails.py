# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 3 of 6): Each rollout source (Current, Teacher, Initial) induces its own parallel
  power-law rail on frozen evaluation banks; switching the rollout policy causes a rapid (~16-20u)
  reversible rail hop onto the target rail at current cumulative LR time tau = sum(eta_s):
  (a)-(b) Inst Full-RKL reversible fork at tau=4.8e-4 / 5.6e-4 (lr=1e-6) on @initial256 & @teacher64.
  (c)-(d) Inst Full-FKL switch at tau=8.0e-5 (lr=1e-6) on @initial & @teacher.
  (e)-(f) Thinking-30B (S=1, lr=1e-6, tau=0..2.2e-4): M2 snaps onto M0's @teacher RKL & FKL rails,
          matches M0's 45% 16K truncation, and erases M1's Math5 & OOD3 gains.
- Semantics: 4 semantic hues (fvstyle paper palette: vteal, vorange, vcoral, vviolet) + neutral gray/mist.
- Geometry: 3x2 grid, figsize=(8.1, 10.1), audited with fv.audit(fig) == [].
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from examples.mirroropd.research.core.plotting import apply_paper_style, format_axes, save_figure, style_ax
from examples.mirroropd.research.studies.offline_fkl.plotting import OUT_DIR, run_figure_cli
from examples.mirroropd.research.studies.offline_fkl.plotting._data import (
    load_eval_pair,
    load_ood3_metrics,
    load_t30b_run,
    models_root,
    reuse_curves_csv,
    rolling_mean,
    runs_root,
)


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")
    models, runs = models_root(), runs_root()

    df = pd.read_csv(reuse_curves_csv())

    def _run_xy(run: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        sub = df[df["run"] == run].sort_values("update")
        return sub["update"].to_numpy(float) * 1e-6, sub[col].to_numpy(float)

    tf_t, tf_i, tf_q = load_eval_pair(
        models / "teacher-rollout-fkl-current-fkl-u160-20261213" / "teacher-fkl" / "metrics.jsonl"
    )
    cf1_t, cf1_i, cf1_q = load_eval_pair(
        models / "teacher-rollout-fkl-current-fkl-u160-20261213" / "current-fkl" / "metrics.jsonl"
    )
    cf2_t, cf2_i, cf2_q = load_eval_pair(models / "fkl-teacher80-current480-20261214" / "metrics.jsonl")
    m2 = cf2_t > 1.6e-4
    t80c_t = np.concatenate([cf1_t, cf2_t[m2]])
    t80c_i = np.concatenate([cf1_i, cf2_i[m2]])
    t80c_q = np.concatenate([cf1_q, cf2_q[m2]])

    f1_t, f1_i, f1_q = load_eval_pair(
        runs / "qwen-full-kl-b256-r16-960u-20261204" / "qwen4bi-fkl-full-b256-r16" / "metrics.jsonl"
    )
    mf1 = (f1_t >= 1.6e-5) & (f1_t <= 4.8e-4)

    fig, axes = plt.subplots(3, 2, figsize=(8.1, 10.1), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.928, bottom=0.095, wspace=0.30, hspace=0.41)

    # (a) Reversible Full-RKL Switch (@initial256)
    ax = axes[0, 0]
    p_t, p_y = _run_xy("reuse8", "initial256_rkl")
    on_t, on_y = _run_xy("online", "initial256_rkl")
    in_t, in_y = _run_xy("initial_rollout", "initial256_rkl")
    tr_t, tr_y = _run_xy("teacher_rollout", "initial256_rkl")
    tc_t, tc_y = _run_xy("teacher_to_current", "initial256_rkl")

    mp = p_t >= 4.0e-4
    ax.axvline(4.8e-4, color=theme.gray, ls=":", lw=1.0)
    ax.axvline(5.6e-4, color=theme.gray, ls=":", lw=1.0)
    ax.plot(p_t[mp], p_y[mp], color=theme.gray, ls="--", lw=1.5, label="Parent Current (τ≤4.8e-4)")
    ax.plot(on_t, on_y, color=theme.teal, ls="-", lw=2.0, label="Stay Current (→0.2407)")
    ax.plot(in_t, in_y, color=theme.violet, ls="-", lw=1.9, label="Current→Initial (→0.2346)")
    ax.plot(tr_t, tr_y, color=theme.orange, ls="-", lw=2.1, label="Current→Teacher")
    ax.plot(
        tc_t,
        tc_y,
        color=theme.coral,
        ls="-",
        lw=2.1,
        marker="o",
        ms=3.2,
        markevery=[0, -1],
        label="Teacher→Current (→0.2413)",
    )

    format_axes(
        ax,
        xlim=(4.0e-4, 6.6e-4),
        ylim=(0.228, 0.308),
        xticks=[4.0e-4, 4.8e-4, 5.6e-4, 6.4e-4],
        xlabels=["4.0e-4", "4.8e-4", "5.6e-4", "6.4e-4"],
        yticks=[0.23, 0.25, 0.27, 0.30],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Frozen @initial256 RKL (nats, log)", fontsize=8.8)
    ax.set_title("(a) RKL Switch: @initial Bank (Reversible)", fontsize=8.9, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    # (b) Reversible Full-RKL Switch (@teacher64)
    ax = axes[0, 1]
    p_t, p_y = _run_xy("reuse8", "teacher64_rkl")
    on_t, on_y = _run_xy("online", "teacher64_rkl")
    in_t, in_y = _run_xy("initial_rollout", "teacher64_rkl")
    tr_t, tr_y = _run_xy("teacher_rollout", "teacher64_rkl")
    tc_t, tc_y = _run_xy("teacher_to_current", "teacher64_rkl")

    ax.axvline(4.8e-4, color=theme.gray, ls=":", lw=1.0)
    ax.axvline(5.6e-4, color=theme.gray, ls=":", lw=1.0)
    ax.plot(p_t[mp], p_y[mp], color=theme.gray, ls="--", lw=1.5, label="Parent Current (τ≤4.8e-4)")
    ax.plot(on_t, on_y, color=theme.teal, ls="-", lw=2.0, label="Stay Current (→0.2638)")
    ax.plot(in_t, in_y, color=theme.violet, ls="-", lw=1.9, label="Current→Initial (→0.2688)")
    ax.plot(tr_t, tr_y, color=theme.orange, ls="-", lw=2.1, label="Current→Teacher (→0.2498)")
    ax.plot(
        tc_t,
        tc_y,
        color=theme.coral,
        ls="-",
        lw=2.1,
        marker="o",
        ms=3.2,
        markevery=[0, -1],
        label="Teacher→Current (→0.2632)",
    )

    format_axes(
        ax,
        xlim=(4.0e-4, 6.6e-4),
        ylim=(0.244, 0.375),
        xticks=[4.0e-4, 4.8e-4, 5.6e-4, 6.4e-4],
        xlabels=["4.0e-4", "4.8e-4", "5.6e-4", "6.4e-4"],
        yticks=[0.25, 0.28, 0.32, 0.36],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Frozen @teacher64 RKL (nats, log)", fontsize=8.8)
    ax.set_title("(b) RKL Switch: @teacher Bank (Mirror Hop)", fontsize=8.9, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.20)
    style_ax(ax, theme)

    # (c) Full-FKL Switch (@initial)
    ax = axes[1, 0]
    mtf = tf_t >= 1.6e-5
    ax.axvline(8.0e-5, color=theme.gray, ls=":", lw=1.0)
    ax.plot(f1_t[mf1], f1_i[mf1], color=theme.teal, ls="-", lw=2.1, label="Pure Current-FKL (F1 rail)")
    ax.plot(
        tf_t[mtf], tf_i[mtf], color=theme.orange, ls="--", lw=2.0, marker="s", ms=3.0, label="Pure Teacher-FKL (T rail)"
    )
    ax.plot(
        t80c_t,
        t80c_i,
        color=theme.coral,
        ls="-",
        lw=2.1,
        marker="o",
        ms=3.2,
        markevery=[0, 1, 5, -1],
        label="T80→Current480 (snaps down)",
    )

    format_axes(
        ax,
        xlim=(1.4e-5, 5.4e-4),
        ylim=(0.160, 0.365),
        xticks=[1.6e-5, 4.0e-5, 8.0e-5, 1.6e-4, 4.8e-4],
        xlabels=["1.6e-5", "4e-5", "8e-5", "1.6e-4", "4.8e-4"],
        yticks=[0.16, 0.20, 0.25, 0.32],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Frozen @initial FKL (nats, log)", fontsize=8.8)
    ax.set_title("(c) FKL Switch at 8e-5: @initial Snaps Down to F1", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.22)
    style_ax(ax, theme)

    # (d) Full-FKL Switch (@teacher)
    ax = axes[1, 1]
    ax.axvline(8.0e-5, color=theme.gray, ls=":", lw=1.0)
    ax.plot(f1_t[mf1], f1_q[mf1], color=theme.teal, ls="-", lw=2.1, label="Pure Current-FKL (F1 rail)")
    ax.plot(
        tf_t[mtf], tf_q[mtf], color=theme.orange, ls="--", lw=2.0, marker="s", ms=3.0, label="Pure Teacher-FKL (T rail)"
    )
    ax.plot(
        t80c_t,
        t80c_q,
        color=theme.coral,
        ls="-",
        lw=2.1,
        marker="o",
        ms=3.2,
        markevery=[0, 1, 5, -1],
        label="T80→Current480 (snaps UP!)",
    )

    format_axes(
        ax,
        xlim=(1.4e-5, 5.4e-4),
        ylim=(0.160, 0.335),
        xticks=[1.6e-5, 4.0e-5, 8.0e-5, 1.6e-4, 4.8e-4],
        xlabels=["1.6e-5", "4e-5", "8e-5", "1.6e-4", "4.8e-4"],
        yticks=[0.16, 0.20, 0.25, 0.32],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Frozen @teacher FKL (nats, log)", fontsize=8.8)
    ax.set_title("(d) FKL Switch at 8e-5: @teacher Snaps UP to F1", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.22)
    style_ax(ax, theme)

    # (e) Thinking-30B Switch M2 vs M0 on Shared @teacher Bank
    ax = axes[2, 0]
    m0_t30 = load_t30b_run("t30b-m0-vanilla-opd-rkl-1e6")
    m2_t30 = load_t30b_run("t30b-m2-s0-rkl-1e6-u110-to-opd")

    m0_rt, m0_ry = m0_t30["tea_rkl"]
    m0_ft, m0_fy = m0_t30["tea_fkl"]
    m2_rt, m2_ry = m2_t30["tea_rkl"]
    m2_ft, m2_fy = m2_t30["tea_fkl"]

    ax.axvline(1.1e-4, color=theme.gray, ls=":", lw=1.0)
    ax.plot(
        m0_rt[m0_rt >= 8e-6],
        m0_ry[m0_rt >= 8e-6],
        color=theme.teal,
        ls="-",
        lw=2.0,
        label=f"M0 @teacher RKL (→{m0_ry[-1]:.3f})",
    )
    ax.plot(
        m0_ft[m0_ft >= 8e-6],
        m0_fy[m0_ft >= 8e-6],
        color=theme.teal,
        ls="--",
        lw=1.9,
        label=f"M0 @teacher FKL (→{m0_fy[-1]:.3f})",
    )
    ax.plot(
        1.1e-4 + m2_rt[m2_rt >= 1e-6],
        m2_ry[m2_rt >= 1e-6],
        color=theme.coral,
        ls="-",
        lw=2.1,
        marker="o",
        ms=3.2,
        markevery=[0, -1],
        label=f"M2 RKL ({m2_ry[m2_rt >= 1e-6][0]:.3f}→{m2_ry[-1]:.3f})",
    )
    ax.plot(
        1.1e-4 + m2_ft[m2_ft >= 1e-6],
        m2_fy[m2_ft >= 1e-6],
        color=theme.coral,
        ls="--",
        lw=2.1,
        marker="s",
        ms=3.2,
        markevery=[0, -1],
        label=f"M2 FKL ({m2_fy[m2_ft >= 1e-6][0]:.3f}→{m2_fy[-1]:.3f})",
    )

    format_axes(
        ax,
        xlim=(7.5e-6, 2.5e-4),
        ylim=(0.455, 1.15),
        xticks=[8e-6, 2.4e-5, 6.4e-5, 1.1e-4, 2.2e-4],
        xlabels=["8e-6", "2.4e-5", "6.4e-5", "1.1e-4", "2.2e-4"],
        yticks=[0.48, 0.58, 0.72, 0.90, 1.10],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Shared @teacher KL (nats, log)", fontsize=8.8)
    ax.set_title("(e) T30B: M2 Snaps to M0 @teacher RKL & FKL", fontsize=8.7, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.18)
    style_ax(ax, theme)

    # (f) Thinking-30B 16K Truncation Rate & Benchmark Collapse vs. linear tau
    ax = axes[2, 1]
    m0_lt, m0_ly = m0_t30["len_trunc"]
    m2_lt, m2_ly = m2_t30["len_trunc"]
    m0_sm_t, m0_sm_y = rolling_mean(m0_lt, m0_ly * 100.0, window=11)
    m2_sm_t, m2_sm_y = rolling_mean(1.1e-4 + m2_lt, m2_ly * 100.0, window=11)

    m0_ood_d = load_ood3_metrics(models / "t30b-m0-vanilla-opd-rkl-1e6/evals/u220/ood3_thinking_32k/metrics.json")
    m2_ood_d = load_ood3_metrics(models / "t30b-m2-s0-rkl-1e6-u110-to-opd/evals/u110/ood3_thinking_32k/metrics.json")
    m0_ood_u220 = float(np.mean([m0_ood_d["ifeval"], m0_ood_d["gpqa"], m0_ood_d["lcb"]]))
    m2_ood_u220 = float(np.mean([m2_ood_d["ifeval"], m2_ood_d["gpqa"], m2_ood_d["lcb"]]))

    ax.axvline(1.1e-4, color=theme.gray, ls=":", lw=1.0)
    ax.axhline(26.71, color=theme.violet, ls="--", lw=1.8, label="M1 S0 (26.7%, Math5 62.1→61.2%)")
    ax.plot(m0_lt, m0_ly * 100.0, color=theme.teal, lw=0.7, alpha=0.25)
    ax.plot(
        m0_sm_t,
        m0_sm_y,
        color=theme.teal,
        ls="-",
        lw=2.1,
        label=f"M0 Online ({m0_ly[-20:].mean() * 100:.1f}%, OOD3 {m0_ood_u220:.1f}%)",
    )
    ax.plot(1.1e-4 + m2_lt, m2_ly * 100.0, color=theme.coral, lw=0.7, alpha=0.25)
    ax.plot(
        m2_sm_t,
        m2_sm_y,
        color=theme.coral,
        ls="-",
        lw=2.2,
        marker="o",
        ms=3.2,
        markevery=[0, -1],
        label=f"M2 M1→OPD ({m2_ly[-20:].mean() * 100:.1f}%, OOD3 {m2_ood_u220:.1f}%)",
    )

    format_axes(
        ax,
        log_x=False,
        log_y=False,
        xlim=(0.0, 2.28e-4),
        ylim=(18, 72),
        xticks=[0.0, 5.5e-5, 1.1e-4, 1.65e-4, 2.2e-4],
        xlabels=["0", "5.5e-5", "1.1e-4", "1.65e-4", "2.2e-4"],
        yticks=[20, 30, 40, 50, 60, 70],
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (linear; lr=1e-6)", fontsize=8.6)
    ax.set_ylabel("Online 16K length truncation (%)", fontsize=8.8)
    ax.set_title("(f) T30B: M2 Matches M0 Truncation, Math5 & OOD3", fontsize=8.6, fontweight="bold", pad=6)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left", labelspacing=0.20)
    style_ax(ax, theme)

    fig.suptitle(
        "Fig 3. Rollout-Specific Power-Law Rails & Rapid Reversible Rail-Hopping",
        fontsize=10.8,
        fontweight="bold",
        y=0.972,
    )
    caption = (
        "Rows 1–2: Inst (1.7B←4B, lr=1e-6) RKL reversible fork & FKL switch. "
        "Row 3: Thinking-30B (1.7B←30B, S=1, lr=1e-6, τ≤2.2e-4)\n"
        "100%-shared @teacher KL & 11-step rolling 16K truncation "
        f"(M2 erases M1: Math5 62.1%→57.4%, OOD3 {m2_ood_u220:.1f}% vs. M0 u220 {m0_ood_u220:.1f}%)."
    )
    dest = (out_dir or OUT_DIR) / "fig3_rollout_switch_rails"
    return save_figure(fig, dest, caption, caption_size=8.2, caption_y=0.012, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 3: Rollout-specific power-law rails and reversible switching", argv)


if __name__ == "__main__":
    raise SystemExit(main())
