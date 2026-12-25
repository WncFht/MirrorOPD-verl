# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 2 of 6): Stitch Warmup -> Online OPD trajectories on true cumulative LR time
  tau = sum(eta_s) and causally decompose the handoff jump into bank shift vs. loss switch:
  (a) Inst Per-Token RKL vs. tau: lr=1e-5 warmup uses 10x more LR time (tau=9.6e-3 vs. Cold 9.4e-4);
      post-OPD (lr=1e-6, u=304, Delta_tau=3.0e-4) plunges vertically yet ends ABOVE Cold's tau-rail.
  (b) Inst Sequence-Sum KL (~E[T]*E[ell_R]) vs. tau: Cold R1/F1 resume sequence power laws after u16;
      S0-Warm suffers a 7.1x bank-switch spike (410->2922 nats) vs. T-Warm's 1.4x (1132->1614).
  (c) T30B Pure Bank-Switch Control (RKL -> RKL, constant lr=1e-6, ZERO loss change): both M1->M2
      (S0->Cur, +24%) and M0->M3 (Cur->S0, +9%, snapping onto M1) jump UP at tau=1.1e-4.
  (d) Base Converse Control (FIXED @teacher bank, loss switch FKL -> RKL): RKL drops -30% with NO
      upward jump; Weak vs. Strong share one shifted @teacher trend (alpha~=0.20), split by EOS.
- Semantics: 4 semantic hues (fvstyle paper palette: vteal, vorange, vcoral, vviolet) + neutral gray/mist.
- Geometry: 2x2 grid, figsize=(8.1, 7.35), audited with fv.audit(fig) == [].
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.core.plotting import apply_paper_style, format_axes, save_figure, style_ax
from examples.mirroropd.research.studies.offline_fkl.plotting import OUT_DIR, run_figure_cli
from examples.mirroropd.research.studies.offline_fkl.plotting._data import (
    fit_powerlaw,
    load_offline_tau_binned,
    load_opd_tok_seq_tau,
    load_s1_binned,
    load_verl_series,
    models_root,
    runs_root,
)


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")
    models, runs = models_root(), runs_root()

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 7.35), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.896, bottom=0.132, wspace=0.30, hspace=0.41)

    s0w_off_t, s0w_off_tok, s0w_off_seq = load_offline_tau_binned(
        "offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", "train_rkl_diag", u_min=16, u_max=960
    )
    tw_off_t, tw_off_tok, tw_off_seq = load_offline_tau_binned(
        "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", "train_rkl_diag", u_min=16, u_max=960
    )
    semi1_t, semi1_tok, _ = load_offline_tau_binned(
        "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6", "train_rkl_diag", u_min=16, u_max=1058
    )
    s0w_opd_t, s0w_opd_tok, s0w_opd_seq = load_opd_tok_seq_tau(
        models / "inst-warmup-s0-u960-to-opd-rkl-r16-u320" / "metrics.jsonl", lr=1e-6, tau_offset=9.6e-3
    )
    tw_opd_t, tw_opd_tok, tw_opd_seq = load_opd_tok_seq_tau(
        models / "inst-warmup-t-u960-to-opd-rkl-r16-u320" / "metrics.jsonl", lr=1e-6, tau_offset=9.6e-3
    )
    r1_t, r1_tok, r1_seq = load_opd_tok_seq_tau(
        runs / "qwen-full-kl-b256-r16-960u-20261204" / "qwen4bi-rkl-full-b256-r16" / "metrics.jsonl", lr=1e-6
    )
    f1_t, _, f1_seq = load_opd_tok_seq_tau(
        runs / "qwen-full-kl-b256-r16-960u-20261204" / "qwen4bi-fkl-full-b256-r16" / "metrics.jsonl", lr=1e-6
    )

    # (a) Inst Per-Token RKL vs. tau
    ax = axes[0, 0]
    ax.axvline(9.6e-3, color=theme.gray, ls=":", lw=1.0, alpha=0.85)
    mr1 = r1_t >= 1.6e-5
    a_r1, b_r1, _ = fit_powerlaw(r1_t[mr1], r1_tok[mr1], x_min=1.6e-5)
    t_ext = np.array([9.44e-4, 1.05e-2])
    y_ext = np.exp(b_r1 - a_r1 * np.log(t_ext))

    s0w_jump = (s0w_opd_tok[0] / s0w_off_tok[-1] - 1.0) * 100.0
    tw_jump = (tw_opd_tok[0] / tw_off_tok[-1] - 1.0) * 100.0

    ax.plot(r1_t[mr1], r1_tok[mr1], color=theme.coral, ls="-", lw=2.0, label=f"Cold OPD 1e-6 (α={a_r1:.2f})")
    ax.plot(t_ext, y_ext, color=theme.coral, ls=":", lw=1.8, label=f"Cold τ-extrap. (→{y_ext[-1]:.3f})")
    ax.plot(semi1_t, semi1_tok, color=theme.violet, ls="--", lw=1.7, label="Semi-OPD S0 (51.5%)")

    ax.plot(s0w_off_t, s0w_off_tok, color=theme.orange, ls="--", lw=1.6, alpha=0.85)
    ax.plot(
        [s0w_off_t[-1], s0w_opd_t[0]], [s0w_off_tok[-1], s0w_opd_tok[0]], color=theme.orange, ls=":", lw=1.2, alpha=0.85
    )
    ax.plot(
        s0w_opd_t,
        s0w_opd_tok,
        color=theme.orange,
        ls="-",
        lw=2.3,
        marker="o",
        ms=3.4,
        markevery=[0, -1],
        label=f"S0-FKL→OPD ({s0w_jump:+.0f}%→{s0w_opd_tok[-1]:.3f})",
    )

    ax.plot(tw_off_t, tw_off_tok, color=theme.teal, ls="--", lw=1.6, alpha=0.85)
    ax.plot([tw_off_t[-1], tw_opd_t[0]], [tw_off_tok[-1], tw_opd_tok[0]], color=theme.teal, ls=":", lw=1.2, alpha=0.85)
    ax.plot(
        tw_opd_t,
        tw_opd_tok,
        color=theme.teal,
        ls="-",
        lw=2.3,
        marker="s",
        ms=3.2,
        markevery=[0, -1],
        label=f"T-FKL→OPD ({tw_jump:+.0f}%→{tw_opd_tok[-1]:.3f})",
    )

    format_axes(
        ax,
        xlim=(1.3e-5, 1.8e-2),
        ylim=(0.145, 0.96),
        xticks=[1.6e-5, 1.6e-4, 1.6e-3, 1.0e-2],
        xlabels=["1.6e-5", "1.6e-4", "1.6e-3", "1e-2"],
        yticks=[0.16, 0.22, 0.32, 0.50, 0.80],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; handoff 9.6e-3)", fontsize=8.4)
    ax.set_ylabel("Inst→4B Per-Token RKL (nats, log)", fontsize=8.8)
    ax.set_title("(a) Inst Token RKL vs. τ: Warmup Trails Cold τ-Rail", fontsize=8.6, fontweight="bold", pad=6)
    ax.legend(fontsize=8.3, frameon=False, loc="upper left", labelspacing=0.18)
    style_ax(ax, theme)

    # (b) Inst Sequence-Sum KL vs. tau
    ax = axes[0, 1]
    ax.axvline(9.6e-3, color=theme.gray, ls=":", lw=1.0, alpha=0.85)
    mf1 = f1_t >= 1.6e-5
    a_r1s, b_r1s, _ = fit_powerlaw(r1_t[mr1], r1_seq[mr1], x_min=1.6e-5)
    a_f1s, _, _ = fit_powerlaw(f1_t[mf1], f1_seq[mf1], x_min=1.6e-5)
    y_ext_s = np.exp(b_r1s - a_r1s * np.log(t_ext))

    s0w_seq_mult = s0w_opd_seq[0] / s0w_off_seq[-1]
    tw_seq_mult = tw_opd_seq[0] / tw_off_seq[-1]

    ax.plot(f1_t[mf1], f1_seq[mf1], color=theme.violet, ls="--", lw=1.7, label=f"Cold F1 Online (α={a_f1s:.2f})")
    ax.plot(r1_t[mr1], r1_seq[mr1], color=theme.coral, ls="-", lw=2.0, label=f"Cold R1 Online (α={a_r1s:.2f})")
    ax.plot(t_ext, y_ext_s, color=theme.coral, ls=":", lw=1.8, label=f"Cold R1 τ-extrap. (→{y_ext_s[-1]:.0f})")

    ax.plot(s0w_off_t, s0w_off_seq, color=theme.orange, ls="--", lw=1.5, alpha=0.85)
    ax.plot(
        [s0w_off_t[-1], s0w_opd_t[0]], [s0w_off_seq[-1], s0w_opd_seq[0]], color=theme.orange, ls=":", lw=1.2, alpha=0.85
    )
    ax.plot(
        s0w_opd_t,
        s0w_opd_seq,
        color=theme.orange,
        ls="-",
        lw=2.3,
        marker="o",
        ms=3.4,
        markevery=[0, -1],
        label=f"S0-Warm→OPD ({s0w_seq_mult:.1f}×→{s0w_opd_seq[-1]:.0f})",
    )

    ax.plot(tw_off_t, tw_off_seq, color=theme.teal, ls="--", lw=1.5, alpha=0.85)
    ax.plot([tw_off_t[-1], tw_opd_t[0]], [tw_off_seq[-1], tw_opd_seq[0]], color=theme.teal, ls=":", lw=1.2, alpha=0.85)
    ax.plot(
        tw_opd_t,
        tw_opd_seq,
        color=theme.teal,
        ls="-",
        lw=2.3,
        marker="s",
        ms=3.2,
        markevery=[0, -1],
        label=f"T-Warm→OPD ({tw_seq_mult:.1f}×→{tw_opd_seq[-1]:.0f})",
    )

    format_axes(
        ax,
        xlim=(1.3e-5, 1.8e-2),
        ylim=(340, 22000),
        xticks=[1.6e-5, 1.6e-4, 1.6e-3, 1.0e-2],
        xlabels=["1.6e-5", "1.6e-4", "1.6e-3", "1e-2"],
        yticks=[400, 800, 1600, 3200, 6400, 12800],
        yfmt="%d",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; handoff 9.6e-3)", fontsize=8.4)
    ax.set_ylabel("Sequence-sum RKL ≈ E[T]·E[ℓ_R] (nats, log)", fontsize=8.8)
    ax.set_title(
        f"(b) Inst Seq KL vs. τ: {s0w_seq_mult:.1f}× Bank Spike & Vertical Cliff",
        fontsize=8.5,
        fontweight="bold",
        pad=6,
    )
    ax.legend(fontsize=8.3, frameon=False, loc="upper left", labelspacing=0.18)
    style_ax(ax, theme)

    # (c) T30B Pure Bank-Switch Control (RKL -> RKL, lr=1e-6)
    ax = axes[1, 0]
    ax.axvline(1.1e-4, color=theme.gray, ls=":", lw=1.0, alpha=0.85)
    m0_t, m0_y = load_s1_binned("t30b-m0-vanilla-opd-rkl-1e6", lr=1e-6, tau_offset=0.0, bin_size=8, u_min=8)
    m2_t, m2_y = load_s1_binned("t30b-m2-s0-rkl-1e6-u110-to-opd", lr=1e-6, tau_offset=1.1e-4, bin_size=8, u_min=1)
    m1_t, m1_y, _ = load_offline_tau_binned("t30b-m1-s0-rkl-1e6", "train_rkl_diag", bin_size=8, u_min=8, u_max=220)
    m3_rows = sorted(
        (
            json.loads(line)
            for line in (models / "t30b-m3-opd-u110-to-s0-rkl-1e6" / "metrics.jsonl").open(encoding="utf-8")
            if line.strip()
        ),
        key=lambda r: int(r["step"]),
    )
    m3_t_list = [1.11e-4]
    m3_y_list = [float(m3_rows[0]["train_rkl_diag"])]
    for st in range(112, 221, 8):
        ch = [r for r in m3_rows if st <= int(r["step"]) <= min(st + 7, 220)]
        if ch:
            m3_t_list.append(float(np.mean([int(r["step"]) * 1e-6 for r in ch])))
            m3_y_list.append(float(np.mean([float(r["train_rkl_diag"]) for r in ch])))
    m3_t, m3_y = np.asarray(m3_t_list, float), np.asarray(m3_y_list, float)
    m1_110 = float(np.interp(1.1e-4, m1_t, m1_y))
    m0_110 = float(np.interp(1.1e-4, m0_t, m0_y))

    m2_jump = (m2_y[0] / m1_110 - 1.0) * 100.0
    m3_jump = (m3_y[0] / m0_110 - 1.0) * 100.0
    ax.plot(m0_t, m0_y, color=theme.coral, ls="-", lw=2.0, label="M0 Online RKL (flat ~0.27)")
    ax.plot(m1_t, m1_y, color=theme.teal, ls="--", lw=2.0, label=f"M1 Static S0 (→{m1_y[-1]:.3f})")
    ax.plot([1.1e-4, m2_t[0]], [m1_110, m2_y[0]], color=theme.orange, ls=":", lw=1.4)
    ax.plot(
        m2_t,
        m2_y,
        color=theme.orange,
        ls="-",
        lw=2.2,
        marker="o",
        ms=3.3,
        markevery=[0, -1],
        label=f"M1→M2 (S0→Cur: {m2_jump:+.0f}%↑)",
    )
    ax.plot([1.1e-4, m3_t[0]], [m0_110, m3_y[0]], color=theme.violet, ls=":", lw=1.4)
    ax.plot(
        m3_t,
        m3_y,
        color=theme.violet,
        ls="-",
        lw=2.2,
        marker="s",
        ms=3.2,
        markevery=[0, -1],
        label=f"M0→M3 (Cur→S0: {m3_jump:+.0f}%↑→M1)",
    )

    format_axes(
        ax,
        xlim=(1.0e-5, 2.5e-4),
        ylim=(0.185, 0.380),
        xticks=[1.6e-5, 4.0e-5, 1.1e-4, 2.2e-4],
        xlabels=["1.6e-5", "4.0e-5", "1.1e-4", "2.2e-4"],
        yticks=[0.20, 0.23, 0.27, 0.32],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6, switch 1.1e-4)", fontsize=8.3)
    ax.set_ylabel("T30B Per-Token RKL (nats, log)", fontsize=8.8)
    ax.set_title("(c) T30B Pure Bank Switch (RKL→RKL): Both Jump UP", fontsize=8.5, fontweight="bold", pad=6)
    ax.legend(fontsize=8.3, frameon=False, loc="upper left", labelspacing=0.18)
    style_ax(ax, theme)

    # (d) Base Fixed @teacher Converse Control (FKL -> RKL)
    ax = axes[1, 1]
    bw1_t, bw1_y, _ = load_offline_tau_binned("offline-full-fkl-qwen3-1.7b-base-4x-lr1e6", "train_rkl_diag", u_min=16)
    bw5_t, bw5_y, _ = load_offline_tau_binned(
        "offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", "train_rkl_diag", u_min=16, u_max=220
    )
    a0_u, a0_y = load_verl_series("exp2-b3-a0p00-wd0-r16-u160-s1", "eval/rkl/public_teacher/all/question_mean")
    a1_u, a1_y = load_verl_series("exp2-b3-a1p00-wd0-r16-u160-s1", "eval/rkl/public_teacher/all/question_mean")

    m_b1 = (bw1_t >= 1.15e-4) & (bw1_t <= 2.3e-3)
    m_b5 = (bw5_t >= 1.15e-4) & (bw5_t <= 2.3e-3)
    ax.axvspan(4.8e-4, 1.6e-3, color=theme.gray, alpha=0.12, zorder=0)
    ax.plot(bw1_t[m_b1], bw1_y[m_b1], color=theme.orange, ls="--", lw=1.7, label="Base Offline T-FKL master (@T RKL)")
    ax.plot(bw5_t[m_b5], bw5_y[m_b5], color=theme.orange, ls="--", lw=1.7)

    t_join = np.array([1.76e-4, 1.85e-3])
    s_join = np.log(a1_y[-1] / a0_y[-1]) / np.log(1.76e-3 / 3.20e-4)
    y_join = a0_y[-1] * (t_join / 3.20e-4) ** s_join
    ax.plot(t_join, y_join, color=theme.gray, ls=":", lw=1.5, label=f"Online-OPD @T trend (α≈{-s_join:.2f})")

    ax.plot(
        1.6e-4 + a0_u * 1e-6,
        a0_y,
        color=theme.coral,
        ls="-",
        lw=2.2,
        marker="o",
        ms=3.2,
        markevery=[0, -1],
        label="Weak→OPD (-34%, Stop 0.4%)",
    )
    ax.plot(
        1.6e-3 + a1_u * 1e-6,
        a1_y,
        color=theme.teal,
        ls="-",
        lw=2.2,
        marker="s",
        ms=3.2,
        markevery=[0, -1],
        label="Strong→OPD (-26%, Stop 66%)",
    )

    format_axes(
        ax,
        xlim=(1.1e-4, 2.5e-3),
        ylim=(0.31, 1.55),
        xticks=[1.6e-4, 3.2e-4, 6.4e-4, 1.6e-3],
        xlabels=["1.6e-4", "3.2e-4", "6.4e-4", "1.6e-3"],
        yticks=[0.35, 0.50, 0.72, 1.05, 1.45],
        yfmt="%.2f",
    )
    ax.set_xlabel("Cumulative LR time τ = Σ η_s (log)", fontsize=8.8)
    ax.set_ylabel("Base Fixed @teacher RKL (nats, log)", fontsize=8.8)
    ax.set_title("(d) Base Fixed @T (FKL→RKL): Drops -30%, No Up-Jump", fontsize=8.5, fontweight="bold", pad=6)
    ax.legend(fontsize=8.3, frameon=False, loc="upper right", labelspacing=0.18)
    style_ax(ax, theme)

    fig.suptitle(
        "Fig 2. Stitched Warmup → OPD on Cumulative LR Time τ & Bank-Switch Handoff Jump",
        fontsize=10.5,
        fontweight="bold",
        y=0.962,
    )
    caption = (
        "Top (Inst, τ=Ση_s): 1e-5 warmup uses 10× more LR time than Cold 1e-6; "
        "post-OPD (Δτ=3e-4) plunges vertically yet stays ABOVE Cold's τ-rail.\n"
        "Bottom: (c) Pure bank switch (RKL→RKL, same LR) jumps UP both ways; "
        "(d) Fixed bank + FKL→RKL drops -30%—bank shift causes the jump."
    )
    dest = (out_dir or OUT_DIR) / "fig2_stitched_warmup_and_handoff"
    return save_figure(fig, dest, caption, caption_size=8.2, caption_y=0.012, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 2: Stitched warmup to OPD and bank-switch handoff", argv)


if __name__ == "__main__":
    raise SystemExit(main())
