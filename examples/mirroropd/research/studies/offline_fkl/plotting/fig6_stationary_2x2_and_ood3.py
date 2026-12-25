# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 6 of 6): Completed Stationary S=1 2x2 Matrix ({T, S0} x {FKL, RKL}) + Cross-Domain OOD3
  on Qwen3-1.7B-Inst <- Qwen3-4B-Inst (67,676 unique trajectories, B=64, reuse=1):
  (a) Math5 Strict s24K trajectories vs. offline step u in {0, 160, 320, 1058}: S0+RKL 1e-5 collapses
      transiently to 9.02% (64.1% rep) at u160 and self-recovers to 47.21% at u1058 under 100% static data.
  (b) Raw gradient variance trace tr(Sigma) (log scale, n=64 frozen panel) on training-matched banks:
      RKL sustains an 8x-19x higher gradient variance floor than FKL across both S0 and T banks.
  (c) Cross-domain OOD3 (IFEval Prompt-Strict, GPQA-Diamond, LCBv5) across stationary endpoints,
      WSD cooldown, and S0-Warm->OPD: exposes u160 stop-rate collapse (GPQA 3.2%, LCB 14.2%) and recovery.
- Semantics: Strictly <=4 semantic hues from fvstyle paper palette (vteal, vorange, vcoral, vviolet)
  + neutral gray/mist.
- Geometry: 1x3 grid, figsize=(14.4, 4.65), audited via fv.audit(fig).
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
    analyses_root,
    load_math5_strict,
    load_ood3_metrics,
    models_root,
)


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")
    mroot = models_root()
    aroot = analyses_root()

    u0_strict = 36.79
    steps_a = [0, 160, 320, 1058]

    def _get_curve(model_name: str, ckpts: list[int]) -> list[float]:
        ys = [u0_strict]
        for u in ckpts:
            sp = mroot / model_name / "evals" / f"u{u}" / "math5_n32" / "results" / "scores.jsonl"
            if not sp.is_file():
                sp = mroot / model_name / "evals" / f"u{u}" / "math5_n32" / "scores.jsonl"
            st, _ = load_math5_strict(sp)
            ys.append(st)
        return ys

    c_s0_fkl_1e6 = _get_curve("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", [160, 320, 1058])
    c_s0_rkl_1e6 = _get_curve("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6", [160, 320, 1058])
    c_s0_fkl_1e5 = _get_curve("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", [160, 320, 1058])
    c_s0_rkl_1e5 = _get_curve("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5", [160, 320, 1058])
    c_t_fkl_1e5 = _get_curve("offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", [160, 320, 1058])
    c_t_rkl_1e5 = _get_curve("offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5", [160, 320, 1058])

    d_s0_fkl = json.loads(
        (aroot / "offline-fkl-inst-s0-diagnostics" / "coherence_heldout_results.json").read_text(encoding="utf-8")
    )
    d_s0_rkl = json.loads(
        (aroot / "offline-rkl-inst-s0-diagnostics" / "coherence_heldout_results.json").read_text(encoding="utf-8")
    )
    d_t_rkl = json.loads(
        (
            mroot / "offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5" / "diagnostics" / "coherence_heldout_results.json"
        ).read_text(encoding="utf-8")
    )

    steps_b = [160, 320, 640, 960, 1058]
    v_s0_fkl_1e6 = [d_s0_fkl[f"s0_1e6_u{u}__initial__fkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_fkl_1e5 = [d_s0_fkl[f"s0_1e5_u{u}__initial__fkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_rkl_1e6 = [d_s0_rkl[f"s0_rkl_1e6_u{u}__initial__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_rkl_1e5 = [d_s0_rkl[f"s0_rkl_1e5_u{u}__initial__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_t_rkl_1e5 = [d_t_rkl[f"t_rkl_1e5_u{u}__teacher__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]

    ood_specs = (
        ("S0-RKL\n1e-6", mroot / "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6/evals/u1058/ood3/results/metrics.json"),
        (
            "S0-RKL\n1e-5 u160",
            mroot / "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/evals/u160/ood3/results/metrics.json",
        ),
        ("S0-RKL\n1e-5", mroot / "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        ("T-FKL\n1e-5", mroot / "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        ("T-RKL\n1e-5", mroot / "offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        (
            "WSD\ncd98",
            mroot / "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5-wsd-cd98/evals/u1058/ood3/results/metrics.json",
        ),
        ("S0→OPD\nu320", mroot / "inst-warmup-s0-u960-to-opd-rkl-r16-u320/evals/u320/all/metrics.json"),
    )
    ood_labels = [s[0] for s in ood_specs]
    ood_vals = [load_ood3_metrics(s[1]) for s in ood_specs]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.75), constrained_layout=False)
    fig.subplots_adjust(left=0.052, right=0.985, top=0.845, bottom=0.195, wspace=0.25)

    # (a) Stationary S=1 2x2 Math5 Strict
    ax = axes[0]
    ax.plot(
        steps_a, c_s0_fkl_1e6, "-o", color=theme.teal, lw=2.0, ms=4.8, label=f"S0+FKL 1e-6 ({c_s0_fkl_1e6[-1]:.1f}%)"
    )
    ax.plot(
        steps_a, c_s0_rkl_1e6, "--s", color=theme.violet, lw=2.0, ms=4.6, label=f"S0+RKL 1e-6 ({c_s0_rkl_1e6[-1]:.1f}%)"
    )
    ax.plot(
        steps_a,
        c_s0_fkl_1e5,
        "-^",
        color=theme.teal,
        lw=1.5,
        ms=4.4,
        alpha=0.65,
        label=f"S0+FKL 1e-5 ({c_s0_fkl_1e5[-1]:.1f}%)",
    )
    ax.plot(steps_a, c_s0_rkl_1e5, "-D", color=theme.coral, lw=2.3, ms=5.4, zorder=6, label="S0+RKL 1e-5 (9.0→47.2%)")
    ax.plot(
        steps_a, c_t_fkl_1e5, "-P", color=theme.orange, lw=1.7, ms=4.8, label=f"T+FKL 1e-5 ({c_t_fkl_1e5[-1]:.1f}%)"
    )
    ax.plot(steps_a, c_t_rkl_1e5, "--X", color=theme.gray, lw=1.7, ms=4.8, label=f"T+RKL 1e-5 ({c_t_rkl_1e5[-1]:.1f}%)")

    ax.annotate(
        "Static S=1 collapse:\n9.02% (64% rep) → +38 pp",
        xy=(160, c_s0_rkl_1e5[1]),
        xytext=(330, 23.0),
        fontsize=7.6,
        color=theme.coral,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=theme.coral, lw=1.0, connectionstyle="arc3,rad=0.14"),
    )
    format_axes(
        ax,
        log_x=False,
        log_y=False,
        xlim=(-40, 1110),
        ylim=(2, 60),
        xticks=[0, 160, 320, 640, 1058],
        yticks=[10, 20, 30, 40, 50, 60],
    )
    ax.set_xlabel("Stationary offline step u (B=64, S=1)", fontsize=8.8)
    ax.set_ylabel("Held-out Math5 Strict s24K (%)", fontsize=8.8)
    ax.set_title("(a) Stationary S=1 2×2: Math5 Strict", fontsize=9.4, fontweight="bold", pad=7)
    ax.legend(fontsize=7.3, loc="lower right", frameon=False, labelspacing=0.22)
    style_ax(ax, theme)

    # (b) Stationary S=1 Gradient Variance Floor (log scale)
    ax = axes[1]
    ax.plot(steps_b, v_s0_fkl_1e5, "-^", color=theme.teal, lw=2.0, ms=4.8, label="S0-FKL 1e-5 (59–68)")
    ax.plot(steps_b, v_s0_fkl_1e6, "--o", color=theme.teal, lw=1.6, ms=4.5, alpha=0.72, label="S0-FKL 1e-6 (77–104)")
    ax.plot(steps_b, v_s0_rkl_1e6, "-s", color=theme.violet, lw=2.0, ms=4.8, label="S0-RKL 1e-6 (778–1168)")
    ax.plot(steps_b, v_s0_rkl_1e5, "-D", color=theme.coral, lw=2.1, ms=5.0, label="S0-RKL 1e-5 (662–1144)")
    ax.plot(steps_b, v_t_rkl_1e5, "--X", color=theme.orange, lw=1.9, ms=5.0, label="T-RKL 1e-5 (458–7413)")

    ax.axhspan(55, 110, color=theme.teal, alpha=0.09)
    ax.axhspan(450, 1250, color=theme.coral, alpha=0.08)
    ax.text(620, 205, "8×–19× RKL variance floor\n(100% static, S=1)", fontsize=7.8, color=theme.ink, ha="center")
    format_axes(ax, log_x=False, log_y=True, xlim=(115, 1105), ylim=(35, 14000), xticks=steps_b)
    ax.set_xlabel("Stationary offline step u (B=64, S=1)", fontsize=8.8)
    ax.set_ylabel("Gradient variance trace tr(Σ) [log]", fontsize=8.8)
    ax.set_title("(b) Gradient Variance Floor (n=64 Frozen)", fontsize=9.4, fontweight="bold", pad=7)
    ax.legend(fontsize=7.3, loc="upper right", frameon=False, labelspacing=0.22)
    style_ax(ax, theme)

    # (c) Cross-Domain OOD3 (Stop-Strict accuracy, matching Panel (a)'s natural-stop convention)
    ax = axes[2]
    x = np.arange(len(ood_labels))
    w = 0.26
    ifevals = [v["ifeval_strict"] for v in ood_vals]
    gpqas = [v["gpqa_strict"] for v in ood_vals]
    lcbs = [v["lcb_strict"] for v in ood_vals]

    ax.bar(x - w, ifevals, width=w, color=theme.violet, label="IFEval (stop-strict)")
    ax.bar(x, gpqas, width=w, color=theme.orange, label="GPQA-D (stop-strict)")
    ax.bar(x + w, lcbs, width=w, color=theme.teal, label="LCBv5 (stop-strict)")

    ax.axhline(69.87, color=theme.violet, ls=":", lw=1.0, alpha=0.6)
    u160_d = ood_vals[1]
    ax.annotate(
        f"u160 stop collapse:\nGPQA {u160_d['gpqa_strict']:.1f}% (stop {u160_d['gpqa_stop']:.1f}%)\n"
        f"LCB {u160_d['lcb_strict']:.1f}% (stop {u160_d['lcb_stop']:.1f}%)",
        xy=(1.0, u160_d["gpqa_strict"] + 1.5),
        xytext=(1.75, 74.5),
        fontsize=6.9,
        color=theme.coral,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=theme.coral, lw=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=theme.coral, lw=0.95, connectionstyle="arc3,rad=0.14"),
    )
    format_axes(
        ax,
        log_x=False,
        log_y=False,
        xlim=(-0.55, len(ood_labels) - 0.45),
        ylim=(0, 88),
        xticks=list(x),
        xlabels=ood_labels,
        yticks=[0, 20, 40, 60, 80],
    )
    ax.tick_params(axis="x", labelsize=7.3)
    ax.set_ylabel("OOD3 stop-strict accuracy (%)", fontsize=8.8)
    ax.set_title("(c) Cross-Domain OOD3 (Stop-Strict) & Recovery", fontsize=9.2, fontweight="bold", pad=7)
    ax.legend(fontsize=7.2, loc="upper right", frameon=False, ncol=1, labelspacing=0.18)
    style_ax(ax, theme)

    fig.suptitle(
        "Fig 6. Stationary S=1 2×2 Matrix ({T, S0} × {FKL, RKL}): Math5, Variance Floor & Cross-Domain OOD3",
        fontsize=10.6,
        fontweight="bold",
        y=0.955,
    )
    caption = (
        "Qwen3-1.7B-Inst ← 4B-Inst (67,676 unique trajectories, B=64, S=1): completed 2×2 Math5 Strict s24K, "
        "8×–19× RKL gradient variance floor, and stop-strict OOD3 (u1058 except S0-RKL 1e-5 u160 & S0→OPD u320)."
    )
    dest = (out_dir or OUT_DIR) / "fig6_stationary_2x2_and_ood3"
    return save_figure(fig, dest, caption, caption_size=8.2, caption_y=0.015, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 6: Stationary S=1 2x2 matrix and cross-domain OOD3", argv)


if __name__ == "__main__":
    raise SystemExit(main())
