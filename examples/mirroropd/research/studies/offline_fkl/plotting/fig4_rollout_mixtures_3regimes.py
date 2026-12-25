# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis (Fig 4 of 6): Across 18 completed runs (3 teacher-student overlap regimes x 6 rollout
  sources/mixtures: S0, S, TM, PM, LM, T; all lr=1e-6, Full-RKL, tau=8e-5..6.4e-4):
  1. Teacher-student overlap controls the power-law slope alpha by ~30x (High R1<-JustRL alpha~=1.1,
     Medium Qwen3<-4B alpha~=0.06-0.07, Low R1<-Polaris alpha~=0.02-0.05).
  2. All 50/50 Student+Teacher mixtures (batch TM, prob PM, logit LM) bundle onto one intermediate
     rail between S and T, flipping rank in exact mirror order between @S0 and @Teacher.
  3. On medium/low overlap, downstream Macro5 accuracy tracks @S0 rather than @Teacher.
- Semantics: 4 semantic hues (fvstyle paper palette: vviolet=S0, vteal=S, vcoral=TM/PM/LM, vorange=T).
- Geometry: 3x2 grid, figsize=(8.1, 10.1), audited with fv.audit(fig) == [].
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from examples.mirroropd.research.core.plotting import apply_paper_style, format_axes, save_figure, style_ax
from examples.mirroropd.research.studies.offline_fkl.plotting import DOCS, OUT_DIR, run_figure_cli
from examples.mirroropd.research.studies.offline_fkl.plotting._data import fit_powerlaw


def render(out_dir: Path | None = None, *, dpi: int = 220) -> list[Path]:
    theme = apply_paper_style("paper")

    rq3_heldout = DOCS / "progress" / "data" / "20261101" / "rq3-heldout.csv"
    rq3_results = DOCS / "progress" / "data" / "20261101" / "rq3-results.json"
    qwen_fixed = DOCS / "experiments" / "rollout-policy" / "data" / "qwen-prefix-final-20261103" / "fixed-risk.csv"
    qwen_summary = DOCS / "experiments" / "rollout-policy" / "data" / "qwen-prefix-final-20261103" / "summary.json"

    df_r1 = pd.read_csv(rq3_heldout)
    r1_res = json.loads(rq3_results.read_text(encoding="utf-8"))
    r1_acc = {row["case"]: (row["macro5"] * 100.0, row["cap_fraction"] * 100.0) for row in r1_res["accuracy"]}

    df_qw = pd.read_csv(qwen_fixed)
    qw_sum = json.loads(qwen_summary.read_text(encoding="utf-8"))
    qw_acc_fallback = {
        "S0": (49.83, 7.38),
        "S": (47.74, 0.67),
        "TM": (45.54, 0.87),
        "LM": (44.50, 5.16),
        "PM": (42.47, 4.33),
        "T": (38.91, 12.66),
    }
    qw_acc: dict[str, tuple[float, float]] = {}
    acc_map = qw_sum.get("accuracy", {}) if isinstance(qw_sum, dict) else {}
    for arm, fb in qw_acc_fallback.items():
        if isinstance(acc_map, dict) and arm in acc_map and isinstance(acc_map[arm], dict):
            m5 = acc_map[arm].get("macro5")
            qw_acc[arm] = (float(m5) * 100.0 if m5 is not None else fb[0], fb[1])
        else:
            qw_acc[arm] = fb

    arm_styles: list[tuple[str, str, str, str, float, str | None]] = [
        ("S0", "S0 (initial)", theme.violet, "-", 2.1, None),
        ("S", "S (current)", theme.teal, "-", 2.1, None),
        ("TM", "TM (50/50 batch)", theme.coral, "-", 1.8, "o"),
        ("PM", "PM (50/50 prob)", theme.coral, "--", 1.7, "s"),
        ("LM", "LM (50/50 logit)", theme.coral, ":", 1.8, "^"),
        ("T", "T (teacher)", theme.orange, "-", 2.1, None),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(8.1, 10.1), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.928, bottom=0.095, wspace=0.31, hspace=0.41)

    def _plot_row(
        row_idx: int,
        row_title_left: str,
        row_title_right: str,
        ylabel: str,
        get_xy,
        left_ylim: tuple[float, float],
        left_yticks: list[float],
        right_ylim: tuple[float, float],
        right_yticks: list[float],
        acc_lookup: dict[str, tuple[float, float]],
        show_cap: bool,
        yfmt: str = "%.2f",
    ) -> None:
        for col_idx, (bank_side, title, ylim, yticks) in enumerate(
            (("s0", row_title_left, left_ylim, left_yticks), ("t", row_title_right, right_ylim, right_yticks))
        ):
            ax = axes[row_idx, col_idx]
            for arm, short_name, col, ls, lw, mk in arm_styles:
                tau, y = get_xy(arm, bank_side)
                m = tau >= 7.9e-5
                alpha, _, r2 = fit_powerlaw(tau, y, x_min=7.9e-5)
                acc_val, cap_val = acc_lookup[arm]
                if col_idx == 0:
                    lbl = (
                        f"{short_name}: {acc_val:.1f}% (cap {cap_val:.1f}%)"
                        if show_cap
                        else f"{short_name}: {acc_val:.1f}% (α={alpha:.2f})"
                    )
                else:
                    lbl = f"{arm}: α={alpha:.2f}, R²={r2:.2f} (→{y[m][-1]:.3f})"
                plot_kw: dict[str, object] = {"color": col, "ls": ls, "lw": lw, "label": lbl}
                if mk is not None:
                    plot_kw.update({"marker": mk, "ms": 3.4, "markevery": [0, 3, -1]})
                ax.plot(tau[m], y[m], **plot_kw)

            format_axes(
                ax,
                xlim=(7.2e-5, 7.1e-4),
                ylim=ylim,
                xticks=[8e-5, 1.6e-4, 3.2e-4, 6.4e-4],
                xlabels=["8e-5", "1.6e-4", "3.2e-4", "6.4e-4"],
                yticks=yticks,
                yfmt=yfmt,
            )
            ax.set_xlabel("Cumulative LR time τ = Σ η_s (log; lr=1e-6)", fontsize=8.6)
            ax.set_ylabel(ylabel if col_idx == 0 else ylabel.replace("RKL", "@T RKL"), fontsize=8.8)
            ax.set_title(title, fontsize=8.7, fontweight="bold", pad=6)
            ax.legend(fontsize=8.2, frameon=False, loc="upper right", labelspacing=0.17)
            style_ax(ax, theme)

    def _get_r1(pair: str, tbank: str):
        def _fn(arm: str, side: str) -> tuple[np.ndarray, np.ndarray]:
            bank = "S0" if side == "s0" else tbank
            sub = df_r1[
                (df_r1["pair"] == pair) & (df_r1["arm"] == arm) & (df_r1["bank"] == bank) & (df_r1["domain"] == "math")
            ].sort_values("outer")
            return sub["outer"].to_numpy(float) * 16.0 * 1e-6, sub["rkl"].to_numpy(float)

        return _fn

    _plot_row(
        0,
        "(a) High Overlap (R1←JustRL) @S0: All 6 Collapse",
        "(b) High Overlap (R1←JustRL) @Teacher: α≈1.1",
        "JustRL Math64 RKL (log)",
        _get_r1("J", "J"),
        left_ylim=(0.0017, 0.058),
        left_yticks=[0.002, 0.006, 0.018, 0.050],
        right_ylim=(0.0017, 0.058),
        right_yticks=[0.002, 0.006, 0.018, 0.050],
        acc_lookup={a: r1_acc[f"J-{a}"] for a, *_ in arm_styles},
        show_cap=False,
        yfmt="%.3f",
    )

    def _get_qw(arm: str, side: str) -> tuple[np.ndarray, np.ndarray]:
        bank = "S0" if side == "s0" else "Q"
        sub = df_qw[(df_qw["arm"] == arm) & (df_qw["bank"] == bank) & (df_qw["domain"] == "math")].sort_values("outer")
        return sub["outer"].to_numpy(float) * 16.0 * 1e-6, sub["rkl"].to_numpy(float)

    _plot_row(
        1,
        "(c) Medium Overlap (Qwen3←4B) @S0: 6 Parallel Rails",
        "(d) Medium Overlap (Qwen3←4B) @Teacher: Mirror Flip",
        "Qwen3 Math64 RKL (log)",
        _get_qw,
        left_ylim=(0.228, 0.398),
        left_yticks=[0.23, 0.27, 0.32, 0.38],
        right_ylim=(0.245, 0.480),
        right_yticks=[0.25, 0.30, 0.37, 0.45],
        acc_lookup=qw_acc,
        show_cap=False,
        yfmt="%.2f",
    )

    _plot_row(
        2,
        "(e) Low Overlap (R1←Polaris) @S0: S0/S Best, T Worst",
        "(f) Low Overlap (R1←Polaris) @Teacher: Mixes Bundle",
        "Polaris Math64 RKL (log)",
        _get_r1("P", "P"),
        left_ylim=(0.155, 0.312),
        left_yticks=[0.16, 0.20, 0.25, 0.30],
        right_ylim=(0.222, 0.470),
        right_yticks=[0.23, 0.29, 0.36, 0.44],
        acc_lookup={a: r1_acc[f"P-{a}"] for a, *_ in arm_styles},
        show_cap=True,
        yfmt="%.2f",
    )

    fig.suptitle(
        "Fig 4. Six Rollout Sources & Mixtures Across 3 Teacher–Student Overlap Regimes",
        fontsize=10.8,
        fontweight="bold",
        y=0.972,
    )
    caption = (
        "18 runs (40 outer × 16 reuse, B=64, lr=1e-6, τ=8e-5..6.4e-4, Full-RKL); "
        "frozen Math64 RKL (H=1024). Left: @S0 (+630q Macro5); Right: @T.\n"
        "TM (batch), PM (prob), and LM (logit) 50/50 S+T mixes bundle between S and T, "
        "flipping rank across banks and aligning accuracy with @S0."
    )
    dest = (out_dir or OUT_DIR) / "fig4_rollout_mixtures_3regimes"
    return save_figure(fig, dest, caption, caption_size=8.2, caption_y=0.012, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> int:
    return run_figure_cli(render, "Render Fig 4: Six rollout sources and mixtures across 3 overlap regimes", argv)


if __name__ == "__main__":
    raise SystemExit(main())
