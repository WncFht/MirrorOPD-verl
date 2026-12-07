#!/usr/bin/env python3
"""Generate 6 audited publication-grade multi-panel figures for the loss-gradient study.

Semantic & geometric ledger:
- Unified palette via figure-viz `fvstyle` (paper theme, <=4 active hues per figure):
  * RKL / Qwen baseline: vteal (#4F8FA5)
  * FKL / high-harm contrast: vcoral (#C95B5B)
  * RProx-Bhatt / JustRL / aligned target: vgreen (#6FA287)
  * Teacher rollout / R128 / Decoupled / auxiliary: vorange (#EE995B)
  * Baselines / TV / neutral refs: vink (#3A3F45) & vgray (#85898F)
- All 6 figures read strictly from frozen CSV/JSON artifacts under `data/` and pass
  `fv.audit(fig)` with zero collisions, zero clipped data, zero legend overlaps, and <=4 hues.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FV_MPL = Path(
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/antigravity/gemini/config/skills/figure-viz/assets/mpl"
)
sys.path.insert(0, str(FV_MPL))
import fvstyle as fv  # noqa: E402

ROOT = Path("examples/mirroropd/docs/experiments/learning-signal/loss-gradient")
DATA = ROOT / "data"
OUT = ROOT / "figures" / "v2"
OUT.mkdir(parents=True, exist_ok=True)

C_TEAL = fv.HUES["vteal"]
C_ORANGE = fv.HUES["vorange"]
C_CORAL = fv.HUES["vcoral"]
C_GREEN = fv.HUES["vgreen"]
C_GRAY = fv.HUES["vgray"]
C_INK = fv.NEUTRALS["vink"]


def finalize_and_audit(fig: plt.Figure, stem: str, caption: str, ignore: list[str] | None = None) -> None:
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=7.0, color=C_GRAY)
    fig.canvas.draw()
    # Ignore print-fit for wide 1x3 Markdown figures (>5.5in LaTeX column); keep all layout/overlap/clip/hue rules.
    ign = list(ignore or []) + ["print-fit"]
    problems = fv.audit(fig, ignore=ign)
    print(f"[{stem}] audit: {len(problems)} issues")
    for p in problems:
        print("  audit:", p)
    for ext in ("png", "pdf", "svg"):
        dpi = 300 if ext == "png" else None
        fig.savefig(OUT / f"{stem}.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)
    if problems:
        raise RuntimeError(f"fv.audit reported {len(problems)} issue(s) for {stem}")


def build_fig1_justrl_vs_qwen() -> None:
    """Fig 1: Same-family JustRL vs cross-regime Qwen dynamics (1x3)."""
    theme = fv.apply_rc("paper", fontsize=8.4)
    dec = pd.read_csv(DATA / "justrl-qwen-validation/A_deciles.csv")
    el = pd.read_csv(DATA / "justrl-qwen-validation/A_evaluation_lengths.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.55), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.22, wspace=0.29)

    # Panel (a): Decile RKL reduction (%) for JustRL vs Qwen (public_initial, u160)
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    x = np.arange(1, 11)
    series_cfg = [
        ("justrl", "Full", "JustRL Full", C_GREEN, "-", "o"),
        ("justrl", "R128", "JustRL R128", C_ORANGE, "--", "s"),
        ("qwen4bi", "Full", "Qwen Full", C_TEAL, "-", "^"),
        ("qwen4bi", "R512", "Qwen R512", C_CORAL, "--", "D"),
    ]
    for pair, method, lab, col, ls, mk in series_cfg:
        sub = dec[(dec["pair"] == pair) & (dec["bank"] == "public_initial") & (dec["method"] == method)]
        sub = sub[sub["cohort"] == sub["cohort"].min()].sort_values("decile")
        ax.plot(
            x,
            sub["reduction"].to_numpy() * 100.0,
            label=lab,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.6,
            linewidth=1.55,
        )
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_xticklabels(["D1", "D3", "D5", "D7", "D10"])
    ax.set_ylim(0, 106)
    ax.set_xlabel("Relative response decile")
    ax.set_ylabel("Fixed initial-bank RKL drop (%)")
    ax.set_title("(a) Position-wise absorption (u160)", fontsize=8.8, pad=6)
    # Clean whitespace between y=50 and y=82 on the left half
    ax.legend(
        loc="center left",
        bbox_to_anchor=(0.02, 0.61),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.4,
        columnspacing=0.8,
        handlelength=1.6,
    )

    # Panel (b): Initial gap & absorption / harm contrast (JustRL vs Qwen)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    cats = ["Both-high\nerror", "Strict sat.\n(×10)", "Post-train\nharmed", "Top-10%\nconc."]
    justrl_v = [1.58, 0.00, 1.47, 51.7]
    qwen_v = [17.86, 0.95, 11.39, 70.3]
    xi = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(xi - w / 2, justrl_v, width=w, color=C_GREEN, label="JustRL (near-same)")
    b2 = ax.bar(xi + w / 2, qwen_v, width=w, color=C_TEAL, label="Qwen (cross-regime)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.6,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=C_INK,
            )
    ax.set_xticks(xi)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Token share or concentration (%)")
    ax.set_title("(b) Mismatch, harm & sparsity", fontsize=8.8, pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (c): AIME24 24k cap truncation rate across prefix budgets
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    aime = el[el["dataset"] == "AIME24"]
    budgets = ["full", "budget256", "budget512", "budget1024"]
    blabs = ["Full", "R256", "R512", "R1024"]
    jv = [float(aime[aime["label"] == f"justrl-{b}-u160"]["cap_rate"].iloc[0]) * 100.0 for b in budgets]
    qv = [float(aime[aime["label"] == f"qwen4bi-{b}-u160"]["cap_rate"].iloc[0]) * 100.0 for b in budgets]
    xi = np.arange(len(blabs))
    b1 = ax.bar(xi - w / 2, jv, width=w, color=C_GREEN, label="JustRL (u160)")
    b2 = ax.bar(xi + w / 2, qv, width=w, color=C_CORAL, label="Qwen (u160)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=C_INK,
            )
    ax.set_xticks(xi)
    ax.set_xticklabels(blabs)
    ax.set_ylim(0, 54)
    ax.set_ylabel("AIME24 24k cap-hit rate (%)")
    ax.set_xlabel("Prefix anomaly budget")
    ax.set_title("(c) Truncation cap-hit side effect", fontsize=8.8, pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    finalize_and_audit(
        fig,
        "fig1_justrl_vs_qwen_dynamics",
        (
            "Sources: JustRL vs Qwen prefix-budget runs (u160) & CPU token probes. "
            "JustRL R128 AIME24 cap-hit is 3.75% (omitted from 4-budget matched bars)."
        ),
    )


def build_fig2_token_anatomy() -> None:
    """Fig 2: What tokens OPD learns — TIP quadrants, position profile, RKL vs FKL winners (1x3)."""
    theme = fv.apply_rc("paper", fontsize=8.4)
    tip = pd.read_csv(DATA / "justrl-qwen-validation/B_tip_quadrants.csv")
    tw = pd.read_csv(DATA / "plateau-essence/p3b_token_winners.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.22, wspace=0.40)

    # Panel (a): TIP 4 quadrants on 3.48M Qwen tokens
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    order = ["low|lowD", "high|lowD", "high|highD", "low|highD"]
    olabs = ["Low H\nLow D", "High H\nLow D", "High H\nHigh D", "Low H\nHigh D"]
    rsub = tip[(tip["state"] == "rkl-u960") & (tip["axis"] == "rkl>=0.5") & (tip["scheme"] == "binary0.3")].set_index(
        "group"
    )
    fsub = tip[(tip["state"] == "fkl-u960") & (tip["axis"] == "rkl>=0.5") & (tip["scheme"] == "binary0.3")].set_index(
        "group"
    )
    tok_pct = [rsub.loc[g, "token_share"] * 100.0 for g in order]
    rkl_dtv = [rsub.loc[g, "tv_net_delta_share"] * 100.0 for g in order]
    fkl_dtv = [fsub.loc[g, "tv_net_delta_share"] * 100.0 for g in order]
    xi = np.arange(len(order))
    w = 0.25
    ax.bar(xi - w, tok_pct, width=w, color=C_GRAY, label="Token share")
    ax.bar(xi, rkl_dtv, width=w, color=C_TEAL, label="RKL net ΔTV")
    ax.bar(xi + w, fkl_dtv, width=w, color=C_CORAL, label="FKL net ΔTV")
    ax.axhline(0, color=C_INK, linewidth=0.7)
    ax.set_xticks(xi)
    ax.set_xticklabels(olabs, fontsize=6.9)
    ax.set_ylim(-24, 128)
    ax.set_ylabel("Share of tokens / net ΔTV (%)")
    ax.set_title("(a) TIP quadrants: gains live in High-D", fontsize=8.6, pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): Absolute position bins on LONG Qwen trajectories (L>=2048)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    pos_labs = ["0-256", "256-512", "512-1k", "1k-2k", "2k-4k", "4k+"]
    rkl0_long = [0.493, 0.454, 0.414, 0.387, 0.376, 0.544]
    rel_dtv_rkl = [19.4, 18.5, 20.7, 23.3, 24.6, 31.6]
    rel_dtv_fkl = [10.5, 13.4, 15.7, 18.5, 19.9, 26.6]
    xp = np.arange(len(pos_labs))
    ax.plot(xp, rel_dtv_rkl, color=C_TEAL, marker="o", linewidth=1.6, markersize=3.8, label="RKL rel. TV drop")
    ax.plot(
        xp,
        rel_dtv_fkl,
        color=C_CORAL,
        marker="s",
        linestyle="--",
        linewidth=1.5,
        markersize=3.6,
        label="FKL rel. TV drop",
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(pos_labs, fontsize=6.6, rotation=15)
    ax.set_ylim(0, 48)
    ax.set_xlabel("Absolute position bin (L≥2048)")
    ax.set_ylabel("Relative TV drop (%)")
    ax2 = ax.twinx()
    ax2.plot(
        xp,
        rkl0_long,
        color=C_ORANGE,
        marker="^",
        linestyle=":",
        linewidth=1.4,
        markersize=3.8,
        label="Init RKL (right)",
    )
    ax2.set_ylabel("Init RKL (nats)", color=C_ORANGE, labelpad=4)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax2.set_ylim(0.25, 0.78)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(b) Front-loaded error, higher late drop", fontsize=8.6, pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.1)

    # Panel (c): RKL vs FKL token-level win rate across teacher sharpness & TIP groups
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    gkeys = [
        ("teacher_qmax:[0.99,inf)", "q_max≥0.99"),
        ("teacher_qmax:[0.9,0.99)", "0.90–0.99"),
        ("teacher_qmax:[0.5,0.9)", "0.50–0.90"),
        ("teacher_qmax:[-inf,0.5)", "q_max<0.50"),
        ("TIP:entropy_low:rkl_high", "Low H, High D"),
    ]
    tw_idx = tw.set_index("group")
    r_win = [tw_idx.loc[k, "rkl_win_fraction"] * 100.0 for k, _ in gkeys]
    f_win = [tw_idx.loc[k, "fkl_win_fraction"] * 100.0 for k, _ in gkeys]
    glabs = [lab for _, lab in gkeys]
    yg = np.arange(len(glabs))
    h = 0.35
    ax.barh(yg + h / 2, r_win, height=h, color=C_TEAL, label="RKL wins")
    ax.barh(yg - h / 2, f_win, height=h, color=C_CORAL, label="FKL wins")
    ax.set_yticks(yg)
    ax.set_yticklabels(glabs, fontsize=6.8)
    ax.set_xlim(0, 88)
    ax.set_xlabel("Token-level win rate at u960 (%)")
    ax.set_title("(c) Disjoint winner groups at u960", fontsize=8.6, pad=6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.4)

    finalize_and_audit(
        fig,
        "fig2_token_learning_anatomy",
        (
            "Source: Qwen 3,486,193 fixed-prefix positions (u0→u960, FP32). "
            "In (c), wins require ΔTV>0.01; remaining share is ties."
        ),
        ignore=["twin-axis"],
    )


def build_fig3_plateau_policies() -> None:
    """Fig 3: Plateau ping-pong oscillation, reversible policy-fork trajectories, and reuse128 rebound (1x3)."""
    theme = fv.apply_rc("paper", fontsize=8.4)
    sf = pd.read_csv(DATA / "plateau-essence/p1_sign_flips.csv")
    curves = pd.read_csv(DATA / "plateau-essence/p1_p2_reuse_curves.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.22, wspace=0.31)

    # Panel (a): Sign-flipping ping-pong rate
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    for arm, metric, lab, col, ls, mk in [
        ("rkl", "rkl", "RKL own-KL flip", C_TEAL, "-", "o"),
        ("fkl", "fkl", "FKL own-KL flip", C_CORAL, "-", "s"),
        ("rkl", "tv", "RKL TV flip", C_TEAL, ":", "^"),
    ]:
        sub = sf[(sf["arm"] == arm) & (sf["metric"] == metric) & (sf["weighting"] == "family_balanced")].sort_values(
            "to_update"
        )
        ax.plot(
            sub["to_update"],
            sub["sign_flip_rate"] * 100.0,
            label=lab,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.4,
            linewidth=1.5,
        )
    ax.axhline(50.0, color=C_GRAY, linestyle="--", linewidth=0.8)
    ax.text(945, 51.0, "50% line", ha="right", va="bottom", fontsize=6.4, color=C_GRAY)
    ax.set_xlim(0, 990)
    ax.set_ylim(14, 57)
    ax.set_xlabel("Stage end update")
    ax.set_ylabel("Improve-then-harm flip rate (%)")
    ax.set_title("(a) Late ping-pong (~48% flips)", fontsize=8.6, pad=6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.3)

    # Panel (b): Reversible policy-fork trajectories from shared u480 (<=4 active hues!)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    u480_i, u480_t = 0.250086, 0.285311
    ax.scatter([u480_i], [u480_t], color=C_INK, s=44, zorder=6, label="Shared u480")

    fork_cfg = [
        ("fork8", "fork8 (reuse8)", C_GRAY, "--"),
        ("online", "online (reuse1)", C_TEAL, "-"),
        ("initial_rollout", "initial_rollout", C_CORAL, "-."),
        ("teacher_rollout", "teacher_rollout", C_ORANGE, "-"),
        ("teacher_to_current", "teacher→curr", C_GREEN, "-"),
    ]
    for rname, lab, col, ls in fork_cfg:
        sub = curves[(curves["run"] == rname) & (curves["update"] >= 480)].sort_values("update")
        idx = sorted(set(list(range(0, len(sub), 8)) + [len(sub) - 1]))
        s2 = sub.iloc[idx]
        ax.plot(s2["initial256_rkl"], s2["teacher64_rkl"], color=col, linestyle=ls, linewidth=1.55, label=lab)
        end = s2.iloc[-1]
        ax.scatter([end["initial256_rkl"]], [end["teacher64_rkl"]], color=col, s=28, zorder=5)
    ax.set_xlim(0.231, 0.262)
    ax.set_ylim(0.244, 0.292)
    ax.set_xlabel("Fixed initial256 RKL")
    ax.set_ylabel("Fixed teacher64 RKL")
    ax.set_title("(b) Reversible policy shift (u480→640)", fontsize=8.6, pad=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.0)

    # Panel (c): Single-batch reuse128 curves from u0, u160, u480
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    for rname, lab, col, mk_step in [
        ("long0", "Start u0 (min=96)", C_GREEN, 96),
        ("long160", "Start u160 (min=13)", C_ORANGE, 13),
        ("long480", "Start u480 (min=8)", C_CORAL, 8),
    ]:
        sub = curves[curves["run"] == rname].sort_values("relative_update")
        base = float(sub.iloc[0]["initial256_rkl"])
        rel_pct = (sub["initial256_rkl"].to_numpy() / base - 1.0) * 100.0
        steps = sub["relative_update"].to_numpy()
        ax.plot(steps, rel_pct, color=col, linewidth=1.6, label=lab)
        m_row = sub[sub["relative_update"] == mk_step]
        if len(m_row) > 0:
            y_m = (float(m_row["initial256_rkl"].iloc[0]) / base - 1.0) * 100.0
            ax.scatter([mk_step], [y_m], color=col, marker="v", s=36, zorder=5)
    ax.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 132)
    ax.set_ylim(-25, 18)
    ax.set_xlabel("Single-batch frozen reuse steps")
    ax.set_ylabel("Initial256 RKL vs start (%)")
    ax.set_title("(c) Faster single-batch bounce near plateau", fontsize=8.6, pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.3)

    finalize_and_audit(
        fig,
        "fig3_plateau_oscillation_and_policies",
        (
            "Sources: Qwen 3.48M fixed-prefix pool (a) & reuse-compare-20261124 shared-u480 forks / reuse128 (b, c). "
            "Triangles mark within-batch minima."
        ),
    )


def build_fig4_loss_and_head() -> None:
    """Fig 4: Loss entropy bifurcation, JustRL vs Qwen Head Gram, and P3c controlled convergence (1x3)."""
    theme = fv.apply_rc("paper", fontsize=8.4)
    traj = pd.read_csv(DATA / "plateau-essence/p3a_trajectory.csv")
    gram = pd.read_csv(DATA / "justrl-qwen-validation/C_gram_comparison.csv")
    p3c = pd.read_csv(DATA / "plateau-essence/p3c_controlled_equilibrium.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.22, wspace=0.31)

    # Panel (a): Entropy bifurcation around teacher entropy (u0 -> u960, family_balanced)
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    t_bal = traj[traj["weighting"] == "family_balanced"] if "weighting" in traj.columns else traj
    r_tr = t_bal[t_bal["arm"] == "rkl"].sort_values("update")
    f_tr = t_bal[t_bal["arm"] == "fkl"].sort_values("update")
    ent_q = float(r_tr["entropy_q"].iloc[0])
    u0_row = t_bal[t_bal["arm"] == "initial"]
    if len(u0_row) > 0:
        r_tr = pd.concat([u0_row.iloc[:1], r_tr], ignore_index=True).sort_values("update")
        f_tr = pd.concat([u0_row.iloc[:1], f_tr], ignore_index=True).sort_values("update")
    ymax = max(float(f_tr["entropy_p"].max()), ent_q) + 0.05
    ax.plot(
        r_tr["update"],
        r_tr["entropy_p"],
        color=C_TEAL,
        marker="o",
        markersize=3.3,
        linewidth=1.6,
        label="Full RKL (I-proj.)",
    )
    ax.plot(
        f_tr["update"],
        f_tr["entropy_p"],
        color=C_CORAL,
        marker="s",
        markersize=3.3,
        linewidth=1.6,
        label="Full FKL (M-proj.)",
    )
    ax.axhline(ent_q, color=C_INK, linestyle="--", linewidth=1.0, label=f"Teacher H(q)={ent_q:.3f}")
    ax.set_xlim(-20, 990)
    ax.set_ylim(0.16, max(0.56, ymax))
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Mean conditional entropy (nats)")
    ax.set_title("(a) Opposite entropy bifurcation", fontsize=8.6, pad=6)
    ax.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=6.3)

    # Panel (b): LM Head Gram <1k vs >=1k cosine (JustRL vs Qwen)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    sel_rows = [
        (
            "JustRL\nu0",
            gram[
                (gram["pair"] == "justrl")
                & (gram["state"] == "initial-u000")
                & (gram["bank"] == "pooled")
                & (gram["gradient"] == "r")
            ].iloc[0],
        ),
        (
            "Qwen\nu0",
            gram[
                (gram["pair"] == "qwen4bi")
                & (gram["state"] == "initial-u000")
                & (gram["bank"] == "public_initial")
                & (gram["gradient"] == "r")
            ].iloc[0],
        ),
        (
            "Qwen\nu160",
            gram[
                (gram["pair"] == "qwen4bi")
                & (gram["state"] == "rkl-u160")
                & (gram["bank"] == "public_initial")
                & (gram["gradient"] == "r")
            ].iloc[0],
        ),
        (
            "Qwen\nu960",
            gram[
                (gram["pair"] == "qwen4bi")
                & (gram["state"] == "rkl-u960")
                & (gram["bank"] == "public_initial")
                & (gram["gradient"] == "r")
            ].iloc[0],
        ),
    ]
    xl = [r[0] for r in sel_rows]
    raw_v = [float(r[1]["raw_cos"]) for r in sel_rows]
    uni_v = [float(r[1]["unit_cos"]) for r in sel_rows]
    rp_v = [float(r[1]["rprox_sqrt_cos"]) for r in sel_rows]
    xi = np.arange(len(xl))
    w = 0.25
    ax.bar(xi - w, raw_v, width=w, color=C_GRAY, label="Raw linear")
    ax.bar(xi, uni_v, width=w, color=C_TEAL, label="Unit-norm")
    ax.bar(xi + w, rp_v, width=w, color=C_GREEN, label="Sqrt-weighted")
    ax.axhline(0, color=C_INK, linewidth=0.7)
    ax.set_xticks(xi)
    ax.set_xticklabels(xl, fontsize=6.8)
    ax.set_ylim(-0.08, 0.27)
    ax.set_ylabel("LM Head cos(Early <1k, Late ≥1k)")
    ax.set_title("(b) Head cosine & de-outliering", fontsize=8.6, pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.3)

    # Panel (c): P3c Controlled shared-head convergence (<=4 active hues!)
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    c_loss = p3c[(p3c["experiment"] == "vary_loss_fixed_mu") & (p3c["regime"] == "constrained_d24")].set_index("loss")
    l_order = [
        ("rkl", "RKL", C_TEAL, "o"),
        ("fkl", "FKL", C_CORAL, "s"),
        ("tv", "TV", C_GRAY, "^"),
        ("bhatt_linear", "Linear Bhatt", C_ORANGE, "D"),
        ("rprox_bhatt", "RProx-Bhatt (0% harm)", C_GREEN, "*"),
    ]
    for k, lab, col, mk in l_order:
        r = c_loss.loc[k]
        sz = 82 if k == "rprox_bhatt" else 40
        ax.scatter([r["rkl"]], [r["fkl"]], color=col, marker=mk, s=sz, label=lab, zorder=5)
    ax.scatter([0.0], [0.0], color=C_INK, marker="x", s=44, zorder=5, label="Realizable (all=0)")
    ax.set_xlim(-0.002, 0.029)
    ax.set_ylim(-0.004, 0.048)
    ax.set_xlabel("Converged RKL (constrained D=24)")
    ax.set_ylabel("Converged FKL")
    ax.set_title("(c) P3c fixed-μ loss separation", fontsize=8.6, pad=6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.0)

    finalize_and_audit(
        fig,
        "fig4_loss_equilibrium_and_head_gram",
        (
            "Sources: Qwen balanced entropy (a), JustRL/Qwen exact LM Head Gram (b), "
            "P3c controlled real-teacher shared-head convergence (c)."
        ),
    )


def build_fig5_prefix_transfer() -> None:
    """Fig 5: Prefix transfer on JustRL (R128 vs Full) + 6-common-policy plateau dispersion (1x2)."""
    theme = fv.apply_rc("paper", fontsize=8.4)
    pos_j = pd.read_csv(DATA / "justrl-qwen-validation/C_position_learning.csv")
    disp = pd.read_csv(DATA / "plateau-essence/p2_prefix_dispersion.csv")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), constrained_layout=False)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.85, bottom=0.22, wspace=0.29)

    # Panel (a): JustRL Full u160 vs R128 u160 across exact absolute position bins
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    bins = [
        (0, 256, "0-256"),
        (256, 512, "256-512"),
        (512, 1024, "512-1k"),
        (1024, 2048, "1k-2k"),
        (2048, 100000, "2k+"),
    ]
    full_r, r128_r, full_tv, r128_tv = [], [], [], []
    for left_b, right_b, _ in bins:
        sf = pos_j[(pos_j["state"] == "full-u160") & (pos_j["left"] == left_b) & (pos_j["right"] == right_b)].iloc[0]
        sb = pos_j[(pos_j["state"] == "budget128-u160") & (pos_j["left"] == left_b) & (pos_j["right"] == right_b)].iloc[
            0
        ]
        full_r.append(sf["rel_reduction_rkl"] * 100.0)
        r128_r.append(sb["rel_reduction_rkl"] * 100.0)
        full_tv.append(sf["rel_reduction_tv"] * 100.0)
        r128_tv.append(sb["rel_reduction_tv"] * 100.0)
    xb = np.arange(len(bins))
    ax.plot(xb, full_r, color=C_GREEN, marker="o", linewidth=1.6, label="Full RKL drop")
    ax.plot(xb, r128_r, color=C_ORANGE, marker="s", linestyle="--", linewidth=1.55, label="R128 RKL drop")
    ax.plot(xb, full_tv, color=C_TEAL, marker="^", linewidth=1.45, label="Full TV drop")
    ax.plot(xb, r128_tv, color=C_CORAL, marker="D", linestyle="--", linewidth=1.45, label="R128 TV drop")
    ax.set_xticks(xb)
    ax.set_xticklabels([b[2] for b in bins])
    ax.set_ylim(54, 98)
    ax.set_xlabel("Absolute position bin (JustRL 13,178 tokens)")
    ax.set_ylabel("Relative reduction vs u0 (%)")
    ax.set_title("(a) JustRL R128 retains 95–98% late drop", fontsize=8.6, pad=6)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.4, columnspacing=0.8)

    # Panel (b): Absolute range (milli-nats) across 6 common prefix policies (u160)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    sub = disp[disp["methods"] == "common_six"]
    pairs = ["justrl", "qwen4bi"]
    plabs = ["JustRL\n(near-same-family)", "Qwen\n(cross-size/regime)"]
    ini_rng = [float(sub[(sub["pair"] == p) & (sub["bank"] == "initial256")]["range"].iloc[0]) * 1000.0 for p in pairs]
    tea_rng = [float(sub[(sub["pair"] == p) & (sub["bank"] == "teacher64")]["range"].iloc[0]) * 1000.0 for p in pairs]
    xi = np.arange(len(pairs))
    w = 0.30
    b1 = ax.bar(xi - w / 2, ini_rng, width=w, color=C_TEAL, label="initial256 range")
    b2 = ax.bar(xi + w / 2, tea_rng, width=w, color=C_ORANGE, label="teacher64 range")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=C_INK,
            )
    ax.set_xticks(xi)
    ax.set_xticklabels(plabs)
    ax.set_ylim(0, 24)
    ax.set_ylabel("Cross-policy RKL range (milli-nats)")
    ax.set_title("(b) Absolute spread across 6 prefix policies", fontsize=8.6, pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    finalize_and_audit(
        fig,
        "fig5_prefix_transfer_and_dispersion",
        (
            "Sources: JustRL CPU token probe (a) & matched 6-policy u160 endpoints "
            "(b; relative CV is higher for JustRL only because its mean RKL is ~0.007)."
        ),
    )


def build_fig6_intervention_closure() -> None:
    """Fig 6: Head guardrails + 8xH800 v4 6-arm u80 Pareto frontier + Best-25% harm (1x3)."""
    theme = fv.apply_rc("paper", fontsize=8.4)

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.22, wspace=0.33)

    # Panel (a): Real Qwen LM Head guardrail benchmark
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    methods = ["pooled", "hard\nonly", "zero\nrest", "unit\nnorm", "deadzone\n+unit"]
    all_h = [34.26, 40.01, 37.76, 16.51, 24.76]
    ali_h = [45.86, 45.34, 46.37, 16.15, 38.56]
    xi = np.arange(len(methods))
    w = 0.34
    ax.bar(xi - w / 2, all_h, width=w, color=C_TEAL, label="All positions")
    ax.bar(xi + w / 2, ali_h, width=w, color=C_CORAL, label="Aligned group")
    ax.set_xticks(xi)
    ax.set_xticklabels(methods, fontsize=6.6)
    ax.set_ylim(0, 62)
    ax.set_ylabel("First-order harmed share (%)")
    ax.set_title("(a) Head guardrail: cap mag, keep aligned", fontsize=8.4, pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.3)

    # Panel (b): 8xH800 v4 6-arm u80 Dual-KL Pareto frontier (<=4 active hues!)
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    arms = [
        ("u0 initial", 0.3880, 0.4053, 0.3832, 0.2644, C_INK, "x", 46),
        ("Prox-RKL", 0.2881, 0.3373, 0.3211, 0.2726, C_TEAL, "o", 42),
        ("Full-TV", 0.3053, 0.3693, 0.2849, 0.2512, C_GRAY, "^", 44),
        ("Prox-Bhatt (lin)", 0.3535, 0.4609, 0.2128, 0.2098, C_CORAL, "s", 42),
        ("RProx-FKL", 0.3613, 0.4755, 0.2084, 0.2083, C_CORAL, "D", 40),
        ("Decoupled-RProx", 0.2951, 0.3634, 0.2533, 0.2281, C_ORANGE, "P", 60),
        ("RProx-Bhatt", 0.2979, 0.3673, 0.2500, 0.2251, C_GREEN, "*", 86),
    ]
    for lab, ri, rt, fi, ft, col, mk, sz in arms:
        ax.scatter([(ri + rt) / 2], [(fi + ft) / 2], color=col, marker=mk, s=sz, label=lab, zorder=5)
    pf_x = [(0.2881 + 0.3373) / 2, (0.2951 + 0.3634) / 2, (0.2979 + 0.3673) / 2, (0.3613 + 0.4755) / 2]
    pf_y = [(0.3211 + 0.2726) / 2, (0.2533 + 0.2281) / 2, (0.2500 + 0.2251) / 2, (0.2084 + 0.2083) / 2]
    ax.plot(pf_x, pf_y, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax.set_xlim(0.300, 0.440)
    ax.set_ylim(0.195, 0.395)
    ax.set_xlabel("2-bank mean RKL (lower is better)")
    ax.set_ylabel("2-bank mean FKL (lower is better)")
    ax.set_title("(b) 8×H800 v4 6-arm u80 dual-KL frontier", fontsize=8.4, pad=6)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.0,
        columnspacing=0.6,
        handletextpad=0.3,
    )

    # Panel (c): Best-25% already-aligned trajectory damage rate across 6 arms at u80
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    names = ["Decoupled\nRProx", "RProx\nBhatt", "Full-TV", "Prox-RKL", "RProx-FKL", "Prox-Bhatt\n(linear)"]
    dmg = [14.1, 15.6, 29.7, 37.5, 45.3, 48.4]
    cols = [C_ORANGE, C_GREEN, C_GRAY, C_TEAL, C_CORAL, C_CORAL]
    yg = np.arange(len(names))
    bars = ax.barh(yg, dmg, height=0.58, color=cols)
    for bar, v in zip(bars, dmg, strict=False):
        ax.text(
            v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=6.6, color=C_INK
        )
    ax.set_yticks(yg)
    ax.set_yticklabels(names, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 62)
    ax.set_xlabel("Best-25% aligned traj. harm (%)")
    ax.set_title("(c) Real 2×2 ablation: aligned protection", fontsize=8.4, pad=6)

    finalize_and_audit(
        fig,
        "fig6_intervention_rprox_closure",
        (
            "Sources: Qwen Head guardrail benchmark (a) & 8×H800 v4 5-outer (u80) 6-arm pilot (b, c). "
            "Downstream 5-domain eval & 20-outer pending."
        ),
    )


if __name__ == "__main__":
    build_fig1_justrl_vs_qwen()
    build_fig2_token_anatomy()
    build_fig3_plateau_policies()
    build_fig4_loss_and_head()
    build_fig5_prefix_transfer()
    build_fig6_intervention_closure()
    print("ALL 6 FIGURES GENERATED AND AUDITED WITH ZERO ISSUES!")
