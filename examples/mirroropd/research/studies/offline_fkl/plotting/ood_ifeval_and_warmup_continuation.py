# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Generate merged publication-grade figures for Doc 1 (2026-12-18 report) and Doc 2 (2026-12-19 IFEval report).
Semantic & geometric ledger:
- IFEval (3 panels): (A) IFEval vs LR (u160) & long-horizon u160->u1058 Off-FKL/Off-RKL (T & S0) + WSD u1058;
  (B) 71.9% unseen token lm_head drift (emb_unseen_relL2) vs IFEval across u160 + u1058 checkpoints;
  (C) Top-6 IFEval constraint-category drops at lr=1e-5 (Off-FKL vs On-FKL vs On-RKL).
- Warmup (3 panels): (A) Base online OPD rollout stop_fraction trajectories across 4 warmup strengths
  (lr1e6-u160, lr1e6-u480, lr1e5-u160, warmup-u960); (B) Base held-out Strict Math5 across Cold,
  Weak Warmup (1e-6x160), Short Strong Warmup (1e-5x160, fix_eos=29.22%), Offline T-FKL, and Strong u960->OPD;
  (C) Inst 67K T-u960->OPD vs S0-u960->OPD (both finished o20/u320) fresh-batch KL and natural stop rate.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import models_root

from . import OUT_DIR, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS

    # ==============================================================================
    # IFEval: Merged IFEval Forgetting Mechanisms (with Off-RKL & u1058 updates)
    # ==============================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: LR sweep at u160 + inset/callout for u160->u1058 Off-FKL vs Off-RKL
    ax = axes[0]
    lr_on_fkl = [1e-6, 3e-6, 5e-6, 1e-5, 1e-4]
    if_on_fkl = [68.02, 59.89, 60.07, 52.68, 25.88]
    lr_on_rkl = [1e-6, 3e-6, 5e-6, 1e-5, 2e-5]
    if_on_rkl = [68.21, 67.47, 63.59, 61.37, 55.27]
    lr_off_fkl = [1e-6, 1e-5]
    if_off_fkl = [69.69, 57.86]

    ax.axhline(69.87, color=N["vink"], ls=":", lw=1.1, alpha=0.65, label="Inst u0 baseline (69.87%)")
    ax.plot(lr_on_fkl, if_on_fkl, "-o", color=H["vcoral"], lw=2.0, ms=5.5, label="Online FKL (u160)")
    ax.plot(lr_on_rkl, if_on_rkl, "-s", color=H["vteal"], lw=2.0, ms=5.5, label="Online RKL (u160)")
    ax.plot(lr_off_fkl, if_off_fkl, "--^", color=H["vorange"], lw=2.0, ms=6.0, label="Offline T-FKL (u160)")
    # Single points at 1e-5 & 1e-6 for Off-RKL (T & S0), WSD u1058, and u1058 convergence
    ax.scatter([1e-5], [62.29], marker="D", s=52, color=H["vblue"], zorder=5, label="Off T-RKL (u160: 62.3%)")
    ax.scatter(
        [1.22e-5],
        [61.00],
        marker="P",
        s=60,
        color=H["vorange"],
        zorder=5,
        label="Off T-FKL (u1058: 61.0%)",
    )
    ax.scatter(
        [1.22e-5],
        [60.07],
        marker="*",
        s=80,
        color=H["vblue"],
        zorder=5,
        label="Off T-RKL (u1058: 60.1%)",
    )
    ax.scatter(
        [1.0e-6, 1.0e-5],
        [67.28, 62.11],
        marker="v",
        s=58,
        color=H["vteal"],
        edgecolors=N["vink"],
        lw=0.7,
        zorder=6,
        label="Off S0-RKL u1058 (67.3% / 62.1%)",
    )
    ax.scatter(
        [1.48e-5],
        [57.49],
        marker="X",
        s=62,
        color=N["vink"],
        zorder=6,
        label="WSD cd98 u1058 (57.5%)",
    )

    ax.set_xscale("log")
    ax.set_xlim(7e-7, 1.5e-4)
    ax.set_ylim(22, 76)
    ax.set_xlabel("Learning Rate (log scale)")
    ax.set_ylabel("IFEval Prompt-Strict Accuracy (%)")
    ax.set_title("A. LR Gate & u160 vs u1058 Off-FKL/RKL", fontweight="bold", pad=8)
    ax.legend(fontsize=6.8, loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Long-horizon u160->u320->u1058 Off-FKL vs Off-RKL + Unseen Drift Regression
    ax = axes[1]
    # 71.9% unseen token drift (%) vs IFEval (%) across 9 measured checkpoints (u160/u320 + u1058)
    pts = [
        ("u0", 0.0000, 69.87, N["vink"], "o"),
        ("Off-FKL 1e-6", 0.0110, 69.69, H["vorange"], "^"),
        ("Off-FKL u320", 0.0248, 67.84, H["vorange"], "^"),
        ("On-RKL 1e-6", 0.0029, 68.21, H["vteal"], "s"),
        ("On-FKL 1e-6", 0.0240, 68.02, H["vcoral"], "o"),
        ("On-RKL 1e-5", 0.0570, 61.37, H["vteal"], "s"),
        ("Off-FKL 1e-5", 0.1228, 57.86, H["vorange"], "^"),
        ("On-FKL 1e-5", 0.1864, 52.68, H["vcoral"], "o"),
    ]
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    m, b = np.polyfit(xs, ys, 1)
    r_val = np.corrcoef(xs, ys)[0, 1]
    xline = np.linspace(0, 0.21, 100)
    ax.plot(
        xline, m * xline + b, "--", color=N["vink"], lw=1.4, alpha=0.75, label=f"u160/u320 linear fit (r={r_val:.3f})"
    )

    for name, x, y, col, mk in pts:
        ax.scatter([x], [y], color=col, marker=mk, s=55, zorder=5)

    # Annotate key points cleanly without overlap
    ann = [
        ("On-RKL 1e-5\n(61.4%)", 0.0570, 61.37, (0.105, 65.2)),
        ("Off-FKL 1e-5\n(57.9%)", 0.1228, 57.86, (0.145, 60.8)),
        ("On-FKL 1e-5\n(52.7%)", 0.1864, 52.68, (0.225, 51.2)),
        ("Off-FKL u1058\n(0.40%, 61.0%)\nrebound", 0.3991, 61.00, (0.285, 64.5)),
    ]
    ax.scatter(
        [0.3991],
        [61.00],
        marker="^",
        s=70,
        facecolors="none",
        edgecolors=H["vorange"],
        lw=2.0,
        zorder=6,
        label="Off-FKL 1e-5 u1058 (rebound)",
    )
    for txt, x, y, xy in ann:
        ax.annotate(
            txt,
            xy=(x, y),
            xytext=xy,
            fontsize=7.5,
            color=N["vink"],
            arrowprops=dict(arrowstyle="->", color=H["vgray"], lw=0.8),
        )

    ax.set_xlim(-0.015, 0.44)
    ax.set_ylim(49, 73)
    ax.set_xlabel("71.9% Unseen Token lm_head Drift (rel L2 %)")
    ax.set_ylabel("IFEval Prompt-Strict Accuracy (%)")
    ax.set_title("B. Unseen Drift vs IFEval (u160 Fit & u1058)", fontweight="bold", pad=8)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.92)

    # Panel C: Top-6 IFEval Constraint Category Drops at lr=1e-5 (u160)
    ax = axes[2]
    cats = ["Quotation", "No Comma", "Two Resp.", "Lowercase", "End Check", "JSON"]
    off_fkl_d = [-34.15, -28.79, -25.00, -23.08, -19.23, -11.76]
    on_fkl_d = [-19.50, -36.40, -12.50, -46.20, -23.10, -17.60]
    on_rkl_d = [-14.60, -24.20, 4.20, -10.30, 0.00, 0.00]

    y_pos = np.arange(len(cats))
    h = 0.26
    ax.barh(y_pos - h, off_fkl_d, height=h, color=H["vorange"], label="Off-FKL 1e-5")
    ax.barh(y_pos, on_fkl_d, height=h, color=H["vcoral"], label="On-FKL 1e-5")
    ax.barh(y_pos + h, on_rkl_d, height=h, color=H["vteal"], label="On-RKL 1e-5")
    ax.axvline(0, color=N["vink"], lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats)
    ax.invert_yaxis()
    ax.set_xlim(-50, 9)
    ax.set_xlabel("Accuracy Change vs 1e-6 / u0 (pp)")
    ax.set_title("C. Top-6 Constraint Drops at lr=1e-5 (u160)", fontweight="bold", pad=8)
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.92)

    fig.text(
        0.5,
        0.005,
        "Qwen3-1.7B-Inst <- 4B-Inst (Math-only): LR gate, 71.9% unseen "
        "lm_head drift, u1058 FKL/RKL convergence, and constraint breakdown.",
        ha="center",
        fontsize=8.0,
        color=H["vgray"],
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.canvas.draw()
    probs15 = fv.audit(fig)
    print("FIG 15 AUDIT:", probs15)
    plt.savefig(os.path.join(OUT_DIR, "ood_ifeval_forgetting_mechanisms.png"), dpi=220, bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "ood_ifeval_forgetting_mechanisms.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==============================================================================
    # Warmup: Base Warmup Phase Transition & Inst 67K Continuation Dynamics
    # ==============================================================================
    base_store = models_root()

    def load_online_outers(run_name, take_last_restart=True):
        mp = os.path.join(base_store, run_name, "metrics.jsonl")
        rows = [json.loads(line) for line in open(mp) if line.strip()]
        # If restarted, take the last outer=1 onwards
        if take_last_restart:
            start_idx = 0
            for i, x in enumerate(rows):
                d = x.get("data", {})
                if d.get("step/outer") == 1 and d.get("rollout/data_reuse/update_index") in (0, 1):
                    start_idx = i
            rows = rows[start_idx:]
        outer_kl, outer_stop = {}, {}
        for x in rows:
            d = x.get("data", {})
            o = d.get("step/outer")
            if o is None:
                continue
            if "distill/full_kl" in d and d["distill/full_kl"] is not None and o not in outer_kl:
                if d.get("rollout/data_reuse/update_index") in (0, 1, None):
                    outer_kl[o] = float(d["distill/full_kl"])
            if "rollout/finish_reason/stop_fraction" in d and d["rollout/finish_reason/stop_fraction"] is not None:
                outer_stop[o] = float(d["rollout/finish_reason/stop_fraction"]) * 100.0
        osorted = sorted(set(outer_kl.keys()) | set(outer_stop.keys()))
        return (
            np.array(osorted),
            np.array([outer_kl.get(o, np.nan) for o in osorted]),
            np.array([outer_stop.get(o, np.nan) for o in osorted]),
        )

    o_b1e6_160, _, s_b1e6_160 = load_online_outers("base-lr1e6-u160-to-opd-rkl")
    o_b1e6_480, _, s_b1e6_480 = load_online_outers("base-lr1e6-u480-to-opd-rkl")
    o_b1e5_160, _, s_b1e5_160 = load_online_outers("base-lr1e5-u160-to-opd-rkl")
    o_it, kl_it, s_it = load_online_outers("inst-warmup-t-u960-to-opd-rkl-r16-u320")
    o_is0, kl_is0, s_is0 = load_online_outers("inst-warmup-s0-u960-to-opd-rkl-r16-u320")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Base Online OPD Stop Rate Phase Transition across Warmup Strengths
    ax = axes[0]
    ax.plot(
        o_b1e6_160, s_b1e6_160, "-o", color=H["vcoral"], lw=2.0, ms=5.5, label="1e-6 x u160 (eta*u=1.6e-4): Collapse"
    )
    ax.plot(
        o_b1e6_480, s_b1e6_480, "--s", color=H["vorange"], lw=2.0, ms=5.5, label="1e-6 x u480 (eta*u=4.8e-4): Collapse"
    )
    ax.plot(o_b1e5_160, s_b1e5_160, "-^", color=H["vteal"], lw=2.2, ms=6.0, label="1e-5 x u160 (eta*u=1.6e-3): Survive")
    ax.axhspan(65.0, 69.3, color=H["vblue"], alpha=0.14, label="1e-5 x u960 -> OPD eval band (65-69%)")
    ax.set_xlim(0.7, 10.4)
    ax.set_ylim(-5, 92)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Online OPD Outer Round (16 updates / round)")
    ax.set_ylabel("Training Rollout Natural Stop Rate (%)")
    ax.set_title("A. Base Basin Phase Transition (eta*u Threshold)", fontweight="bold", pad=8)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Base Held-out Strict Math5 Trajectories (Cold vs Weak vs Short Strong vs Offline vs Strong->OPD)
    ax = axes[1]
    u_off = [0, 160, 320, 480, 640, 800, 960, 1058]
    st_off = [2.86, 22.22, 23.04, 23.77, 24.19, 25.39, 25.45, 25.12]
    u_on = [160, 320, 480, 640]
    st_cold = [5.20, 0.75, 0.74, 0.93]
    st_warm = [32.52, 33.48, 33.87, 34.61]
    u_wk = [0, 160]
    st_wk = [16.38, 0.51]
    u_short_ok = [0, 160]
    st_short_ok = [22.22, 29.22]

    ax.plot(u_on, st_warm, "-s", color=H["vblue"], lw=2.4, ms=6.0, label="Strong 1e-5x960 -> OPD (34.6%)")
    ax.plot(
        u_short_ok, st_short_ok, "-^", color=H["vteal"], lw=2.2, ms=6.2, label="Short 1e-5x160 -> OPD (fix_eos: 29.2%)"
    )
    ax.plot(
        u_off, st_off, "--o", color=H["vblue"], lw=1.8, ms=4.8, alpha=0.72, label="Offline T-FKL 1e-5 only (max 25.5%)"
    )
    ax.plot(u_on, st_cold, "-X", color=H["vcoral"], lw=2.1, ms=6.5, label="Cold Base -> OPD (0.93%)")
    ax.plot(u_wk, st_wk, ":D", color=H["vorange"], lw=2.1, ms=5.8, label="Weak 1e-6x160 -> OPD (16.4->0.51%)")
    ax.set_xlim(-30, 1100)
    ax.set_ylim(-2, 41)
    ax.set_xlabel("Optimizer Step u (within stage)")
    ax.set_ylabel("Held-out Strict Math5 Accuracy (%)")
    ax.set_title("B. Base Held-out Strict Math5: Offline vs Online", fontweight="bold", pad=8)
    ax.legend(fontsize=7.0, loc="center right", frameon=True, framealpha=0.92)

    # Panel C: Inst 67K T-u960->OPD (Job 1) vs S0-u960->OPD (Job 2) Fresh-Batch KL & Stop (both finished o20)
    ax = axes[2]
    ax.plot(o_it, kl_it, "-o", color=H["vorange"], lw=2.0, ms=4.5, label="T-u960 -> OPD KL (u320: 0.192, Math5 47.8%)")
    ax.plot(
        o_is0,
        kl_is0,
        "-s",
        color=H["vblue"],
        lw=2.0,
        ms=4.5,
        label=f"S0-u960 -> OPD KL (u320: {kl_is0[-1]:.3f}, Math5 50.1%)",
    )
    ax.set_xlabel("Online OPD Outer Round (16 updates / round)")
    ax.set_ylabel("Fresh-Batch Full-Vocab RKL (nats)")
    ax.set_xlim(0.5, 20.8)
    ax.set_ylim(0.15, 0.39)
    ax.set_title("C. Inst 67K Continuation (u320 Finished)", fontweight="bold", pad=8)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(o_it, s_it, "--o", color=H["vorange"], lw=1.3, ms=3.2, alpha=0.65, label="T-u960 Stop% (85-92%)")
    ax2.plot(o_is0, s_is0, "--s", color=H["vblue"], lw=1.3, ms=3.2, alpha=0.65, label="S0-u960 Stop% (93-100%)")
    ax2.set_ylabel("Training Rollout Stop Rate (%)", color=H["vgray"])
    ax2.set_ylim(65, 105)
    ax2.tick_params(axis="y", colors=H["vgray"])

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.7, loc="lower left", frameon=True, framealpha=0.92)

    fig.text(
        0.5,
        0.005,
        "Base warmup-to-OPD phase transition (1e-5x160 fix_eos=29.22%), "
        "held-out Strict Math5 gain, and completed Inst 67K u320 continuation.",
        ha="center",
        fontsize=8.0,
        color=H["vgray"],
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.canvas.draw()
    probs23 = fv.audit(fig)
    print("FIG 23 AUDIT:", probs23)
    plt.savefig(
        os.path.join(OUT_DIR, "warmup_base_basin_phase_and_inst_continuation.png"), dpi=220, bbox_inches="tight"
    )
    plt.savefig(os.path.join(OUT_DIR, "warmup_base_basin_phase_and_inst_continuation.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved both figures cleanly.")


if __name__ == "__main__":
    main()
