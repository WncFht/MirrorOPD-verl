# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis: Disentangle how the 3 factors (Pair, Rollout, Loss) govern stationary power-law
  coefficients L(u) ~ A * (u/80)^(-alpha), and show concretely where non-stationarity breaks
  the power law on log-log axes:
  (a) Pair (Teacher-Student realizability) governs the SLOPE alpha (10x+ span) & residual;
  (b) Rollout source (S0 vs T) shifts the INTERCEPT A (distribution alignment) with near-parallel slope;
  (c) Loss (FKL vs RKL) shifts intercept A (~1.44x) & noise scale while keeping alpha nearly equal;
  (d) Non-stationarity breaks the power law NOT at tiny LR on Inst (still straight), but via
      upward spikes/rebounds off the power-law line at high LR (RKL 1e-5/2e-5, FKL 1e-4) and
      generation collapse.
- Geometry: 2x2 log-log grid, fvstyle paper palette, audited via fv.audit(fig).
"""

import csv
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from examples.mirroropd.paths import REPO_ROOT, store_root

from . import DOCS, OUT_DIR, figure_style

STORE = store_root()
RUNS_960 = REPO_ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
METRICS_CSV = f"{DOCS}/experiments/teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"
FIXED_RISK_CSV = f"{DOCS}/experiments/rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv"


def fit_alpha(xs, ys, u_min=32):
    m = (xs >= u_min) & (ys > 0) & np.isfinite(ys)
    x, y = xs[m], ys[m]
    s, b = np.polyfit(np.log(x / 80.0), np.log(y), 1)
    return float(np.exp(b)), float(-s)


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
            if u_min <= u <= u_max:
                val = d.get(metric_key)
                if val is not None and np.isfinite(val) and val > 0:
                    pts[u] = float(val)
    xs = np.array(sorted(pts.keys()), dtype=float)
    ys = np.array([pts[int(x)] for x in xs], dtype=float)
    return xs, ys


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    cols = fv.series_colors("paper", 4)
    ink = fv.NEUTRALS["vink"]
    mist = fv.NEUTRALS["vmist"]
    base_gray = fv.NEUTRALS["baseline"]

    # Load 41 static pairs and pick 4 clean representative trajectories (normalized to L/L0)
    pairs = defaultdict(list)
    meta = {}
    with open(METRICS_CSV) as f:
        for row in csv.DictReader(f):
            if row["panel"] != "Math":
                continue
            rid = row["run_id"]
            pairs[rid].append((float(row["step"]), float(row["held_rkl"])))
            meta[rid] = (row["student"], row["teacher"], row["same_size"], row["added_stage"])

    by_grp = defaultdict(list)
    for rid, pts in sorted(pairs.items()):
        pts.sort()
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        if len(xs) < 6 or xs[-1] < 240:
            continue
        A, alpha = fit_alpha(xs, ys, 32)
        st, te, ss, add = meta[rid]
        if ss == "True" and "no added SFT" in add:
            g = "Same-size RL"
        elif ss == "True":
            g = "Same-size Public"
        elif "no added SFT" in add:
            g = "Cross-size RL"
        else:
            g = "Cross-size Public"
        by_grp[g].append((alpha, rid, xs, ys))

    # Pick median-alpha curve from each group
    rep_pairs = []
    for g in ["Same-size RL", "Same-size Public", "Cross-size RL", "Cross-size Public"]:
        arr = sorted(by_grp[g], key=lambda t: t[0])
        mid = arr[len(arr) // 2]
        rep_pairs.append((g, mid[0], mid[1], mid[2], mid[3]))

    # Load fixed-risk.csv (Rollout factor)
    fr = defaultdict(list)
    with open(FIXED_RISK_CSV) as f:
        for row in csv.DictReader(f):
            if row["domain"] != "math":
                continue
            fr[(row["arm"], row["bank"])].append((float(row["outer"]) * 16.0, float(row["rkl"])))

    # Load online FKL & RKL 1e-6 (Loss factor) and high-LR breaking curves (Non-stationary)
    fkl_key = "eval/fkl_256_64/public_initial/all/question_mean"
    rkl_key = "eval/rkl_256_64/public_initial/all/question_mean"

    fkl_1e6 = load_online_heldout(f"{RUNS_960}/qwen4bi-fkl-full-b256-r16/metrics.jsonl", fkl_key, 16, 960)
    rkl_1e6 = load_online_heldout(f"{RUNS_960}/qwen4bi-rkl-full-b256-r16/metrics.jsonl", rkl_key, 16, 960)
    rkl_5e6 = load_online_heldout(f"{STORE}/models/qwen-rkl-lr5e-6-u160-20261215/metrics.jsonl", rkl_key, 16, 160)
    rkl_1e5 = load_online_heldout(f"{STORE}/models/qwen-rkl-lr1e-5-u160-20261215/metrics.jsonl", rkl_key, 16, 160)
    rkl_2e5 = load_online_heldout(f"{STORE}/models/qwen-rkl-lr2e-5-u160-20261215/metrics.jsonl", rkl_key, 16, 160)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.10, wspace=0.25, hspace=0.33)

    # Panel (a): Factor 1 - Pair governs SLOPE alpha
    ax = axes[0, 0]
    for idx, (g, alpha, rid, xs, ys) in enumerate(rep_pairs):
        m = xs >= 16
        ynorm = ys[m] / ys[0]
        ax.plot(xs[m], ynorm, marker="o", ms=3.0, lw=1.8, color=cols[idx], label=f"{g} ($\\alpha={alpha:.2f}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.1, 0.2, 0.4, 0.8])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log)", fontsize=9.0)
    ax.set_ylabel(r"Normalized held-out RKL $L(u)/L_0$", fontsize=9.0)
    ax.set_title("(a) Factor 1: Pair Governs Slope $\\alpha$ (10x+ span)", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(fontsize=7.6, frameon=False, loc="lower left")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Factor 2 - Rollout governs INTERCEPT A (target distribution match)
    ax = axes[0, 1]
    rollout_specs = [
        ("S0", "S0", "Train S0 -> Eval S0", cols[0], "-"),
        ("T", "S0", "Train T -> Eval S0", cols[0], "--"),
        ("T", "Q", "Train T -> Eval Teacher", cols[1], "-"),
        ("S0", "Q", "Train S0 -> Eval Teacher", cols[1], "--"),
    ]
    for arm, bank, lbl, c, ls in rollout_specs:
        pts = sorted(fr[(arm, bank)])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        A, alpha = fit_alpha(xs, ys, 32)
        m = xs >= 16
        ax.plot(xs[m], ys[m], marker="o", ms=2.8, lw=1.7, ls=ls, color=c, label=f"{lbl} ($\\alpha={alpha:.2f}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.22, 0.26, 0.30, 0.36])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log, $lr=10^{-6}$)", fontsize=9.0)
    ax.set_ylabel("Held-out RKL (nats)", fontsize=9.0)
    ax.set_title("(b) Factor 2: Rollout Shifts Intercept $A$ (Parallel Slope)", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(fontsize=7.4, frameon=False, loc="lower left")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Factor 3 - Loss (FKL vs RKL) shifts Intercept A & Noise, nearly same alpha
    ax = axes[1, 0]
    Af, af = fit_alpha(fkl_1e6[0], fkl_1e6[1], 32)
    Ar, ar = fit_alpha(rkl_1e6[0], rkl_1e6[1], 32)
    ax.plot(
        fkl_1e6[0],
        fkl_1e6[1],
        marker="o",
        ms=2.6,
        lw=1.8,
        color=cols[0],
        label=f"Full-FKL ($A={Af:.3f},\\ \\alpha={af:.3f}$)",
    )
    ax.plot(
        rkl_1e6[0],
        rkl_1e6[1],
        marker="s",
        ms=2.6,
        lw=1.8,
        color=cols[2],
        label=f"Full-RKL ($A={Ar:.3f},\\ \\alpha={ar:.3f}$)",
    )
    xg = np.geomspace(16, 960, 100)
    ax.plot(xg, Af * (xg / 80.0) ** (-af), color=ink, ls="--", lw=1.1, alpha=0.8)
    ax.plot(xg, Ar * (xg / 80.0) ** (-ar), color=ink, ls="--", lw=1.1, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.15, 0.20, 0.25, 0.32, 0.40])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log, $lr=10^{-6}$, $u\leq 960$)", fontsize=9.0)
    ax.set_ylabel("Held-out Initial-Math KL (nats)", fontsize=9.0)
    ax.set_title("(c) Factor 3: Loss Shifts Intercept $A$ (1.44x), Same Slope", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(fontsize=7.6, frameon=False, loc="lower left")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (d): Where Non-Stationarity BREAKS the Power Law (Upward Spikes / Rebound!)
    ax = axes[1, 1]
    ax.plot(rkl_1e6[0], rkl_1e6[1], lw=1.8, color=cols[0], label="Online RKL 1e-6 (stable power law)")
    ax.plot(rkl_5e6[0], rkl_5e6[1], lw=1.6, ls="--", color=cols[1], label="Online RKL 5e-6 (compressed clock)")
    ax.plot(
        rkl_1e5[0], rkl_1e5[1], marker="^", ms=3.5, lw=1.9, color=cols[2], label="Online RKL 1e-5 (u32 rep 95% shock!)"
    )
    ax.plot(
        rkl_2e5[0], rkl_2e5[1], marker="D", ms=3.3, lw=1.9, color=cols[3], label="Online RKL 2e-5 (breaks power law!)"
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.22, 0.28, 0.36, 0.48, 0.65])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log)", fontsize=9.0)
    ax.set_ylabel("Held-out Initial-Math RKL (nats)", fontsize=9.0)
    ax.set_title("(d) Non-Stationary Breakdown: Upward Spike Off Power Law", fontsize=9.8, fontweight="bold", pad=6)
    ax.legend(fontsize=7.3, frameon=False, loc="upper right")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.53,
        0.018,
        "Disentangling Pair (slope alpha), Rollout (target intercept "
        "A), and Loss (amplitude/noise), vs non-stationary high-LR breakdown off the power-law line.",
        ha="center",
        fontsize=8.0,
        color=base_gray,
    )

    fig.canvas.draw()
    probs = fv.audit(fig)
    print(f"fv.audit found {len(probs)} items:")
    for pr in probs[:10]:
        print(" ", pr)

    png_path = os.path.join(OUT_DIR, "fsl_powerlaw_factors_and_breakdown.png")
    pdf_path = os.path.join(OUT_DIR, "fsl_powerlaw_factors_and_breakdown.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
