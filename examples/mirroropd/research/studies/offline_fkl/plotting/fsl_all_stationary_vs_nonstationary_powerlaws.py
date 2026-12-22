# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Semantic & Geometric Ledger (figure-viz imperative script):
- Thesis: Across ALL stationary distillation datasets in the repository (41 static teacher-student
  pairs across 3 families, 7 large-scale reuse=1 offline runs across Base/Inst x T/S0 x FKL/RKL,
  and 640-step controlled S0/T vs online Current runs), stationary loss follows a smooth power law
  whose exponent alpha and residual floor are governed by the teacher-student realizability pair
  (NOT the student alone). Comparing stationary vs non-stationary trajectories reveals that:
  (1) on the same cross-size pair at lr=1e-6, stationary S0/T and online Current share the SAME
      slow power-law tail (alpha ~ 0.10-0.13);
  (2) the key difference across LRs is that high-GSNR stationary reuse=1 runs scale near-linearly
      with LR (p* = 0.75-0.83), whereas low-GSNR reuse=16 online runs suffer sublinear clock
      compression (FKL p*=0.56, RKL p*=0.39).
- Geometry: 2x2 grid, fvstyle paper palette, audited via fv.audit(fig).
"""

import csv
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from examples.mirroropd.paths import store_root

from . import DOCS, OUT_DIR, figure_style

STORE = store_root()
METRICS_CSV = f"{DOCS}/experiments/teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"
FIXED_RISK_CSV = f"{DOCS}/experiments/rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv"


def fit_2param(xs, ys, u_min=32):
    mask = (xs >= u_min) & (ys > 0) & np.isfinite(ys)
    x, y = xs[mask], ys[mask]
    if len(x) < 4:
        return None
    slope, intercept = np.polyfit(np.log(x / 80.0), np.log(y), 1)
    alpha = float(-slope)
    A = float(np.exp(intercept))
    pred = A * ((x / 80.0) ** (-alpha))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    mape = float(np.mean(np.abs(y - pred) / y) * 100.0)
    return dict(A=A, alpha=alpha, r2=r2, mape=mape, n=len(x), y_start=float(y[0]), y_end=float(y[-1]))


def load_offline_jsonl(path, key="train_fkl", bsz=16, u_min=16, u_max=1056):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            s = r.get("step")
            v = r.get(key)
            if s is not None and v is not None and np.isfinite(v) and v > 0:
                u = int(s) - 1
                if u >= 1:
                    rows.append((u, float(v)))
    rows.sort(key=lambda t: t[0])
    xs, ys = [], []
    for start in range(u_min, u_max, bsz):
        chunk = [v for (u, v) in rows if start <= u < start + bsz]
        if len(chunk) >= bsz // 2:
            xs.append(start + (bsz - 1) / 2.0)
            ys.append(float(np.mean(chunk)))
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def main():
    fv = figure_style()
    # 1. Fit all 41 static teacher-student pairs in metrics.csv
    pairs = defaultdict(list)
    pair_meta = {}
    with open(METRICS_CSV) as f:
        for row in csv.DictReader(f):
            if row["panel"] != "Math":
                continue
            rid = row["run_id"]
            step = float(row["step"])
            hrkl = float(row["held_rkl"])
            pairs[rid].append((step, hrkl))
            pair_meta[rid] = (row["student"], row["teacher"], row["same_size"], row["added_stage"])

    group_stats = defaultdict(list)
    all_pair_fits = []
    for rid, pts in sorted(pairs.items()):
        pts.sort()
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        fit = fit_2param(xs, ys, u_min=32)
        if fit is None:
            continue
        student, teacher, same_size, added_stage = pair_meta[rid]
        if same_size == "True" and "no added sft" in added_stage.lower():
            grp = "Same-size RL"
        elif same_size == "True" and "added sft" in added_stage.lower():
            grp = "Same-size +SFT"
        elif same_size == "True":
            grp = "Same-size Public"
        elif "no added sft" in added_stage.lower():
            grp = "Cross-size RL"
        elif "added sft" in added_stage.lower():
            grp = "Cross-size +SFT"
        else:
            grp = "Cross-size Public"
        rel_end = ys[-1] / ys[0] if ys[0] > 0 else np.nan
        fit.update(run_id=rid, student=student, teacher=teacher, group=grp, rel_end=rel_end)
        group_stats[grp].append(fit)
        all_pair_fits.append(fit)

    print("=== 1. ALL 41 STATIC PAIRS (metrics.csv, held_rkl, u>=32 2-param power-law fit) ===")
    grp_order = [
        "Same-size RL",
        "Same-size +SFT",
        "Same-size Public",
        "Cross-size RL",
        "Cross-size +SFT",
        "Cross-size Public",
    ]
    for g in grp_order:
        items = group_stats[g]
        if not items:
            continue
        alphas = [x["alpha"] for x in items]
        r2s = [x["r2"] for x in items]
        mapes = [x["mape"] for x in items]
        rels = [x["rel_end"] for x in items]
        print(
            f"  {g:18s} (n={len(items):2d}) | alpha med={np.median(alphas):.3f} "
            f"[{np.min(alphas):.3f}, {np.max(alphas):.3f}] | "
            f"R2 med={np.median(r2s):.4f} | MAPE med={np.median(mapes):.2f}% | "
            f"L_end/L0 med={np.median(rels) * 100:.1f}%"
        )

    # 2. Fit all 7 large-scale stationary offline runs (reuse=1, 67K unique rollouts)
    offline_runs = [
        ("Base-T FKL 1e-6", f"{STORE}/models/offline-full-fkl-qwen3-1.7b-base-4x-lr1e6/metrics.jsonl", "train_fkl"),
        ("Base-T FKL 1e-5", f"{STORE}/models/offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/metrics.jsonl", "train_fkl"),
        ("Inst-T FKL 1e-6", f"{STORE}/models/offline-full-fkl-qwen4b-4x-lr1e6/metrics.jsonl", "train_fkl"),
        ("Inst-T FKL 1e-5", f"{STORE}/models/offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5/metrics.jsonl", "train_fkl"),
        ("Inst-S0 FKL 1e-6", f"{STORE}/models/offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6/metrics.jsonl", "train_fkl"),
        ("Inst-S0 FKL 1e-5", f"{STORE}/models/offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5/metrics.jsonl", "train_fkl"),
        (
            "Inst-T RKL 1e-5",
            f"{STORE}/models/offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5/metrics.jsonl",
            "train_rkl_diag",
        ),
    ]
    print("\n=== 2. ALL 7 LARGE-SCALE STATIONARY OFFLINE RUNS (reuse=1, 1058 steps, u>=32) ===")
    off_data = {}
    for label, path, key in offline_runs:
        if not os.path.exists(path):
            continue
        # Check key fallback for RKL run
        with open(path) as f:
            first = json.loads(f.readline())
        use_key = key if key in first else ("train_rkl" if "train_rkl" in first else "train_fkl")
        xs, ys = load_offline_jsonl(path, key=use_key, bsz=16, u_min=16, u_max=1056)
        fit = fit_2param(xs, ys, u_min=32)
        off_data[label] = (xs, ys, fit)
        print(
            f"  {label:18s} ({use_key:14s}) | alpha={fit['alpha']:.3f} | A={fit['A']:.3f} | "
            f"R2={fit['r2']:.4f} | MAPE={fit['mape']:.2f}% | {fit['y_start']:.3f} -> {fit['y_end']:.3f}"
        )

    # 3. Controlled 640-step Stationary (S0, T) vs Non-Stationary (S/Current) in fixed-risk.csv
    fr = defaultdict(list)
    with open(FIXED_RISK_CSV) as f:
        for row in csv.DictReader(f):
            if row["domain"] != "math":
                continue
            fr[(row["arm"], row["bank"])].append((float(row["outer"]) * 16.0, float(row["rkl"])))
    print("\n=== 3. CONTROLLED 640-STEP STATIONARY (S0, Q/T) VS NON-STATIONARY (Current) ===")
    fr_fits = {}
    for (arm, bank), pts in sorted(fr.items()):
        pts.sort()
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        fit = fit_2param(xs, ys, u_min=32)
        fr_fits[(arm, bank)] = (xs, ys, fit)
        if fit:
            print(
                f"  arm={arm:10s} eval_bank={bank:4s} | alpha={fit['alpha']:.3f} | A={fit['A']:.3f} | "
                f"R2={fit['r2']:.4f} | MAPE={fit['mape']:.2f}% | u32={fit['y_start']:.4f} -> u640={fit['y_end']:.4f}"
            )

    # ---- RENDER 2x2 FIGURE ----
    fv.apply_rc("paper")
    cols = fv.series_colors("paper", 4)
    ink = fv.NEUTRALS["vink"]
    mist = fv.NEUTRALS["vmist"]
    base_gray = fv.NEUTRALS["baseline"]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), constrained_layout=False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.10, wspace=0.25, hspace=0.33)

    # Panel (a): Large-scale stationary offline runs (log-log)
    ax = axes[0, 0]
    plot_off = [
        ("Base-T FKL 1e-6", cols[0], "-", 1.5),
        ("Base-T FKL 1e-5", cols[0], "--", 1.7),
        ("Inst-T FKL 1e-6", cols[1], "-", 1.5),
        ("Inst-T FKL 1e-5", cols[1], "--", 1.7),
        ("Inst-S0 FKL 1e-6", cols[2], "-", 1.5),
        ("Inst-S0 FKL 1e-5", cols[2], "--", 1.7),
    ]
    for lbl, c, ls, lw in plot_off:
        if lbl in off_data:
            xs, ys, fit = off_data[lbl]
            ax.plot(xs, ys, color=c, ls=ls, lw=lw, label=f"{lbl} ($\\alpha={fit['alpha']:.2f}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.12, 0.16, 0.22, 0.30, 0.42])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log)", fontsize=9.0)
    ax.set_ylabel("Stationary offline FKL (nats)", fontsize=9.0)
    ax.set_title("(a) 67K Stationary Offline FKL (reuse=1)", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(fontsize=7.2, frameon=False, ncol=1, loc="upper right")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): All 41 static pairs — alpha vs L_end/L_0 by teacher relation
    ax = axes[0, 1]
    grp_style = {
        "Same-size RL": (cols[0], "o"),
        "Same-size +SFT": (cols[1], "s"),
        "Same-size Public": (cols[1], "^"),
        "Cross-size RL": (cols[2], "D"),
        "Cross-size +SFT": (cols[3], "v"),
        "Cross-size Public": (cols[3], "P"),
    }
    for g in grp_order:
        items = group_stats[g]
        if not items:
            continue
        c, mk = grp_style[g]
        ax.scatter(
            [x["rel_end"] * 100.0 for x in items],
            [x["alpha"] for x in items],
            color=c,
            marker=mk,
            s=36,
            alpha=0.85,
            label=f"{g} (n={len(items)})",
        )
    ax.set_xlabel(r"End residual ratio $L_{320}/L_0$ (%)", fontsize=9.0)
    ax.set_ylabel(r"Power-law decay exponent $\alpha$", fontsize=9.0)
    ax.set_title(
        "(b) 41 Static Pairs: Teacher Realizability Governs $\\alpha$", fontsize=10.0, fontweight="bold", pad=6
    )
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    ax.grid(True, ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Controlled 640-step Stationary (S0, T) vs Non-Stationary (S/Current) on S0-Math bank
    ax = axes[1, 0]
    core_arms = [
        ("S0", "Stationary S0", cols[0], "-"),
        ("S", "Online Current (S)", cols[1], "--"),
        ("T", "Stationary Teacher (T)", cols[2], ":"),
    ]
    for a, nice_name, c, ls in core_arms:
        if (a, "S0") not in fr_fits:
            continue
        xs, ys, fit = fr_fits[(a, "S0")]
        mask = xs >= 16
        lbl = f"{nice_name}" + (f" ($\\alpha={fit['alpha']:.3f}$)" if fit else "")
        ax.plot(xs[mask], ys[mask], marker="o", ms=3.2, lw=1.8, ls=ls, color=c, label=lbl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.18, 0.22, 0.26, 0.30, 0.36])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Update step $u$ (log, $lr=10^{-6}$)", fontsize=9.0)
    ax.set_ylabel("Held-out Initial-Math RKL", fontsize=9.0)
    ax.set_title("(c) 640-Step Controlled: Stationary vs Online Current", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(fontsize=7.6, frameon=False, loc="lower left")
    ax.grid(True, which="major", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (d): Optimal LR clock exponent p* across all 5 multi-LR sweeps
    ax = axes[1, 1]
    labels_p = [
        "Offline\nBase-T\n(r=1)",
        "Offline\nInst-T\n(r=1)",
        "Offline\nInst-S0\n(r=1)",
        "Online\nFKL\n(r=16)",
        "Online\nRKL\n(r=16)",
    ]
    vals_p = [0.83, 0.82, 0.75, 0.56, 0.39]
    bar_cols = [cols[0], cols[0], cols[0], cols[1], cols[2]]
    x_pos = np.arange(len(labels_p))
    bars = ax.bar(x_pos, vals_p, color=bar_cols, width=0.58, alpha=0.9)
    ax.axhline(1.0, color=base_gray, ls="--", lw=1.0, label="SGD linear clock ($p=1.0$)")
    ax.axhline(0.5, color=ink, ls=":", lw=1.0, label="Sqrt clock ($p=0.5$)")
    for b, v in zip(bars, vals_p, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.025,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=ink,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_p, fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel(r"Optimal clock exponent $p^*$ in $u\eta^{p^*}$", fontsize=9.0)
    ax.set_title("(d) LR Acceleration Efficiency: Stationary vs Online", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")
    ax.grid(True, axis="y", ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.53,
        0.018,
        "Repository-wide stationary vs non-stationary power-law audit "
        "(41 static pairs, 7 offline 67K runs, 640-step controlled S0/T/Current, 5 LR sweeps).",
        ha="center",
        fontsize=8.0,
        color=base_gray,
    )

    fig.canvas.draw()
    probs = fv.audit(fig)
    print(f"\nfv.audit found {len(probs)} items:")
    for pr in probs[:10]:
        print(" ", pr)

    png_path = os.path.join(OUT_DIR, "fsl_all_stationary_vs_nonstationary_powerlaws.png")
    pdf_path = os.path.join(OUT_DIR, "fsl_all_stationary_vs_nonstationary_powerlaws.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
