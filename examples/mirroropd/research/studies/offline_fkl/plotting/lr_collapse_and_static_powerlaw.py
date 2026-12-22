#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate lr_collapse_and_static_powerlaw (audited):
Panel A: Pre-update aligned (u = step - 1 >= 1) matched-(eta*u) gap y(1e-5) - y(1e-6) in Offline Full-FKL.
Panel B: anchored power law L(u) = c + (L0 - c)*(1 + u/tau)^(-alpha) on 640-step controlled S0/S/T (Init-Math).
Panel C: Illustrative Lyapunov scaling contrasting Fixed-M (1/B, 12x) vs AdamW noise-regime (1/sqrt(B), sqrt(12)=3.46x).
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from examples.mirroropd.paths import models_root

from . import DOCS, OUT_DIR, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS
    INK = N["vink"]

    STORE = models_root()

    def load_offline_preupdate(name: str):
        """train_fkl at logged step k is evaluated BEFORE the k-th optimizer update -> u_done = k - 1."""
        recs = [json.loads(line) for line in (STORE / name / "metrics.jsonl").read_text().splitlines()]
        u_done = np.array([r["step"] - 1 for r in recs], dtype=float)
        y = np.array([r["train_fkl"] for r in recs], dtype=float)
        return u_done, y

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), constrained_layout=True)

    # ---------------- Panel A: Pre-update aligned matched-(eta*u) gap ----------------
    ax = axes[0]
    bins = [(1, 5), (6, 12), (13, 22), (23, 34), (35, 47), (48, 75), (76, 105)]

    for tag, n6, n5, col, mk in [
        (
            "Base (1e-5 vs 1e-6)",
            "offline-full-fkl-qwen3-1.7b-base-4x-lr1e6",
            "offline-full-fkl-qwen3-1.7b-base-4x-lr1e5",
            H["vblue"],
            "o",
        ),
        (
            "Inst (1e-5 vs 1e-6)",
            "offline-full-fkl-qwen4b-4x-lr1e6",
            "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5",
            H["vcoral"],
            "s",
        ),
    ]:
        u6, y6 = load_offline_preupdate(n6)
        u5, y5 = load_offline_preupdate(n5)
        ts, gaps = [], []
        for lo, hi in bins:
            if hi * 10 > u6[-1]:
                continue
            m5 = y5[(u5 >= lo) & (u5 <= hi)].mean()
            m6 = y6[(u6 >= lo * 10) & (u6 <= hi * 10)].mean()
            ts.append(0.5 * (lo + hi) * 1e-5)
            gaps.append((m5 - m6) * 1000.0)
        print(f"Pre-update aligned {tag}: gaps (m-nats) = {[round(g, 2) for g in gaps]}")
        ax.plot(ts, gaps, color=col, marker=mk, markersize=4.8, lw=1.9, label=tag)

    ax.axhline(0.0, color=INK, ls="-", lw=0.8, alpha=0.6)
    ax.axhline(13.4, color=H["vgray"], ls=":", lw=1.1, label="Prior binned avg (13.4 m-nats)")
    ax.set_xscale("log")
    ax.set_xlabel("Matched Completed Intrinsic Time t = eta * u [log]", fontsize=8.4)
    ax.set_ylabel("y(1e-5) - y(1e-6) (milli-nats)", fontsize=8.6)
    ax.set_title("(A) Pre-Update Aligned Offline FKL Gap", fontsize=9.8, fontweight="bold")
    ax.set_ylim(-15.0, 26.0)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    # ---------------- Panel B: 3-Parameter Anchored Power-Law on Controlled 640-Step S0/S/T ----------------
    ax = axes[1]
    fr = pd.read_csv(DOCS / "experiments/rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv")
    fr_m = fr[(fr["domain"] == "math") & (fr["arm"].isin(["S0", "S", "T"])) & (fr["bank"] == "S0")].copy()
    fr_m["u"] = fr_m["outer"] * 16

    def anchored_pmod(u, c, tau, alpha, L0):
        return c + (L0 - c) * np.power(1.0 + u / tau, -alpha)

    series_b = [
        ("Static S0 (Init-Math)", fr_m[fr_m["arm"] == "S0"], H["vorange"], "o", "-"),
        ("Dynamic S (Init-Math)", fr_m[fr_m["arm"] == "S"], H["vblue"], "s", "--"),
        ("Static T (Init-Math)", fr_m[fr_m["arm"] == "T"], H["vcoral"], "^", "-."),
    ]
    for lab, sub, col, mk, ls in series_b:
        sub = sub.sort_values("u")
        uu = sub["u"].values.astype(float)
        yy = sub["rkl"].values.astype(float)
        L0 = yy[0]
        ax.scatter(uu, yy, color=col, marker=mk, s=26, zorder=5)
        popt, _ = curve_fit(
            lambda u, c, tau, a, L0=L0: anchored_pmod(u, c, tau, a, L0),
            uu,
            yy,
            p0=[yy[-1] * 0.8, 30.0, 0.3],
            bounds=([0.0, 0.5, 0.02], [L0, 5000.0, 3.0]),
            maxfev=10000,
        )
        yhat = anchored_pmod(uu, *popt, L0)
        r2 = 1.0 - np.sum((yy - yhat) ** 2) / np.sum((yy - yy.mean()) ** 2)
        u_grid = np.linspace(0, 640, 200)
        ax.plot(
            u_grid,
            anchored_pmod(u_grid, *popt, L0),
            color=col,
            ls=ls,
            lw=1.7,
            label=f"{lab}: c={popt[0]:.3f}, R2={r2:.4f}",
        )

    ax.set_xlabel("Optimizer Update Step u (B=64, reuse=16, RKL)", fontsize=8.4)
    ax.set_ylabel("Held-Out Initial-Math RKL (H1024)", fontsize=8.6)
    ax.set_title("(B) 3-Param Anchored Fit (c Is Window-Sensitive)", fontsize=9.6, fontweight="bold")
    ax.set_ylim(0.22, 0.39)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)

    # ---------------- Panel C: Illustrative Fixed-M vs AdamW Noise Scaling ----------------
    ax = axes[2]
    B_grid = np.logspace(1.2, 3.5, 200)
    fixed_m_rkl = 256.0 / B_grid
    fixed_m_fkl = (256.0 / B_grid) / 12.0
    adamw_rkl = np.sqrt(256.0 / B_grid)
    adamw_fkl = np.sqrt(256.0 / B_grid) / np.sqrt(12.0)

    ax.plot(B_grid, fixed_m_rkl, color=H["vcoral"], lw=1.9, label="Fixed-M RKL (1/B)")
    ax.plot(B_grid, fixed_m_fkl, color=H["vblue"], lw=1.9, label="Fixed-M FKL (1/B, 12x lower)")
    ax.plot(B_grid, adamw_rkl, color=H["vcoral"], lw=1.9, ls="--", label="AdamW approx RKL (1/sqrt(B))")
    ax.plot(B_grid, adamw_fkl, color=H["vblue"], lw=1.9, ls="--", label="AdamW approx FKL (3.5x lower)")
    ax.axvline(256, color=INK, ls=":", lw=1.1)
    ax.text(285, 6.0, "B = 256", fontsize=7.6, color=INK, fontweight="bold")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(16, 3200)
    ax.set_ylim(0.005, 30)
    ax.set_xlabel("Batch Size B [log]", fontsize=8.6)
    ax.set_ylabel("Relative Training Energy Q_H (RKL@256 = 1)", fontsize=8.2)
    ax.set_title("(C) Fixed-M vs AdamW Scaling (Illustrative)", fontsize=9.8, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Panel A: offline metrics.jsonl (pre-update u=step-1). Panel "
        "B: fixed-risk.csv (Init-Math). Panel C: illustrative Q_H scaling (not held-out risk).",
        y=-0.02,
        fontsize=7.3,
        color=H["vgray"],
    )

    issues = fv.audit(fig)
    print("lr_collapse_and_static_powerlaw audit:", issues)
    fig.savefig(OUT_DIR / "lr_collapse_and_static_powerlaw.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "lr_collapse_and_static_powerlaw.pdf", bbox_inches="tight")
    print("Saved clean lr_collapse_and_static_powerlaw to", OUT_DIR)


if __name__ == "__main__":
    main()
