# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate padd (PADD noise/coherence validation) and forecast (39-pair FSL forecast & plateau law).

Semantic ledger:
- padd: Panel A plots per-sample gradient variance trace tr(Sigma_u) vs update step u (log-log) for
  Online RKL (Qwen3-1.7B<-4B), Online FKL (Qwen3-1.7B<-4B), and Same-origin JustRL (R1-1.5B<-JustRL-1.5B);
  Panel B plots critical batch size B_noise(u) vs u with power-law fit on Online FKL u>=160 (R^2=0.9996),
  equilibrium ceiling on Online RKL u>=320 (B_eq~419), and operating batch B=256 reference line;
  Panel C compares controlled single-factor B_noise across RKL vs FKL and static S0 vs dynamic S.
- forecast: Panel A plots blind out-of-time forecast of u=320 held-out RKL fitted only on u<=128 across
  39 pairs (R1/Qwen3/Llama-3); Panel B plots irreducible floor ratio L_inf/L_0 vs late_efficiency (n=35);
  Panel C summarizes median L_inf/L_0 and late_efficiency across the 5 teacher-student relation regimes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr

from . import DOCS, OUT_DIR, figure_style


def make_padd() -> None:
    fv = figure_style()
    H, N = fv.HUES, fv.NEUTRALS
    theme = fv.apply_rc("paper")
    coh = pd.read_csv(DOCS / "theory/data/outcome-response/coherence.csv")

    def get_series(names, steps):
        sub = coh[coh["name"].isin(names)].copy()
        sub["u"] = sub["name"].map(dict(zip(names, steps, strict=False)))
        return sub.sort_values("u")

    rkl = get_series(
        [f"axis5_rkl_u{u:03d}_cur" for u in [16, 32, 80, 160, 320, 640, 960]], [16, 32, 80, 160, 320, 640, 960]
    )
    fkl = get_series(
        [f"axis5_fkl_u{u:03d}_cur" for u in [16, 32, 80, 160, 320, 640, 960]], [16, 32, 80, 160, 320, 640, 960]
    )
    jrl = get_series(["axis6_justrl_u48_cur", "axis6_justrl_u144_cur", "axis6_justrl_u480_cur"], [48, 144, 480])

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.15), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.19, wspace=0.28)

    # Panel A: var_trace vs u
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    ax.loglog(rkl["u"], rkl["var_trace"], "o-", color=H["vcoral"], lw=1.9, ms=5.5, label="Online RKL (4B)")
    ax.loglog(fkl["u"], fkl["var_trace"], "s-", color=H["vteal"], lw=1.9, ms=5.5, label="Online FKL (4B)")
    ax.loglog(jrl["u"], jrl["var_trace"], "^-", color=H["vgreen"], lw=1.9, ms=6.0, label="JustRL (Same-Origin)")

    # Reference power-law fit on JustRL
    lu_j = np.log(jrl["u"].values)
    sl_j, ic_j = np.polyfit(lu_j, np.log(jrl["var_trace"].values), 1)
    ux_j = np.geomspace(40, 600, 50)
    l_j = ax.loglog(ux_j, np.exp(ic_j + sl_j * np.log(ux_j)), "--", color=H["vgreen"], lw=1.1, alpha=0.7)[0]
    fv.mark_neutral(l_j)

    # Horizontal floor annotations
    h1 = ax.axhline(680, ls=":", color=H["vcoral"], lw=1.0, alpha=0.65)
    h2 = ax.axhline(55, ls=":", color=H["vteal"], lw=1.0, alpha=0.65)
    fv.mark_neutral(h1)
    fv.mark_neutral(h2)
    ax.text(20, 1150, r"$\sigma_\infty^2 \approx 680$ (flat)", color=H["vcoral"], fontsize=8.0)
    ax.text(20, 18, r"$\sigma_\infty^2 \approx 55$ ($12\times$ lower)", color=H["vteal"], fontsize=8.0)
    ax.text(18, 0.055, r"JustRL $\propto u^{-1.04}$ ($R^2=0.999$)", color=H["vgreen"], fontsize=8.0)

    ax.set_xlabel(r"Update step $u$")
    ax.set_ylabel(r"Gradient variance $\mathrm{tr}(\Sigma_u)$")
    ax.set_title("(A) Gradient Variance Trajectory", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_ylim(0.03, 3500)
    ax.set_xlim(12, 1300)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.38),
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor=N["vmist"],
        fontsize=7.6,
    )

    # Panel B: B_noise vs u
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    ax.loglog(rkl["u"], rkl["B_noise"], "o-", color=H["vcoral"], lw=1.9, ms=5.5, label="Online RKL (4B)")
    ax.loglog(fkl["u"], fkl["B_noise"], "s-", color=H["vteal"], lw=1.9, ms=5.5, label="Online FKL (4B)")
    ax.loglog(jrl["u"], jrl["B_noise"], "^-", color=H["vgreen"], lw=1.9, ms=6.0, label="JustRL (Same-Origin)")

    # Fit Online FKL u >= 160 and extrapolate to B=256
    fkl_late = fkl[fkl["u"] >= 160]
    sl_f, ic_f = np.polyfit(np.log(fkl_late["u"].values), np.log(fkl_late["B_noise"].values), 1)
    ux_f = np.geomspace(150, 2300, 60)
    l_f = ax.loglog(ux_f, np.exp(ic_f + sl_f * np.log(ux_f)), "--", color=H["vteal"], lw=1.2, alpha=0.8)[0]
    fv.mark_neutral(l_f)

    # Operating batch B=256 line
    hb = ax.axhline(256, ls="--", color=N["vink"], lw=1.2, alpha=0.75)
    fv.mark_neutral(hb)
    ax.text(15, 290, r"Operating batch $B=256$", color=N["vink"], fontsize=7.8)

    # Equilibrium ceiling & FKL slope text
    ax.text(240, 540, r"RKL late reading $\approx 419$", color=H["vcoral"], fontsize=7.8)
    ax.text(
        170,
        5.2,
        r"FKL $u\geq 160$: $\propto u^{+1.25}$" + "\n" + r"($R^2=0.9996$, $u_{256}\approx 2027$)",
        color=H["vteal"],
        fontsize=7.6,
    )

    ax.set_xlabel(r"Update step $u$")
    ax.set_ylabel(r"Critical batch size $B_{\mathrm{noise}}(u)$")
    ax.set_title("(B) Three-Regime $B_{\\mathrm{noise}}$ Dynamics", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_xlim(12, 2600)
    ax.set_ylim(3.5, 1100)

    # Panel C: Controlled single-factor B_noise bar comparison
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    lookup = coh.set_index("name")["B_noise"]
    labels = [
        "u0 S0\nFKL",
        "u0 S0\nRKL",
        "u160 Cur\nFKL",
        "u160 Cur\nRKL",
        "u160 S0\nRKL",
        "u320 Cur\nFKL",
        "u320 Cur\nRKL",
    ]
    keys = [
        "axis5_u0_fkl_on_init",
        "axis5_u0_rkl_on_init",
        "axis5_fkl_u160_cur",
        "axis5_rkl_u160_cur",
        "axis4_init_trained_u160_on_initial",
        "axis5_fkl_u320_cur",
        "axis5_rkl_u320_cur",
    ]
    vals = [float(lookup[k]) for k in keys]
    bar_colors = [H["vteal"], H["vcoral"], H["vteal"], H["vcoral"], H["vorange"], H["vteal"], H["vcoral"]]
    x = np.arange(len(labels))
    bars = ax.bar(
        x, [v - 1.0 for v in vals], bottom=1.0, width=0.62, color=bar_colors, edgecolor=N["vink"], linewidth=0.6
    )
    ax.set_yscale("log")
    ax.set_ylim(1.0, 1300)
    hb2 = ax.axhline(256, ls="--", color=N["vink"], lw=1.1, alpha=0.75)
    fv.mark_neutral(hb2)
    for rect, v in zip(bars, vals, strict=False):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v * 1.18,
            f"{v:.1f}" if v < 100 else f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=N["vink"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel(r"$B_{\mathrm{noise}}$ (log scale)")
    ax.set_title("(C) Controlled FKL vs RKL & Static $S_0$", fontsize=10.0, fontweight="bold", pad=8)

    fig.text(
        0.5,
        0.025,
        "Data source: coherence.csv (n=64 per-prompt gradients, Qwen3-1.7B "
        "<- Qwen3-4B-Instruct & R1-1.5B <- JustRL-1.5B).",
        ha="center",
        fontsize=7.8,
        color=N["baseline"],
    )

    fig.canvas.draw()
    probs = fv.audit(fig, scoped_ignore=[("bar-baseline-truncated", 2)])
    print("padd audit:", probs)
    fig.savefig(OUT_DIR / "fsl_padd_noise_and_coherence.png", dpi=240)
    fig.savefig(OUT_DIR / "fsl_padd_noise_and_coherence.pdf")
    plt.close(fig)


def make_forecast() -> None:
    fv = figure_style()
    H, N = fv.HUES, fv.NEUTRALS
    theme = fv.apply_rc("paper")
    met = pd.read_csv(
        DOCS / "experiments/teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"
    )
    math = met[(met["panel"] == "Math") & (met["budget"] >= 320)].copy()

    def fsl_model(u, L_inf, A, t0, alpha):
        return L_inf + A * np.power(t0 + u, -alpha)

    rows = []
    for rid in math["run_id"].unique():
        df = math[math["run_id"] == rid].sort_values("step")
        u = df["step"].values.astype(float)
        y = df["held_rkl"].values.astype(float)
        if len(u) < 10:
            continue
        # Early-only fit (u <= 128) WITHOUT future-data filtering (all 41 pairs!)
        early = u <= 128
        ue, ye = u[early], y[early]
        pred320 = np.nan
        L_inf_full = np.nan
        try:
            p0e = [max(ye[-1] * 0.7, 1e-4), max(ye[0] - ye[-1], 1e-3), 30.0, 0.5]
            popte, _ = curve_fit(
                fsl_model,
                ue,
                ye,
                p0=p0e,
                bounds=([0.0, 0.0, 1.0, 0.05], [max(ye[-1] * 1.05, 1e-3), 100.0, 500.0, 4.0]),
                maxfev=20000,
            )
            pred320 = float(fsl_model(320.0, *popte))
        except Exception:
            pass
        try:
            p0f = [max(y[-1] * 0.8, 1e-4), max(y[0] - y[-1], 1e-3), 30.0, 0.5]
            popt, _ = curve_fit(
                fsl_model,
                u,
                y,
                p0=p0f,
                bounds=([0.0, 0.0, 1.0, 0.05], [max(y[-1] * 1.05, 1e-3), 100.0, 500.0, 4.0]),
                maxfev=20000,
            )
            L_inf_full = float(popt[0])
        except Exception:
            pass
        end = df.iloc[-1]
        same = bool(end["same_size"])
        stage = str(end["added_stage"])
        if same and stage == "RL; no added SFT":
            cat = "Same-size RL"
        elif same and stage == "added SFT":
            cat = "Same-size +SFT"
        elif same:
            cat = "Same-size Other"
        elif stage == "RL; no added SFT":
            cat = "Cross-size RL"
        else:
            cat = "Cross-size +SFT/Ctrl"
        rows.append(
            {
                "run_id": rid,
                "cat": cat,
                "y0": y[0],
                "y128": float(ye[-1]),
                "y320": y[-1],
                "L_inf": L_inf_full,
                "L_inf_ratio": L_inf_full / y[0] if np.isfinite(L_inf_full) else np.nan,
                "pred320": pred320,
                "late_eff": end["late_efficiency"],
            }
        )
    res = pd.DataFrame(rows)

    cat_order = ["Same-size RL", "Same-size +SFT", "Same-size Other", "Cross-size RL", "Cross-size +SFT/Ctrl"]
    cat_style = {
        "Same-size RL": (H["vgreen"], "o"),
        "Same-size +SFT": (H["vteal"], "s"),
        "Same-size Other": (H["vgray"], "D"),
        "Cross-size RL": (H["vorange"], "^"),
        "Cross-size +SFT/Ctrl": (H["vcoral"], "v"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.25), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.19, wspace=0.28)

    # Panel A: Early (u<=128) -> u=320 forecast
    ax = axes[0]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    diag = ax.plot([0, 0.38], [0, 0.38], "--", color=N["baseline"], lw=1.1)[0]
    fv.mark_neutral(diag)
    for cat in cat_order:
        sub = res[res["cat"] == cat].dropna(subset=["pred320"])
        c, m = cat_style[cat]
        ax.scatter(
            sub["pred320"],
            sub["y320"],
            color=c,
            marker=m,
            s=36,
            alpha=0.9,
            edgecolor="white",
            linewidth=0.4,
            label=f"{cat} (n={len(sub)})",
        )

    vp = res.dropna(subset=["pred320"])
    r_p, _ = pearsonr(vp["y320"], vp["pred320"])
    sse_r2 = 1.0 - np.sum((vp["y320"] - vp["pred320"]) ** 2) / np.sum((vp["y320"] - np.mean(vp["y320"])) ** 2)
    mae = float(np.mean(np.abs(vp["y320"] - vp["pred320"])))
    mae_base = float(np.mean(np.abs(vp["y320"] - vp["y128"])))
    rel = np.median(np.abs(vp["y320"] - vp["pred320"]) / vp["y320"]) * 100
    print(
        f"forecast all-{len(vp)} pairs: SSE R^2={sse_r2:.4f}, r^2={r_p**2:.4f}, "
        f"MAE={mae:.5f} (vs L128 {mae_base:.5f}), MedRel={rel:.2f}%"
    )
    ax.text(
        0.015,
        0.28,
        f"All {len(vp)} pairs (unfiltered)\nSSE $R^2 = {sse_r2:.4f}$\n"
        f"MAE = {mae:.4f} (-{(1 - mae / mae_base) * 100:.0f}% vs $L_{{128}}$)\nMed. Err = {rel:.2f}%",
        fontsize=7.3,
        color=N["vink"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=N["vmist"], alpha=0.92),
    )
    ax.set_xlim(-0.01, 0.38)
    ax.set_ylim(-0.01, 0.38)
    ax.set_xlabel(r"Forecasted $u=320$ RKL (fitted on $u \leq 128$)")
    ax.set_ylabel(r"Observed $u=320$ held-out RKL")
    ax.set_title(f"(A) Temporal Holdout (All {len(vp)} Pairs)", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor=N["vmist"],
        fontsize=6.9,
        handletextpad=0.3,
    )

    # Panel B: L_inf/L_0 vs late_efficiency
    ax = axes[1]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    ve = res.dropna(subset=["late_eff", "L_inf_ratio"]).copy()
    ve["late_eff_plot"] = np.clip(ve["late_eff"], -0.1, 1.55)
    for cat in cat_order:
        sub = ve[ve["cat"] == cat]
        c, m = cat_style[cat]
        ax.scatter(
            sub["L_inf_ratio"] * 100,
            sub["late_eff_plot"],
            color=c,
            marker=m,
            s=38,
            alpha=0.9,
            edgecolor="white",
            linewidth=0.4,
        )

    hz = ax.axhline(0.0, ls=":", color=N["baseline"], lw=1.0)
    fv.mark_neutral(hz)
    r_e, _ = spearmanr(ve["L_inf_ratio"], ve["late_eff"])
    ax.text(
        38,
        1.18,
        r"Descriptive $\rho = " + f"{r_e:.4f}$\n(same-trajectory, n = {len(ve)})",
        fontsize=7.7,
        color=N["vink"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=N["vmist"], alpha=0.92),
    )
    ax.text(4, 1.44, "DeepScaleR = 3.38 (clipped)", fontsize=7.0, color=N["baseline"])
    ax.set_xlim(-3, 102)
    ax.set_ylim(-0.15, 1.65)
    ax.set_xlabel(r"Fitted asymptote ratio $L_\infty / L_0$ (%)")
    ax.set_ylabel(r"Late transfer efficiency ($\Delta$held / $\Delta$train)")
    ax.set_title("(B) Asymptote Ratio vs Late Transfer", fontsize=10.0, fontweight="bold", pad=8)

    # Panel C: Grouped median comparison by category
    ax = axes[2]
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)
    short_names = ["Same\nRL", "Same\n+SFT", "Same\nOther", "Cross\nRL", "Cross\n+SFT/Ctrl"]
    med_floor = [res[res["cat"] == c]["L_inf_ratio"].median() for c in cat_order]
    med_eff = [res[res["cat"] == c]["late_eff"].dropna().median() for c in cat_order]
    x = np.arange(len(cat_order))
    w = 0.36
    b1 = ax.bar(
        x - w / 2,
        med_floor,
        width=w,
        color=H["vcoral"],
        edgecolor=N["vink"],
        linewidth=0.5,
        label=r"Median $L_\infty / L_0$",
    )
    b2 = ax.bar(
        x + w / 2, med_eff, width=w, color=H["vteal"], edgecolor=N["vink"], linewidth=0.5, label="Median late eff."
    )
    for r1, v1 in zip(b1, med_floor, strict=False):
        ax.text(
            r1.get_x() + r1.get_width() / 2,
            v1 + 0.025,
            f"{v1:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=H["vcoral"],
        )
    for r2, v2 in zip(b2, med_eff, strict=False):
        ax.text(
            r2.get_x() + r2.get_width() / 2,
            v2 + 0.025,
            f"{v2:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=H["vteal"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.6)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Ratio (dimensionless)")
    ax.set_title("(C) Phase Regimes by Teacher Lineage", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor=N["vmist"], fontsize=7.5)

    fig.text(
        0.5,
        0.025,
        "Data source: fixed-state-results metrics.csv (all 41 pairs "
        "across R1, Qwen3, Llama-3; Math held-out panel, 0-320 updates).",
        ha="center",
        fontsize=7.8,
        color=N["baseline"],
    )

    fig.canvas.draw()
    probs = fv.audit(fig)
    print("forecast audit:", probs)
    fig.savefig(OUT_DIR / "fsl_39pair_forecast_and_plateau.png", dpi=240)
    fig.savefig(OUT_DIR / "fsl_39pair_forecast_and_plateau.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_padd()
    make_forecast()
    print("Saved padd and forecast to", OUT_DIR)
