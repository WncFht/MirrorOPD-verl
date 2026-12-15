# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the reviewed paper PNGs without editing exp.md or launching evaluation.

CUDA_VISIBLE_DEVICES="" python -m examples.mirroropd.research.studies.coherence_plateau.plot_exp_review
Optional arguments are figure numbers, e.g. 14 18 19. Figure 14 generates both images.
"""

from __future__ import annotations

import argparse
from itertools import groupby

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from examples.mirroropd.research.studies.coherence_plateau import exp_figure_data as data
from examples.mirroropd.research.studies.coherence_plateau.exp_figure_style import (
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    INK,
    OBJECTIVES,
    ORANGE,
    PINK,
    TEAL,
    VIOLET,
    dot,
    header,
    key,
    legend,
    save,
    style,
)

BASE, EMA, SAMPLE, LOSSES, NAMES = data.BASE, data.EMA, data.SAMPLE, data.LOSSES, data.NAMES
COLORS = dict(zip(LOSSES, list(OBJECTIVES.values())[:6], strict=True))
COLORS.update(dict(zip(SAMPLE, (BLUE, PINK, TEAL, VIOLET, ORANGE), strict=True)))
COLORS.update({"r512-globalnorm": GRAY, "rkl-ema-tau0p15": GREEN, "rkl-ema-tau0p35": CORAL})
MARKERS = dict(zip(SAMPLE, ("o", "s", "D", "^", "P"), strict=True))
MARKERS.update(dict(zip(LOSSES[1:], "sD^PX", strict=True)))


def series(ax, pts, x, y, c, marker, ls="-", lw=2):
    ax.plot([p[x] for p in pts], [p[y] for p in pts], marker=marker, color=c, ls=ls, lw=lw)


def trajectory(rows):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.79, bottom=0.13, hspace=0.64, wspace=0.24)
    header(
        fig,
        "Checkpoint trajectories by sampling policy and loss",
        "Top   ·   RKL sampling policies          Bottom   ·   current-policy losses",
    )
    initial = next(row for row in data.tables.ROWS if row.stage == data.tables.INITIAL)
    m = data.read(initial.math / "metrics.json")
    o = data.read(initial.ood / "metrics.json")
    fig.text(
        0.965,
        0.933,
        f"u0    Math5 {100 * data.macro(m, data.tables.MATH5):.2f}%    "
        f"OOD3 {100 * data.macro(o, data.tables.OOD3):.2f}%    "
        f"Rep {100 * data.macro(m, data.tables.MATH5, 'finish_reason/repetition_fraction'):.2f}%",
        ha="right",
        va="top",
        color=GRAY,
        fontsize=10,
    )
    for i, arms in enumerate((SAMPLE, LOSSES)):
        legends = []
        for a in arms:
            label = "RKL" if i and a == BASE else NAMES[a]
            legends.append(key(label, COLORS[a], MARKERS[a], True))
        legend(fig, legends, 0.854 if not i else 0.464)
        for j, (k, title) in enumerate(
            zip(
                ("math", "ood", "fkl_t", "rep"),
                ("Math5 accuracy (%)", "OOD3 accuracy (%)", "Heldout FKLₜ", "Math5 repetition (%)"),
                strict=True,
            )
        ):
            ax = axes[i, j]
            for a in arms:
                pts = [p for p in rows if p["arm"] == a]
                if k == "fkl_t":
                    pts = [dict(u=u, fkl_t=d[k]) for u, d in sorted(data.heldout(a).items()) if u <= pts[-1]["u"]]
                    ax.plot([p["u"] for p in pts], [p[k] for p in pts], color=COLORS[a], lw=1.8)
                    pts = [p for p in rows if p["arm"] == a]
                    series(ax, pts, "u", k, COLORS[a], MARKERS[a], "none")
                else:
                    series(ax, pts, "u", k, COLORS[a], MARKERS[a])
            ax.set_title(title)
            ax.set_xticks([0, 80, 160, 240, 320] if not i else [0, 80, 160, 240, 320, 400, 480])
            ax.set_xlim(-8, 330 if not i else 495)
            if i:
                ax.set_xlabel("Optimizer updates")
            if k == "rep":
                ax.set_ylim(bottom=-0.3)
    save(
        fig,
        "fig18_plateau_convergence_trajectories",
        "Dataset means receive equal weight. Lines in the KL panels use logged outer updates, "
        "with symbols at evaluated checkpoints. Axis ranges vary by row.",
    )


def by_arm(ax, rows, x, y):
    for arm, points in groupby(sorted(rows, key=lambda p: (p["arm"], p["u"])), key=lambda p: p["arm"]):
        pts = list(points)
        marker = MARKERS.get(arm, "o") if arm in SAMPLE else "o"
        color = OBJECTIVES.get(pts[0]["objective"], PINK)
        series(ax, pts, x, y, color, marker, "-" if arm in SAMPLE or arm in LOSSES else "--", 1.45)


def objective_key(fig, y, extra=()):
    legend(
        fig,
        [key(a, c) for a, c in OBJECTIVES.items()]
        + list(extra)
        + [key("S0 4K", INK, "s"), key("S0 7K", INK, "D"), key("b128", INK, "^"), key("EMA", INK, "P")],
        y,
    )


def rho(pts, x):
    return spearmanr([p[x] for p in pts], [p["math"] for p in pts]).statistic


def proxy(rows):
    pts = [p for p in rows if "fkl_t" in p]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9))
    fig.subplots_adjust(left=0.075, right=0.977, top=0.774, bottom=0.115, hspace=0.45, wspace=0.2)
    header(
        fig,
        "Heldout KL and Math5 accuracy",
        f"{len(pts)} of {len(rows)} trained Math5 checkpoints have static KL. Each line joins "
        "one arm in update order. Color indicates the objective.",
    )
    objective_key(fig, 0.855)
    for ax, k, t in zip(
        axes.flat,
        ("rkl_i", "fkl_i", "fkl_t"),
        ("RKL on initial prefixes", "FKL on initial prefixes", "FKL on teacher prefixes"),
        strict=False,
    ):
        by_arm(ax, pts, k, "math")
        ax.set_title(f"{t}   ·   ρ = {rho(pts, k):+.3f}")
        ax.set_ylabel("Math5 (%)")
        ax.set_ylim(33.7, 55.1)
    ax = axes[1, 1]
    late = [p for p in pts if p["u"] >= 160 and p["objective"] == "RKL"]
    opt = [p for p in late if p["arm"] in (*data.OPT, BASE)]
    orig = [p for p in opt if p["arm"] != BASE or p["u"] == 160]
    ax.set_title("Late RKL runs   ·   u ≥ 160")
    by_arm(ax, late, "fkl_t", "math")
    ax.set_ylabel("Math5 (%)")
    ax.set_xlabel("FKL on teacher prefixes")
    for p in opt:
        if p["arm"] == BASE:
            ax.annotate(
                f"u{p['u']}",
                (p["fkl_t"], p["math"]),
                xytext=(0, -16),
                textcoords="offset points",
                ha="center",
                color=BLUE,
                fontsize=10,
            )
    ax.set_xlim(0.239, 0.27)
    ax.set_ylim(45.9, 52.6)
    for i, (label, s) in enumerate([("Original", orig), ("+ u240, u320", opt), ("+ S0, EMA", late)]):
        ax.text(
            0.025,
            0.91 - i * 0.105,
            f"{label}   n={len(s)}   ρ={rho(s, 'fkl_t'):+.3f}",
            transform=ax.transAxes,
            fontsize=10,
            weight="bold",
            ha="left",
        )
    save(
        fig,
        "fig19_heldout_kl_proxy_correlation",
        "Spearman ρ uses KL as measured. Late-stage subsets are cumulative. The original "
        "subset includes current RKL and optimizer variants.",
    )


def displacement(rows):
    rows = data.displacement_points(rows)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.12, hspace=0.42, wspace=0.18)
    header(
        fig,
        "Parameter displacement from the initial student",
        "Total L2 distance includes the backbone and tied vocabulary weights. Lines connect "
        "checkpoints of the same arm.",
    )
    objective_key(fig, 0.855, [key("Prox", PINK)])
    for ax, (metric, title) in zip(
        axes.flat,
        [
            ("math", "Math5 accuracy"),
            ("ood", "OOD3 accuracy"),
            ("gpqa", "GPQA-Diamond accuracy"),
            ("emb_energy_pct", "Embedding / head energy share"),
        ],
        strict=True,
    ):
        pts = [p for p in rows if metric in p]
        by_arm(ax, pts, "tot", metric)
        ax.set_title(f"{title} (%)    ·    n = {len(pts)}")
        ax.set_xticks(np.arange(0, 3.61, 0.6))
        ax.set_xlim(0, 3.68)
        ax.set_xlabel("Total displacement  ‖Δθ‖₂")
    save(
        fig,
        "fig14_displacement_vs_accuracy_and_ood",
        "All registered exports. Energy share is 100 × ‖Δθemb‖² / ‖Δθ‖². The ε=1e−6 u80 "
        "exports differ by suite, so each uses its own distance.",
    )


def predict(points, target, group, train=None):
    def design(rows):
        features = [p.get("ood_kl", p) if target == "ood" else p for p in rows]
        return np.array([[1, p["fkl_t"], p["rkl_i"], p["rkl_t"]] for p in features])

    x = design(points)
    y = np.array([p[target] for p in points])
    if train is None:
        ids = np.array([p[group] for p in points])
        if target == "ood" and group == "arm":
            # The OOD export in the ε=1e−6 u80 row is a separate optimizer run.
            ids = np.array([p["row"].theta_key if "ood_kl" in p else p[group] for p in points])
        pred = np.empty_like(y)
        for g in np.unique(ids):
            test = ids == g
            pred[test] = x[test] @ np.linalg.lstsq(x[~test], y[~test], rcond=None)[0]
    else:
        pred = x @ np.linalg.lstsq(design(train), [p[target] for p in train], rcond=None)[0]
    err = pred - y
    return err, 1 - np.mean(err**2) / y.var(), np.mean(abs(err)), np.corrcoef(y, pred)[0, 1]


def prediction(rows):
    pts = [p for p in rows if "fkl_t" in p]
    # Reproduce the original cohort with its archived joins and method groups.
    old = [
        dict(p, key=p["slug"], arm=p["slug"].rsplit("-u", 1)[0], objective=p["group"], math=p["math5"], ood=p["ood3"])
        for p in data.analysis("delta_theta_and_heldout_corr", "joined_metrics.json")
        if p["dt"] and p.get("fkl_t")
    ]
    transfer = [p for p in pts if p["arm"] in SAMPLE[1:]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.745, bottom=0.405, wspace=0.19)
    header(
        fig,
        "How well do three heldout KL values predict accuracy?",
        "OLS with intercept, FKLₜ, RKLᵢ and RKLₜ. Each fold refits the model. Displacement is "
        "shown for context and is excluded from the fit.",
    )
    objective_key(fig, 0.84)
    for ax, g, name in zip(
        axes,
        ("key", "arm", "objective"),
        ("Leave one point out", "Leave one arm out", "Leave one objective out"),
        strict=True,
    ):
        err, r2, mae, r = predict(pts, "math", g)
        print(name, len(pts), r2, mae, r)
        ax.axhline(0, lw=1, color=GRAY)
        by_arm(ax, [dict(p, error=v) for p, v in zip(pts, err, strict=True)], "tot", "error")
        folds = str(len({p[g] for p in pts}))
        if g == "arm" and any("ood_kl" in p for p in pts):
            folds += f"/{int(folds) + 1}"
        ax.set_title(f"{name}   ·   {folds} folds")
        ax.set(xlim=(0, 3.68), xticks=np.arange(0, 3.61, 0.6), xlabel="Total displacement  ‖Δθ‖₂")
    axes[0].set_ylabel("Math5 prediction − observed (pp)")
    low, high = zip(*(ax.get_ylim() for ax in axes), strict=True)
    for ax in axes:
        ax.set_ylim(min(low), max(high))
    for i, (label, cohort, target) in enumerate(
        [("Math5", pts, "math"), ("OOD3", pts, "ood"), ("Math5 archive", old, "math"), ("OOD3 archive", old, "ood")]
    ):
        y = 0.26 - i * 0.044
        fig.text(0.04, y, f"{label}   n={len(cohort)}", weight="bold")
        for ax, g in zip(axes, ("key", "arm", "objective"), strict=True):
            _, r2, mae, r = predict(cohort, target, g)
            fig.text(
                ax.get_position().x1 - 0.004,
                y,
                f"R² {r2:+.3f}    MAE {mae:.2f}",
                ha="right",
                color=BLUE if i < 2 else GRAY,
            )
    scores = [predict(transfer, t, None, train=old)[2] for t in ("math", "ood")]
    fig.text(
        0.04,
        0.077,
        f"Transfer test   ·   Fit on {len(old)} archived points, test on {len(transfer)} S0 / EMA points"
        f"    ·    MAE   Math5 {scores[0]:.2f} pp    OOD3 {scores[1]:.2f} pp",
        weight="bold",
        color=TEAL,
    )
    save(
        fig,
        "fig14_heldout_delta_theta_vs_acc",
        "MAE in pp. Arm folds differ by suite (Math5 / OOD3) due to distinct u80 exports. "
        "The archive uses its original seven method groups.",
    )


def forest(rows):
    fig, axes = plt.subplots(1, 4, figsize=(14, 15.6))
    fig.subplots_adjust(left=0.193, right=0.98, top=0.884, bottom=0.065, wspace=0.15)
    header(
        fig,
        "Accuracy and repetition at matched updates",
        "Ranked by raw Math5 within each stage. Whiskers are 95% percentile intervals from "
        "4,000 within-dataset question bootstraps.",
    )
    ticks, labels = [], []
    pos = 0
    for step in (80, 160, 240, 320):
        pts = sorted([p for p in rows if p["u"] == step], key=lambda p: -p["math"])
        for ax in axes:
            ax.axhspan(pos - 0.52, pos + 0.48, color="#e9eff5", lw=0)
        ticks.append(pos)
        labels.append(f"u{step}    ·    {len(pts)} arms")
        pos += 1
        for p in pts:
            a = p["arm"]
            ticks.append(pos)
            labels.append(NAMES[a] if a != BASE else "RKL current")
            for ax, k in zip(axes, ("math", "clean", "ood", "rep"), strict=True):
                if k not in p:
                    ax.text(
                        0.5,
                        pos,
                        "unavailable",
                        transform=ax.get_yaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=10,
                        color=GRAY,
                    )
                else:
                    dot(ax, p[k], pos, p[k + "_ci"], COLORS.get(a, GRAY))
            pos += 1
    for j, (ax, title) in enumerate(
        zip(axes, ("Math5 raw (%)", "Math5 clean (%)", "OOD3 raw (%)", "Math5 Rep (%)"), strict=True)
    ):
        ax.set_title(title, pad=29)
        ax.set_ylim(pos - 0.4, -0.6)
        ax.set_yticks(ticks, labels if not j else [])
        ax.grid(axis="y", color="#f0f3f5")
        ax.tick_params(axis="x", top=True, labeltop=True)
        if j < 2:
            ax.set_xlim(30, 60)
            ax.set_xticks(range(35, 60, 5))
        if j == 3:
            ax.set_xlim(left=-0.7)
    for label in axes[0].get_yticklabels():
        if label.get_text().startswith("u"):
            label.set_weight("bold")
            label.set_color(INK)
    save(
        fig,
        "fig13_math5_n32_and_ood_ci",
        "Clean requires a correct stop by 24,576 tokens. Rep counts repetition finishes. "
        "The ε=1e−6 u80 row uses different exports for Math5 and OOD3.",
    )


def mechanism(rows):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    fig.subplots_adjust(left=0.167, right=0.98, top=0.76, bottom=0.13, wspace=0.2, hspace=0.49)
    header(
        fig,
        "Sampling and truncation at the same update",
        "Current RKL (b256) and R512-hard (b64) have a 16K training cap. S0 and EMA use the "
        "caps shown. Math5 evaluation uses 24K.",
    )
    legend(fig, [key("Raw score", INK), key("Clean stop", TEAL, "D"), key("Same-step current", BLUE, "s")], 0.845)
    arms = (*SAMPLE[:4], "r512-globalnorm", EMA)
    for i, u in enumerate((80, 160)):
        subset = {p["arm"]: p for p in rows if p["u"] == u}
        for ax, title in zip(
            axes[i], ("Math5 length (k tokens)", "Math5 accuracy (%)", "GPQA-D Δ vs current (pp)"), strict=True
        ):
            ax.set_title(f"u{u}   ·   {title}")
            ax.set_ylim(5.55, -0.55)
            ax.set_yticks(
                range(6), [NAMES[a] if a != EMA else "EMA τ=.05 7K" for a in arms] if ax == axes[i, 0] else []
            )
        left, mid, right = axes[i]
        left.set(xlim=(0, 16), xticks=[0, 4, 8, 12, 16])
        mid.set(xlim=(46, 54.5), xticks=[46, 48, 50, 52, 54])
        right.set(xlim=(-12, 14), xticks=[-10, -5, 0, 5, 10])
        right.axvline(0, color=BLUE, lw=1)
        for y, a in enumerate(arms):
            p = subset.get(a)
            if not p:
                for ax in axes[i]:
                    ax.text(
                        0.5,
                        y,
                        "no checkpoint",
                        transform=ax.get_yaxis_transform(),
                        color=GRAY,
                        va="center",
                        ha="center",
                        bbox=dict(color="white", pad=0.5),
                    )
                continue
            left.barh(y, p["length"], color=COLORS[a], height=0.42)
            left.text(p["length"] + 0.3, y, f"{p['length']:.2f}", va="center", fontsize=10)
            mid.plot([p["clean"], p["math"]], [y + 0.105, y - 0.105], lw=1.8, color=GRAY)
            mid.plot(p["math"], y - 0.105, "o", color=INK, ms=8)
            mid.plot(p["clean"], y + 0.105, "D", color=TEAL, ms=6)
            if "gpqa" not in p:
                right.text(
                    0.5,
                    y,
                    "no GPQA evaluation",
                    transform=right.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    bbox=dict(color="white", pad=1),
                    color=GRAY,
                )
            elif a == BASE:
                right.plot(0, y, "s", color=BLUE)
            else:
                diff, ci = data.paired_gpqa(p, subset[BASE])
                dot(right, diff, y, ci, COLORS[a])
    diff, (lo, hi) = data.paired_gpqa(subset["rkl-s0-4k"], subset["r512-globalnorm"])
    save(
        fig,
        "fig20_s0_vs_r512_three_mechanism",
        "Math5 uses five equal dataset weights. GPQA intervals resample paired questions "
        f"(95%). At u160, S0 4K − R512-hard = {diff:+.2f} pp [{lo:+.2f}, {hi:+.2f}].",
    )


def ema(rows):
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5))
    fig.subplots_adjust(left=0.052, right=0.98, top=0.65, bottom=0.215, wspace=0.29)
    header(
        fig,
        "Formal 7K rollout experiments",
        "Teacher-prefix KL is measured during training. Accuracy panels use completed "
        "checkpoint evaluations at 80, 160 and 240 updates.",
    )
    handles = []
    for a, m in zip((EMA, "rkl-ema-tau0p15", "rkl-ema-tau0p35", "rkl-s0-7k"), ("P", "^", "s", "D"), strict=True):
        if not (data.tables.RUNS / data.TRAIN[a] / "metrics.jsonl").exists():
            continue
        history = data.heldout(a)
        pts = [p for p in rows if p["arm"] == a]
        if a not in SAMPLE:
            for u in (80, 160, 240):
                row = data.tables.row("", a, f"{a}-u{u}", None, None)
                p = {"u": u}
                if (row.math / "metrics.json").exists():
                    p["math"] = 100 * data.macro(data.read(row.math / "metrics.json"), data.tables.MATH5)
                if (row.ood / "metrics.json").exists():
                    o = data.read(row.ood / "metrics.json")
                    p.update(ood=100 * data.macro(o, data.tables.OOD3), gpqa=100 * data.macro(o, ["GPQA-Diamond"]))
                if len(p) > 1:
                    pts.append(p)
        label = "S0 7K" if a == "rkl-s0-7k" else "EMA τ=." + a[-2:]
        handles.append(key(label + ("   (KL only)" if not pts else ""), COLORS[a], m, True))
        for ax, k in zip(axes, ("fkl_t", "math", "ood", "gpqa"), strict=True):
            matched = (
                [p for p in pts if k in p]
                if k != "fkl_t"
                else [dict(u=u, **v) for u, v in sorted(history.items()) if u in (80, 160, 240)]
            )
            series(ax, matched, "u", k, COLORS[a], m)
    legend(fig, handles, 0.785)
    for ax, t in zip(axes, ("Heldout FKLₜ", "Math5 (%)", "OOD3 (%)", "GPQA-Diamond (%)"), strict=True):
        ax.set_title(t)
        ax.set(xticks=[80, 160, 240], xlim=(67, 253), xlabel="Optimizer updates")
    save(
        fig,
        "fig16_outer_tail_explosion_and_ema",
        "All points are observations. S0 freezes the rollout policy at initialization. Missing "
        "evaluations are omitted. The 48-update pilot is excluded.",
    )


def optimizers(rows):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.9))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.66, bottom=0.21, wspace=0.22)
    header(
        fig,
        "RKL optimizer comparisons by update",
        "Both axes use the same model export. At u80 the ε=1e−6 suites use different exports, "
        "so this configuration is omitted.",
    )
    arms = (BASE, *data.OPT)
    for a, m, c in zip(arms, "osD^P", (BLUE, VIOLET, TEAL, ORANGE, CORAL), strict=True):
        for ax, u in zip(axes, (80, 160, 240), strict=True):
            for p in rows:
                if p["u"] == u and p["arm"] == a and not p["row"].math_theta_key:
                    ax.plot(p["ood"], p["math"], marker=m, color=c, ms=11, label=NAMES[a])
    legend(fig, axes[1].get_legend_handles_labels()[0], 0.79)
    for ax, u in zip(axes, (80, 160, 240), strict=True):
        ax.set_title(f"u{u}   ·   {len(ax.lines)} arms")
        ax.set(xlim=(33.4, 39.35), ylim=(46.65, 48.95), xlabel="OOD3 (%)")
    axes[0].set_ylabel("Math5 (%)")
    save(
        fig,
        "fig21_optimizer_pareto_and_drift",
        "Current uses AdamW with ε=1e−8 and β₁=.9. Reset variants clear momentum at outer "
        "boundaries. Group B has no completed paired evaluations, so no frontier is drawn.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int)
    selected = set(parser.parse_args().figures) or {5, 6, 7, 8, 13, 14, 15, 16, 18, 19, 20, 21}
    style()
    if selected & {13, 14, 16, 18, 19, 20, 21}:
        rows = data.checkpoints()
        if 18 in selected:
            trajectory(rows)
        if 19 in selected:
            proxy(rows)
        if 14 in selected:
            displacement(rows)
            prediction(rows)
        if 16 in selected:
            ema(rows)
        if 21 in selected:
            optimizers(rows)
        if selected & {13, 20}:
            data.uncertainty(rows)
            if 13 in selected:
                forest(rows)
            if 20 in selected:
                mechanism(rows)
    if selected & {5, 6, 7, 8, 15}:
        from examples.mirroropd.research.studies.coherence_plateau import plot_exp_probes

        plot_exp_probes.draw(selected)


if __name__ == "__main__":
    main()
