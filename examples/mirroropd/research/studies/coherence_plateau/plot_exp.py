# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild exp.md from the repo root with figure-viz/assets/mpl on PYTHONPATH.

Ledger: each line vertex is one observed checkpoint or completion deadline.
Math5 is the equal mean of five task accuracies (0 to 100). Intervals resample
paired questions within tasks. Each gradient point is one backbone D estimate
or paired difference, with archived jackknife limits. Linear axes in updates,
binary token thousands, percent, percentage points or 1000 D as labelled.
"""

import csv
import json
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.studies.coherence_plateau.plot_opd_audit import BASE, MATH, load

OUT = Path("examples/mirroropd/docs/paper/figures/exp")
OUT.mkdir(parents=True, exist_ok=True)
ARMS = {
    "S": "baseline",
    "S 4K": "rkl-current-4k-u240",
    "S0 4K": "rkl-s0-4k",
    "S0 7K": "rkl-s0-7k",
    "R512": "r512-globalnorm",
    "FKL": "full-fkl",
    "EOPD": "eopd",
    "TOP-D": "topd-eta0p1",
    "Reset": "p0b-warmup",
    "Head": "rkl-adamw-emb-e1e4",
    "Both": "rkl-adamw-rstm-emb-e1e4",
    "Fixed": "fixedcap",
    "Soft": "r512-soft",
    "EMA05": "rkl-ema-tau0p05",
    "EMA15": "rkl-ema-tau0p15",
    "EMA35": "rkl-ema-tau0p35",
}


def table(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure():
    ref = None
    scores = []
    raw = {}
    for name, prefix in ARMS.items():
        for u in [80, 144, 160, 192, 240, 320, 480]:
            folder = BASE / f"{prefix}-u{u}"
            if not (folder / "results/complete.json").exists():
                continue
            q, x = load(folder, False)
            if ref is None:
                ref = q
            assert q == ref
            raw[name, u] = x
            avg = 100 * np.mean([a.mean(0) for a in x.values()], 0)
            scores.append(
                dict(
                    arm=name,
                    u=u,
                    acc=avg[0],
                    stop=avg[4],
                    length=avg[1] / 100,
                    cap=avg[2],
                    **{f"k{i * 4}": v for i, v in enumerate(avg[5:], 1)},
                    **{d: 100 * a[:, 0].mean() for d, a in x.items()},
                )
            )
    table("accuracy", scores)
    rng = np.random.default_rng(20261212)
    draws = {d: rng.multinomial(n, np.full(n, 1 / n), 10000) / n for d, (n, _) in MATH.items()}
    rows = []
    for arm, base in [
        ("S0 4K", "R512"),
        ("S0 4K", "S 4K"),
        ("S0 4K", "S"),
        ("S0 7K", "S"),
        ("R512", "S"),
        ("S 4K", "S"),
        ("S0 7K", "S0 4K"),
        ("S0 7K", "S 4K"),
        ("Both", "S"),
    ]:
        for u in [80, 160, 240]:
            if (arm, u) not in raw or (base, u) not in raw:
                continue
            delta = {d: 100 * (x - raw[base, u][d]) for d, x in raw[arm, u].items()}
            boot = np.mean([draws[d] @ x for d, x in delta.items()], 0)
            for i, m in [(0, "acc"), (4, "stop"), (7, "12K"), (9, "20K")]:
                lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
                rows.append(
                    dict(
                        arm=arm,
                        base=base,
                        u=u,
                        metric=m,
                        delta=np.mean([x[:, i].mean() for x in delta.values()]),
                        lo=lo,
                        hi=hi,
                    )
                )
    table("paired", rows)


def plots():
    fv.apply_rc(font="sans", fontsize=8)
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "axes.titleweight": "bold",
            "axes.titlesize": 9,
        }
    )
    ink = fv.NEUTRALS["vink"]
    teal, red, purple = [fv.HUES[k] for k in ["vteal", "vcoral", "vviolet"]]
    with (OUT / "accuracy.csv").open() as f:
        rows = list(csv.DictReader(f))

    def panel(titles):
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.85))
        fig.subplots_adjust(left=0.109, right=0.978, top=0.85, bottom=0.305, wspace=0.43)
        for ax, title in zip(axes, titles, strict=True):
            ax.set_title(title, loc="left", pad=8)
            ax.grid(axis="y", color=fv.NEUTRALS["vmist"], lw=0.55)
            ax.set_axisbelow(True)
            ax.tick_params(length=2)
        return fig, *axes

    def finish(fig, name):
        h, labels = fig.axes[0].get_legend_handles_labels()
        if h:
            fig.legend(h, labels, ncol=len(h), frameon=False, loc="lower center", columnspacing=1.4)
        fig.canvas.draw()
        issues = fv.audit(fig)
        print(name, issues)
        assert not any(fv.problem_severity(x) == "error" for x in issues)
        for ext in ["png", "pdf"]:
            fig.savefig(OUT / f"{name}.{ext}", dpi=220)
        plt.close(fig)

    for name, arms, titles in [
        ("rollout", ["S", "R512", "S0 4K"], ["(a)  Same update budget", "(b)  Correct by length at u160"]),
        ("loss", ["S", "FKL", "EOPD", "TOP-D"], ["(a)  Training objectives", "(b)  Near the plateau"]),
    ]:
        fig, a, b = panel(titles)
        for i, key in enumerate(arms):
            data = [r for r in rows if r["arm"] == key and (name != "rollout" or int(r["u"]) <= 160)]
            style = dict(
                color=[ink, teal, red, purple][i],
                marker="os^D"[i],
                ms=4,
                lw=1.55,
                label={"S": "RKL" if name == "loss" else "S (16K)", "S0 4K": "S₀ (4K)"}.get(key, key),
            )
            for ax in [a, b]:
                if ax == b and name == "rollout":
                    d = next(r for r in data if r["u"] == "160")
                    xs = list(range(4, 25, 4))
                    ax.plot(xs, [float(d[f"k{x}"]) for x in xs], **style)
                    ax.set_xticks(xs)
                    ax.set_xlabel("Response limit (1,024 tokens)")
                else:
                    points = [
                        (int(r["u"]), float(r["acc"]))
                        for r in data
                        if ax == a or (int(r["u"]) <= 320 and key != "TOP-D")
                    ]
                    if not points:
                        continue
                    ax.plot(*zip(*points, strict=True), **style)
                    ax.set_xticks([80, 160] if name == "rollout" else [80, 160, 240, 320] + ([480] if ax == a else []))
                    ax.set_xlabel("Optimizer updates")
                ax.set_ylabel(
                    "Math5 accuracy (%)"
                    if ax == a
                    else "Correct by limit (%)"
                    if name == "rollout"
                    else "Math5 accuracy (%)"
                )
        if name == "rollout":
            a.set_xlim(68, 172)
            a.set_ylim(46, 54)
            b.set_ylim(30, 54)
        finish(fig, name)

    probes = json.loads(Path("runs/batch-weighting-probe-256q-20261209/results.json").read_text())
    grad = []
    fig, a, b = panel(["(a)  Same 256 responses at u320", "(b)  Hard budget vs token mean"])
    for name, p in probes.items():
        for scheme in ["globalnorm", "uniform", "R_hard"]:
            x = p["schemes"][scheme]
            diff = x["delta_vs_globalnorm"]
            grad.append(
                dict(
                    model=name,
                    scheme=scheme,
                    D=x["bb_D"],
                    half=x["bb_half_split_cos"],
                    signal=x["bb_signal_norm2"],
                    second=x["bb_E_g_norm2"],
                    delta=diff["delta"],
                    lo=diff["ci95"][0],
                    hi=diff["ci95"][1],
                )
            )
    table("gradient", grad)

    def dot(ax, y, d, ci, c):
        lo, hi = ci
        ax.errorbar(1000 * d, y, xerr=[[1000 * (d - lo)], [1000 * (hi - d)]], fmt="o", ms=5, capsize=3, color=c)

    for j, key in enumerate(["globalnorm", "uniform", "R_hard"]):
        v = probes["full-rkl-baseline-u320"]["schemes"][key]
        dot(a, 2 - j, v["bb_D"], v["ci95"], [ink, purple, teal][j])
    a.set_yticks(range(3), ["Hard", "Equal", "Token"])
    a.set_xlabel("Backbone coherence × 1,000")
    for j, key in enumerate(
        [
            "full-rkl-eps1e-6-b1-0.9-u80",
            "full-rkl-eps1e-5-b1-0.9-u80",
            "full-rkl-eps1e-6-b1-0.0-u80",
            "full-rkl-baseline-u320",
        ]
    ):
        d = probes[key]["schemes"]["R_hard"]["delta_vs_globalnorm"]
        dot(b, 3 - j, d["delta"], d["ci95"], teal)
    b.set_yticks(range(4), ["Base 320", "No m 80", "1e-5 80", "1e-6 80"])
    b.axvline(0, color=ink, ls=":", lw=1)
    b.set_xlabel("Paired change × 1,000")
    a.set_ylim(-0.5, 2.5)
    b.set_ylim(-0.5, 3.5)
    finish(fig, "weight")
    fig, a, b = panel(["(a)  Student and teacher prefixes", "(b)  Current responses at u320"])
    pairs = [
        ("R1 / JustRL", 0.2571, 0.2607),
        ("Base / 30B", 0.2617, 0.31),
        ("Inst / 30B", 0.0299, 0.044),
        ("Inst / 4B", 0.0288, 0.0424),
    ]
    for j, label in enumerate(["Initial", "Teacher"]):
        a.plot(
            [p[j + 1] for p in pairs],
            np.arange(4)[::-1] + (0.12 if j else -0.12),
            "os"[j],
            label=label,
            color=[ink, purple][j],
            ms=5,
        )
    a.set_yticks(range(4), [p[0] for p in pairs[::-1]])
    a.set_xlabel("Backbone coherence")
    a.set_xlim(0, 0.34)
    a.set_ylim(-0.5, 3.5)
    fig.subplots_adjust(left=0.15, wspace=0.51)
    buckets = json.loads(Path("runs/token-coherence-probe-20261209/results.json").read_text())[
        "full-rkl-baseline-u320"
    ]["position_buckets"]
    for j, v in enumerate(buckets.values()):
        dot(b, 4 - j, v["D_Q"], v["ci95"], ink)
    b.axvline(0, ls=":", lw=1, color=ink)
    b.set_yticks(range(5), ["4–8K", "2–4K", "1–2K", "512–1K", "0–512"])
    b.set_ylim(-0.5, 4.5)
    b.set_xlabel("Coherence × 1,000")
    finish(fig, "coherence")


if __name__ == "__main__":
    measure()
    plots()
