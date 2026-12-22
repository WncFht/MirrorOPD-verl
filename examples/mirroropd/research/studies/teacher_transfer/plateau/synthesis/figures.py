# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate manuscript figures. The optional fvstyle theme is used for the archived edition."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from curves import inp, out, root

try:
    import fvstyle as fv
except ImportError:
    fv = None
if fv:
    fv.apply_rc("paper", fontsize=9.5)
    colors = fv.series_colors("paper", 5)
    grey = fv.NEUTRALS["baseline"]
else:
    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    colors = ["#105e91", "#d65f28", "#009777", "#725694", "#ae4465"]
    grey = "#70828c"
dest = root / "paper" / "figures"
dest.mkdir(parents=True, exist_ok=True)


def load(n):
    return pd.read_csv(out / (n + ".csv"))


p = load("panels").query("rule=='strict'")
x = load("contrasts")
ks = [1, 2, 4, 8, 16]


def series(ax, i, a, b, lab, **kw):
    ax.plot(a, b, color=colors[i], marker=["o", "s", "^", "D", "v"][i], ms=4, lw=1.6, label=lab, **kw)


def axes(ax, title, ylabel="", xlabel="", zero=False):
    ax.set_title(title, loc="left", fontsize=10.6, pad=9, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    if zero:
        ax.axhline(0, color=grey, lw=1, ls="--", zorder=0)


def finish(fig, name, legend=None, ncol=3):
    fig.tight_layout(rect=(0, 0.135 if legend else 0, 1, 1), w_pad=1.0)
    if legend:
        fig.legend(
            *legend.get_legend_handles_labels(),
            loc="lower center",
            frameon=False,
            ncol=ncol,
            fontsize=9.3,
            bbox_to_anchor=(0.5, 0),
        )
    fig.canvas.draw()
    if fv:
        print(name, fv.audit(fig, scoped_ignore=[("facet-ylim-mismatch", j) for j in range(1, len(fig.axes))]))
    for ext in ["pdf", "png"]:
        fig.savefig(dest / (name + "." + ext), dpi=165)
    plt.close(fig)


def opening():
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.25))
    final = p.query("panel=='novR' and group=='Contest2' and cap==24").set_index("model")
    for i, (k, label) in enumerate([("J", "JustRL student"), ("P", "Polaris student")]):
        u = np.arange(0, 481, 48)
        a = final.loc[["init"] + [k + str(j) for j in u[1:]]]
        series(ax[0], i, u, a.avg, label)
        for j, cap in enumerate([8, 24]):
            z = p.query("panel=='novR' and group=='Contest2' and cap==@cap").set_index("model")
            series(ax[j + 1], i, ks, z.loc[k + "480", ["p" + str(attempt) for attempt in ks]], label)
    for j in (1, 2):
        b = ax[j]
        b.set_xscale("log", base=2)
        b.set_xticks(ks, ks)
        axes(b, ["", "B   8K deadline", "C   24K deadline"][j], "Pass@k (%)", "Attempts (k)")
        b.set_ylim(32, 93)
    ax[0].set_xticks([0, 144, 288, 432])
    axes(ax[0], "A   Training curve, 24K", "Accuracy (%)", "Student updates")
    finish(fig, "opening", ax[0], 2)


def regimes():
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.3), sharey=True)
    for i, (name, tag, group, lab) in enumerate(
        [
            ("novR", "mean u144-480", "Contest2", "A   R1 distilled"),
            ("sftMi", "E93-outer-020 vs E91-outer-020", "Contest4", "B   MiMo SFT"),
            ("baseMi", "E72-outer-020 vs E73-outer-020", "Contest4", "C   MiMo Base"),
        ]
    ):
        a = ax[i]
        for j, metric in enumerate(["avg", "p16"]):
            z = x[
                (x.panel == name)
                & (x.contrast == tag)
                & (x.group == group)
                & (x.metric == metric)
                & (x.cap != "8-full")
            ].copy()
            z["b"] = z.cap.astype(int)
            z = z.sort_values("b")
            series(a, j, z.b, z.gap, ["Accuracy", "Pass@16"][j])
            a.fill_between(z.b.to_numpy(), z.lo.to_numpy(), z.hi.to_numpy(), color=colors[j], alpha=0.13, linewidth=0)
        axes(a, lab, "Student gap (pp)" if i == 0 else "", "Deadline (K tokens)", True)
        a.set_xticks([4, 8, 12, 16, 24])
    finish(fig, "regimes", ax[0], 2)


def sources():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.68))
    names = ["S", "S0", "PM", "LM", "TM", "T"]
    labels = ["Current", "Initial", "Prob.", "Logits", "Paths", "Teacher"]
    m = p.query("panel=='online640' and group=='Math5' and cap==31").set_index("model")
    for i, (k, label) in enumerate([("J", "JustRL"), ("P", "Polaris")]):
        z = m.loc[[k + "-" + a for a in names]]
        ax[0].scatter(
            np.arange(6) + 0.08 * (2 * i - 1), z.avg, color=colors[i], marker=["o", "s"][i], label=label, zorder=3
        )
    for i, b in enumerate([8, 31]):
        z = (
            x.query(
                "panel=='online640' and group=='Math5' and metric=='p4' and cap==@strb", local_dict={"strb": str(b)}
            )
            .set_index("contrast")
            .loc[["J-" + k + " vs P-" + k for k in names]]
        )
        ax[1].errorbar(
            np.arange(6) + 0.105 * (2 * i - 1),
            z.gap,
            yerr=[z.gap - z.lo, z.hi - z.gap],
            color=colors[2 + i],
            ms=5,
            fmt=["^", "D"][i],
            label=str(b) + "K",
            capsize=2,
        )
    for a in ax:
        a.set_xticks(range(6), labels, rotation=24, ha="right")
        a.set_xlim(-0.5, 5.55)
        a.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.0)
    axes(ax[0], "A   Same student, two teachers", "Accuracy at 31K (%)")
    axes(ax[1], "B   JustRL student minus Polaris student", "Pass@4 gap (pp)", zero=True)
    ax[0].set_ylim(31, 68)
    ax[1].set_ylim(-4, 37)
    finish(fig, "sources")


def clocks():
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.28))
    d = load("windows")
    for j, (field, title, unit) in enumerate(
        [
            ("teacher", "A   Teacher contexts", "Reverse KL (nat/token)"),
            ("avg24", "B   Correct and stopped", "Math3 at 24K (%)"),
            ("wrong24", "C   Wrong and stopped", "Math3 at 24K (%)"),
        ]
    ):
        for i, tag in enumerate(["rkl", "fkl"]):
            z = d.loc[d.loss == tag]
            series(ax[j], i, z.window, z[field], tag.upper())
        axes(ax[j], title, unit, "Window endpoint")
        ax[j].set_xticks([160, 480, 800, 960])
    ax[1].set_ylim(60, 67)
    finish(fig, "clocks", ax[0], 2)


def transfer():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1.05, 1.3]})
    z = (
        load("crossover")
        .query("panel=='all' and metric=='Y'")
        .pivot(index="writer", columns="reader", values="avg")
        .loc[["C7", "S7", "R", "fresh"], ["C7", "S7", "R", "T"]]
    )
    ax[0].imshow(z, cmap="Blues", vmin=0, vmax=113, aspect="auto")
    ax[0].set_xticks(range(4), z.columns)
    ax[0].set_yticks(range(4), ["C7", "S7", "R", "Restart"])
    ax[0].set_ylabel("Prefix source")
    ax[0].set_xlabel("Continuation model")
    ax[0].set_title("A   Success in another 8K (%)", fontsize=10.6, loc="left", pad=9, fontweight="bold")
    ax[0].grid(False)
    for i, j in np.ndindex(z.shape):
        ax[0].text(j, i, f"{z.iloc[i, j]:.1f}", ha="center", va="center", fontsize=10, color="#3A3F45")
    a = ax[1]
    s = (
        load("handoff_effects")
        .query("panel=='all' and response=='Y'")
        .set_index("metric")
        .loc[["diagonal_C7-S7", "writer_C7-S7", "reader_C7-S7", "onC7_C7-S7", "onS7_C7-S7"]]
        .reset_index()
    )
    a.errorbar(
        s.est, range(5), xerr=[s.est - s.lo, s.hi - s.est], fmt="o", ms=6, capsize=2, color=colors[0], label="95% CI"
    )
    a.legend(frameon=False, loc="lower left", fontsize=8.9)
    a.set_yticks(range(5), ["Self vs self", "Prefix effect", "Solver effect", "On C7", "On S7"])
    a.set_ylim(4.6, -0.6)
    a.axvline(0, color=grey, ls="--", lw=1)
    axes(a, "B   C7 minus S7", "", "Difference in success (pp)")
    finish(fig, "handoff")


def deadline():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.48))
    d = load("screen").set_index("model")
    bs = [4, 7, 8, 12, 16, 20, 24]
    for i, (name, label) in enumerate(
        [("R", "Current 16K"), ("C7", "Current 7K"), ("S7", "Initial 7K"), ("S4r1", "Initial 4K, reuse 1")]
    ):
        series(ax[0], i, bs, d.loc[name, list(map(str, bs))], label)
        series(ax[1], i, bs, d.loc[name, list(map(str, bs))] - d.loc["R", list(map(str, bs))], label)
    for a in ax:
        a.set_xticks([4, 8, 12, 16, 20, 24])
    axes(ax[0], "A   Same evaluation panel", "Accuracy (%)", "Deadline (K tokens)")
    axes(ax[1], "B   Ranking changes with the deadline", "Gap vs current 16K (pp)", "Deadline (K tokens)", True)
    finish(fig, "deadline", ax[0], 4)


def perturb():
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.4))
    a = load("screen").set_index("model")
    for j, (m, lab) in enumerate(
        [
            (["T80", "TtoC", "TC240", "TC320", "TC400", "TC480"], "Teacher to student"),
            (["T80", "TtoT"], "Teacher only"),
            (["full-fkl-u80", "oldF"], "Student only"),
        ]
    ):
        series(ax[0], j, np.arange(1, len(m) + 1) * 80, a.loc[m, "24"], lab)
    ax[0].set_xticks([80, 160, 320, 480])
    axes(ax[0], "A   FKL, batch 64", "Math5 at 24K (%)", "Updates")
    ax[0].legend(loc="lower right", fontsize=8.7, frameon=False)
    ax[0].set_ylim(33, 51)
    for j, (m, lab) in enumerate(
        [
            (["baseline-u80", "R", "baseline-u240", "baseline-u320"], "RKL"),
            (["eopd-u80", "eopd-u144", "eopd-u192", "eopd-u240", "eopd-u320"], "EOPD"),
            (["topd-eta0p1-u80", "topd-eta0p1-u160", "topd-eta0p1-u320", "topd-eta0p1-u480"], "TOP-D"),
            (["full-tv-u80", "full-tv-u160", "full-tv-u240"], "TV"),
        ]
    ):
        series(ax[1], j, [160 if k == "R" else int(k.split("-u")[-1]) for k in m], a.loc[m, "24"], lab)
    ax[1].legend(loc="lower right", fontsize=8.7, frameon=False, ncol=2, columnspacing=0.8, handlelength=1.35)
    axes(ax[1], "B   Loss, batch 256", "Math5 at 24K (%)", "Updates")
    ax[1].set_xticks([80, 160, 320, 480])
    ax[1].set_ylim(30, 51)
    t = pd.read_csv(inp / "lr.csv").query("step==160")
    for i, m in enumerate(["rkl", "fkl"]):
        w = t[t.objective == m].sort_values("lr_in_1e6")
        series(ax[2], i, w.lr_in_1e6, w.strict, m.upper())
    axes(ax[2], "C   Step size, u160", "Math5 at 24K (%)", "Learning rate (×10⁻⁶)")
    ax[2].set_xscale("log")
    ax[2].set_xticks([1, 3, 10, 20, 100], [1, 3, 10, 20, 100])
    ax[2].legend(frameon=False, fontsize=8.7, loc="lower left")
    ax[2].set_ylim(30, 51)
    finish(fig, "training")


def decomposition():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    q = load("invariance")
    specs = [
        ("novR", "Contest2", "J480 vs P480", "R1, u480"),
        ("online640", "Math5", "J-S vs P-S", "Current"),
        ("online640", "Math5", "J-S0 vs P-S0", "Initial"),
        ("online640", "Math5", "J-T vs P-T", "Teacher"),
        ("sftMi", "Contest4", "E93-outer-020 vs E91-outer-020", "MiMo SFT"),
        ("q32", "Math5", "C7 vs R", "C7 vs R"),
        ("q32", "Math5", "TtoC vs TtoT", "Switch vs stay"),
    ]
    z = q[q.cap == 8].set_index(["panel", "group", "contrast"]).loc[[v[:3] for v in specs]]
    for j, (metric, low, h, title) in enumerate(
        [
            ("timing", "tlo", "thi", "A   Both draws succeed by the end"),
            ("single", "slo", "shi", "B   Only one draw succeeds by the end"),
        ]
    ):
        a = ax[j]
        a.errorbar(
            z[metric],
            range(len(z)),
            xerr=[z[metric] - z[low], z[h] - z[metric]],
            fmt="o",
            color=colors[j],
            capsize=2,
            label="95% CI",
        )
        a.legend(loc="lower right", frameon=False, fontsize=8.9)
        a.axvline(0, color=grey, lw=1, ls="--")
        a.set_ylim(len(z) - 0.4, -0.65)
        a.set_xlim(-6, 21)
        a.set_yticks(range(len(z)), [v[-1] for v in specs])
        a.tick_params(axis="y", labelleft=True)
        axes(a, title, "", "Contribution to 8K gap (pp)")
    finish(fig, "timing")


if __name__ == "__main__":
    for draw in [opening, regimes, sources, clocks, deadline, transfer, perturb, decomposition]:
        draw()
