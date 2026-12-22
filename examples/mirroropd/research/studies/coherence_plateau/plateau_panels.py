# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Vector figures for the paired plateau study. Add figure-viz/assets/mpl to PYTHONPATH."""

from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HOME = HERE if (HERE / "data/long.csv").exists() else HERE.parents[2] / "docs/manuscript/kl-diagnostics"
fv.apply_rc("paper", fontsize=8)
C = fv.series_colors("paper", 5)
GRAY = fv.NEUTRALS["baseline"]
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False})


def data(name):
    return pd.read_csv(HOME / "data" / (name + ".csv"))


def base(titles, share=False):
    fig, axes = plt.subplots(1, len(titles), figsize=(6.72, 2.55), sharey=share)
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.set_title("(" + chr(97 + k) + ") " + title, loc="left", fontsize=9, fontweight="bold", pad=7)
        ax.grid(axis="y", color=fv.NEUTRALS["vmist"], linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    return fig, axes


def export(fig, name, caption, legend=None):
    fig.text(0.5, 0.025, caption, ha="center", color=fv.NEUTRALS["vink"], fontsize=7)
    if legend:
        handles, labels = fig.axes[legend - 1].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, 0.063), frameon=False)
    fig.tight_layout(rect=(0, 0.146 if legend else 0.062, 1, 1), w_pad=1.3, pad=0.7)
    fig.canvas.draw()
    issues = fv.audit(fig)
    print(name, issues)
    fig.savefig(HOME / "figures" / f"{name}.pdf", dpi=220)
    plt.close(fig)
    return sum(fv.RENDER_RULES.get(x.split()[0], "error") == "error" for x in issues)


def fit():
    fig, (ax, b) = base(["Weakest of four KL gains", "Strict accuracy on the same prompts"])
    d = data("long")
    for arm, color, label in [("rkl", C[0], "Reverse KL"), ("fkl", C[1], "Forward KL")]:
        v = d[(d.arm == arm) & d.rt.notna()]
        m = ["ri", "rt", "fi", "ft"]
        gains = (
            v[(v.u > 160) & (v.u <= 320)].groupby("q")[m].mean() - v[(v.u > 320) & (v.u <= 640)].groupby("q")[m].mean()
        )
        y = np.sort(gains.min(axis=1) * 1000)
        ax.plot(np.arange(1, 65), y, color=color, lw=1.6, label=label)
        match = data("matched_" + arm)
        assert np.allclose(match[m].min(axis=1), gains.loc[match.q].min(axis=1))
        b.scatter(match[m].min(axis=1) * 1000, match.s24, s=17, alpha=0.74, edgecolors="none", color=color, label=label)
    for a in (ax, b):
        a.axhline(0, lw=0.9, ls=":", color=GRAY)
    b.axvline(0, lw=0.9, ls=":", color=GRAY)
    ax.set(xlabel="Prompt rank within each run", ylabel="Minimum KL gain (mnat/token)", xticks=[1, 16, 32, 48, 64])
    b.set(xlabel="Minimum KL gain (mnat/token)", ylabel="Change in accuracy (pp)")
    return export(
        fig, "joint", "Updates 176–320 vs. 336–640  /  64 paired prompts at left, 40 with generation scores at right", 1
    )


def switch():
    fig, (ax, b) = base(["Difference in mean risk", "Difference in prefix preference"], True)
    d = data("switch")
    for color, name, label in [
        (C[2], "teacher_rollout", "Teacher, then current"),
        (C[3], "initial_rollout", "Initial student"),
        (C[0], "fork8", "Current, reuse 8"),
    ]:
        v = d[d.arm == name]
        if name == "teacher_rollout":
            v = pd.concat([v, d[(d.arm == "teacher_to_current") & (d.u > 560)]])
        for key, interval, a in [("mean", "avg", ax), ("tilt", "tilt", b)]:
            a.plot(v.u, v[key] * 1000, color=color, lw=1.5, label=label)
            a.fill_between(
                v.u.to_numpy(),
                v[interval + "_lo"].to_numpy() * 1000,
                v[interval + "_hi"].to_numpy() * 1000,
                color=color,
                alpha=0.13,
                lw=0,
            )
    for a in (ax, b):
        a.axhline(0, lw=0.9, ls=":", color=GRAY)
        a.axvline(560, lw=0.9, ls=":", color=GRAY)
        a.set(xlabel="Optimizer update", xticks=[480, 520, 560, 600, 640])
    ax.set_ylabel("Relative to current (mnat/token)")
    return export(
        fig,
        "switch",
        "Qwen  /  64 paired prompts  /  reference uses one update per batch  /  pointwise 95% intervals",
        1,
    )


def budgets():
    fig, (ax, b) = base(["Strict completion by test budget", "Accuracy at update 160"])
    d = data("math5").set_index("key")
    limits = np.array([2, 4, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24])
    for k, color, label in [("R", C[0], "Current 16K"), ("C7", C[3], "Current 7K"), ("S7", C[2], "Initial 7K")]:
        ax.plot(limits, d.loc[k, ["s" + str(x) for x in limits]].astype(float), color=color, label=label, lw=1.6)
    ax.set(xlabel="Test budget (1,024 tokens)", ylabel="Strict Math5 (%)", xticks=[2, 4, 8, 12, 16, 20, 24])
    d = data("rates")
    for arm, color, label in [("rkl", C[0], "Reverse KL"), ("fkl", C[1], "Forward KL")]:
        v = d[(d.objective == arm) & (d.step == 160)].sort_values("lr_in_1e6")
        b.plot(v.lr_in_1e6, v.strict, lw=1.25, color=color, label=label, marker="o", ms=4)
    b.set_xscale("log")
    b.set_xticks([1, 2, 3, 5, 10, 20, 100], labels=["1", "2", "3", "5", "10", "20", "100"])
    b.set(xlabel=r"Learning rate ($10^{-6}$)", ylabel="Strict Math5 at 24K (%)", ylim=(33, 50))
    b.minorticks_off()
    for a in (ax, b):
        a.legend(frameon=False, loc="lower right" if a is ax else "lower left", fontsize=7)
    return export(
        fig,
        "budget",
        "Qwen  /  630 prompts  /  curves connect observed points  /  learning-rate sweeps use current rollouts at 16K",
    )


if __name__ == "__main__":
    raise SystemExit(sum([fit(), switch(), budgets()]) > 0)
