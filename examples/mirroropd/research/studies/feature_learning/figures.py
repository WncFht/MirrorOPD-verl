# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproduce figures and a seed-level summary from local CPU outputs."""

import json
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd import paths

OUT = paths.analysis_dir("feature_learning_root_cause")
FIG = paths.MIRROROPD_ROOT / "docs/paper/figures/feature-learning"
BLUE = "#19599a"
ORANGE = "#bd5123"
GREEN = "#0a766c"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def finish(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    data = read("toy") | read("interventions")
    result = {}
    for name, rows in data.items():
        assert len(rows) == 5
        last = [r["history"][-1] for r in rows]
        result[name] = {}
        for k in last[0]:
            vals = [r[k] for r in last]
            result[name][k] = dict(mean=mean(vals), sd=stdev(vals))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for i, (loss, color) in enumerate([("rkl", BLUE), ("fkl", ORANGE)]):
        rates = [0, 0.01, 0.05, 0.25, 0.9]
        ys = np.array([[r["history"][-1]["acc"] for r in data[f"{loss}-{rate}"]] for rate in rates]) * 100
        x = np.arange(5) + 0.1 * (2 * i - 1)
        a.plot(x, ys.mean(1), "o-", color=color, label=loss.upper())
        a.scatter((x[:, None] + np.linspace(-0.06, 0.06, 5)).flatten(), ys.flatten(), s=14, color=color, alpha=0.34)
    a.set(
        xticks=np.arange(5),
        xticklabels=["0", "1", "5", "25", "90"],
        ylim=(35, 105),
        xlabel="Forced informative prefix rate (%)",
        ylabel="Held-out XOR accuracy (%)",
        title="A   Change only the prefix distribution",
    )
    a.legend(loc="lower right", frameon=False)
    names = ["rkl-S", "rkl-T", "rkl-S0", "rkl-head", "ce-T", "demean", "rl-S", "rl-entropy"]
    labels = [
        "RKL / S",
        "RKL / T",
        "RKL / S0",
        "RKL / head only",
        "CE / T",
        "CE / batch demean",
        "RL",
        "RL + baseline + entropy",
    ]
    y = np.arange(len(names))
    for m, color, off, label in [("acc", BLUE, -0.17, "Given prefix"), ("joint", GREEN, 0.17, "Joint success")]:
        b.barh(y + off, [100 * result[n][m]["mean"] for n in names], 0.32, color=color, label=label)
    b.set(
        yticks=y, yticklabels=labels, xlim=(0, 105), xlabel="Success (%)", title="B   Can the model reach the prefix?"
    )
    b.invert_yaxis()
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False)
    finish(fig, "access")
    names = ["rkl-u320", "rkl-s0-4k-u160", "fkl-u160"]
    runs = [read("qwen-" + n) for n in names]
    labels = ["RKL / S\nu320", "RKL / S0\nu160", "FKL / S\nu160"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    x = np.arange(3)
    for off, vals, color, label in [
        (-0.17, [r["kl_to_init"] for r in runs], BLUE, "Initial"),
        (0.17, [r["linear_0.01"]["kl_to_linear"] for r in runs], ORANGE, "Linearized"),
    ]:
        bars = a.bar(x + off, vals, width=0.32, color=color, label=label)
        a.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    a.set(
        xticks=x,
        xticklabels=labels,
        ylabel="KL from checkpoint (nats / token)",
        ylim=(0, 3.2),
        title="A   Prediction error on the same prefixes",
    )
    a.legend(frameon=False)
    for n, r, color, label in zip(names, runs, [BLUE, GREEN, ORANGE], labels, strict=True):
        q = np.sort(r["linear_0.01"]["per_question_kl"])
        b.plot(np.arange(1, 17), q, "o-", color=color, ms=4, label=label.replace("\n", " "))
    b.set(
        yscale="log",
        xlabel="Question rank within each curve",
        ylabel="KL to linearized model",
        title="B   Per-question error across 16 prompts",
        xticks=[1, 4, 8, 12, 16],
    )
    b.legend(frameon=False, fontsize=9)
    finish(fig, "linearization")


if __name__ == "__main__":
    main()
