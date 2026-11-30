# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Illustrate IS correction and rejection rules")
parser.add_argument("--output", type=Path, required=True)
OUT = parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.titleweight": "bold",
    }
)
BLUE, ORANGE, GREEN, RED = "#2563eb", "#ea580c", "#059669", "#dc2626"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


k = np.linspace(0, 4, 1601)
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
for ax in axes:
    ax.plot(k, k, "--", color="#94a3b8", lw=2, label="Unmodified ratio")
    ax.set(
        xlim=(0, 4), ylim=(-0.12, 4.2), xlabel=r"Input ratio $k=q_g(a|h)/\beta(a|h)$", ylabel="Correction coefficient"
    )
    ax.grid(alpha=0.15)
axes[0].plot(k, np.minimum(k, 2), color=BLUE, lw=3, label=r"TIS: $\min(k,2)$")
axes[0].axvspan(2, 4, color=BLUE, alpha=0.06)
axes[0].annotate(
    "Large ratio is capped\n3.5 becomes 2",
    (3.5, 2),
    (2.2, 2.8),
    arrowprops={"arrowstyle": "->", "color": BLUE},
    color=BLUE,
)
axes[0].set_title("TIS: keep the token, cap its weight")
lo, hi = 0.5, 2
for a, b, fun in [(0, lo, False), (lo, hi, True), (hi, 4, False)]:
    xx = np.linspace(a, b, 200)
    axes[1].plot(xx, xx if fun else np.zeros_like(xx), color=ORANGE, lw=3)
axes[1].plot([], [], color=ORANGE, lw=3, label=r"Weighted IcePop: $k\,\mathbf{1}[0.5\leq k\leq2]$")
for v in [lo, hi]:
    axes[1].plot(v, v, "o", color=ORANGE, ms=6)
    axes[1].plot(v, 0, "o", mfc="white", mec=ORANGE, ms=6)
axes[1].axvspan(0, lo, color=RED, alpha=0.06)
axes[1].axvspan(hi, 4, color=RED, alpha=0.06)
axes[1].annotate(
    "Outside interval: discard\n3.5 becomes 0",
    (3.5, 0),
    (2.05, 2.7),
    arrowprops={"arrowstyle": "->", "color": ORANGE},
    color=ORANGE,
)
axes[1].set_title("IcePop: reject out-of-range tokens")
for ax in axes:
    ax.legend(loc="upper left", fontsize=10)
fig.suptitle("1. Same ratio, different treatment   |   illustrative thresholds", fontsize=15)
save(fig, "01-tis-icepop")

# Only feasible (x,k): y=x/k must be a valid probability.
xs = [0.01, 0.5, 0.9]
colors = [BLUE, GREEN, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
for x, color in zip(xs, colors, strict=False):
    kk = np.linspace(x + 1e-7, 4, 5000)
    y = x / kk
    db = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    d = np.maximum(db(x, y), db(y, x))
    axes[0].plot(kk, d, color=color, lw=2.5, label=rf"Trainer probability $x={x}$")
    axes[1].plot(kk, (d <= 0.05).astype(float), color=color, lw=2.5, label=rf"$x={x}$")
axes[0].axhline(0.05, color=RED, ls="--", label=r"Threshold $\phi=0.05$")
axes[0].set(
    ylim=(0, 0.3), ylabel=r"$\max\{D_B(x\Vert y), D_B(y\Vert x)\}$", title="KPop measures binary KL, not ratio alone"
)
axes[1].set(
    ylim=(-0.08, 1.16),
    yticks=[0, 1],
    yticklabels=["Reject (0)", "Keep (1)"],
    ylabel="Gate (not an IS weight)",
    title="The same ratio can be kept or rejected",
)
axes[1].axvline(2, color="#64748b", ls=":", lw=1.5)
for ax in axes:
    ax.set(xlim=(0, 4), xlabel=r"Ratio $k=x/y$  (curves start at feasible $k\geq x$)")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=9, loc="upper right")
fig.suptitle("2. KPop: token confidence changes the acceptance region", fontsize=15)
save(fig, "02-kpop")

fig, ax = plt.subplots(figsize=(9.6, 4.9), layout="constrained")
ax.plot(k, k, "--", color="#94a3b8", lw=2, label="Unmodified ratio")
ax.plot(k, np.minimum(k, 2), color="#334155", ls=":", lw=2.5, label="TIS: fixed cap = 2")
for x, color in zip(xs, colors, strict=False):
    kk = np.linspace(x, 4, 1000)
    cap = 1 + 2 * (1 - x)
    ax.plot(kk, np.minimum(kk, cap), color=color, lw=2.6, label=rf"CIS: $x={x}$, cap = {cap:.2f}")
    ax.text(4.03, cap, f"{cap:.2f}", color=color, va="center", weight="bold")
ax.set(
    xlim=(0, 4.35),
    ylim=(0, 4.1),
    xlabel=r"Input ratio $k=x/y$",
    ylabel="Correction coefficient",
    title=r"3. CIS: $\widetilde{k}=\min\{k,1+\delta(1-x)\}$, here $\delta=2$",
)
ax.grid(alpha=0.15)
ax.legend(loc="upper left", fontsize=10)
save(fig, "03-cis")
for x in xs:
    y = x / 2
    d1 = x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))
    d2 = y * np.log(y / x) + (1 - y) * np.log((1 - y) / (1 - x))
    print(
        f"k=2, x={x}: max_binary_KL={max(d1, d2):.5f}, "
        f"KPop_keep={max(d1, d2) <= 0.05}, CIS={min(2, 1 + 2 * (1 - x)):.2f}"
    )
