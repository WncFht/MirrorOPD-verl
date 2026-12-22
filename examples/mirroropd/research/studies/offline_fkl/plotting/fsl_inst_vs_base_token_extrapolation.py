# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare one-epoch offline FKL fits and downstream gains for Base and Instruct.

Panel B uses the evaluation snapshot printed in the original figure, in percentage points.
Panel A refits the logged training data, with token counts in millions.
"""

import matplotlib.pyplot as plt
import numpy as np

from . import OUT_DIR
from ._powerlaw import fit, metrics, powerlaw

BASE, TEACHER, INITIAL, COST = "#24a424", "#ed1818", "#1476bd", "#935649"


def offline_curve(arm):
    rows = metrics(f"offline-full-fkl-qwen3-1.7b-{arm}-4x-lr1e5")
    tokens = np.cumsum([r["valid_tokens"] for r in rows]) / 1e6
    losses = np.array([r["train_fkl"] for r in rows])
    # Skip the initial ten updates and average complete blocks of twenty.
    stop = 10 + (len(rows) - 10) // 20 * 20
    return tokens[10:stop].reshape(-1, 20).mean(1), losses[10:stop].reshape(-1, 20).mean(1)


def main():
    fig, (ax, gain) = plt.subplots(1, 2, figsize=(14, 5.7), layout="constrained")
    fig.suptitle("One-epoch warmup and downstream Math5 gains for Base and Instruct", weight="bold")
    ax.axvspan(10, 298, color="#eaf5f8", label="One-epoch endpoints at 122M and 298M")
    for target in (0.10, 0.08):
        ax.axhline(target, color="gray", ls=":", lw=1)
    for arm, name, color, targets in [
        ("base", "Base T", BASE, []),
        ("inst", "Inst T", TEACHER, [(0.1, (4500, 0.16))]),
        ("inst-s0", "Inst S0", INITIAL, [(0.1, (350, 0.055)), (0.08, (14000, 0.045))]),
    ]:
        x, y = offline_curve(arm)
        params, r2 = fit(x, y)
        floor, amplitude, exponent = params
        label = f"{name}  α={exponent:.2f}, floor={floor:.3f}, R²={r2:.3f}"
        ax.plot(x, y, lw=2.4, color=color, label=label)
        grid = np.geomspace(x[-1], 120000, 200)
        ax.plot(grid, powerlaw(grid, *params), "--", color=color)
        for target, position in targets:
            crossing = (amplitude / (target - floor)) ** (1 / exponent)
            ax.scatter(crossing, target, color=color, edgecolors="black", zorder=4)
            ax.annotate(
                f"{name} → {target:.2f}\n{crossing / 1000:.1f}B tokens",
                (crossing, target),
                xytext=position,
                color=color,
                arrowprops={"arrowstyle": "->", "color": color},
            )
    ax.annotate(
        "Base u160 (45M)\n+28.5 pp after RKL",
        (45, 0.235),
        xytext=(120, 0.32),
        color=BASE,
        arrowprops={"arrowstyle": "->", "color": BASE},
    )
    ax.set(
        xscale="log",
        yscale="log",
        ylim=(0.035, 0.44),
        xlabel="Offline warmup tokens (millions)",
        ylabel="Offline full FKL (nats)",
        title="A. Token power-law extrapolation at LR 1e-5",
    )
    ax.set_yticks([0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4], ["0.05", "0.08", "0.10", "0.15", "0.20", "0.30", "0.40"])
    gain.axhline(0, color="gray", lw=1)
    gain.plot([1, 45, 271], [0, 28.5, 32.7], "o-", color=BASE, label="Base T → RKL")
    gain.plot([1, 111], [0, 0.68], "s-", color=INITIAL, label="Inst S0 → RKL")
    gain.plot([1, 271], [0, -0.85], "^-", color=TEACHER, label="Inst T → RKL")
    for tokens, drop in [(111, -10.7), (271, -7.2)]:
        gain.plot([1, tokens], [0, drop], "X:", color=COST, label="Inst IFEval" if tokens == 111 else None)
    for tokens, value, color in [
        (45, 28.5, BASE),
        (271, 32.7, BASE),
        (111, 0.68, INITIAL),
        (271, -0.85, TEACHER),
        (111, -10.7, COST),
        (271, -7.2, COST),
    ]:
        gain.annotate(
            f"{value:+g} pp",
            (tokens, value),
            xytext=(-12, 9 if value > 0 else -16),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold",
        )
    gain.set(
        xscale="log",
        ylim=(-16, 42),
        xlabel="Offline tokens before online RKL",
        ylabel="Change vs cold (pp)",
        title="B. Math5 improvement and IFEval cost",
    )
    gain.set_xticks([1, 45, 111, 271], ["Cold", "45M\nu160", "111M\nS0 u960", "271M\nT u960"])
    for panel in (ax, gain):
        panel.grid(True, which="both", alpha=0.16)
        panel.legend(fontsize=8)
    fig.savefig(OUT_DIR / "fsl_inst_vs_base_token_extrapolation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
