# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fit outer-first RKL from local logs and compare the original strict Math5 evaluation snapshot."""

import matplotlib.pyplot as plt
import numpy as np

from . import OUT_DIR
from ._powerlaw import fit, metrics, powerlaw


def outer_first(run):
    first = {}
    for row in metrics(run):
        data = row["data"]
        if data.get("rollout/data_reuse/update_index") == 1 and data.get("distill/full_kl") is not None:
            first[int(data["step/outer"])] = data["distill/full_kl"]
    outer = np.array(sorted(first))
    return 1 + 16 * (outer - 1), np.array([first[i] for i in outer])


def main():
    fig, (ax, score) = plt.subplots(1, 2, figsize=(13.8, 5.6), layout="constrained")
    fig.suptitle("Online RKL OPD from cold, teacher-warm and S0-warm Instruct starts", weight="bold")
    for run, label, color, marker, accuracy, repetition in [
        ("rkl-current-7k-u160", "Cold 7K", "#555555", "o", [50.79], []),
        ("inst-warmup-s0-u960-to-opd-rkl-r16-u320", "S0-warm", "#1476bd", "s", [49.22, 50.09], [4.5, 3.5]),
        ("inst-warmup-t-u960-to-opd-rkl-r16-u320", "T-warm", "#ed1818", "^", [47.69, 47.77], [14.8, 16.6]),
    ]:
        x, y = outer_first(run)
        params, r2 = fit(x, y)
        floor, _, exponent = params
        grid = np.geomspace(1, 2000, 200)
        ax.scatter(x, y, marker=marker, color=color, label=f"{label}  floor={floor:.3f}, α={exponent:.2f}, R²={r2:.3f}")
        ax.plot(grid, powerlaw(grid, *params), color=color, ls="-" if repetition else "--")
        if floor > 0.1:
            ax.axhline(floor, color=color, ls=":")
        # Compare the first loss of each checkpoint's final outer (u145 and u305).
        kl = [y[x == u][0] for u in (145, 305)[: len(accuracy)]]
        score.plot(kl, accuracy, marker=marker if repetition else "D", color=color, ms=9, label=label)
        if repetition:
            for i, (loss, acc, rep) in enumerate(zip(kl, accuracy, repetition, strict=True)):
                score.annotate(
                    f"u{160 * (i + 1)}  {acc:.2f}%\nRep {rep:.1f}%",
                    (loss, acc),
                    xytext=(-85, 14 if i else -32),
                    textcoords="offset points",
                    color=color,
                    arrowprops={"arrowstyle": "->", "color": color},
                )
    score.axhline(48.54, color="gray", ls="--", label="Cold 16K u160 (48.54%)")
    ax.set(
        xscale="log",
        xlabel="Outer-first update",
        ylabel="Online RKL (nats)",
        title="A. Power-law fit and extrapolation",
    )
    score.set(
        xlim=(0.275, 0.18),
        ylim=(45.8, 51.8),
        xlabel="Outer-first RKL (lower to the right)",
        ylabel="Strict Math5 s24K (%)",
        title="B. KL and Math5 over training",
    )
    for panel in (ax, score):
        panel.legend(fontsize=8, loc="upper right" if panel is ax else "lower left")
        panel.grid(True, which="both", alpha=0.16)
    fig.savefig(OUT_DIR / "fsl_online_opd_powerlaw_fits.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
