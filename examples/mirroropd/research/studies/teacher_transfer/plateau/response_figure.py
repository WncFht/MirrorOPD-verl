# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot question-level contrasts, using figure-viz's fvstyle."""

import argparse
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(data, out):
    fv.apply_rc("paper", fontsize=9)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.18), sharey=True)
    colors = fv.series_colors("paper", 3)
    ticks = ["0 of 3", "1 or 2 of 3", "3 of 3"]
    x = np.arange(3)
    for i, (ax, tag, left, right, title) in enumerate(
        zip(
            axes,
            ["u64", "R1"],
            ["post-near", "J-S"],
            ["post-far", "P-S"],
            ["(a) 64 updates, fixed prefixes", "(b) 640 updates, current rollouts"],
            strict=True,
        )
    ):
        for j, (key, label) in enumerate(
            [
                (left, "Five RL descendants" if i == 0 else "JustRL"),
                (right, "Four 7B teachers" if i == 0 else "Polaris"),
            ]
        ):
            d = (
                data[(data.cohort == tag) & (data.outcome == "raw") & (data.model == key)]
                .set_index("group")
                .loc[["0/3", "1-2/3", "3/3"]]
            )
            pos = x + (0.08 if j else -0.08)
            ax.vlines(pos, d.gain_lo, d.gain_hi, color=colors[j], linewidth=1.6)
            ax.scatter(pos, d.gain, s=34, color=colors[j], label=label, zorder=5)
        ax.axhline(0, ls=":", color=fv.NEUTRALS["vink"], lw=0.9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
        ax.set(
            xticks=x,
            xticklabels=ticks,
            ylim=(-16, 50),
            xlim=(-0.45, 2.45),
            xlabel="Initial student successes on other draws",
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.30),
            ncol=2,
            fontsize=7.3,
            frameon=False,
            columnspacing=1.1,
            handletextpad=0.3,
        )
    axes[0].set_ylabel("Student gain (percentage points)")
    fig.text(
        0.5,
        0.022,
        "R1-1.5B  /  630 questions  /  four held-out slots per question  /  95% question-bootstrap intervals",
        ha="center",
        color=fv.NEUTRALS["vink"],
        fontsize=7.3,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 1], pad=0.65, w_pad=1)
    fig.canvas.draw()
    warnings = fv.audit(fig)
    print(warnings)
    for ext in ("png", "pdf"):
        fig.savefig(out / ("response." + ext), dpi=200)
    return any(fv.RENDER_RULES.get(s.split()[0], "error") == "error" for s in warnings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("tables"))
    folder = parser.parse_args().out
    raise SystemExit(plot(pd.read_csv(folder / "scores.csv"), folder))
