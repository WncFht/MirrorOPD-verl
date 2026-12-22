# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import pandas as pd

home = Path(os.environ["OPD_REPLAY_DIR"])
fv.apply_rc("paper", fontsize=10)
colors = fv.series_colors("paper", 4)
df = pd.read_csv(home / "summary.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), layout="constrained")
for ax, title in zip(axes, ["a   Score after regrading each prefix", "b   Initial 7K minus current 7K"], strict=False):
    ax.set_title(title, loc="left", pad=10, fontsize=12)
    fv.apply_frame(ax, "open")
    ax.set(xlabel="Evaluation budget (1,024 tokens)", xticks=[2, 4, 8, 12, 16, 20, 24])
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.28)
for key, lab, color, mark in zip(
    ["R", "C7", "S7"],
    ["Current 16K", "Current 7K", "Initial 7K"],
    [colors[3], colors[0], colors[1]],
    ["s", "o", "^"],
    strict=False,
):
    d = df[df.model == key]
    axes[0].plot(d.cap, d.raw, color=color, lw=1.65, marker=mark, ms=4.2, label=lab)
axes[0].set(ylabel="Math5 accuracy (%)", ylim=[26, 54])
axes[0].legend(frameon=False, loc="lower right", fontsize=10)
fv.mark_neutral(axes[1].axhline(0, ls="--", color=fv.NEUTRALS["baseline"], lw=0.9))
diff = pd.read_csv(home / "paired.csv")
for key, lab, color, mark in zip(
    ["raw", "strict"], ["Regraded prefix", "Stopped and correct"], [colors[1], colors[0]], ["^", "o"], strict=False
):
    d = diff[(diff.metric == key) & (diff.a == "S7") & (diff.b == "C7")]
    axes[1].plot(d.cap, d.delta, color=color, marker=mark, lw=1.6, ms=4.2, label=lab)
    if key == "raw":
        axes[1].fill_between(
            d.cap.to_numpy(), d.sim_lo.to_numpy(), d.sim_hi.to_numpy(), color=color, alpha=0.2, linewidth=0
        )
axes[1].set(ylabel="Difference (pp)", ylim=[-4.3, 4.5])
axes[1].legend(frameon=False, loc="upper left", fontsize=10)
fig.canvas.draw()
print(fv.audit(fig))
fv.save(fig, "prefix", home, formats=["png", "pdf"])
