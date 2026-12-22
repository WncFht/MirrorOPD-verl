# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Show the observed teacher-by-source interaction and a separate two-history calculation."""

from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from exposure import predict

try:
    import fvstyle as fv
except ImportError:
    fv = None


def main():
    if fv:
        fv.apply_rc("paper", fontsize=9.5)
        colors = fv.series_colors("paper", 3)
    else:
        colors = ["#3890a9", "#f5924b", "#b0575e"]
        plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    x = pd.read_csv("input/online640.gz")
    x = x[x.model.isin(["J-S", "P-S", "J-T", "P-T"])].copy()
    assert x.groupby(["ds", "q", "model"]).size().eq(4).all()
    rows = []
    for b in [4, 8, 12, 16, 24, 31]:
        x["hit"] = x.original * x.reason.eq("stop") * x.length.le(b * 1024)
        hits = x.groupby(["ds", "q", "model"]).hit.sum().unstack("model")
        assert len(hits) == 630 and hits.notna().all().all()
        for k in [1, 4]:
            values = (
                hits.apply(lambda v, k=k: v.map(lambda c: 1 - comb(4 - int(c), k) / comb(4, k)))
                .groupby("ds")
                .mean()
                .mean()
                * 100
            )
            for arm in ["S", "T"]:
                a, bval = values["J-" + arm], values["P-" + arm]
                rows.append([arm, b, k, a, bval, a - bval])
    y = pd.DataFrame(rows, columns=["source", "cap", "k", "J", "P", "gap"])
    y.to_csv("results/observed.csv", index=False)
    xgrid = np.geomspace(0.2, 2400, 250)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2))
    for i, (key, src, lab) in enumerate([("S", "current", "Student rollouts"), ("T", "teacher", "Teacher rollouts")]):
        line = dict(color=colors[i], lw=1.6, label=lab)
        for j, k in enumerate([1, 4]):
            view = y[(y.source == key) & (y.k == k)]
            axes[j].plot(view.cap, view.gap, marker=["o", "s"][i], ms=4, **line)
        difference = np.array([predict("A", src, t)[4] - predict("B", src, t)[4] for t in xgrid])
        axes[2].plot(xgrid, 100 * difference, **line)
    for j, (a, title, yl) in enumerate(
        zip(
            axes,
            ["A   R1 accuracy", "B   R1 pass@4", "C   Two histories"],
            ["J minus P (pp)", "J minus P (pp)", "Late gain, A minus B (pp)"],
            strict=True,
        )
    ):
        a.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
        a.set_ylabel(yl)
        a.spines[["top", "right"]].set_visible(False)
        a.axhline(0, ls="--", color="#85898F", lw=1, zorder=0)
        a.grid(axis="y", alpha=0.25)
        if j < 2:
            a.set_xticks([4, 8, 16, 24, 31])
            a.set_xlabel("Deadline (K tokens)")
            a.set_ylim(-3, 26)
        else:
            a.set_xscale("log")
            a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
            a.set_xlabel("Training time (model units)")
    fig.tight_layout(rect=[0, 0.12, 1, 1], w_pad=0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.canvas.draw()
    if fv:
        print(fv.audit(fig, scoped_ignore=[("facet-ylim-mismatch", 2)]))
    for suffix in ["png", "pdf"]:
        fig.savefig(Path("results") / ("source-effect." + suffix), dpi=175)


if __name__ == "__main__":
    main()
