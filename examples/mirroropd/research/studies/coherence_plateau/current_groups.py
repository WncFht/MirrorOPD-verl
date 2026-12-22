# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot current OPD geometry alone, summing mutually exclusive history classes."""

import argparse
import json
from pathlib import Path

import fvstyle as fv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def archive(root):
    panel = json.loads((root.parents[1] / "plateau_dynamics/results.json").read_bytes())["qwen_timeseries_frozen"]
    rows = []
    for obj in ["rkl", "fkl"]:
        for u in [0, 16, 32, 80, 160, 320, 640, 960]:
            d = panel["u0"] if not u else panel["checkpoints"][f"{obj}-u{u:03}"]
            assert d["total_tokens"] == 95874
            for group, item in d["axis_G"].items():
                rows.append(
                    dict(
                        arm=obj,
                        step=u,
                        G=int(group[1]),
                        n=item["count"],
                        tok_pct=100 * item["count"] / 95874,
                        mean_rkl=item["mean_rkl"],
                        mean_fkl=item["mean_fkl"],
                        **{k + "_pct": item[k + "_pct"] for k in ["rkl", "fkl", "tv"]},
                    )
                )
    return pd.DataFrame(rows)


def collect(path):
    d = pd.read_csv(path).query("axis=='rkl'").copy()
    keys = ["arm", "step", "G"]
    pct = ["tok_pct", "rkl_pct", "fkl_pct", "r_l1_pct", "f_l1_pct", "tv_pct"]
    for metric in ["rkl", "fkl", "tv", "r_l1", "f_l1"]:
        d[metric + "_sum"] = d["mean_" + metric].fillna(0) * d.n
    sums = d.groupby(keys)[["n", *pct, *[k for k in d if k.endswith("_sum")]]].sum()
    for metric in ["rkl", "fkl", "tv", "r_l1", "f_l1"]:
        sums["mean_" + metric] = sums.pop(metric + "_sum") / sums.n
    return sums.reset_index()


def plot(d, root, columns, name):
    fv.apply_rc("paper", fontsize=10)
    colors = [fv.NEUTRALS["baseline"], *fv.series_colors("paper", 4)]
    fig, axes = plt.subplots(
        len(columns), 2, figsize=(8.55, 2.54 * len(columns) + 0.54), layout="constrained", squeeze=False
    )
    for i, (metric, lab, ylim) in enumerate(columns):
        for j, obj in enumerate(["rkl", "fkl"]):
            ax = axes[i, j]
            for g in [0, 1, 2, 3, 4]:
                z = d[(d.arm == obj) & (d.G == g)].sort_values("step")
                values = z[metric] if metric != "delta" else None
                if metric == "delta":
                    values = z.tok_pct - z.tok_pct.iloc[0]
                ax.plot(
                    z.step,
                    values,
                    lw=1.7,
                    color=colors[g],
                    marker=["o", "v", "s", "D", "^"][g],
                    ms=4.2,
                    markevery=np.flatnonzero(z.step.isin([0, 16, 32, 80, 160, 320, 640, 960])).tolist(),
                    label=f"G{g}",
                )
            ax.set_xscale("symlog", linthresh=16, base=2)
            ax.set_xlim(-1, 1090)
            ax.set_xticks([0, 16, 32, 80, 160, 320, 640, 960], ["0", "16", "32", "80", "160", "320", "640", "960"])
            if metric == "delta":
                fv.mark_neutral(ax.axhline(0, ls="--", color=fv.NEUTRALS["baseline"], lw=0.8))
            ax.grid(axis="y", alpha=0.22)
            fv.apply_frame(ax, "open")
            ax.set_ylim(*ylim)
            ax.set_axisbelow(True)
            ax.set_xlabel("Training step")
            ax.set_ylabel(lab)
            ax.tick_params(labelsize=9.4)
            if i == 0:
                ax.set_title(obj.upper() + " training", loc="left", fontsize=11)
                ax.legend(
                    loc="upper center",
                    frameon=False,
                    ncols=5,
                    fontsize=9.3,
                    columnspacing=0.8,
                    handlelength=1.25,
                    handletextpad=0.32,
                )
    fig.canvas.draw()
    print(name, fv.audit(fig), flush=True)
    fv.save(fig, name, root, formats=["png"])
    plt.close(fig)


def main(a):
    d = archive(a.folder) if a.legacy else collect(a.folder / "current_fixed.csv")
    assert d.groupby(["arm", "step"]).n.sum().eq(95874).all()
    for k in ["rkl", "fkl"]:
        d[k + "_per_position"] = d["mean_" + k] * d.tok_pct / 100
    d.round(8).to_csv(a.out / "groups.csv", index=False)
    plot(d, a.out, [("tok_pct", "Positions (%)", (-2, 95)), ("delta", "Change from u0 (pp)", (-16, 16))], "groups")
    plot(
        d,
        a.out,
        [
            ("rkl_per_position", "RKL per position (nat)", (-0.005, 0.36)),
            ("fkl_per_position", "FKL per position (nat)", (-0.005, 0.36)),
        ],
        "group-loss",
    )
    if not a.legacy:
        own = collect(a.folder / "current_own.csv")
        own.to_csv(a.out / "groups_own.csv", index=False)
        plot(
            d,
            a.out,
            [("r_l1_pct", "RKL gradient share (%)", (-2, 87)), ("f_l1_pct", "FKL gradient share (%)", (-2, 87))],
            "group-gradient",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy", action="store_true")
    main(p.parse_args())
