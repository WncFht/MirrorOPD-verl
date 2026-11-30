# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot captured real prefixes after the diagnostic job finishes.

Semantic ledger: every scatter point is one actual prefix; adjacent prefixes
are correlated. Depth0 is the empty prefix. ECDF weights every observed token
prefix equally, so longer responses have more mass; no absorbing EOS rows.
Geometry ledger: two origins have equal-size panels, with independent y ranges.
Scatter includes all observed points; rasterization affects export only.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plot_prefix_kernels import figure_style


def read_snapshot(folder):
    depths, logs = [], []
    paths = sorted(folder.glob("*.npz"))
    if len(paths) != 64:
        raise ValueError(f"Expected64 responses: {folder}")
    for path in paths:
        with np.load(path) as data:
            depths.append(np.arange(len(data["log_omega"])))
            logs.append(data["log_omega"] / np.log(10))
    return np.concatenate(depths), np.concatenate(logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    out = root / "figures"
    out.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parents[5]
    fv = figure_style(repo.parent / ".agents/skills/figure-viz")
    quantiles = [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]
    summaries = []

    def save(fig, name, caption):
        fig.text(0.5, 0.015, caption, ha="center", fontsize=9, color=fv.NEUTRALS["baseline"])
        fig.canvas.draw()
        issues = fv.audit(fig, ignore=["facet-ylim-mismatch"])
        (out / f"{name}.audit.json").write_text(json.dumps(issues, indent=2) + "\n")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(out / f"{name}.{ext}", dpi=190)
        plt.close(fig)

    cdf, cdf_axes = plt.subplots(1, 2, figsize=(8.2, 4.6))
    cdf.subplots_adjust(left=0.1, right=0.97, bottom=0.22, top=0.75, wspace=0.35)
    colors = [fv.HUES[k] for k in ["vteal", "vorange", "vviolet", "vblue"]]
    for col, origin in enumerate((0, 160)):
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2))
        fig.subplots_adjust(left=0.1, right=0.97, bottom=0.14, top=0.93, hspace=0.55, wspace=0.35)
        for inner in range(32):
            folder = root / f"power25_from{origin}/prefix-traces" / f"before-update-{origin + inner:06d}"
            depth, logs = read_snapshot(folder)
            summaries.append(
                dict(
                    origin=origin,
                    optimizer_step_before=origin + inner,
                    prefixes=len(logs),
                    quantiles=quantiles,
                    log10_omega_quantiles=np.quantile(logs, quantiles).tolist(),
                    fraction_omega_below_001=float(np.mean(logs < -2)),
                    fraction_omega_above_1=float(np.mean(logs > 0)),
                )
            )
            if inner not in (0, 7, 15, 31):
                continue
            index = (0, 7, 15, 31).index(inner)
            ax = axes.flat[index]
            ax.scatter(depth, logs, s=0.3, alpha=0.06, color=fv.HUES["vteal"], rasterized=True)
            ax.set(
                title=f"Origin{origin}, before update{origin + inner}",
                xlabel="Prefix depth (tokens)",
                ylabel=r"Actual $\log_{10}\omega$",
            )
            order = np.sort(logs)
            # Quantile-spaced vertices retain the exact empirical ranks without
            # implying that the decimated ECDF contains synthetic observations.
            indices = np.unique(np.linspace(0, len(order) - 1, min(4000, len(order))).astype(int))
            cdf_axes[col].plot(
                order[indices], (indices + 1) / len(order), label=f"Before inner{inner}", color=colors[index]
            )
        save(
            fig,
            f"prefix-scatter-origin{origin}",
            "Every point is a real prefix; all64 responses shown; adjacent prefixes are correlated.",
        )
        cdf_axes[col].set(
            title=f"Origin{origin}", xlabel=r"Actual $\log_{10}\omega$", ylabel="Empirical cumulative fraction"
        )
    cdf.legend(*cdf_axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(cdf, "raw-omega-ecdf", "Real token-prefix ECDF; longer responses contribute more points; no EOS padding.")
    (out / "prefix-quantiles.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
