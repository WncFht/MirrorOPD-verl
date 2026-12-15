# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a compact, audited view of the completed u160 LR checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from examples.mirroropd import paths

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("examples/mirroropd/docs/experiments/learning-signal/loss-gradient")
FV_MPL = paths.REPO_ROOT.parent / "dotfiles/.agents/skills/figure-viz/assets/mpl"
if not (FV_MPL / "fvstyle.py").is_file():
    FV_MPL = paths.REPO_ROOT.parent / "antigravity/gemini/config/skills/figure-viz/assets/mpl"
sys.path.insert(0, str(FV_MPL.resolve()))
import fvstyle as fv  # noqa: E402


def render(source: Path, output: Path) -> list[str]:
    frame = pd.read_csv(source)
    frame = frame[(frame["series"] == "main") & (pd.to_numeric(frame["step"], errors="coerce") == 160)].copy()
    frame["lr_numeric"] = pd.to_numeric(frame["lr"], errors="raise")
    frame = frame[frame["method"].isin(("fkl", "rkl"))].sort_values(["method", "lr_numeric"])

    theme = fv.apply_rc("paper", fontsize=8.5)
    colors = {"fkl": fv.HUES["vcoral"], "rkl": fv.HUES["vteal"]}
    labels = {"fkl": "FKL", "rkl": "RKL"}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=False)

    for ax, metric, title in zip(
        axes[:2],
        ("Math5_score", "OOD3_score"),
        ("Math5 accuracy", "OOD3 accuracy"),
        strict=True,
    ):
        for method in ("fkl", "rkl"):
            rows = frame[(frame["method"] == method) & frame[metric].notna()].copy()
            if rows.empty:
                continue
            x = rows["lr_numeric"].to_numpy()
            y = rows[metric].to_numpy() * 100
            color = colors[method]
            ax.scatter(
                x,
                y,
                color=color,
                marker="o" if method == "fkl" else "s",
                s=34,
                linewidths=0.45,
                edgecolors="white",
                label=labels[method],
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xticks([1e-6, 3e-6, 1e-5, 3e-5, 1e-4], ["1e-6", "3e-6", "1e-5", "3e-5", "1e-4"])
        ax.set_title(title)
        ax.set_xlabel("Learning rate")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlim(7e-7, 1.4e-4)
        ax.set_ylim(0, 55)
        fv.apply_frame(ax, theme.frame)
        fv.apply_grid(ax, theme.grid)

    ax = axes[2]
    for method in ("fkl", "rkl"):
        rows = frame[(frame["method"] == method) & frame["Math5_score"].notna() & frame["mpa_degrees"].notna()]
        if rows.empty:
            continue
        color = colors[method]
        ax.scatter(
            rows["mpa_degrees"],
            rows["Math5_score"] * 100,
            color=color,
            marker="o" if method == "fkl" else "s",
            s=34,
            linewidths=0.45,
            edgecolors="white",
            label=labels[method],
            zorder=3,
        )
    ax.axhline(29.62, color=fv.HUES["vgray"], linestyle="--", linewidth=0.9, label="Initial student")
    ax.set_title("Math5 vs activation MPA")
    ax.set_xlabel("MPA at rank 64 (degrees)")
    ax.set_ylabel("Math5 accuracy (%)")
    ax.set_xlim(4, 27)
    ax.set_ylim(0, 55)
    fv.apply_frame(ax, theme.frame)
    fv.apply_grid(ax, theme.grid)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    geometry_handles, geometry_labels = ax.get_legend_handles_labels()
    for handle, label in zip(geometry_handles, geometry_labels, strict=True):
        if label not in legend_labels:
            handles.append(handle)
            legend_labels.append(label)
    fig.legend(handles, legend_labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(
        0.5,
        0.005,
        "Completed u160 points only. Blank rates are unmeasured. One training seed.",
        ha="center",
        va="bottom",
        fontsize=7,
        color=fv.HUES["vgray"],
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.2, top=0.8, wspace=0.34)
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["print-fit"])
    output.mkdir(parents=True, exist_ok=True)
    fv.save(fig, "lr-u160-accuracy-20261215", output, formats=["png", "pdf", "svg"], close=False)
    plt.close(fig)
    (output / "lr-u160-accuracy-20261215.audit.txt").write_text(
        f"points={len(frame)}\naudit_issues={len(problems)}\n" + "".join(f"{problem}\n" for problem in problems)
    )
    if problems:
        raise RuntimeError("; ".join(problems))
    return sorted(set(frame["point"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    points = render(args.source, args.output)
    print(f"Rendered {len(points)} completed LR checkpoints", flush=True)


if __name__ == "__main__":
    main()
