# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render audited activation-geometry panels for the LR sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from examples.mirroropd import paths

FV_MPL = paths.REPO_ROOT.parent / "dotfiles/.agents/skills/figure-viz/assets/mpl"
if not (FV_MPL / "fvstyle.py").is_file():
    FV_MPL = paths.REPO_ROOT.parent / "antigravity/gemini/config/skills/figure-viz/assets/mpl"
sys.path.insert(0, str(FV_MPL))
import fvstyle as fv  # noqa: E402

ROOT = Path("examples/mirroropd/docs/experiments/learning-signal/loss-gradient")
COLORS = {"fkl": fv.HUES["vcoral"], "rkl": fv.HUES["vteal"]}
MARKERS = {"fkl": "o", "rkl": "s"}


def read_summary(path: Path) -> pd.DataFrame:
    # Per-model CSVs preserve FKL output when the resumed RKL-only run refreshes
    # summary.csv. Prefer them when available, then fall back to the aggregate.
    per_model = sorted(path.parent.glob("[fr]kl* u160.csv"))
    if not per_model:
        per_model = sorted(path.parent.glob("[fr]kl*u160.csv"))
    frame = pd.concat((pd.read_csv(item) for item in per_model), ignore_index=True) if per_model else pd.read_csv(path)
    frame["method"] = frame["model"].str.extract(r"^(fkl|rkl)", expand=False)
    rate_parts = frame["model"].str.extract(r"(?:fkl|rkl)(\d+)e(-?\d+)u")
    frame["lr_numeric"] = [
        int(mantissa) * 10.0 ** -abs(int(exponent)) if pd.notna(mantissa) and pd.notna(exponent) else float("nan")
        for mantissa, exponent in rate_parts.itertuples(index=False, name=None)
    ]
    frame["checkpoint"] = pd.to_numeric(frame["model"].str.extract(r"u(\d+)$", expand=False))
    frame = frame[frame["checkpoint"] == 160].copy()
    if frame["lr_numeric"].isna().any():
        raise ValueError("Could not parse LR from wide activation summary")
    return frame


def render(source: Path, output: Path) -> None:
    frame = read_summary(source)
    aggregate = (
        frame.groupby(["model", "method", "lr_numeric"], as_index=False)
        .agg(
            linear_cka=("linear_cka", "mean"),
            relative_drift=("relative_drift", "mean"),
            model_effective_rank=("model_effective_rank", "mean"),
            model_stable_rank=("model_stable_rank", "mean"),
            mpa_64=("mpa_64", "mean"),
        )
        .sort_values(["method", "lr_numeric"])
    )
    theme = fv.apply_rc("paper", fontsize=8.5)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=False)
    panels = [
        ("linear_cka", "CKA", (0.96, 1.002)),
        ("mpa_64", "MPA rank 64 (degrees)", (0, None)),
        ("model_effective_rank", "Activation effective rank", (None, None)),
    ]
    for ax, (metric, title, ylim) in zip(axes, panels, strict=True):
        for method in ("fkl", "rkl"):
            rows = aggregate[aggregate["method"] == method]
            if rows.empty:
                continue
            ax.scatter(
                rows["lr_numeric"],
                rows[metric],
                color=COLORS[method],
                marker=MARKERS[method],
                s=36,
                edgecolors="white",
                linewidths=0.5,
                label=method.upper(),
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xticks([1e-6, 1e-5, 1e-4])
        ax.set_xticklabels(["1e-6", "1e-5", "1e-4"])
        ax.set_xlabel("Learning rate")
        ax.set_title(title)
        if ylim[0] is not None or ylim[1] is not None:
            lower = ylim[0] if ylim[0] is not None else ax.get_ylim()[0]
            upper = ylim[1] if ylim[1] is not None else ax.get_ylim()[1]
            ax.set_ylim(lower, upper)
        fv.apply_frame(ax, theme.frame)
        fv.apply_grid(ax, theme.grid)
    axes[0].set_ylabel("Similarity")
    axes[1].set_ylabel("Degrees")
    axes[2].set_ylabel("Rank")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(
        0.5,
        0.005,
        "u160 checkpoints only. Fixed S0 sample-0 prefixes, five Math5 tasks, up to 30 questions per task.",
        ha="center",
        va="bottom",
        fontsize=7,
        color=fv.HUES["vgray"],
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.2, top=0.8, wspace=0.34)
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["print-fit"])
    output.mkdir(parents=True, exist_ok=True)
    fv.save(fig, "lr-u160-feature-geometry-20261215", output, formats=["png", "pdf", "svg"], close=False)
    plt.close(fig)
    (output / "lr-u160-feature-geometry-20261215.audit.txt").write_text(
        f"models={len(aggregate)}\naudit_issues={len(problems)}\n" + "".join(f"{problem}\n" for problem in problems)
    )
    if problems:
        raise RuntimeError("; ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    render(args.source, args.output)


if __name__ == "__main__":
    main()
