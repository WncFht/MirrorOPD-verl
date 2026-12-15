# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render LR checkpoints, activation panels or the u160 specification."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from examples.mirroropd import paths

FV_MPL = paths.workspace_root() / "dotfiles/.agents/skills/figure-viz/assets/mpl"
if not (FV_MPL / "fvstyle.py").is_file():
    FV_MPL = paths.workspace_root() / "antigravity/gemini/config/skills/figure-viz/assets/mpl"
sys.path.insert(0, str(FV_MPL))
import fvstyle as fv  # noqa: E402

ROOT = Path("examples/mirroropd/docs/experiments/learning-signal/loss-gradient")
COLORS = {"fkl": fv.HUES["vcoral"], "rkl": fv.HUES["vteal"]}
MARKERS = {"fkl": "o", "rkl": "s"}


def render_checkpoints(source: Path, output: Path) -> list[str]:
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


def render_features(source: Path, output: Path) -> None:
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


RESULTS = paths.REPO_ROOT / "runs/diagnosis-20261214/metrics/lr-accuracy"
WEIGHTS = paths.REPO_ROOT / "runs/diagnosis-20261214/metrics/lr-long-geometry"
ACTIVATION = paths.analyses_root() / "lr-plateau-20261214/geometry/act-u160"
OUT = paths.REPO_ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient/data/lr-accuracy-2026-12-14"

RATES = ("1e-6", "2e-6", "3e-6")
DOMAINS = {
    "Math5": "rkl-{rate}-u160-vs-rkl-1e-6-u160-math5.json",
    "OOD3": "rkl-{rate}-u160-vs-rkl-1e-6-u160-ood3-only.json",
}


def accuracy_rows() -> list[dict]:
    rows = []
    position = {rate: index for index, rate in enumerate(RATES)}
    for domain, template in DOMAINS.items():
        rows.append(
            dict(
                domain=domain,
                rate="1e-6",
                position=position["1e-6"],
                delta_pp=0.0,
                err_low_pp=0.0,
                err_high_pp=0.0,
            )
        )
        for rate in RATES[1:]:
            name = template.format(rate="2e-6" if rate == "2e-6" else "3e-6")
            path = RESULTS / name
            if not path.is_file():
                # The 2e-6 Math result uses the canonical paired full-suite file.
                if domain == "Math5" and rate == "2e-6":
                    path = RESULTS / "rkl-2e-6-u160-vs-rkl-1e-6-u160-math5.json"
            payload = json.loads(path.read_text())
            effect = payload["paired_equal_task_macro"]["score"]
            delta = effect["delta"] * 100
            low, high = (x * 100 for x in effect["ci95"])
            rows.append(
                dict(
                    domain=domain,
                    rate=rate,
                    position=position[rate],
                    delta_pp=delta,
                    err_low_pp=delta - low,
                    err_high_pp=high - delta,
                )
            )
    return rows


def geometry_rows() -> list[dict]:
    weight_by_rate = {
        "1e-6": WEIGHTS / "rkl-1e-6/layerwise-weight-dynamics.csv",
        "2e-6": WEIGHTS / "rkl-2e-6/layerwise-weight-dynamics.csv",
        "3e-6": WEIGHTS / "rkl-3e-6/layerwise-weight-dynamics.csv",
    }
    weight = {}
    for rate, path in weight_by_rate.items():
        rows = list(csv.DictReader(path.open()))
        row = next(
            item
            for item in rows
            if item["step"] == "160" and item["scope"] == "cumulative" and item["group"] == "all/all"
        )
        weight[rate] = {
            "net_displacement_pct": float(row["relative_update_l2"]) * 100,
            "bf16_changed_pct": float(row["bf16_changed_fraction"]) * 100,
            "coordinates_with_delta_le_1e-6_pct": float(row["sparsity_le_1e-06"]) * 100,
        }

    activation_path = ACTIVATION / "activation-feature-learning.csv"
    activation = list(csv.DictReader(activation_path.open()))
    metrics = {}
    for rate in RATES:
        label = f"rkl-{rate}-u160"
        subset = [
            row
            for row in activation
            if row["model"] == label and row["panel"] == "heldout_math5_s0" and row["rank"] == "64"
        ]
        if len(subset) != 5:
            raise ValueError(f"Expected five layer MPA rows for {label}, found {len(subset)}")
        metrics[rate] = {
            "mpa64_degrees": sum(float(row["mpa_degrees"]) for row in subset) / len(subset),
            "activation_cka": sum(float(row["activation_linear_cka"]) for row in subset) / len(subset),
        }

    return [dict(rate=rate, position=RATES.index(rate), **weight[rate], **metrics[rate]) for rate in RATES]


def make_spec(scores: list[dict], geometry: list[dict]) -> dict:
    registry = {"1e-6": "vgray", "2e-6": "vblue", "3e-6": "vcoral"}
    accuracy_panel = lambda domain, title, limits: {
        "title": title,
        "xaxis": {"label": "paired accuracy change (pp)", "lim": limits},
        "yaxis": {"label": "LR", "ticks": [0, 1, 2], "tick_labels": ["1e-6", "2e-6", "3e-6"], "lim": [-0.35, 2.35]},
        "grid": "x-only",
        "series": [
            {
                "kind": "scatter",
                "from": "accuracy",
                "where": {"domain": domain},
                "by": "rate",
                "x": "delta_pp",
                "y": "position",
                "xerr": {"lo": "err_low_pp", "hi": "err_high_pp"},
                "errprops": {"capsize": 2.0, "elinewidth": 0.8},
                "color": "rate",
                "s": 24,
                "alpha": 0.95,
                "label": {rate: rate for rate in RATES},
            },
            {"kind": "ref", "dir": "v", "at": 0, "color": "vink", "ls": "--", "lw": 0.7},
        ],
    }

    def metric_panel(
        title: str,
        metric: str,
        label: str,
        limits: list[float],
        ticks: list[float] | None = None,
        tick_labels: list[str] | None = None,
    ) -> dict:
        xaxis = {"label": label, "lim": limits}
        if ticks is not None:
            xaxis["ticks"] = ticks
        if tick_labels is not None:
            xaxis["tick_labels"] = tick_labels
        return {
            "title": title,
            "xaxis": xaxis,
            "yaxis": {"label": "LR", "ticks": [0, 1, 2], "tick_labels": ["1e-6", "2e-6", "3e-6"], "lim": [-0.35, 2.35]},
            "grid": "x-only",
            "series": [
                {
                    "kind": "scatter",
                    "from": "geometry",
                    "by": "rate",
                    "x": metric,
                    "y": "position",
                    "color": "rate",
                    "s": 24,
                    "alpha": 0.95,
                }
            ],
        }

    return {
        "version": 1,
        "theme": "paper",
        "rc": {"font": "serif", "base": 7.6},
        "size": {"slot": "full", "height": 7.5},
        "colors": {"registries": {"rate": registry}},
        "data": {"accuracy": scores, "geometry": geometry},
        "meta": {
            "ledger": (
                "Panels a-b show equal-task Math5/OOD3 score differences from same-update 1e-6 RKL, "
                "with paired-question 95% bootstrap x-intervals. Panels c-f show u160 FP32 master-weight "
                "displacement, BF16 coordinate changes, and fixed-prefix activation MPA/CKA. Each point is one LR."
            ),
            "caption": "u160, one seed, question-only bootstrap intervals",
        },
        "layout": {
            "kind": "grid",
            "shape": [3, 2],
            "cells": [["math", "ood"], ["displacement", "bf16"], ["mpa", "cka"]],
            "tags": True,
        },
        "panels": {
            "math": accuracy_panel("Math5", "Math5 accuracy", [-3.5, 3.5]),
            "ood": accuracy_panel("OOD3", "OOD3 accuracy", [-1, 6]),
            "displacement": metric_panel(
                "Net weight displacement", "net_displacement_pct", "relative L2 (%)", [0, 0.19]
            ),
            "bf16": metric_panel(
                "BF16-visible weight coordinates", "bf16_changed_pct", "changed coordinates (%)", [0, 55]
            ),
            "mpa": metric_panel(
                "Activation subspace drift", "mpa64_degrees", "MPA (deg)", [5, 12], ticks=[6, 8, 10, 12]
            ),
            "cka": metric_panel(
                "Activation similarity",
                "activation_cka",
                "CKA",
                [0.985, 1.0],
                ticks=[0.985, 0.99, 0.995, 1.0],
                tick_labels=["0.985", "0.990", "0.995", "1.000"],
            ),
        },
        "legend": {"where": "below", "from": ["math"], "ncol": 3, "fontsize": 6.8},
        "arrange": {"engine": "tight", "rect": [0, 0.12, 1, 1], "w_pad": 0.35, "h_pad": 0.4},
    }


def spec_main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = accuracy_rows()
    geometry = geometry_rows()
    spec = make_spec(scores, geometry)
    (OUT / "lr-u160-accuracy-geometry.spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    with (OUT / "lr-u160-accuracy-effects.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    with (OUT / "lr-u160-weight-activation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=geometry[0].keys())
        writer.writeheader()
        writer.writerows(geometry)
    print(f"wrote {OUT / 'lr-u160-accuracy-geometry.spec.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("spec")
    for name in ("checkpoints", "features"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if args.command == "spec":
        spec_main()
    elif args.command == "features":
        render_features(args.source, args.output)
    else:
        points = render_checkpoints(args.source, args.output)
        print(f"Rendered {len(points)} completed LR checkpoints", flush=True)


if __name__ == "__main__":
    main()
