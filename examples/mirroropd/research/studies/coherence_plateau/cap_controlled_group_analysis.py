# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Small-multiple analysis of response length and cap effects across complete runs.

Ledger: each point is one complete Math5 run, each family summary gives every
run equal weight, and each stacked segment is clean-correct mass by response
length bin. The evaluation cap replays saved completions without regeneration.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import MIRROROPD_ROOT, analysis_dir

TRAIN_CAP_ORDER = ("4K", "7K", "16K")
FAMILY_ORDER = (
    "RKL",
    "S0",
    "EMA",
    "R512",
    "FixedCap",
    "FKL",
    "EOPD",
    "FKL→RKL",
    "TV",
    "TopQ-Rescue",
)
BIN_ORDER = ("0-4K", "4K-8K", "8K-16K", "16K-24K")
BIN_LABELS = ("≤4K", "4–8K", "8–16K", "16–24K")
EVAL_CAPS = (2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576)


def training_cap(name):
    if "s0-4k" in name:
        return "4K"
    if "s0-7k" in name or "ema" in name:
        return "7K"
    if name.startswith("u0-"):
        return None
    return "16K"


def family(name):
    if "s0-" in name:
        return "S0"
    if "ema" in name:
        return "EMA"
    if "r512" in name:
        return "R512"
    if name.startswith("fixedcap"):
        return "FixedCap"
    if name.startswith("fkl-to-rkl"):
        return "FKL→RKL"
    if name.startswith("full-fkl") or "fkl-rstm" in name:
        return "FKL"
    if name.startswith("eopd"):
        return "EOPD"
    if name.startswith("topd"):
        return "TOP-D"
    if name.startswith("topq"):
        return "TopQ-Rescue"
    if name.startswith("full-tv"):
        return "TV"
    return "RKL"


def summarize(models, *, include_topd=False):
    records = {}
    for name, model in models.items():
        if name.startswith("u0-"):
            continue
        if not include_topd and name.startswith("topd-"):
            continue
        result = model["Math5"]
        cap16 = result["caps"]["16384"]["accuracy"] * 100
        cap24 = result["caps"]["24576"]["accuracy"] * 100
        records[name] = {
            "training_cap": training_cap(name),
            "family": family(name),
            "accuracy_16k": cap16,
            "accuracy_24k": cap24,
            "accuracy_by_test_cap_pct": {str(cap): result["caps"][str(cap)]["accuracy"] * 100 for cap in EVAL_CAPS},
            "late_clean_correct_pp": cap24 - cap16,
            "mean_tokens_k": result["mean_tokens"] / 1024,
            "cap_hit_24k_pct": result["cap_hit"] * 100,
            "correct_mass_bins_pp": {key: result["bins"][key]["correct_mass"] * 100 for key in BIN_ORDER},
        }
        identity = records[name]["correct_mass_bins_pp"]["16K-24K"]
        if not math.isclose(identity, records[name]["late_clean_correct_pp"], abs_tol=1e-10):
            raise ValueError(f"16K→24K score change does not match the 16K–24K clean-correct bin: {name}")

    train_groups = defaultdict(list)
    family_groups = defaultdict(list)
    for name, record in records.items():
        train_groups[record["training_cap"]].append(name)
        family_groups[record["family"]].append(name)

    baseline_16k = records["baseline-u160"]["accuracy_16k"]

    def group_stats(names):
        selected = [records[name] for name in names]
        fields = (
            "accuracy_16k",
            "accuracy_24k",
            "late_clean_correct_pp",
            "mean_tokens_k",
            "cap_hit_24k_pct",
        )
        output = {"n_runs": len(selected)}
        for field in fields:
            values = [row[field] for row in selected]
            output[f"mean_{field}"] = math.fsum(values) / len(values)
            output[f"median_{field}"] = float(np.median(values))
        output["mean_correct_mass_bins_pp"] = {
            key: math.fsum(row["correct_mass_bins_pp"][key] for row in selected) / len(selected) for key in BIN_ORDER
        }
        output["mean_accuracy_by_test_cap_pct"] = {
            str(cap): math.fsum(row["accuracy_by_test_cap_pct"][str(cap)] for row in selected) / len(selected)
            for cap in EVAL_CAPS
        }
        output["median_accuracy_by_test_cap_pct"] = {
            str(cap): float(np.median([row["accuracy_by_test_cap_pct"][str(cap)] for row in selected]))
            for cap in EVAL_CAPS
        }
        output["n_above_rkl_u160_at_16k"] = sum(row["accuracy_16k"] > baseline_16k for row in selected)
        output["n_equal_rkl_u160_at_16k"] = sum(
            math.isclose(row["accuracy_16k"], baseline_16k, abs_tol=1e-12) for row in selected
        )
        output["mean_delta_vs_rkl_u160_16k"] = math.fsum(row["accuracy_16k"] - baseline_16k for row in selected) / len(
            selected
        )
        output["median_delta_vs_rkl_u160_16k"] = float(
            np.median([row["accuracy_16k"] - baseline_16k for row in selected])
        )
        return output

    train_summary = {key: group_stats(train_groups[key]) for key in TRAIN_CAP_ORDER}
    family_summary = {key: group_stats(family_groups[key]) for key in FAMILY_ORDER if family_groups[key]}

    x = np.array([row["mean_tokens_k"] for row in records.values()])
    y = np.array([row["late_clean_correct_pp"] for row in records.values()])
    cap_hit = np.array([row["cap_hit_24k_pct"] for row in records.values()])
    sixteen_k = [row for row in records.values() if row["training_cap"] == "16K"]

    def cohort_stats(names):
        selected = [records[name] for name in names]
        return {
            "n_runs": len(selected),
            "mean_accuracy_16k": math.fsum(row["accuracy_16k"] for row in selected) / len(selected),
            "median_accuracy_16k": float(np.median([row["accuracy_16k"] for row in selected])),
            "mean_delta_vs_rkl_u160_16k": math.fsum(row["accuracy_16k"] - baseline_16k for row in selected)
            / len(selected),
            "median_delta_vs_rkl_u160_16k": float(np.median([row["accuracy_16k"] - baseline_16k for row in selected])),
            "mean_accuracy_24k": math.fsum(row["accuracy_24k"] for row in selected) / len(selected),
            "mean_gain_16k_to_24k": math.fsum(row["late_clean_correct_pp"] for row in selected) / len(selected),
            "mean_tokens_k": math.fsum(row["mean_tokens_k"] for row in selected) / len(selected),
            "n_above_rkl_u160_at_16k": sum(row["accuracy_16k"] > baseline_16k for row in selected),
            "n_equal_rkl_u160_at_16k": sum(
                math.isclose(row["accuracy_16k"], baseline_16k, abs_tol=1e-12) for row in selected
            ),
            "min_accuracy_16k": min(row["accuracy_16k"] for row in selected),
            "max_accuracy_16k": max(row["accuracy_16k"] for row in selected),
            "mean_accuracy_by_test_cap_pct": {
                str(cap): math.fsum(row["accuracy_by_test_cap_pct"][str(cap)] for row in selected) / len(selected)
                for cap in EVAL_CAPS
            },
            "median_accuracy_by_test_cap_pct": {
                str(cap): float(np.median([row["accuracy_by_test_cap_pct"][str(cap)] for row in selected]))
                for cap in EVAL_CAPS
            },
            "n_above_rkl_u160_by_test_cap": {
                str(cap): sum(
                    row["accuracy_by_test_cap_pct"][str(cap)]
                    > records["baseline-u160"]["accuracy_by_test_cap_pct"][str(cap)]
                    for row in selected
                )
                for cap in EVAL_CAPS
            },
        }

    direct_current = [name for name, row in records.items() if row["family"] in {"RKL", "FKL", "EOPD"}]
    limited_or_weighted = [name for name, row in records.items() if row["family"] in {"S0", "EMA", "R512", "FixedCap"}]
    return {
        "definitions": [
            f"TOP-D is excluded by default. The cohort excludes the untrained student and"
            f" contains {len(records)} trained runs, including the RKL-u160 reference.",
            "Each run contributes equally to group means and medians. These are descriptive"
            " summaries, not confidence intervals.",
            "For every run, 24K accuracy minus 16K accuracy equals clean-correct response mass in (16K,24K].",
            "Response cap-hit is the fraction ending with finish_reason=length at the saved 24K generation limit.",
            "Pearson correlations compare run-level means and are descriptive because runs"
            " cluster by method and training recipe.",
            "RKL/FKL/EOPD versus S0/EMA/R512/FixedCap are descriptive method cohorts, not"
            " randomized or update-matched treatment arms. R512 and FixedCap are"
            " reweighting/truncation methods, not off-policy rollout sources.",
        ],
        "runs": records,
        "training_cap_groups": train_summary,
        "family_groups": family_summary,
        "analysis_cohorts": {
            "current_RKL_FKL_EOPD": cohort_stats(direct_current),
            "S0_EMA_R512_FixedCap": cohort_stats(limited_or_weighted),
        },
        "run_level_correlations": {
            "n_trained_runs": len(records),
            "pearson_mean_tokens_k_vs_16k_to_24k_gain": float(np.corrcoef(x, y)[0, 1]),
            "pearson_cap_hit_pct_vs_16k_to_24k_gain": float(np.corrcoef(cap_hit, y)[0, 1]),
            "n_16k_training_cap_runs": len(sixteen_k),
            "pearson_mean_tokens_k_vs_16k_to_24k_gain_within_16k_training_cap": float(
                np.corrcoef(
                    [row["mean_tokens_k"] for row in sixteen_k],
                    [row["late_clean_correct_pp"] for row in sixteen_k],
                )[0, 1]
            ),
        },
    }


def write_run_csv(analysis, output):
    """Write every non-TOP-D run at every measured 24K-matrix test cap."""
    fieldnames = [
        "run",
        "family",
        "training_cap",
        "mean_tokens_k",
        "cap_hit_24k_pct",
        "accuracy_16k_pct",
        "accuracy_24k_pct",
        "gain_16k_to_24k_pp",
        *[f"accuracy_{cap // 1024}k_pct" for cap in EVAL_CAPS],
        *[f"correct_mass_{key.replace('-', '_')}_pp" for key in BIN_ORDER],
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, record in analysis["runs"].items():
            row = {
                "run": name,
                "family": record["family"],
                "training_cap": record["training_cap"] or "untrained",
                "mean_tokens_k": record["mean_tokens_k"],
                "cap_hit_24k_pct": record["cap_hit_24k_pct"],
                "accuracy_16k_pct": record["accuracy_16k"],
                "accuracy_24k_pct": record["accuracy_24k"],
                "gain_16k_to_24k_pp": record["late_clean_correct_pp"],
            }
            row.update(
                {
                    f"accuracy_{int(cap) // 1024}k_pct": value
                    for cap, value in record["accuracy_by_test_cap_pct"].items()
                }
            )
            row.update(
                {
                    f"correct_mass_{key.replace('-', '_')}_pp": value
                    for key, value in record["correct_mass_bins_pp"].items()
                }
            )
            writer.writerow(row)


def plot_tradeoff(analysis, output):
    import fvstyle as fv

    fv.apply_rc(font="sans", fontsize=8)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.80, top=0.78, bottom=0.20, wspace=0.34)
    cap_colors = {
        "4K": fv.HUES["vcoral"],
        "7K": fv.HUES["vteal"],
        "16K": fv.HUES["vblue"],
    }
    records = analysis["runs"]
    rng = np.random.default_rng(20261213)

    ax = axes[0]
    for xpos, cap in enumerate(TRAIN_CAP_ORDER):
        rows = [row for row in records.values() if row["training_cap"] == cap]
        values = np.array([row["late_clean_correct_pp"] for row in rows])
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(
            xpos + jitter,
            values,
            s=27,
            color=cap_colors[cap],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        median = float(np.median(values))
        ax.plot(
            [xpos - 0.22, xpos + 0.22],
            [median, median],
            color=fv.NEUTRALS["vink"],
            lw=2.0,
            label="Group median" if xpos == 0 else "_nolegend_",
            zorder=4,
        )
    ax.set_xticks(
        range(len(TRAIN_CAP_ORDER)),
        [cap for cap in TRAIN_CAP_ORDER],
    )
    ax.set_xlabel("Training response cap")
    ax.set_ylabel("Accuracy gained from 16K to 24K (pp)")
    ax.set_title("A   Long-answer gain by training cap", loc="left", weight="bold")
    ax.set_ylim(-0.35, 5.05)
    ax.grid(axis="y", color="#E3E7EA", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper right", borderaxespad=0.5)

    ax = axes[1]
    for cap in TRAIN_CAP_ORDER:
        rows = [row for row in records.values() if row["training_cap"] == cap]
        ax.scatter(
            [row["mean_tokens_k"] for row in rows],
            [row["late_clean_correct_pp"] for row in rows],
            s=34,
            color=cap_colors[cap],
            edgecolor="white",
            linewidth=0.6,
            alpha=0.9,
            label=f"{cap} cap",
            zorder=3,
        )
    x = np.array([row["mean_tokens_k"] for row in records.values()])
    y = np.array([row["late_clean_correct_pp"] for row in records.values()])
    slope, intercept = np.polyfit(x, y, 1)
    grid_x = np.linspace(x.min(), x.max(), 100)
    fit_y = slope * grid_x + intercept
    valid_fit = (fit_y >= -0.35) & (fit_y <= 5.05)
    ax.plot(
        grid_x[valid_fit],
        fit_y[valid_fit],
        color=fv.HUES["vgray"],
        ls="--",
        lw=1.1,
        label="Linear trend",
        zorder=2,
    )
    corr = analysis["run_level_correlations"]["pearson_mean_tokens_k_vs_16k_to_24k_gain"]
    r16 = analysis["run_level_correlations"]["pearson_mean_tokens_k_vs_16k_to_24k_gain_within_16k_training_cap"]
    ax.text(
        0.04,
        0.96,
        f"Pearson r = {corr:.2f} across all runs\n r = {r16:.2f} within 16K-trained runs",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
    )
    ax.set_xlabel("Mean generated response length (K tokens)")
    ax.set_ylabel("")
    ax.set_title("B   Longer-output runs expose more clean-correct tail", loc="left", weight="bold")
    ax.grid(color="#E3E7EA", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.text(
        0.44,
        0.035,
        "Each point is a trained run. Group medians are 4K 3.90 pp (n=3), 7K 2.46 pp (n=7), and 16K 0.00 pp (n=35).\n"
        "Gains replay the same saved completions. Run groups differ in method, checkpoint, and training recipe.",
        ha="center",
        fontsize=7.5,
        color=fv.HUES["vgray"],
    )
    issues = fv.audit(fig, ignore=["print-fit"])
    if issues:
        print("Figure audit (cap tradeoff groups):", issues)
    fig.savefig(output, dpi=350)
    plt.close(fig)


def plot_family_decomposition(analysis, output):
    import fvstyle as fv

    fv.apply_rc(font="sans", fontsize=8)
    family_data = analysis["family_groups"]
    families = [name for name in FAMILY_ORDER if name in family_data]
    y = np.arange(len(families))
    fig = plt.figure(figsize=(10.8, 6.2))
    grid = fig.add_gridspec(1, 2, width_ratios=(3.4, 1.2), left=0.18, right=0.98, top=0.72, bottom=0.15, wspace=0.16)
    ax_score = fig.add_subplot(grid[0, 0])
    ax_cap = fig.add_subplot(grid[0, 1], sharey=ax_score)
    bin_colors = (fv.HUES["vblue"], fv.HUES["vteal"], fv.HUES["vgreen"], fv.HUES["vgold"])
    left = np.zeros(len(families))
    for key, label, color in zip(BIN_ORDER, BIN_LABELS, bin_colors, strict=True):
        values = np.array([family_data[name]["mean_correct_mass_bins_pp"][key] for name in families])
        ax_score.barh(y, values, left=left, color=color, edgecolor="white", linewidth=0.6, height=0.72, label=label)
        for ypos, start, value in zip(y, left, values, strict=True):
            if value >= 5.0:
                ax_score.text(
                    start + value / 2,
                    ypos,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    weight="bold",
                    color=fv.NEUTRALS["vink"],
                )
        left += values
    ax_score.set_yticks(y, [f"{name}  (n={family_data[name]['n_runs']})" for name in families])
    ax_score.invert_yaxis()
    ax_score.set_xlim(0, 55)
    totals = left.copy()
    for ypos, total in zip(y, totals, strict=True):
        ax_score.text(
            total + 0.35, ypos, f"{total:.1f}", va="center", ha="left", fontsize=6.5, color=fv.NEUTRALS["vink"]
        )
    ax_score.set_xlabel("Mean clean-correct contribution to 24K score (pp)")
    ax_score.set_ylabel("Algorithm family")
    ax_score.set_title("A   Where each family’s correct answers occur", loc="left", weight="bold")
    handles, labels = ax_score.get_legend_handles_labels()
    ax_score.grid(axis="x", color="#E3E7EA", lw=0.6)
    ax_score.set_axisbelow(True)

    cap_values = [family_data[name]["median_cap_hit_24k_pct"] for name in families]
    ax_cap.barh(y, cap_values, color=fv.NEUTRALS["baseline"], height=0.58, alpha=0.9)
    for ypos, value in zip(y, cap_values, strict=True):
        ax_cap.text(value + 0.5, ypos, f"{value:.1f}%", va="center", ha="left", fontsize=6.5)
    ax_cap.set_xlim(0, 42)
    ax_cap.set_xlabel("Median 24K cap-hit (%)")
    ax_cap.set_title("B   24K cap hits", loc="left", weight="bold")
    ax_cap.tick_params(axis="y", left=False, labelleft=False)
    ax_cap.grid(axis="x", color="#E3E7EA", lw=0.6)
    ax_cap.set_axisbelow(True)
    fig.suptitle(
        "Method families differ in where correct answers occur and how often generation hits 24K",
        x=0.18,
        ha="left",
        fontsize=10,
        weight="bold",
    )
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.89),
        fontsize=7,
        title="Correct-answer response length",
        columnspacing=1.5,
    )
    fig.text(
        0.57,
        0.045,
        "Each run has equal weight. Stacks sum to mean strict 24K accuracy; numbers at bar"
        " ends give that total. Cap-hit bars show the family median.",
        ha="center",
        fontsize=7.5,
        color=fv.HUES["vgray"],
    )
    issues = fv.audit(fig, ignore=["print-fit"], scoped_ignore=[("text-overlaps-data", 0)])
    if issues:
        print("Figure audit (family score decomposition):", issues)
    fig.savefig(output, dpi=350)
    plt.close(fig)


def plot_32k_replay(summary, output):
    """Show the independent AIME cap replay separately from the 24K Math5 cohort."""
    import fvstyle as fv

    fv.apply_rc(font="sans", fontsize=8)
    runs = summary["long_horizon_32k"]
    order = (
        "RKL rst-m (arm-1b) u160 (32K eval)",
        "R512 globalnorm u160 (32K eval)",
    )
    labels = {order[0]: "RKL", order[1]: "R512-global"}
    colors = {order[0]: fv.HUES["vblue"], order[1]: fv.HUES["vcoral"]}
    caps = sorted({int(cap) for name in order for ds in runs[name]["datasets"].values() for cap in ds["accuracy"]})
    cap_k = np.array(caps, dtype=float) / 1024

    def macro_accuracy(run, cap):
        return 100 * math.fsum(ds["accuracy"][str(cap)] for ds in run["datasets"].values()) / len(run["datasets"])

    # Keep the arithmetic and dataset weighting explicit. Each of the three
    # AIME sets contributes equally, with 480 responses per set.
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.20, wspace=0.32)
    ax = axes[0]
    curves = {}
    for name in order:
        values = np.array([macro_accuracy(runs[name], cap) for cap in caps])
        curves[name] = values
        ax.plot(cap_k, values, marker="o", ms=3.5, lw=1.7, color=colors[name], label=labels[name])
        for cap, value in zip(cap_k, values, strict=True):
            if cap in {24, 32}:
                dx = -15 if name == order[0] else 15
                dy = -12 if name == order[0] else 10
                ax.annotate(
                    f"{value:.1f}%",
                    (cap, value),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=colors[name],
                )
    ax.axvline(16, color=fv.HUES["vgray"], lw=0.8, ls="--")
    ax.set_ylabel("AIME24/25/26 macro accuracy (%)")
    ax.set_xlabel("Evaluation response cap (K tokens)")
    ax.set_xlim(0, 35)
    ax.set_title("A   Strict score by evaluation cap", loc="left", weight="bold")
    ax.grid(axis="y", color="#E3E7EA", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower right")

    ax = axes[1]
    delta = curves[order[1]] - curves[order[0]]
    ax.plot(cap_k, delta, marker="o", ms=3.5, lw=1.7, color=fv.HUES["vgreen"])
    ax.text(
        0.04,
        0.95,
        f"Δ @16K  {delta[np.flatnonzero(cap_k == 16)[0]]:+.2f} pp"
        f"\nΔ @32K  {delta[np.flatnonzero(cap_k == 32)[0]]:+.2f} pp",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color=fv.HUES["vgreen"],
    )
    ax.axhline(0, color=fv.NEUTRALS["vink"], lw=0.8)
    ax.axvline(16, color=fv.HUES["vgray"], lw=0.8, ls="--")
    ax.set_ylabel("R512-global minus RKL (pp)")
    ax.set_xlabel("Evaluation response cap (K tokens)")
    ax.set_title("B   Relative advantage changes with cap", loc="left", weight="bold")
    ax.grid(axis="y", color="#E3E7EA", lw=0.6)
    ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.035,
        "Independent 32K AIME replay. Same saved completions are rescored at each cap;"
        " results are not directly pooled with the 24K Math5 cohort.",
        ha="center",
        fontsize=7.2,
        color=fv.HUES["vgray"],
    )
    issues = fv.audit(fig, ignore=["print-fit"], scoped_ignore=[("text-overlaps-data", 0)])
    if issues:
        print("Figure audit (32K AIME replay):", issues)
    fig.savefig(output, dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=analysis_dir("cap_controlled_score_analysis") / "summary.json")
    parser.add_argument("--output-dir", type=Path, default=MIRROROPD_ROOT / "docs/paper/figures/exp/cap-study")
    args = parser.parse_args()
    main_summary = json.loads(args.summary.read_text())
    analysis = summarize(main_summary["models"], include_topd=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_summary = analysis_dir("cap_controlled_score_analysis") / "group_summary.json"
    out_summary.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    write_run_csv(analysis, out_summary.with_name("cap_scores_by_run.csv"))
    plot_tradeoff(analysis, args.output_dir / "evaluation_family_tradeoffs.png")
    plot_family_decomposition(analysis, args.output_dir / "evaluation_family_correct_length_mass.png")
    plot_32k_replay(main_summary, args.output_dir / "evaluation_aime_32k_replay.png")
    print(f"Analyzed {len(analysis['runs'])} trained runs; wrote {out_summary}")


if __name__ == "__main__":
    main()
