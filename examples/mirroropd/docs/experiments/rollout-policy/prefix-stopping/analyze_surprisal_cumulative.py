# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare cumulative signed excess, absolute excess and positive excess offline."""

import json
from pathlib import Path

import analyze_surprisal as base
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures/teacher-surprisal"
DATA = ROOT / "data/teacher-surprisal"
SELECTED = (1, 9, 18)
FIELDS = ("C", "D", "P")
LABELS = {"C": "C = sum e", "D": "D = sum abs(e)", "P": "P = sum max(e, 0)"}


def accumulators(row):
    e = row["v"]["e"]
    values = {"C": np.cumsum(e), "D": np.cumsum(np.abs(e)), "P": np.cumsum(np.maximum(e, 0))}
    np.testing.assert_allclose(values["D"], 2 * values["P"] - values["C"], atol=1e-9)
    assert np.all(values["D"] + 1e-9 >= values["P"])
    assert np.all(values["P"] + 1e-9 >= values["C"])
    return values


def main():
    arm = Path(base.DEFAULT_RUN) / "seed42"
    sources = []
    batches = {o: base.load_outer(arm, o, sources)[0] for o in range(1, 19)}
    paths, summaries, stopping = [], [], []
    curves = {}
    # Shared budgets are sensitivity comparisons, not calibrated decision thresholds.
    budgets = (100.0, 256.0, 512.0, 1024.0)
    for outer, rows in batches.items():
        curves[outer] = {}
        for row in rows:
            values = accumulators(row)
            curves[outer][row["id"]] = values
            item = {"outer": outer, "id": row["id"], "T": row["T"]}
            for f in FIELDS:
                item[f + "_final"] = float(values[f][-1])
                item[f + "_256"] = float(values[f][255])
                item[f + "_1024"] = float(values[f][1023]) if row["T"] >= 1024 else None
                for budget in budgets:
                    stop, hit = base.crossing(values[f], budget)
                    stopping.append(
                        {
                            "outer": outer,
                            "id": row["id"],
                            "T": row["T"],
                            "metric": f,
                            "budget": budget,
                            "endpoint": stop,
                            "crossed": hit,
                        }
                    )
            item["negative_abs_final"] = (item["D_final"] - item["C_final"]) / 2
            item["D_over_C_final"] = item["D_final"] / item["C_final"] if item["C_final"] > 0 else None
            paths.append(item)
        cohort = [row for row in rows if row["T"] >= 2048]
        summary = {"outer": outer, "update_before": (outer - 1) * 16, "matched_2048_paths": len(cohort)}
        for f in FIELDS:
            summary[f + "_final_mean"] = float(np.mean([curves[outer][r["id"]][f][-1] for r in rows]))
            summary[f + "_256_mean"] = float(np.mean([curves[outer][r["id"]][f][255] for r in rows]))
            summary[f + "_1024_matched2048_mean"] = float(np.mean([curves[outer][r["id"]][f][1023] for r in cohort]))
            summary[f + "_2048_matched2048_mean"] = float(np.mean([curves[outer][r["id"]][f][2047] for r in cohort]))
        summaries.append(summary)

    # Same cohort and actual token axis, so the denominator does not change with position.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained", sharex=True, sharey="row")
    for col, outer in enumerate(SELECTED):
        cohort = [r for r in batches[outer] if r["T"] >= 2048]
        for f, color in zip(FIELDS, base.COLORS, strict=False):
            matrix = np.array([curves[outer][r["id"]][f][:2048] for r in cohort])
            low, med, high = np.quantile(matrix, [0.25, 0.5, 0.75], axis=0)
            x = np.arange(1, 2049)
            axes[0, col].plot(x, med, color=color, label=LABELS[f])
            axes[0, col].fill_between(x, low, high, color=color, alpha=0.10)
            axes[1, col].plot(x, matrix.mean(axis=0), color=color, label=LABELS[f])
        axes[0, col].set(
            title=f"Outer {outer} | same {len(cohort)} paths, T >= 2048", ylabel="Median cumulative nats; band = IQR"
        )
        axes[1, col].set(xlabel="Response token", ylabel="Mean cumulative nats")
        for ax in axes[:, col]:
            ax.grid(axis="y")
            ax.legend(fontsize=8)
    fig.suptitle(
        "Cumulative signed / absolute / positive excess | fixed path cohorts\n"
        "C permits cancellation; D counts both tails; P accumulates only teacher-surprising choices"
    )
    base.finish(fig, FIGURES / "cumulative-matched-paths.png")

    # Explicit length extrema, plus the already reviewed single-token anomaly.
    examples = []
    for outer in SELECTED:
        ordered = sorted(batches[outer], key=lambda r: r["T"])
        examples.extend([(outer, "shortest", ordered[0]), (outer, "longest", ordered[-1])])
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")
    for ax, (outer, label, row) in zip(axes.flat, examples, strict=True):
        for f, color in zip(FIELDS, base.COLORS, strict=False):
            ax.plot(np.arange(1, row["T"] + 1), curves[outer][row["id"]][f], color=color, label=LABELS[f], lw=1.4)
        ax.set(
            title=f"Outer {outer} {label} | {row['id'][:8]} | T={row['T']:,}",
            xlabel="Response token",
            ylabel="Cumulative nats",
        )
        ax.grid(axis="y")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Same six shortest / longest examples | full paths, linear scales\n"
        "A repeated low-score suffix makes cumulative curves plateau; it does not erase earlier anomalies"
    )
    base.finish(fig, FIGURES / "cumulative-short-long.png")

    # Same shared budget in nats, deliberately avoiding per-metric median calibration.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained", sharey=True)
    distribution = []
    for ax, outer in zip(axes, SELECTED, strict=True):
        for f, color in zip(FIELDS, base.COLORS, strict=False):
            relevant = [r for r in stopping if r["outer"] == outer and r["metric"] == f and r["budget"] == 256]
            values = np.sort([r["endpoint"] for r in relevant])
            ax.step(np.r_[1, values], np.r_[0, np.arange(1, 65) / 64], where="post", color=color, label=LABELS[f])
            distribution.append(
                {
                    "outer": outer,
                    "metric": f,
                    "illustrative_budget": 256,
                    "quartiles": np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                    "crossed": sum(r["crossed"] for r in relevant),
                }
            )
        ax.set(xscale="log", xlim=(128, 4096), xlabel="Endpoint token (log scale)", title=f"Outer {outer} | 64 paths")
        ax.set_xticks([128, 256, 512, 1024, 2048, 4096], ["128", "256", "512", "1k", "2k", "4k"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Fraction with endpoint at or before token")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(
        "Same 256-nat budget for all three accumulators | sensitivity illustration only\n"
        "Endpoint = first strict crossing (inclusive) or original response end; 256 is not a recommended threshold"
    )
    base.finish(fig, FIGURES / "cumulative-shared-budget-cdf.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    x = [s["update_before"] for s in summaries]
    panels = (("_final_mean", "Complete paths: mean endpoint"), ("_256_mean", "First 256: all 64 paths"))
    for ax, (suffix, title) in zip(axes[0], panels, strict=True):
        for f, color in zip(FIELDS, base.COLORS, strict=False):
            ax.plot(x, [s[f + suffix] for s in summaries], label=LABELS[f], color=color, marker=".")
        ax.set(title=title, xlabel="Applied updates before rollout", ylabel="Cumulative nats")
        ax.grid(axis="y")
        ax.legend(fontsize=8)
    for ax, outer in zip(axes[1], (1, 18), strict=True):
        for f, color in zip(FIELDS, base.COLORS, strict=False):
            means = [
                np.mean(
                    [
                        s["endpoint"]
                        for s in stopping
                        if s["outer"] == outer and s["metric"] == f and s["budget"] == budget
                    ]
                )
                for budget in budgets
            ]
            ax.plot(budgets, means, label=LABELS[f], color=color, marker="o")
        ax.set(
            title=f"Outer {outer}: shared-budget sensitivity",
            xlabel="Budget (nats), not calibrated",
            ylabel="Mean endpoint token",
        )
        ax.grid(axis="y")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Training / length effects and common-budget sensitivity\n"
        "No new stopping parameter has been selected or deployed"
    )
    base.finish(fig, FIGURES / "cumulative-training-budgets.png")

    # Pathwise D >= P >= C implies ordered first crossings for every positive shared budget.
    for outer, rows in batches.items():
        for row in rows:
            for budget in budgets:
                times = [base.crossing(curves[outer][row["id"]][f], budget)[0] for f in FIELDS]
                assert times[1] <= times[2] <= times[0]
    base.write_csv(DATA / "cumulative-paths.csv", paths)
    base.write_csv(DATA / "cumulative-outer-summary.csv", summaries)
    base.write_csv(DATA / "cumulative-stopping.csv", stopping)
    output = {
        "arm": "seed42",
        "outers": list(batches),
        "selected": SELECTED,
        "definitions": {"C": "sum e", "D": "sum abs(e)", "P": "sum max(e,0)"},
        "illustrative_budgets": budgets,
        "shared256_distributions": distribution,
        "script_sha256": base.digest(Path(__file__)),
        "formula_script_sha256": base.digest(Path(base.__file__)),
        "sources": sources,
    }
    (DATA / "cumulative-analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {"summaries": [s for s in summaries if s["outer"] in SELECTED], "distributions": distribution}, indent=2
        )
    )


if __name__ == "__main__":
    main()
