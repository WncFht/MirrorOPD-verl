# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute within-outer minimum positions from complete applied-update paths."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from examples.mirroropd.research.studies.rkl_optimizers.reuse_feasible import census, draw_path, load
from examples.mirroropd.research.studies.rkl_optimizers.reuse_long_curves import measured

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
OUTPUT = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank/within-outer/minimum-position"


def main():
    for name in ("figures", "data"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    evidence = ROOT / "examples/mirroropd/research-evidence/reuse-and-optimizers"
    campaign = ROOT / "runs/reuse-compare-20261124"
    cohorts = []
    for label, reuse, paths, key in [
        (
            "Historical reuse16 · Math128",
            16,
            [evidence / "fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"],
            "eval/rkl/public_initial/dataset/math/question_mean",
        ),
        (
            "Reuse8 + fork8 · Math256",
            8,
            [
                campaign / "shared/heldout-256-64-history.jsonl",
                campaign / "reuse8/metrics.jsonl",
                campaign / "fork8/metrics.jsonl",
            ],
            "eval/rkl_256_64/public_initial/math/question_mean",
        ),
    ]:
        values, applied, sources = load(paths, key)
        cohorts.append(
            dict(
                label=label,
                reuse=reuse,
                banks={"initial": census(values, applied, reuse)},
                sources={"initial": sources},
                group="historical",
                metric=key,
            )
        )
    for run, arm, label, group in [
        ("unweighted-reuse16-480u-20261127-glrm7", "unweighted_reuse16", "Unweighted", "qwen"),
        ("power25-reuse16-480u-20261127-glrm7", "power25_reuse16", "Power25", "qwen"),
        (
            "power25-normalized-reuse16-480u-20261127-bsud-quicksilver-glrm-7",
            "power25_normalized_reuse16",
            "Normalized Power25",
            "qwen",
        ),
        ("rational3-reuse16-480u-20261127-glrm7", "rational3_reuse16", "Rational3", "qwen"),
        ("r1-polaris-unweighted-reuse16-480u-20261127-glrm7", "reuse8", "R1 / Polaris", "r1"),
        ("r1-justrl-unweighted-reuse16-480u-20261128-bsud-quicksilver-glrm-7", "reuse8", "R1 / JustRL", "r1"),
    ]:
        spec = dict(metrics=str(ROOT / "runs" / run / arm / "metrics.jsonl"), reuse=16)
        banks, sources = {}, {}
        for bank in ("initial", "teacher"):
            banks[bank], sources[bank] = measured(spec, bank)
            if len(banks[bank]) != 30:
                raise ValueError(f"Expected 30 complete outers: {label}/{bank}")
        cohorts.append(
            dict(
                label=label,
                reuse=16,
                banks=banks,
                sources=sources,
                group=group,
                metric="eval/rkl_256_64/public_{bank}/all/question_mean",
            )
        )
    summary = {}
    for index, cohort in enumerate(cohorts):
        item = dict(reuse=cohort["reuse"], metric=cohort["metric"], sources=cohort["sources"], banks={})
        for bank, rows in cohort["banks"].items():
            if not rows:
                raise ValueError(f"No complete paths: {cohort['label']}/{bank}")
            stem = f"{index:02d}-{bank}"
            (OUTPUT / "data" / f"{stem}-paths.json").write_text(json.dumps(rows, indent=2) + "\n")
            fields = [k for k in rows[0] if k != "path"]
            with (OUTPUT / "data" / f"{stem}-outers.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({k: r[k] for k in fields} for r in rows)
            item["banks"][bank] = dict(
                complete_outers=len(rows),
                final_update=rows[-1]["end"],
                mean=float(np.mean([r["best_inner"] for r in rows])),
                first10_mean=float(np.mean([r["best_inner"] for r in rows[:10]])),
                last10_mean=float(np.mean([r["best_inner"] for r in rows[-10:]])),
                at_zero=sum(r["best_inner"] == 0 for r in rows),
                at_cap=sum(r["best_inner"] == cohort["reuse"] for r in rows),
                data=f"{stem}-outers.csv",
            )
        summary[cohort["label"]] = item
    (OUTPUT / "data/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for group in ("historical", "qwen", "r1"):
        selected = [c for c in cohorts if c["group"] == group]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
        for col, ax in enumerate(axes):
            bank = "initial" if col == 0 or group == "historical" else "teacher"
            plotted = [selected[col]] if group == "historical" else selected
            for i, cohort in enumerate(plotted):
                draw_path(
                    ax,
                    cohort["banks"][bank],
                    cohort["reuse"],
                    field="best_inner",
                    xkey="outer",
                    color=f"C{i if group != 'historical' else col}",
                    label=cohort["label"],
                )
            if group == "qwen":
                # Keep all observed positions without connecting four noisy paths.
                for line in ax.lines[::2]:
                    line.set_linestyle("None")
            ax.set(
                title=plotted[0]["label"] if group == "historical" else f"{bank.title()} bank",
                xlabel="Outer (1-based)",
                ylim=(-0.6, 17.2),
                yticks=[0, 4, 8, 12, 16],
            )
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8, loc="lower left")
        axes[0].set_ylabel("Inner updates to minimum RKL")
        fig.text(
            0.5,
            0.02,
            "Dots: complete outers · thick: trailing-10 mean · triangles: observed reuse cap",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(OUTPUT / "figures" / f"{group}-minimum-position.{ext}", dpi=180)
        plt.close(fig)
    print(json.dumps({k: v["banks"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
