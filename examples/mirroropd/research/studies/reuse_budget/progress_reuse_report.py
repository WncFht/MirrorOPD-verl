# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Freeze existing reuse figures and plot long-run RKL for the progress report."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
DOCS = ROOT / "examples/mirroropd/docs/progress"
TAG = "20261127-reuse-prefix"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS)
    args = parser.parse_args()
    figures, data = args.output / "figures" / TAG, args.output / "data" / TAG
    figures.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    manifest = {}

    def source(relative):
        raw = (ROOT / relative).read_bytes()
        manifest[relative] = hashlib.sha256(raw).hexdigest()
        return raw

    existing = {
        "historical-minimum.png": "runs/reuse-feasible-20261126/minimum-rkl-reuse.png",
        "historical-recovery.png": "runs/reuse-feasible-20261126/recovery-examples.png",
        "long-minimum.png": "runs/reuse-feasible-20261126/long-training/figures/long-qwen3-minimum-rkl-reuse.png",
        "prefix-heldout.png": "runs/prefix-kernels-20261127/empirical/heldout-trajectories.png",
        "prefix-kernels.png": "runs/prefix-kernels-20261127/weight-kernel-parameters.png",
    }
    for name, relative in existing.items():
        (figures / name).write_bytes(source(relative))
    for name, relative in {
        "historical-summary.json": "runs/reuse-feasible-20261126/summary.json",
        "minimum-summary.json": "runs/reuse-feasible-20261126/long-training/data/summary.json",
        "prefix-summary.csv": "runs/prefix-kernels-20261127/empirical/summary.csv",
    }.items():
        (data / name).write_bytes(source(relative))

    colors = {"power25": "#2477b3", "rational3": "#d26929", "unweighted": "#46956a"}
    trajectories, endpoints = {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for method in colors:
        arm = f"{method}_reuse16"
        relative = f"runs/{method}-reuse16-480u-20261127-glrm7/{arm}/metrics.jsonl"
        records = [json.loads(line) for line in source(relative).splitlines()]
        trajectories[method], endpoints[method] = {}, {}
        for bank, ax in zip(("public_initial", "public_teacher"), axes, strict=True):
            key = f"eval/rkl_256_64/{bank}/math/question_mean"
            points = {int(r["step"]): r["data"][key] for r in records if key in r["data"]}
            if set(points) != set(range(481)):
                raise ValueError(f"Incomplete long run: {method}/{bank}")
            trajectories[method][bank] = points
            endpoints[method][bank] = {"start": points[0], "end": points[480]}
            ax.plot(range(481), [points[i] for i in range(481)], color=colors[method], lw=1, label=method)
            ax.set(
                title=bank.replace("public_", "") + " fixed bank",
                xlabel="Applied optimizer updates",
                ylabel="Heldout Math RKL",
            )
            ax.grid(alpha=0.2)
            ax.legend()
    fig.savefig(figures / "long-rkl.png", dpi=180)
    fig.savefig(figures / "long-rkl.pdf")
    plt.close(fig)
    (data / "long-rkl.json").write_text(json.dumps(trajectories, indent=2) + "\n")
    (data / "long-endpoints.json").write_text(json.dumps(endpoints, indent=2) + "\n")

    relative = "runs/teacher-student-sources-reuse16-320u-20261127-bsud-quicksilver-glrm-7/outer-source-comparison.json"
    comparison = json.loads(source(relative))
    (data / "source-stopping.json").write_text(json.dumps(comparison, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for label, rows in comparison["rows"].items():
        for mode, ax in zip(("negative", "absolute", "sum_absolute"), axes, strict=True):
            for threshold, style in ((256, "-"), (512, "--")):
                points = sorted(
                    (r for r in rows if r["sides"] == mode and r["threshold"] == threshold and r["inner"] == 0),
                    key=lambda r: r["outer"],
                )
                ax.plot(
                    [r["outer"] for r in points],
                    [r["retained_mean"] for r in points],
                    style,
                    marker="o",
                    ms=3,
                    label=f"{label}, a={threshold}",
                )
    for ax, title in zip(axes, ("sum(delta) < -a", "|sum(delta)| > a", "sum(|delta|) > a"), strict=True):
        ax.set(title=title, xlabel="Outer (fresh rollout, inner0)", ylabel="Mean retained tokens")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.savefig(figures / "source-stopping.png", dpi=180)
    fig.savefig(figures / "source-stopping.pdf")
    plt.close(fig)
    # Keep the frozen input identity alongside copied figures.
    shutil.copyfile(__file__, data / "generator.py.snapshot")
    (data / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "endpoints": endpoints,
                "source_coverage": {k: sorted({r["outer"] for r in v}) for k, v in comparison["rows"].items()},
            }
        )
    )


if __name__ == "__main__":
    main()
