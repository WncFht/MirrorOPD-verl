# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed decoder-capture probes without assuming HF equivalence."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    captures, scores = [], []
    for path in sorted(root.glob("*/results/summary.json")):
        result = json.loads(path.read_text())
        if not result.get("complete"):
            continue
        name = path.parents[1].name
        if "cases" in result:
            on = [r for r in result["cases"] if r["capture"]]
            off = [r for r in result["cases"] if not r["capture"]]

            def maximum(field, rows=on):
                values = [r[field] for r in rows if r[field] is not None]
                return max(values) if values else None

            captures.append(
                dict(
                    name=name,
                    source=str(path),
                    tokens_per_repeat=on[0]["generated_tokens"],
                    generation_on_seconds=[r["generation_seconds"] for r in on],
                    generation_off_seconds=[r["generation_seconds"] for r in off],
                    generation_overhead_percent=100
                    * (
                        np.median([r["generation_seconds"] for r in on])
                        / np.median([r["generation_seconds"] for r in off])
                        - 1
                    ),
                    drain_validation_seconds=[r["drain_validation_seconds"] for r in on],
                    raw_head_max_absolute_error=maximum("reconstructed_logits_max_abs_error"),
                    fp32_projection_max_absolute_error=maximum("fp32_projection_max_abs_error"),
                    action_alignment=all(r["action_alignment"] for r in on) and result["session"]["action_alignment"],
                    identical_output_owners=[r["identical_output_owners_with_capture_toggle"] for r in on],
                    session=result["session"],
                )
            )
        else:
            rows = result["records"]
            cuts = {
                budget: sum(r["cuts"][budget]["captured"] != r["cuts"][budget]["replayed"] for r in rows)
                for budget in ("32", "128", "512", "2048")
            }
            scores.append(
                dict(
                    name=name,
                    source=str(path),
                    trajectories=len(rows),
                    token_count=sum(r["tokens"] for r in rows),
                    hidden_max_absolute_error=max(r["hidden_max_absolute_error"] for r in rows),
                    cumulative_R_max_absolute_error=max(r["cumulative_R_max_absolute_error"] for r in rows),
                    field_max_absolute_error={
                        key: max(r["field_max_absolute_error"][key] for r in rows)
                        for key in rows[0]["field_max_absolute_error"]
                    },
                    changed_cuts=cuts,
                    # Medians across owners are not independent repeated trials.
                    median_teacher_seconds=float(np.median([r["teacher_seconds"] for r in rows])),
                    median_student_replay_seconds=float(np.median([r["replayed_student_seconds"] for r in rows])),
                    median_captured_h2d_seconds=float(np.median([r["captured_h2d_seconds"] for r in rows])),
                    behavior_verified=result["behavior_verified"],
                )
            )
    result = dict(captures=captures, scores=scores)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ax = axes[0]
    ax.barh([r["name"] for r in captures], [r["generation_overhead_percent"] for r in captures], color="#238A8D")
    ax.axvline(0, color="#52677D", linewidth=0.8)
    ax.set(xlabel="Capture generation overhead (%)", title="Two repeats, reverse order; excludes drain")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)
    ax = axes[1]
    labels = [r["name"].removeprefix("score-").upper() for r in scores]
    ax.bar(
        np.arange(len(scores)) - 0.18,
        [r["median_student_replay_seconds"] * 1000 for r in scores],
        width=0.36,
        label="HF student replay",
        color="#52677D",
    )
    ax.bar(
        np.arange(len(scores)) + 0.18,
        [r["median_captured_h2d_seconds"] * 1000 for r in scores],
        width=0.36,
        label="Captured hidden H2D",
        color="#238A8D",
    )
    ax.set(
        xticks=np.arange(len(scores)),
        xticklabels=labels,
        ylabel="Median over owners (ms)",
        title="Local stages only; numerical drift reported separately",
    )
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=False)
    fig.suptitle("Decoder-hidden reuse probes | not a production speedup claim")
    fig.savefig(output / "hidden-reuse.png", dpi=180)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
