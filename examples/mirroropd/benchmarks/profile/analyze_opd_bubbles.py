# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize phase envelopes and NVML samples; these are not kernel duty cycles."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (root / "gpu.jsonl").read_text().splitlines()]
    events = [json.loads(line) for line in (root / "phases.jsonl").read_text().splitlines()]
    pending, intervals = {}, []
    for event in events:
        key = event["phase"]
        if event["event"] == "start":
            if key in pending:
                raise ValueError(f"Overlapping same-name timer: {key}")
            pending[key] = event["time"]
        else:
            intervals.append((key, pending.pop(key), event["time"]))
    if pending:
        raise ValueError(f"Incomplete phase timers: {pending}")
    exit_record = json.loads((root / "exit.json").read_text())
    if exit_record["returncode"] != 0:
        raise ValueError("Require a completed trainer")
    steps = sorted((a, b) for name, a, b in intervals if name == "step")
    if len(steps) != 2:
        raise ValueError("Require two complete outers")
    # Sync TQ submission blocks inside prepare_step, before the narrower gen timer.
    # Include submission, generation, sample retrieval, release and balancing.
    for start, end in steps:
        teacher_start = min(a for name, a, b in intervals if name == "teacher_transfer" and start <= a < end)
        intervals.append(("rollout_pipeline", start, teacher_start))
    times = np.array([row["time"] for row in rows])
    util = np.array([[card["utilization"] for card in row["cards"]] for row in rows])
    memory = np.array([[card["memory_mib"] / 1024 for card in row["cards"]] for row in rows])
    if util.shape[1] != 8:
        raise ValueError("Require eight physical GPUs")
    ends = np.r_[times[1:], times[-1] + np.median(np.diff(times))]
    summary = dict(
        source=str(root),
        config_sha256=hashlib.sha256((root / "config.yaml").read_bytes()).hexdigest(),
        measurement="NVML reported GPU activity, sampled every ~0.2s; not kernel duty or SM occupancy",
        low_activity_threshold_percent=10,
        sample_gap_max_seconds=float(np.diff(times).max()),
        startup_to_first_outer_seconds=steps[0][0] - times[0],
        outers=[],
    )
    phases = ["rollout_pipeline", "teacher_transfer", "teacher_forward", "update_actor"]
    for number, (start, end) in enumerate(steps, 1):
        gen_start, gen_end = next((a, b) for name, a, b in intervals if name == "gen" and start <= a < end)
        result = dict(
            outer=number,
            seconds=end - start,
            submission_before_gen_seconds=gen_start - start,
            sample_timer_seconds=gen_end - gen_start,
            phases={},
        )
        for phase in ["step", "gen", *phases]:
            spans = [(a, b) for name, a, b in intervals if name == phase and start <= a < end]
            weights = sum(
                (np.maximum(0, np.minimum(ends, b) - np.maximum(times, a)) for a, b in spans),
                start=np.zeros(len(times)),
            )
            duration = weights.sum()
            if duration <= 0:
                continue
            result["phases"][phase] = dict(
                seconds=sum(b - a for a, b in spans),
                mean_gpu_util_percent=np.average(util, axis=0, weights=weights).round(2).tolist(),
                low_activity_card_seconds=float((weights[:, None] * (util <= 10)).sum()),
                all_cards_low_activity_seconds=float(weights[(util <= 10).all(axis=1)].sum()),
                at_most_one_active_card_seconds=float(weights[(util > 10).sum(axis=1) <= 1].sum()),
                peak_memory_gib=memory[weights > 0].max(axis=0).round(3).tolist(),
            )
        summary["outers"].append(result)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [1, 3, 2, 1.2]})
    origin, finish = steps[0][0], steps[-1][1]
    selected = (times >= origin) & (times <= finish)
    x = times[selected] - origin
    palette = dict(
        rollout_pipeline="#2687c2", teacher_transfer="#d9a024", teacher_forward="#3aa77a", update_actor="#9c6ac1"
    )
    for phase, color in palette.items():
        spans = [(a - origin, b - a) for name, a, b in intervals if name == phase]
        axes[0].broken_barh(spans, (phases.index(phase) - 0.35, 0.7), facecolors=color)
    cold_submit = summary["outers"][0]["submission_before_gen_seconds"]
    axes[0].broken_barh([(0, cold_submit)], (-0.35, 0.7), facecolors="#bfc4c8", hatch="//")
    axes[0].set_yticks(range(4), ["Rollout", "Teacher transfer", "Teacher forward", "Actor update"])
    axes[0].set_ylim(-0.6, 3.6)
    fig.suptitle("Shared 8-GPU OPD: phases and per-card activity", x=0.11, ha="left", weight="bold")
    for ax, values, cmap, maximum, label in [
        (axes[1], util, "YlGnBu", 100, "GPU activity (%)"),
        (axes[2], memory, "magma", 80, "Memory (GiB)"),
    ]:
        plot = ax.pcolormesh(x, np.arange(8), values[selected].T, shading="nearest", cmap=cmap, vmin=0, vmax=maximum)
        ax.set_yticks(range(8), [f"GPU {i}" for i in range(8)])
        fig.colorbar(plot, cax=ax.inset_axes([1.015, 0, 0.015, 1]), label=label)
    axes[3].fill_between(x, (util[selected] > 10).sum(axis=1), step="post", color="#2687c2", alpha=0.6)
    axes[3].set_ylabel("Cards >10%")
    axes[3].set_yticks([0, 2, 4, 6, 8])
    axes[3].set_ylim(0, 8.5)
    axes[3].set_xlabel("Seconds since first outer began (pre-outer initialization excluded)")
    for ax in axes:
        ax.set_xlim(0, finish - origin)
        for number, (start, end) in enumerate(steps, 1):
            ax.axvline(start - origin, color="0.4", linestyle="--", linewidth=0.8)
            if ax is axes[0]:
                label = f"Outer {number}" + (" (cold submission hatched)" if number == 1 else " (warm)")
                ax.text((start + end) / 2 - origin, 3.8, label, ha="center")
    fig.text(
        0.01,
        0.01,
        "NVML sampling is a coarse activity proxy; low activity does not establish exact kernel idle time.",
        color="0.35",
    )
    fig.tight_layout(rect=(0, 0.025, 0.94, 0.96))
    fig.savefig(output / "gpu-timeline.png", dpi=170)
    for ax in axes:
        ax.set_xlim(steps[-1][0] - origin, finish - origin)
    fig.savefig(output / "gpu-timeline-warm.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root.resolve(), args.output.resolve())
