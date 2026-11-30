# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot measured driver phases beside all-eight GPU utilization and memory.

NVML samples show device activity, not exclusive kernel occupancy. Uninstrumented
gaps remain visible and are not assigned to compute or transfer by inference.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

COLORS = {
    "generation": "#277DA8",
    "decoder_hidden_drain": "#9B59A6",
    "decoder_hidden_align": "#CD8BC7",
    "score": "#21978B",
    "handoff": "#8996A2",
    "actor": "#D69638",
}
LABELS = dict(
    generation="Generate",
    decoder_hidden_drain="Drain hidden",
    decoder_hidden_align="Align hidden",
    score="Teacher / statistics",
    handoff="Handoff",
    actor="Actor updates",
)


def read(path):
    return json.loads(path.read_text())


def load_samples(root):
    rows = []
    for line in (root / "gpu.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A sampler may still be writing its final row.
    if len(rows) < 2:
        raise ValueError("Timeline requires at least two NVML samples")
    indices = [c["index"] for c in rows[0]["cards"]]
    if any([c["index"] for c in row["cards"]] != indices for row in rows):
        raise ValueError("NVML physical GPU ordering changed during the run")
    times = np.array([r["time"] for r in rows])
    if np.any(np.diff(times) <= 0):
        raise ValueError("NVML sample timestamps must increase")
    return (
        times,
        indices,
        np.array([[c["utilization"] for c in r["cards"]] for r in rows]),
        np.array([[c["memory_mib"] / 1024 for c in r["cards"]] for r in rows]),
    )


def interval_metrics(times, util, memory, start, end):
    weights = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
    mask = weights > 0
    if not mask.any():
        return dict(coverage_seconds=0)
    return dict(
        coverage_seconds=float(weights.sum()),
        mean_utilization_per_gpu=(weights @ util[:-1] / weights.sum()).tolist(),
        low_util_gpu_seconds=float(np.sum(weights[:, None] * (util[:-1] <= 10))),
        peak_memory_gib_per_gpu=memory[:-1][mask].max(axis=0).tolist(),
    )


def analyze(root, names, output):
    output.mkdir(parents=True, exist_ok=True)
    times, indices, util, memory = load_samples(root)
    fig, axes = plt.subplots(
        len(names) * 3,
        1,
        figsize=(15, 4.8 * len(names)),
        gridspec_kw=dict(height_ratios=[0.65, 2.2, 1.4] * len(names)),
        constrained_layout=True,
        squeeze=False,
    )
    results, used = [], set()
    for index, name in enumerate(names):
        case = root / name
        summary = read(case / "summary.json")
        start, end = summary["started"], summary["ended"]
        events = read(case / "events.json")
        actor_path = case / "actor/summary.json"
        if actor_path.exists():
            actor = read(actor_path)["residency"]
            events.append(dict(phase="actor", start=actor["phase_started"], end=actor["phase_ended"]))
            end = max(end, actor["phase_ended"])
        metrics = dict(name=name, wall_span_seconds=end - start, phases=[])
        stage_ax, util_ax, memory_ax = axes[3 * index : 3 * index + 3, 0]
        for event in events:
            phase = event["phase"]
            category = "handoff" if phase.startswith("handoff_") else phase
            if category not in COLORS:
                raise ValueError(f"Unknown driver timeline phase: {phase}")
            used.add(category)
            stage_ax.broken_barh(
                [(event["start"] - start, event["end"] - event["start"])],
                (0, 1),
                facecolors=COLORS[category],
            )
            metrics["phases"].append(event | interval_metrics(times, util, memory, event["start"], event["end"]))
        stage_ax.set(title=f"{name} | {end - start:.2f}s wall span", yticks=[], ylim=(0, 1))
        stage_ax.set_facecolor("#F1F3F5")
        selected = (times[:-1] < end) & (times[1:] > start)
        sample_indices = np.flatnonzero(selected)
        if not len(sample_indices):
            raise ValueError(f"No NVML coverage for {name}")
        first, last = sample_indices[0], sample_indices[-1]
        edges = np.clip(times[first : last + 2], start, end) - start
        image = util_ax.pcolormesh(
            edges,
            np.arange(len(indices) + 1),
            util[first : last + 1].T,
            cmap="YlGnBu",
            vmin=0,
            vmax=100,
            shading="flat",
            rasterized=True,
        )
        util_ax.set(yticks=np.arange(len(indices)) + 0.5, yticklabels=indices, ylabel="Physical GPU")
        fig.colorbar(image, ax=util_ax, label="NVML utilization (%)", pad=0.01)
        memory_ax.fill_between(
            times[first : last + 1] - start,
            memory[first : last + 1].min(axis=1),
            memory[first : last + 1].max(axis=1),
            color="#B3C9D9",
            label="Min–max across eight GPUs",
        )
        memory_ax.plot(
            times[first : last + 1] - start,
            memory[first : last + 1].mean(axis=1),
            color="#315D79",
            linewidth=1.5,
            label="Mean",
        )
        memory_ax.set(xlabel="Seconds since collection start", ylabel="Device memory (GiB)", ylim=(0, None))
        memory_ax.legend(frameon=False, loc="upper right", fontsize=8)
        for ax in (stage_ax, util_ax, memory_ax):
            ax.set_xlim(0, end - start)
        memory_ax.grid(alpha=0.15)
        results.append(metrics)
    fig.legend(
        handles=[Patch(color=color, label=LABELS[label]) for label, color in COLORS.items() if label in used],
        loc="outside upper center",
        ncol=6,
        frameon=False,
    )
    fig.savefig(output / "gpu-timeline.png", dpi=180)
    plt.close(fig)
    result = dict(
        physical_gpu_indices=indices,
        note=(
            "NVML is sampled device activity, not exclusive kernel occupancy. Low activity means <=10%. "
            "Gray gaps are uninstrumented; the wall span includes artifact gaps omitted from measured cycle. "
            "Collection activation precedes the plotted start; actor includes staging/offload."
        ),
        records=results,
    )
    (output / "timeline.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.cases, args.output)


if __name__ == "__main__":
    main()
