# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Explain finalized scheduling cases with host timelines, NVML and response lengths.

Request envelopes are host intervals, not measured kernel occupancy. Pipeline
request times overlap and are never added together as sequential stage costs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from examples.mirroropd.benchmarks.gpu_scheduling.analysis.report import read, save

LAYOUTS = (
    ("phased-8", "Staged 8"),
    ("resident_round-8", "Shared round 8"),
    ("resident_pipeline-8", "Shared pipeline 8"),
    ("split_pipeline-1", "Split 7+1"),
    ("split_pipeline-2", "Split 6+2"),
    ("split_pipeline-4", "Split 4+4"),
)
COLORS = ("#9AABC7", "#247C8C", "#D99B42", "#946C9B", "#D8DEE5")


def union(intervals, start, end):
    merged = []
    for a, b in sorted((max(start, a), min(end, b)) for a, b in intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def sample_metrics(samples, start, end):
    times = np.asarray([r["time"] for r in samples])
    util = np.asarray([[c["utilization"] for c in r["cards"]] for r in samples])
    memory = np.asarray([[c["memory_mib"] / 1024 for c in r["cards"]] for r in samples])
    weights = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
    keep = weights > 0
    if not keep.any():
        raise ValueError("No NVML interval coverage")
    w, u, m = weights[keep], util[:-1][keep], memory[:-1][keep]
    return dict(
        covered_seconds=float(w.sum()),
        per_gpu_util_percent=(np.sum(w[:, None] * u, axis=0) / w.sum()).tolist(),
        mean_util_percent=float(np.sum(w[:, None] * u) / (8 * w.sum())),
        peak_memory_gib=float(m.max()),
        low_util_gpu_seconds=float(np.sum(w[:, None] * (u <= 10))),
        largest_sample_gap_seconds=float(np.diff(times)[keep].max()),
    )


def stages(case):
    cfg, summary, events = (read(case / name) for name in ("config.json", "summary.json", "events.json"))
    start = summary["started"]
    pipeline = "pipeline" in cfg["placement"]
    if pipeline:
        boundary = min(e["start"] for e in events if e["phase"].startswith("handoff"))
        generation, score, joint = 0, 0, boundary - start
        transfers = sum(e["end"] - e["start"] for e in events if e["phase"].startswith("handoff"))
    else:
        generation = sum(e["end"] - e["start"] for e in events if e["phase"] == "generation")
        score = sum(e["end"] - e["start"] for e in events if e["phase"] == "score")
        joint = 0
        transfers = sum(e["end"] - e["start"] for e in events if e["phase"] not in ("generation", "score"))
    other = summary["seconds"] - generation - score - joint - transfers
    if other < -1e-5:
        raise ValueError(f"Overlapping sequential phases: {case}")
    return dict(
        case=str(case),
        activation=summary["activation_seconds"],
        generation=generation,
        score=score,
        pipeline_joint=joint,
        transfers=transfers,
        other=max(0, other),
        total=summary["activation_plus_collection_seconds"],
        stage_definition="Pipeline joint is wall time; individual request durations must not be summed.",
    )


def plot_stages(root, output, samples):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True, sharex=True)
    rows = []
    fields = ("activation", "generation", "score", "pipeline_joint", "transfers", "other")
    colors = (COLORS[0], COLORS[1], COLORS[2], "#5E9280", COLORS[3], COLORS[4])
    for axis, mode in zip(axes, ("labels", "stop"), strict=True):
        labels = []
        for index, (prefix, label) in enumerate(LAYOUTS):
            name = f"{prefix}-{mode}-r0"
            case = root / name
            if not (case / "summary.json").exists():
                if prefix == "phased-8" and mode == "stop":
                    labels.append(label + " (not in this slice)")
                    continue
                raise FileNotFoundError(case)
            row = stages(case)
            summary = read(case / "summary.json")
            row["nvml"] = sample_metrics(samples, summary["started"], summary["ended"])
            rows.append(row)
            left = 0
            for field, color in zip(fields, colors, strict=True):
                axis.barh(index, row[field], left=left, color=color, height=0.58)
                left += row[field]
            assert np.isclose(left, row["total"])
            axis.text(left + 0.1, index, f"{left:.2f}s", va="center", fontsize=9)
            labels.append(label)
        axis.set(yticks=range(len(LAYOUTS)), yticklabels=labels, xlabel="Activation + collection + handoff (s)")
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.15)
        axis.set_title("Full responses / teacher hidden" if mode == "labels" else "Chunk512 / R budget512")
        axis.margins(x=0.17)
    fig.legend(
        [Patch(color=c) for c in colors],
        ["Activation", "Decode", "Score", "Pipeline joint", "Transfers / sleep", "Other"],
        ncol=3,
        loc="outside lower center",
        frameon=False,
    )
    fig.suptitle("G1 | first pass, 64 x 2048 fixed tokens | no actor updates; no signal cuts at B512", fontsize=12)
    save(fig, output / "stages-g1.png")
    return rows


def plot_activity(root, output, samples):
    selections = (
        ("phased-8-labels-r0", "Staged 8 / full"),
        ("resident_round-8-stop-r0", "Shared round 8 / chunk512"),
        ("resident_pipeline-8-stop-r0", "Shared pipeline 8 / chunk512"),
        ("split_pipeline-2-stop-r0", "Split 6+2 / chunk512"),
    )
    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(2, 2, left=0.10, right=0.91, top=0.91, bottom=0.11, hspace=0.47, wspace=0.42)
    norm = Normalize(0, 100)
    for index, (name, title) in enumerate(selections):
        case = root / name
        summary = read(case / "summary.json")
        start, end = summary["started"], summary["ended"]
        inner = grid[index // 2, index % 2].subgridspec(3, 1, height_ratios=[1.1, 2, 1.2], hspace=0.18)
        top = fig.add_subplot(inner[0])
        heat = fig.add_subplot(inner[1], sharex=top)
        mem = fig.add_subplot(inner[2], sharex=top)
        for lane, (filename, color) in enumerate((("generation.json", COLORS[1]), ("scores.json", COLORS[2]))):
            intervals = union([(r["started"], r["ended"]) for r in read(case / filename)], start, end)
            top.broken_barh([(a - start, b - a) for a, b in intervals], (lane - 0.32, 0.64), color=color)
        events = read(case / "events.json")
        for event in events:
            if event["phase"] not in ("generation", "score"):
                top.broken_barh(
                    [(event["start"] - start, event["end"] - event["start"])], (1.68, 0.64), color=COLORS[3]
                )
        top.set(yticks=[0, 1, 2], yticklabels=["Decode requests", "Score forward", "Transfer / sleep"])
        top.tick_params(labelsize=8)
        top.invert_yaxis()
        top.set_title(title + f" | collection {end - start:.2f}s", fontsize=11)
        selected = [r for r in samples if start - 1 <= r["time"] <= end + 1]
        t = np.array([r["time"] - start for r in selected])
        u = np.array([[c["utilization"] for c in r["cards"]] for r in selected])
        m = np.array([[c["memory_mib"] / 1024 for c in r["cards"]] for r in selected])
        # Left-hold each sample over its actual timestamp interval; no interpolation.
        mesh = heat.pcolormesh(t, np.arange(9) - 0.5, u[:-1].T, cmap="YlGnBu", norm=norm, shading="flat")
        heat.set(yticks=range(8), yticklabels=[f"GPU{j}" for j in range(8)])
        heat.tick_params(labelsize=8)
        heat.invert_yaxis()
        for gpu in range(8):
            mem.step(t, m[:, gpu], where="post", color=plt.get_cmap("tab10")(gpu), linewidth=1, alpha=0.9)
        mem.set(xlim=(0, end - start), ylabel="Device GiB", xlabel="Collection time (s); activation excluded")
        mem.tick_params(labelsize=8)
        mem.xaxis.label.set_fontsize(9)
        mem.yaxis.label.set_fontsize(9)
        mem.grid(alpha=0.16)
        top.tick_params(labelbottom=False)
        heat.tick_params(labelbottom=False)
        top.set_xlim(0, end - start)
    fig.colorbar(mesh, cax=fig.add_axes((0.94, 0.23, 0.012, 0.55)), label="NVML GPU util (%)")
    fig.legend(
        [Line2D([], [], color=plt.get_cmap("tab10")(gpu), label=f"GPU{gpu}") for gpu in range(8)],
        [f"GPU{gpu}" for gpu in range(8)],
        loc="lower center",
        ncol=8,
        frameon=False,
        fontsize=8,
        title="Memory line colors",
    )
    fig.suptitle("G1 measured host windows + device samples | overlap is not proof of concurrent kernels", fontsize=13)
    save(fig, output / "activity-g1.png")


def plot_lengths(cases, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    rows = []
    for axis, (case, title) in zip(axes.flat, cases, strict=True):
        config, trajectories = read(case / "config.json"), read(case / "trajectories.json")
        generated = np.array([len(r["response"]) for r in trajectories])
        retained = np.array([r["retained"] for r in trajectories])
        for values, color, style in ((generated, "#8294B7", "--"), (retained, COLORS[1], "-")):
            axis.step(
                np.sort(values), np.arange(1, len(values) + 1) / len(values), where="post", color=color, linestyle=style
            )
        axis.axvline(config["cap"], color="#B55B49", linestyle=":", linewidth=1.4)
        axis.set(
            xlim=(0, config["cap"] * 1.03),
            ylim=(0, 1.04),
            xlabel="Response tokens (prompt excluded)",
            ylabel="Cumulative fraction",
        )
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.16)
        rows.append(
            dict(
                case=str(case),
                cap=config["cap"],
                chunk=config["chunk"],
                budget=config["budget"],
                generated=generated.tolist(),
                retained=retained.tolist(),
                generated_mean=float(generated.mean()),
                retained_mean=float(retained.mean()),
                retained_median=float(np.median(retained)),
                discarded_tokens=int((generated - retained).sum()),
                finish_counts={key: sum(r["finish"] == key for r in trajectories) for key in ("signal", "eos", "cap")},
            )
        )
    fig.legend(
        [
            Line2D([], [], color=COLORS[1]),
            Line2D([], [], color="#8294B7", linestyle="--"),
            Line2D([], [], color="#B55B49", linestyle=":"),
        ],
        ["Retained", "Generated", "Response cap"],
        ncol=3,
        loc="outside lower center",
        frameon=False,
    )
    fig.suptitle("Measured response length distributions | G1: 64 trajectories; Qwen extension: 48", fontsize=13)
    save(fig, output / "lengths.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qwen-case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # A live sampler can be midway through appending its final line.
    lines = (args.root / "gpu.jsonl").read_text().splitlines(keepends=True)
    samples = [json.loads(line) for line in lines if line.endswith("\n")]
    evidence = dict(stages=plot_stages(args.root, args.output, samples))
    plot_activity(args.root, args.output, samples)
    names = (
        ("resident_round-8-labels-r0", "G1 full | cap2048"),
        ("resident_round-8-stop-r0", "G1 stop | cap2048, chunk512, B512"),
        ("chunk128-budget128", "G1 stop | cap2048, chunk128, B128"),
        ("resident_round-8-natural", "G1 natural EOS | cap12288"),
        ("resident_round-8-natural-stop", "G1 stop + EOS | cap12288, chunk512, B512"),
    )
    cases = [(args.root / name, title) for name, title in names]
    cases.append((args.qwen_case, "Qwen 1.7B to 4B | cap2048, chunk512, B512"))
    evidence["lengths"] = plot_lengths(cases, args.output)
    (args.output / "illustrations.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
