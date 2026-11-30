# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate transport-stage latency from synchronized consumer round-trip cost."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze(source, output):
    result = json.loads(source.read_text())
    if not result.get("complete"):
        raise ValueError("Transport probe has no completed receipt")
    output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in result["records"] if not r["warmup"]]
    groups = []
    for width in sorted({r["width"] for r in rows}):
        for chunk in sorted({r["chunk"] for r in rows}):
            entry = dict(width=width, chunk=chunk, modes={})
            for mode in ("host", "ipc"):
                selected = [r for r in rows if r["width"] == width and r["chunk"] == chunk and r["mode"] == mode]
                entry["modes"][mode] = {
                    field: float(np.median([r[field] for r in selected]))
                    for field in ("seconds", "export_seconds", "mapped_seconds")
                }
            groups.append(entry)
    summary = dict(
        source=str(source.resolve()),
        scope=result["scope"],
        timing=result["timing"],
        comparisons=groups,
        producer_gpu=result["gpu"],
        consumer_gpu=result.get("consumer_gpu", result["gpu"]),
        consumer_device=result.get("consumer_device", 0),
        peer_access=result.get("peer_access"),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, width in zip(axes, sorted({r["width"] for r in rows}), strict=True):
        for mode, color in (("host", "#52677D"), ("ipc", "#238A8D")):
            selected = [r for r in groups if r["width"] == width]
            ax.plot(
                [r["chunk"] for r in selected],
                [1000 * (r["modes"][mode]["export_seconds"] + r["modes"][mode]["mapped_seconds"]) for r in selected],
                marker="o",
                color=color,
                label=mode,
            )
        ax.set(
            xlabel="Chunk tokens per owner (6 owners)",
            ylabel="Export + map / peer materialization (ms)",
            title=f"BF16 hidden width {width}",
            xticks=[128, 512, 2048],
        )
        ax.grid(alpha=0.15)
        ax.legend(frameon=False)
    device = result.get("consumer_device", 0)
    fig.suptitle(f"GPU 0 → {device} IPC transport | excludes model, vLLM and control-RPC latency")
    fig.savefig(output / "transport-stages.png", dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == "__main__":
    main()
