# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare observed pooling coverage/cache reads, without inferring scoring speedup."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(sources, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in sources:
        result = json.loads(source.read_text())
        grouped = defaultdict(list)
        for record in result["records"]:
            grouped[record["response_end"]].append(record)
        for stage in result["stages"]:
            records = grouped[stage["response_end"]]
            rows.append(
                dict(
                    source=str(source),
                    read_prefix_cache=result.get("read_prefix_cache", False),
                    end=stage["response_end"],
                    seconds=stage["seconds"],
                    owners=len(records),
                    input_tokens=sum(r["input_tokens"] for r in records),
                    returned_tokens=sum(r["returned_tokens"] for r in records),
                    cached_tokens=sum(r["cached_tokens"] for r in records),
                    all_required_suffixes_covered=all(r["suffix_covered"] for r in records),
                )
            )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for enabled, color in ((False, "#65758B"), (True, "#008A87")):
        selected = [r for r in rows if r["read_prefix_cache"] == enabled]
        selected.sort(key=lambda r: r["end"])
        name = "Cache reads enabled" if enabled else "Default: skip cache reads"
        for ax, field in zip(axes, ("returned_tokens", "seconds"), strict=True):
            ax.plot([r["end"] for r in selected], [r[field] for r in selected], "o-", label=name, color=color)
            ax.set_xlabel("Response prefix end (tokens)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
    axes[0].set(title="Hidden returned after cohort churn", ylabel="Returned hidden positions")
    axes[1].set(title="Encode wall time (one run per condition)", ylabel="Seconds")
    axes[0].legend(frameon=False)
    fig.suptitle("Qwen3-4B | causal ALL pooling | required suffix covered in both runs")
    fig.savefig(output / "pooling-cache.png", dpi=180)
    plt.close(fig)
    result = dict(
        scope="Single native pooling probe per condition. Not full-vocab scoring or training throughput.", rows=rows
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == "__main__":
    main()
