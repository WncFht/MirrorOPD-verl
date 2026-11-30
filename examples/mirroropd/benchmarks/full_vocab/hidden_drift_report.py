# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot GPU-produced statistics; no model forward or vocabulary scoring on CPU."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    cases = sorted(root.glob("score-*/results/summary.json"))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    selected = []
    for ax, source in zip(axes.flat, cases, strict=False):
        summary = json.loads(source.read_text())
        values = torch.load(source.with_name("statistics.pt"), map_location="cpu", weights_only=True)
        owner = max(values, key=lambda key: float((values[key]["captured_R"] - values[key]["replayed_R"]).abs().max()))
        row = values[owner]
        captured, replayed = row["captured_R"].numpy(), row["replayed_R"].numpy()
        x = np.arange(1, len(captured) + 1)
        ax.plot(x, replayed, color="#52677D", label="HF replay R", linewidth=1.7)
        ax.plot(x, captured, color="#238A8D", label="Decoder R", linewidth=1.4, linestyle="--")
        drift = ax.twinx()
        drift.plot(x, captured - replayed, color="#B65B52", label="Decoder - HF", linewidth=1.0, alpha=0.85)
        drift.set_ylabel("R difference (nats)", color="#B65B52")
        drift.tick_params(axis="y", labelcolor="#B65B52")
        ax.set(
            title=f"{source.parents[1].name.upper()} | {owner}",
            xlabel="Response token position",
            ylabel="Cumulative R (nats)",
        )
        ax.grid(alpha=0.15)
        if not selected:
            lines, labels = ax.get_legend_handles_labels()
            dl, dt = drift.get_legend_handles_labels()
            fig.legend(lines + dl, labels + dt, loc="outside lower center", ncol=3, frameon=False)
        selected.append(
            dict(
                source=str(source),
                owner=owner,
                selection="Maximum absolute R drift among the eight captured owners; diagnostic extreme.",
                max_absolute_R_drift=float(np.abs(captured - replayed).max()),
                all_owner_cuts={r["owner"]: r["cuts"] for r in summary["records"]},
                field_max_absolute_error={
                    key: max(r["field_max_absolute_error"][key] for r in summary["records"])
                    for key in summary["records"][0]["field_max_absolute_error"]
                },
            )
        )
    for ax in list(axes.flat)[len(selected) :]:
        ax.set_visible(False)
    fig.suptitle("Same tokens, same teacher | decoder vs HF student hidden | extreme-case diagnostics")
    fig.savefig(output / "hidden-drift.png", dpi=180)
    plt.close(fig)
    (output / "hidden-drift.json").write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
