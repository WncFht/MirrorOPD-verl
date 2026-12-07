# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect individual frozen R paths without averaging token increments."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq

from examples.mirroropd.research.studies.rkl_optimizers.prefix_report_paths import evidence_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BUDGETS = (256, 512, 1024)
WINDOW = 512


def describe(values):
    """Summarize a distribution over responses, never average tokens."""
    return dict(
        zip(("min", "p25", "p50", "p75", "max"), np.quantile(values, (0, 0.25, 0.5, 0.75, 1)).tolist(), strict=True)
    )


def measure(key, delta):
    r = np.maximum(np.asarray(delta, dtype=np.float64), 0)
    if not len(r) or not np.isfinite(r).all():
        raise ValueError(f"Empty or nonfinite path: {key}")
    cumulative = np.cumsum(r)
    blocks = r[: len(r) // WINDOW * WINDOW].reshape(-1, WINDOW).sum(axis=1)
    total = float(cumulative[-1])
    top_count = int(np.ceil(0.01 * len(r)))
    record = dict(
        id=key,
        length=len(r),
        total_R=total,
        top_1pct_token_count=top_count,
        top_1pct_mass_fraction=float(np.sort(r)[-top_count:].sum() / total) if total else None,
        complete_window_sums=blocks.tolist(),
        excluded_final_partial_window_tokens=len(r) % WINDOW,
        cuts={},
    )
    if len(r) >= 2 * WINDOW:
        record.update(first512=float(r[:WINDOW].sum()), last512=float(r[-WINDOW:].sum()))
        record["last_minus_first512"] = record["last512"] - record["first512"]
    for budget in BUDGETS:
        cut = int(np.searchsorted(cumulative, budget, side="right"))
        record["cuts"][str(budget)] = dict(
            retained_tokens=cut,
            first_crossing_token=cut + 1 if cut < len(r) else None,
            retained_R=float(cumulative[cut - 1]) if cut else 0.0,
        )
    # Check that fixed-window sums preserve the exact mass of their covered tokens.
    assert np.isclose(blocks.sum(), r[: len(blocks) * WINDOW].sum())
    return record, r, cumulative, blocks


def draw_path(axes, path, title):
    record, r, cumulative, blocks = path
    x = np.arange(1, len(r) + 1)
    # Disable line simplification so the exported vector atlas retains token spikes.
    axes[0].plot(x, r, lw=0.45, color="#336caa", rasterized=True)
    axes[1].plot(x, cumulative, lw=1, color="#b83a40")
    axes[2].plot(np.arange(1, len(blocks) + 1) * WINDOW, blocks, marker=".", lw=1, color="#388454")
    for budget, color in zip(BUDGETS, ("#e19424", "#8554a3", "#333333"), strict=True):
        crossing = record["cuts"][str(budget)]["first_crossing_token"]
        if crossing is not None:
            axes[1].plot(crossing, cumulative[crossing - 1], "o", ms=4, color=color, label=f"B{budget}: {crossing}")
            for ax in axes:
                ax.axvline(crossing, color=color, lw=0.7, ls=":", alpha=0.65)
    axes[0].set_title(title, fontsize=9)
    axes[1].set_title("Cumulative R; first strict crossings", fontsize=9)
    axes[2].set_title("Disjoint complete 512-token window sums", fontsize=9)
    for ax, ylabel in zip(axes, ("Raw R increment (nats)", "Cumulative R (nats)", "Window R mass (nats)"), strict=True):
        ax.set(xlabel="Actual response token position", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.margins(y=0.08)
    if len(blocks) == 0:
        axes[2].text(0.5, 0.5, "No complete 512-token window", transform=axes[2].transAxes, ha="center")
    if any(v["first_crossing_token"] is not None for v in record["cuts"].values()):
        axes[1].legend(fontsize=7)


def analyze(source, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["path.simplify"] = False
    evidence = dict(
        source=str(source.resolve()),
        scope="Qwen independent full5 diagnostics; not the B1024 training trajectory",
        definition="R increment = max(saved expected_delta, 0); cumulative sum in float64",
        aggregation="Individual paths; exact disjoint complete 512-token sums; response-distribution quantiles only",
        window=WINDOW,
        crossing="First cumulative R strictly greater than budget; crossing token excluded from training prefix",
        input_sha256={},
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        batches={},
    )
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    all_paths = {}
    for col, outer in enumerate(sorted(source.glob("outer-*"))):
        rows = []
        for p in sorted(outer.glob("*/statistics.parquet")):
            manifest = json.loads((p.parent / "manifest.json").read_text())
            if manifest.get("status") != "complete":
                raise ValueError(f"Incomplete input: {p}")
            evidence["input_sha256"][str(p.relative_to(source))] = hashlib.sha256(p.read_bytes()).hexdigest()
            rows.extend(pq.read_table(p, columns=["id", "expected_delta"]).to_pylist())
        rows.sort(key=lambda r: str(r["id"]))
        if len(rows) != 64 or len({r["id"] for r in rows}) != 64:
            raise ValueError(f"Expected 64 unique trajectories: {outer}")
        paths = [measure(str(row["id"]), row["expected_delta"]) for row in rows]
        records = [p[0] for p in paths]
        eligible = [r for r in records if "first512" in r]
        summary = dict(
            responses=len(records),
            tokens=sum(r["length"] for r in records),
            length_at_least1024=len(eligible),
            last512_gt_first512=sum(r["last512"] > r["first512"] for r in eligible),
            first512=describe([r["first512"] for r in eligible]),
            last512=describe([r["last512"] for r in eligible]),
            last_minus_first512=describe([r["last_minus_first512"] for r in eligible]),
            top_1pct_mass_fraction=describe([r["top_1pct_mass_fraction"] for r in records if r["total_R"] > 0]),
            crossed={
                str(b): sum(r["cuts"][str(b)]["first_crossing_token"] is not None for r in records) for b in BUDGETS
            },
        )
        evidence["batches"][outer.name] = dict(summary=summary, rows=records)
        all_paths[outer.name] = paths
        print(outer.name, json.dumps(summary), flush=True)
        for record, r, cumulative, blocks in paths:
            axes[0, col].plot(np.arange(1, len(r) + 1), cumulative, lw=0.6, alpha=0.4)
            axes[1, col].plot(np.arange(1, len(blocks) + 1) * WINDOW, blocks, lw=0.6, alpha=0.4)
        axes[0, col].set_title(f"{outer.name}: 64 individual paths")
        for b in BUDGETS:
            axes[0, col].axhline(b, color="gray", ls=":", lw=0.7)
        axes[0, col].set(ylabel="Cumulative R (nats)")
        axes[1, col].set(ylabel="R mass per complete 512-token window")
        for ax in axes[:, col]:
            ax.set_xlabel("Actual response token position")
            ax.grid(alpha=0.2)
            ax.margins(y=0.08)
        # Every response appears in the atlas, four per page; no cherry-picked exclusions.
        with PdfPages(output / f"{outer.name}-all-paths.pdf") as pdf:
            for start in range(0, len(paths), 4):
                page, panels = plt.subplots(4, 3, figsize=(16, 13), constrained_layout=True)
                for j, path in enumerate(paths[start : start + 4]):
                    record = path[0]
                    draw_path(panels[j], path, f"Row {start + j}: {record['id'][:12]}, L={record['length']}")
                page.suptitle(f"{outer.name}: raw individual paths, rows {start}-{start + 3}")
                pdf.savefig(page, dpi=140)
                plt.close(page)
    fig.savefig(output / "qwen-r-individual-overview.png", dpi=160)
    plt.close(fig)
    last = sorted(all_paths)[-1]
    eligible = sorted((p for p in all_paths[last] if "first512" in p[0]), key=lambda p: p[0]["last_minus_first512"])
    selected = [eligible[-1], eligible[len(eligible) // 2], eligible[0]]
    evidence["example_selection"] = dict(
        batch=last,
        rule="Maximum, upper median, minimum last512-minus-first512 among paths length >=1024; descriptive extrema",
        ids=[p[0]["id"] for p in selected],
    )
    fig, panels = plt.subplots(3, 3, figsize=(17, 11), constrained_layout=True)
    for row, (label, path) in enumerate(
        zip(("Largest tail rise", "Median tail change", "Largest tail decline"), selected, strict=True)
    ):
        draw_path(panels[row], path, f"{label}: {path[0]['id'][:12]}, L={path[0]['length']}")
    fig.suptitle(f"{last}: individual examples selected by tail-minus-head 512-token mass")
    fig.savefig(output / "qwen-r-individual-examples.png", dpi=180)
    plt.close(fig)
    (evidence_directory(output) / "qwen-r-individual-trends.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == "__main__":
    main()
