# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Preview exclusive teacher-excess exponential weights on frozen full paths."""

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


def quantiles(x):
    return dict(zip(("min", "p10", "p50", "p90", "max"), np.quantile(x, (0, 0.1, 0.5, 0.9, 1)).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=512)
    parser.add_argument("--signal", choices=("p", "r"), default="p")
    args = parser.parse_args()
    if not np.isfinite(args.budget) or args.budget <= 0:
        raise ValueError("Budget must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {}
    inputs = []
    justrl = args.root / "topk-signal-priority/justrl-replay/rows"
    groups["JustRL initial"] = [
        (p.stem, dict(np.load(p))) for p in sorted(justrl.glob("*.npz"), key=lambda p: int(p.stem.split("-")[-1]))
    ]
    inputs.extend(justrl.glob("*.npz"))
    source = args.root / "qwen4bi-full5-signals-top16/checkpoints/prefix-statistics"
    for outer in sorted(source.glob("outer-*")):
        rows = []
        for p in sorted(outer.glob("*/statistics.parquet")):
            inputs.append(p)
            rows.extend(pq.read_table(p, columns=["id", "teacher_logprob", "entropy", "expected_delta"]).to_pylist())
        groups[f"Qwen outer{int(outer.name.split('-')[-1])}"] = [(r["id"], r) for r in rows]
    fig, axes = plt.subplots(2, 6, figsize=(23, 8), constrained_layout=True)
    evidence = {
        "budget": args.budget,
        "signal": args.signal,
        "formula": "w_t=exp(-exclusive cumulative cost/B)",
        "groups": {},
    }
    evidence["source"] = str(args.root.resolve())
    evidence["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    evidence["input_sha256"] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    for col, (name, rows) in enumerate(groups.items()):
        if len(rows) != (48 if col == 0 else 64):
            raise ValueError(f"Unexpected trajectory count: {name}")
        records = []
        for key, row in rows:
            c = np.maximum(
                -np.asarray(row["teacher_logprob"], dtype=float) - np.asarray(row["entropy"], dtype=float), 0
            )
            if args.signal == "r":
                p_prefix = np.r_[0, np.cumsum(c[:-1])]
                axes[0, col].plot(
                    np.arange(1, len(c) + 1), np.exp(-p_prefix / args.budget), color="0.65", lw=0.5, alpha=0.25
                )
                axes[1, col].plot(
                    np.arange(1, len(c) + 1), -p_prefix / args.budget / np.log(10), color="0.65", lw=0.5, alpha=0.25
                )
                c = np.maximum(np.asarray(row["expected_delta"], dtype=float), 0)
            prefix = np.r_[0, np.cumsum(c[:-1])]
            w = np.exp(-prefix / args.budget)
            assert w[0] == 1 and np.isfinite(w).all() and (np.diff(w) <= 0).all()
            axes[0, col].plot(np.arange(1, len(w) + 1), w, lw=0.65, alpha=0.45)
            axes[1, col].plot(np.arange(1, len(w) + 1), -prefix / args.budget / np.log(10), lw=0.65, alpha=0.45)
            records.append(
                dict(
                    id=str(key),
                    length=len(w),
                    terminal_weight=float(w[-1]),
                    terminal_log10_weight=float(-prefix[-1] / args.budget / np.log(10)),
                    weight_mass=float(w.sum()),
                    cost_sum=float(c.sum()),
                )
            )
        total = sum(r["length"] for r in records)
        summary = dict(
            responses=len(rows),
            tokens=total,
            terminal_weight=quantiles([r["terminal_weight"] for r in records]),
            terminal_log10_weight=quantiles([r["terminal_log10_weight"] for r in records]),
            weighted_token_mass_fraction=sum(r["weight_mass"] for r in records) / total,
            terminal_below={str(t): sum(r["terminal_weight"] < t for r in records) for t in (0.1, 0.01, 0.001)},
        )
        evidence["groups"][name] = dict(summary=summary, rows=records)
        print(name, json.dumps(summary), flush=True)
        axes[0, col].set(title=name, ylabel="Weight (individual responses)")
        axes[1, col].set(ylabel="log10(weight); computed before exp")
        for ax in axes[:, col]:
            ax.set_xlabel("Actual response token position")
            ax.grid(alpha=0.2)
            ax.margins(y=0.06)
    fig.suptitle(
        f"{args.signal.upper()} exclusive prefix weights, B={args.budget:g}; no token averaging; gray=P, colored=R"
        if args.signal == "r"
        else f"P exclusive prefix weights, B={args.budget:g}; no token averaging"
    )
    signal_tag = "" if args.signal == "p" else f"-{args.signal}"
    stem = f"teacher-excess{signal_tag}-b{args.budget:g}-weights"
    fig.savefig(args.output / f"{stem}.png", dpi=160)
    plt.close(fig)
    (evidence_directory(args.output) / f"{stem}.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
