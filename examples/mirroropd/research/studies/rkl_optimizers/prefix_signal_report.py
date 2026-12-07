# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay four prefix signals on a complete frozen batch, matching total retained tokens."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from examples.mirroropd.research.studies.rkl_optimizers.prefix_report_paths import evidence_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from examples.mirroropd.benchmarks.gpu_scheduling.verify import load

ROOT = Path(__file__).resolve().parents[5]
CASE = ROOT / "runs/justrl-prefix-offline-cap16k-20261130/collection/data/complete-natural-cap16k"
REPORT = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
NAMES = {
    "P": "Actual positive excess P",
    "Z": "Signed background-centered Z",
    "C": "Positive centered increments C",
    "R": "Positive expected difference R",
}
COLORS = dict(zip(NAMES, ("#2477b3", "#d98229", "#399c56", "#bc3b46"), strict=True))


def cuts(paths, threshold):
    """Strict first crossing, excluding the crossing action; Z cannot resume."""
    return np.array([np.searchsorted(path, threshold, side="right") for path in paths], dtype=np.int64)


def calibrate(paths, target):
    """Nearest feasible shared nonnegative threshold, preserving tied crossing events."""
    events = np.sort(np.concatenate(paths))
    at = min(max(target - 1, 0), len(events) - 1)
    # Each event is a token accepted once threshold >= its running maximum.
    candidates = {0.0, max(0.0, float(events[at])), max(0.0, float(np.nextafter(events[at], -np.inf)))}
    threshold = min(candidates, key=lambda value: (abs(int(cuts(paths, value).sum()) - target), value))
    return threshold, cuts(paths, threshold)


def main():
    rows, values = load(CASE)
    ids = sorted(rows, key=lambda key: rows[key]["slot"])
    fragments = json.loads((CASE / "scores.json").read_text())
    summary = json.loads((CASE / "summary.json").read_text())
    lengths = np.array([len(rows[key]["response"]) for key in ids])
    assert len(ids) == 48 and lengths.sum() == summary["generated_tokens"] == 424364
    for key in ids:
        offset = 0
        for fragment in sorted((f for f in fragments if f["id"] == key), key=lambda f: f["offset"]):
            assert fragment["offset"] == offset
            offset += len(fragment["values"])
        assert offset == len(rows[key]["response"])
        assert values[key].shape == (offset, 8) and np.isfinite(values[key]).all()
    signals, primitives, maxima = {}, {}, {}
    for key in ids:
        s = values[key].astype(np.float64)
        u, a, b, delta = np.maximum(-s[:, 0] - s[:, 2], 0), s[:, 4], s[:, 5], s[:, 6]
        assert np.max(np.abs(a - b - delta)) < 2e-5
        increments = {"P": u, "Z": u - b, "C": np.maximum(u - b, 0), "R": np.maximum(delta, 0)}
        signals[key] = {name: x.cumsum() for name, x in increments.items()}
        primitives[key] = {"u": u, "a": a, "b": b, "delta": delta, "rho": np.maximum(delta, 0)}
    for name in NAMES:
        maxima[name] = [np.maximum.accumulate(signals[key][name]) for key in ids]
    budgets = {}
    for budget in (128, 256, 512, 1024):
        baseline = cuts(maxima["R"], budget)
        target = int(baseline.sum())
        comparisons = {}
        for name in (*NAMES, "fixed"):
            if name == "R":
                threshold, selected = float(budget), baseline
            elif name == "fixed":
                low, high = 0, int(lengths.max())
                while low < high:
                    mid = (low + high + 1) // 2
                    if np.minimum(lengths, mid).sum() <= target:
                        low = mid
                    else:
                        high = mid - 1
                threshold, selected = float(low), np.minimum(lengths, low)
            else:
                threshold, selected = calibrate(maxima[name], target)
            overlap = np.minimum(selected, baseline).sum() / np.maximum(selected, baseline).sum()
            selected_primitives = {
                field: float(sum(primitives[key][field][:n].sum() for key, n in zip(ids, selected, strict=True)))
                for field in ("u", "a", "b", "rho")
            }
            comparisons[name] = {
                "threshold": threshold,
                "retained_tokens": int(selected.sum()),
                "token_difference_from_R": int(selected.sum() - target),
                "retained_fraction": float(selected.sum() / lengths.sum()),
                "mean_length": float(selected.mean()),
                "length_quantiles_p10_p50_p90": np.quantile(selected, (0.1, 0.5, 0.9)).tolist(),
                "cut_rows": int(np.sum(selected < lengths)),
                "empty_rows": int(np.sum(selected == 0)),
                "same_cut_as_R_rows": int(np.sum(selected == baseline)),
                "mean_absolute_cut_difference_from_R": float(np.abs(selected - baseline).mean()),
                "prefix_token_jaccard_with_R": float(overlap),
                "retained_primitive_sums": selected_primitives,
                "lengths": selected.tolist(),
            }
        budgets[budget] = {"target_tokens": target, "signals": comparisons}
    chosen = budgets[512]["signals"]
    median = int(np.argsort(lengths, kind="stable")[len(ids) // 2])
    disagreements = np.abs(np.array(chosen["Z"]["lengths"]) - chosen["R"]["lengths"])
    extreme = int(np.argmax(disagreements))
    examples = list(dict.fromkeys((median, extreme)))
    figures = REPORT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22, "figure.dpi": 150})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / name, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(len(examples), 3, figsize=(15, 3.8 * len(examples)), squeeze=False)
    for axes_row, index in zip(axes, examples, strict=True):
        key = ids[index]
        p = primitives[key]
        # Non-overlapping block means show scale without hiding raw spikes entirely.
        for field, label in (("u", "Observed u"), ("a", "Student expectation a"), ("b", "Teacher background b")):
            chunks = [p[field][i : i + 64].mean() for i in range(0, lengths[index], 64)]
            axes_row[0].plot(np.arange(len(chunks)) * 64, chunks, label=label, lw=1)
        axes_row[0].set(title=f"{key}: 64-token block means", ylabel="nats / action")
        for name in NAMES:
            path = signals[key][name]
            axes_row[1].plot(np.arange(1, len(path) + 1), path, color=COLORS[name], label=name)
            threshold = chosen[name]["threshold"]
            axes_row[2].plot(np.arange(1, len(path) + 1), path / threshold, color=COLORS[name], label=name)
            n = chosen[name]["lengths"][index]
            axes_row[2].axvline(n, color=COLORS[name], ls=":", alpha=0.6)
        axes_row[1].set(title="Raw cumulative signals", ylabel="nats")
        axes_row[2].axhline(1, color="black", lw=0.8)
        axes_row[2].set(title="Matched to batch R=512 token budget", ylabel="Signal / its calibrated threshold")
        for ax in axes_row:
            ax.set_xlabel("Generated response position")
            ax.legend(fontsize=8)
    save(fig, "signal-paths.png")
    key = ids[extreme]
    center = chosen["R"]["lengths"][extreme]
    lo, hi = max(0, center - 96), min(int(lengths[extreme]), center + 96)
    positions = np.arange(lo + 1, hi + 1)
    p = primitives[key]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for field, label in (("u", "Observed u"), ("a", "Student expectation a"), ("b", "Teacher background b")):
        axes[0].plot(positions, p[field][lo:hi], label=label, lw=0.8)
    axes[0].set(title=f"{key}: raw actions near R512 cut", ylabel="nats / action")
    for values_, label in (
        (p["u"] - p["b"], "Observed u-b"),
        (p["delta"], "Expected a-b"),
        (p["rho"], "Positive expected (a-b)+"),
    ):
        axes[1].plot(positions, values_[lo:hi], label=label, lw=0.8)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set(title="Observed spikes vs expected drift", ylabel="nats / action")
    for name in NAMES:
        axes[2].plot(positions, signals[key][name][lo:hi] / chosen[name]["threshold"], color=COLORS[name], label=name)
    axes[2].axhline(1, color="black", lw=0.8)
    axes[2].set(title="Local cumulative signal / calibrated threshold", ylabel="Ratio")
    for ax in axes:
        ax.axvline(center + 1, color=COLORS["R"], ls=":", label="R first excluded token")
        ax.set_xlabel("Generated response position")
        ax.legend(fontsize=7)
    save(fig, "signal-local.png")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    order = np.argsort(lengths, kind="stable")
    for axes_row, budget in zip(axes, (128, 512), strict=True):
        data = budgets[budget]["signals"]
        baseline = np.array(data["R"]["lengths"])
        axes_row[0].plot(lengths[order], color="gray", alpha=0.5, label="Full generated length")
        for name in (*NAMES, "fixed"):
            selected = np.array(data[name]["lengths"])
            color = COLORS.get(name, "black")
            axes_row[0].plot(selected[order], marker=".", ms=3, lw=0.6, color=color, label=name)
            if name != "R":
                axes_row[1].plot(selected[order] - baseline[order], marker=".", ms=3, lw=0.6, color=color, label=name)
        axes_row[0].set(title=f"Same total tokens as R={budget}", ylabel="Retained prefix length")
        axes_row[1].set(title=f"Allocation change vs R={budget}", ylabel="Cut length minus R cut (tokens)")
        axes_row[1].axhline(0, color="gray", lw=0.8)
        for ax in axes_row:
            ax.set_xlabel("Response rank by full generated length (same identities)")
            ax.legend(fontsize=8, ncol=3)
    save(fig, "signal-matched-cuts.png")
    inputs = []
    for name in ("trajectories.json", "scores.json", "summary.json", "config.json"):
        path = CASE / name
        inputs.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    tokens = {
        field: np.concatenate([primitives[key][field] for key in ids]) for field in ("u", "a", "b", "delta", "rho")
    }
    evidence = {
        "inputs": inputs,
        "scope": "Initial JustRL pair, frozen 48-row batch, full generation cap16384; not a longrun outer",
        "reference": "teacher",
        "rollout_expectation": "HF recomputed raw student; behavior_verified=false",
        "cut_contract": "First strict crossing, excluding that action; signed Z never resumes after crossing",
        "calibration": "Nearest feasible nonnegative shared threshold on this same batch, not a heldout policy",
        "unavailable": {
            "per_token_KL": "Only per-trajectory rkl_sum stored",
            "student_reference": "Student entropy/background absent",
        },
        "rows": len(ids),
        "generated_tokens": int(lengths.sum()),
        "ids": ids,
        "full_lengths": lengths.tolist(),
        "budget_comparisons": budgets,
        "examples": [ids[i] for i in examples],
        "example_selection": "Upper-median full length; largest absolute Z-vs-R cut difference at matched R512",
        "primitive_token_means": {field: float(x.mean()) for field, x in tokens.items()},
        "primitive_quantiles_p10_p50_p90_p99": {
            field: np.quantile(x, (0.1, 0.5, 0.9, 0.99)).tolist() for field, x in tokens.items()
        },
        "negative_delta_fraction": float(np.mean(tokens["delta"] < 0)),
        "positive_centered_observation_fraction": float(np.mean(tokens["u"] > tokens["b"])),
        "total_KL": float(sum(f["rkl_sum"] for f in fragments)),
        "per_row_totals": {
            key: {
                **{name: float(path[-1]) for name, path in signals[key].items()},
                "b": float(primitives[key]["b"].sum()),
            }
            for key in ids
        },
    }
    (evidence_directory(REPORT) / "signal-comparison.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({"means": evidence["primitive_token_means"], "budgets": budgets}, indent=2))


if __name__ == "__main__":
    main()
