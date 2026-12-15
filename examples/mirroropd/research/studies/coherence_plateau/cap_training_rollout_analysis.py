# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact training-rollout length, truncation and repetition audit for saved raw samples.

Ledger: one observation is one raw generated response. Token counts come directly
from response_ids and are checked against response_mask. Truncation and repetition
use saved finish_reason. Every model directory with a raw cache is discovered.
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import MIRROROPD_ROOT, REPO_ROOT, analysis_dir, models_root

RUN_LABELS = {
    "rkl-s0-4k-b128-r1": "S0 4K",
    "semi-rkl-s0-4k-b128-r1": "S0 4K partial run",
    "rkl-current-7k-u160": "RKL current 7K partial cache",
}
LENGTH_THRESHOLDS = (0, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 28672, 32768)


def discover_runs():
    """Return all saved raw rollout caches for the cap-related experiment tree."""
    found = {}
    for raw_dir in sorted(models_root().glob("*/rollouts*/raw")):
        if next(raw_dir.rglob("*.json.gz"), None) is None:
            continue
        name = raw_dir.parent.parent.name
        found[f"models/{name}"] = (raw_dir, RUN_LABELS.get(name, name))
    runs_root = REPO_ROOT / "runs"
    for raw_dir in sorted(runs_root.glob("*/*/rollouts*/raw")):
        if next(raw_dir.rglob("*.json.gz"), None) is None:
            continue
        run_id = raw_dir.relative_to(runs_root).parts[:2]
        name = "/".join(run_id)
        if any(token in name.lower() for token in ("topd", "microbench")):
            continue
        found[name] = (raw_dir, short_run_label(name))
    if not found:
        raise FileNotFoundError(f"No raw training rollout caches under {models_root()} or {runs_root}")
    return found


def short_run_label(name):
    """Keep the run family and distinguishing arm visible in a compact label."""
    parts = name.split("/")
    leaf = parts[-1]
    group = parts[0]
    if "ema" in leaf:
        prefix = "EMA"
    elif "s0" in leaf:
        prefix = "S0"
    elif "r512" in leaf or "excess-r512" in leaf:
        prefix = "R512"
    elif "fixed-cap" in leaf or "fixedcap" in leaf:
        prefix = "FixedCap"
    elif "eopd" in leaf:
        prefix = "EOPD"
    elif "fkl" in leaf:
        prefix = "FKL"
    elif "tv" in leaf:
        prefix = "TV"
    elif "topq" in leaf:
        prefix = "TopQ"
    else:
        prefix = "RKL"
    return f"{prefix} | {leaf} ({group})"


def read_run(name, raw_dir):
    files = sorted(raw_dir.rglob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"No saved raw training rollouts under {raw_dir}")

    def read_sample(path):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            row = json.load(handle)
        if len(row["response_ids"]) != len(row["response_mask"]):
            raise ValueError(f"Response token and mask lengths differ in {path}")
        if sum(row["response_mask"]) != len(row["response_ids"]):
            raise ValueError(f"Response mask excludes generated tokens in {path}")
        if row["finish_reason"] not in {"stop", "length", "repetition"}:
            raise ValueError(f"Unknown finish reason {row['finish_reason']!r} in {path}")
        return {
            "length": len(row["response_ids"]),
            "finish_reason": row["finish_reason"],
            "outer": int(row["submission_outer"]),
            "cap": int(row["configured_sampling"]["response_length"]),
        }

    # Raw samples are small but numerous on the shared filesystem. Concurrent
    # reads hide per-file metadata latency while keeping results deterministic.
    with ThreadPoolExecutor(max_workers=16) as executor:
        rows = list(executor.map(read_sample, files))
    return rows


def quantile(sorted_values, q):
    return int(sorted_values[round((len(sorted_values) - 1) * q)])


def _length_histogram(lengths, cap):
    """Build fixed 1–4K bins through 32K, clipped at each configured cap."""
    edges = [edge for edge in LENGTH_THRESHOLDS if edge <= cap]
    if not edges or edges[0] != 0:
        raise ValueError(f"Invalid response cap for length histogram: {cap}")
    # Include a response exactly at cap in the final bin.
    edges.append(cap + 1)
    edges = sorted(set(edges))
    counts, _ = np.histogram(lengths, bins=edges)
    output = {}
    for lower, upper, count in zip(edges[:-1], edges[1:], counts, strict=True):
        lower_k = lower / 1024
        upper_k = (upper - 1) / 1024
        if upper - lower == 1:
            label = f"{lower_k:g}K"
        else:
            label = f"{lower_k:g}–{upper_k:g}K"
        output[label] = {"count": int(count), "fraction": float(count / len(lengths))}
    return output


def summarize_run(name, label, rows, raw_dir):
    lengths = np.asarray([row["length"] for row in rows], dtype=np.int64)
    reasons = Counter(row["finish_reason"] for row in rows)
    caps = sorted({row["cap"] for row in rows})
    if len(caps) != 1:
        raise ValueError(f"Mixed response caps in {name}: {caps}")
    cap = caps[0]
    if lengths.max() > cap:
        raise ValueError(f"Observed response exceeds configured cap in {name}")
    by_outer = defaultdict(list)
    for row, length in zip(rows, lengths, strict=True):
        by_outer[row["outer"]].append((int(length), row["finish_reason"]))
    ordered = np.sort(lengths)
    cap_token_mass = sum(row["length"] for row in rows if row["finish_reason"] == "length")
    total_token_mass = int(lengths.sum())
    return {
        "run": name,
        "source_path": str(raw_dir),
        "label": label,
        "response_cap_tokens": cap,
        "n_responses": len(rows),
        "outer_steps": len(by_outer),
        "responses_per_outer_min": min(map(len, by_outer.values())),
        "responses_per_outer_max": max(map(len, by_outer.values())),
        "finish_reason_counts": {key: reasons.get(key, 0) for key in ("stop", "length", "repetition")},
        "finish_reason_rates_pct": {
            key: 100 * reasons.get(key, 0) / len(rows) for key in ("stop", "length", "repetition")
        },
        "length_tokens": {
            "mean": float(lengths.mean()),
            "median": quantile(ordered, 0.5),
            "p75": quantile(ordered, 0.75),
            "p90": quantile(ordered, 0.90),
            "p95": quantile(ordered, 0.95),
            "p99": quantile(ordered, 0.99),
            "max": int(lengths.max()),
        },
        "length_histogram": _length_histogram(lengths, cap),
        "truncated_response_token_mass_share_pct": 100 * cap_token_mass / total_token_mass,
        "outer_step_metrics": [
            {
                "outer_step": step,
                "n": len(values),
                "mean_tokens": float(np.mean([item[0] for item in values])),
                "p90_tokens": int(np.quantile([item[0] for item in values], 0.9, method="nearest")),
                "truncation_rate_pct": 100 * sum(reason == "length" for _, reason in values) / len(values),
                "repetition_rate_pct": 100 * sum(reason == "repetition" for _, reason in values) / len(values),
            }
            for step, values in sorted(by_outer.items())
        ],
    }


def summarize_cap_groups(summaries, all_rows):
    """Pool raw observations by their configured training response cap."""
    grouped = defaultdict(list)
    for summary in summaries.values():
        grouped[summary["response_cap_tokens"]].append(summary)
    output = {}
    for cap, runs in sorted(grouped.items()):
        run_names = [run["run"] for run in runs]
        pooled_lengths = np.asarray([row["length"] for name in run_names for row in all_rows[name]], dtype=np.int64)
        sorted_pooled_lengths = np.sort(pooled_lengths)
        total_responses = sum(run["n_responses"] for run in runs)
        total_tokens = sum(run["length_tokens"]["mean"] * run["n_responses"] for run in runs)
        finish_counts = {
            reason: sum(run["finish_reason_counts"][reason] for run in runs)
            for reason in ("stop", "length", "repetition")
        }
        token_mass_capped = sum(
            run["truncated_response_token_mass_share_pct"] * run["length_tokens"]["mean"] * run["n_responses"] / 100
            for run in runs
        )
        pooled_histogram = defaultdict(int)
        for run in runs:
            for label, values in run["length_histogram"].items():
                pooled_histogram[label] += values["count"]
        output[str(cap)] = {
            "training_response_cap_tokens": cap,
            "n_runs": len(runs),
            "n_responses": total_responses,
            "pooled_finish_reason_counts": finish_counts,
            "pooled_finish_reason_rates_pct": {
                key: 100 * count / total_responses for key, count in finish_counts.items()
            },
            "equal_run_mean_finish_reason_rates_pct": {
                key: float(np.mean([run["finish_reason_rates_pct"][key] for run in runs]))
                for key in ("stop", "length", "repetition")
            },
            "median_run_finish_reason_rates_pct": {
                key: float(np.median([run["finish_reason_rates_pct"][key] for run in runs]))
                for key in ("stop", "length", "repetition")
            },
            "pooled_mean_length_tokens": total_tokens / total_responses,
            "pooled_length_tokens": {
                "mean": float(pooled_lengths.mean()),
                "median": quantile(sorted_pooled_lengths, 0.5),
                "p90": quantile(sorted_pooled_lengths, 0.90),
                "p95": quantile(sorted_pooled_lengths, 0.95),
                "p99": quantile(sorted_pooled_lengths, 0.99),
                "max": int(pooled_lengths.max()),
            },
            "median_run_mean_length_tokens": float(np.median([run["length_tokens"]["mean"] for run in runs])),
            "median_run_p90_length_tokens": float(np.median([run["length_tokens"]["p90"] for run in runs])),
            "pooled_truncated_response_token_mass_share_pct": 100 * token_mass_capped / total_tokens,
            "pooled_length_histogram": {
                label: {"count": count, "fraction": count / total_responses}
                for label, count in pooled_histogram.items()
            },
            "per_run_mean_length_tokens": [run["length_tokens"]["mean"] for run in runs],
            "per_run_truncation_rate_pct": [run["finish_reason_rates_pct"]["length"] for run in runs],
            "per_run_repetition_rate_pct": [run["finish_reason_rates_pct"]["repetition"] for run in runs],
            "runs": [run["run"] for run in runs],
        }
    return output


def moving_average(values, window=5):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_cap_ecdf(all_rows, summaries, output):
    import fvstyle as fv

    fv.apply_rc(font="sans", fontsize=8)
    cap_palette = ("vcoral", "vteal", "vblue", "vorange", "vviolet", "vgreen", "vrose")
    cap_lengths = defaultdict(list)
    cap_runs = defaultdict(set)
    for run, rows in all_rows.items():
        cap = summaries[run]["response_cap_tokens"]
        cap_lengths[cap].extend(row["length"] for row in rows)
        cap_runs[cap].add(run)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.18)
    for cap in sorted(cap_lengths):
        lengths = np.sort(np.asarray(cap_lengths[cap], dtype=np.int64))
        y = np.arange(1, len(lengths) + 1) / len(lengths)
        color = fv.HUES[cap_palette[sorted(cap_lengths).index(cap) % len(cap_palette)]]
        ax.plot(
            lengths,
            y,
            color=color,
            lw=1.8,
            label=(
                f"{cap // 1024}K cap · n={len(lengths):,} · "
                f"median {np.quantile(lengths, 0.5, method='nearest') / 1024:.1f}K · "
                f"P90 {np.quantile(lengths, 0.9, method='nearest') / 1024:.1f}K · {len(cap_runs[cap])} runs"
            ),
        )
        ax.axvline(cap, color=color, ls="--", lw=0.8, alpha=0.65)
    ax.set_xlim(left=0, right=max(cap_lengths))
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Saved training response length (tokens)")
    ax.set_ylabel("Cumulative fraction of saved responses")
    ax.set_title("Training response-length distribution by configured cap", loc="left", weight="bold")
    ax.grid(color="#E3E7EA", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.text(
        0.5,
        0.035,
        "Each curve pools all currently saved raw responses for that training cap. Runs have"
        " unequal cache sizes, and many caches cover only selected outer steps.",
        ha="center",
        fontsize=7.2,
        color=fv.HUES["vgray"],
    )
    issues = fv.audit(fig, ignore=["print-fit"])
    if issues:
        print("Figure audit (training response ECDF):", issues)
    fig.savefig(output, dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=MIRROROPD_ROOT / "docs/paper/figures/exp/cap-study")
    parser.add_argument("--summary", type=Path, default=analysis_dir("cap_training_rollout_analysis") / "summary.json")
    args = parser.parse_args()
    runs = discover_runs()
    all_rows = {}
    for index, (name, (raw_dir, _)) in enumerate(runs.items(), start=1):
        all_rows[name] = read_run(name, raw_dir)
        print(
            f"Loaded training rollout cache {index}/{len(runs)}: {name} ({len(all_rows[name]):,} responses)", flush=True
        )
    summaries = {name: summarize_run(name, label, all_rows[name], raw_dir) for name, (raw_dir, label) in runs.items()}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": [
            "One saved response per gzip JSON file. Length is len(response_ids), checked"
            " against the full response_mask.",
            "Truncation rate is the fraction with finish_reason=length. Repetition rate is"
            " the fraction with finish_reason=repetition.",
            "Runs whose path contains TOP-D or microbench are excluded. Other discovered raw"
            " rollout caches are included, including partial caches.",
            "Pooled cap-group rates weight each saved response equally. Equal-run means weight each raw cache equally.",
        ],
        "n_raw_caches": len(summaries),
        "n_responses": sum(row["n_responses"] for row in summaries.values()),
        "cap_groups": summarize_cap_groups(summaries, all_rows),
        "runs": summaries,
    }
    args.summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with args.summary.with_name("cap_training_rollout_by_run.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "run",
            "label",
            "response_cap_tokens",
            "n_responses",
            "outer_steps",
            "mean_tokens",
            "median_tokens",
            "p90_tokens",
            "p95_tokens",
            "p99_tokens",
            "max_tokens",
            "truncation_rate_pct",
            "repetition_rate_pct",
            "truncated_response_token_mass_share_pct",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries.values():
            writer.writerow(
                {
                    "run": row["run"],
                    "label": row["label"],
                    "response_cap_tokens": row["response_cap_tokens"],
                    "n_responses": row["n_responses"],
                    "outer_steps": row["outer_steps"],
                    "mean_tokens": row["length_tokens"]["mean"],
                    "median_tokens": row["length_tokens"]["median"],
                    "p90_tokens": row["length_tokens"]["p90"],
                    "p95_tokens": row["length_tokens"]["p95"],
                    "p99_tokens": row["length_tokens"]["p99"],
                    "max_tokens": row["length_tokens"]["max"],
                    "truncation_rate_pct": row["finish_reason_rates_pct"]["length"],
                    "repetition_rate_pct": row["finish_reason_rates_pct"]["repetition"],
                    "truncated_response_token_mass_share_pct": row["truncated_response_token_mass_share_pct"],
                }
            )
    with args.summary.with_name("cap_training_rollout_by_outer.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "run",
            "training_response_cap_tokens",
            "outer_step",
            "n_responses",
            "mean_tokens",
            "p90_tokens",
            "truncation_rate_pct",
            "repetition_rate_pct",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries.values():
            for step in row["outer_step_metrics"]:
                writer.writerow(
                    {
                        "run": row["run"],
                        "training_response_cap_tokens": row["response_cap_tokens"],
                        "outer_step": step["outer_step"],
                        "n_responses": step["n"],
                        "mean_tokens": step["mean_tokens"],
                        "p90_tokens": step["p90_tokens"],
                        "truncation_rate_pct": step["truncation_rate_pct"],
                        "repetition_rate_pct": step["repetition_rate_pct"],
                    }
                )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_cap_ecdf(all_rows, summaries, args.output_dir / "training_length_ecdf.png")
    for name, summary in summaries.items():
        print(
            f"{name}: n={summary['n_responses']} cap={summary['response_cap_tokens']} "
            f"trunc={summary['finish_reason_rates_pct']['length']:.4f}% "
            f"rep={summary['finish_reason_rates_pct']['repetition']:.4f}% "
            f"mean={summary['length_tokens']['mean']:.2f} p90={summary['length_tokens']['p90']}"
        )
    print(f"Wrote {args.summary}")


if __name__ == "__main__":
    main()
