# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-cache, per-method response-length weighting audit for saved rollouts.

Ledger: one row is one saved training response. The token-mean coefficient of
response i is proportional to its valid response length T_i. Cache-level
summaries are descriptive and are not independent-seed estimates.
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

FAMILY_ORDER = ("RKL", "S0", "EMA", "R512", "FixedCap", "FKL", "FKL→RKL", "EOPD", "TV", "TopQ-Rescue")
LENGTH_BINS = (0, 1024, 2048, 4096, 7168, 8192, 12288, 16384, 20480, 24576, 28672, 32768)


def family_for(name):
    # Classify from the experiment leaf, not a parent directory. Parent run
    # names such as qwen-ema-sweep can contain unrelated S0/RKL siblings.
    parts = Path(name).parts
    experiment = parts[-3] if len(parts) >= 3 else parts[-1]
    lowered = experiment.lower()
    if "topq" in lowered:
        return "TopQ-Rescue"
    if "fkl-to-rkl" in lowered:
        return "FKL→RKL"
    if "s0" in lowered:
        return "S0"
    if "ema" in lowered:
        return "EMA"
    if "r512" in lowered:
        return "R512"
    if "fixedcap" in lowered or "fixed-cap" in lowered:
        return "FixedCap"
    if "tv" in lowered:
        return "TV"
    if "eopd" in lowered:
        return "EOPD"
    if "fkl" in lowered:
        return "FKL"
    return "RKL"


def discover_caches():
    """Find current and archived failed raw-rollout directories."""
    found = {}
    for raw_dir in sorted(models_root().glob("*/rollouts*/raw")):
        if next(raw_dir.rglob("*.json.gz"), None) is None:
            continue
        name = f"models/{raw_dir.relative_to(models_root())}"
        found[name] = raw_dir
    for raw_dir in sorted((REPO_ROOT / "runs").glob("*/*/rollouts*/raw")):
        name_lower = str(raw_dir).lower()
        if "topd" in name_lower or "microbench" in name_lower:
            continue
        if next(raw_dir.rglob("*.json.gz"), None) is None:
            continue
        name = f"runs/{raw_dir.relative_to(REPO_ROOT / 'runs')}"
        found[name] = raw_dir
    if not found:
        raise FileNotFoundError("No raw rollout caches found")
    return found


def read_cache(cache_name, raw_dir):
    files = sorted(raw_dir.rglob("*.json.gz"))

    def read_one(path):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            row = json.load(handle)
        length = len(row["response_ids"])
        if length != len(row["response_mask"]) or sum(row["response_mask"]) != length:
            raise ValueError(f"Unexpected response mask in {path}")
        reason = row["finish_reason"]
        if reason not in {"stop", "length", "repetition"}:
            raise ValueError(f"Unexpected finish reason {reason!r} in {path}")
        cap = int(row["configured_sampling"]["response_length"])
        if length > cap:
            raise ValueError(f"Response exceeds cap in {path}")
        return length, cap, reason

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(read_one, files))
    caps = {row[1] for row in rows}
    if len(caps) != 1:
        raise ValueError(f"Mixed caps in {cache_name}: {sorted(caps)}")
    return rows, caps.pop()


def quantile(sorted_lengths, q):
    return int(sorted_lengths[round((len(sorted_lengths) - 1) * q)])


def length_metrics(lengths, cap):
    values = np.asarray(lengths, dtype=np.float64)
    ordered = np.sort(values)
    n = len(values)
    total = float(values.sum())
    order_desc = np.argsort(values)[::-1]
    top_decile_count = int(np.ceil(0.1 * n))
    size_biased_mean = float(np.square(values).sum() / total)
    return {
        "n_responses": n,
        "mean_tokens": float(values.mean()),
        "median_tokens": quantile(ordered, 0.5),
        "p90_tokens": quantile(ordered, 0.9),
        "p95_tokens": quantile(ordered, 0.95),
        "p99_tokens": quantile(ordered, 0.99),
        "max_tokens": int(ordered[-1]),
        "size_biased_mean_tokens": size_biased_mean,
        "size_biased_mean_ratio": float(size_biased_mean / values.mean()),
        "top_decile_token_mass_share_pct": float(100 * values[order_desc[:top_decile_count]].sum() / total),
        "effective_sequence_weight_fraction": float(total * total / (n * np.square(values).sum())),
        "cap_to_mean_coefficient": float(cap / values.mean()),
        "p90_coefficient": float(np.quantile(values, 0.9, method="nearest") / values.mean()),
        "p95_coefficient": float(np.quantile(values, 0.95, method="nearest") / values.mean()),
        "length_histogram": {
            f"{lower}-{upper}": int(np.count_nonzero((values >= lower) & (values < upper)))
            for lower, upper in zip(LENGTH_BINS[:-1], LENGTH_BINS[1:], strict=True)
        },
    }


def summarize_cache(name, raw_dir, rows, cap):
    lengths = [row[0] for row in rows]
    reasons = Counter(row[2] for row in rows)
    n = len(rows)
    result = length_metrics(lengths, cap)
    result.update(
        {
            "cache": name,
            "family": family_for(name),
            "response_cap_tokens": cap,
            "source_path": str(raw_dir),
            "finish_reason_counts": {key: reasons.get(key, 0) for key in ("stop", "length", "repetition")},
            "truncation_rate_pct": 100 * reasons["length"] / n,
            "repetition_rate_pct": 100 * reasons["repetition"] / n,
            "truncated_token_mass_share_pct": 100 * sum(row[0] for row in rows if row[2] == "length") / sum(lengths),
        }
    )
    return result


def aggregate_groups(cache_rows, all_rows):
    grouped = defaultdict(list)
    for name, summary in cache_rows.items():
        grouped[(summary["family"], summary["response_cap_tokens"])].append(name)
    groups = {}
    for (family, cap), names in sorted(grouped.items(), key=lambda item: (FAMILY_ORDER.index(item[0][0]), item[0][1])):
        rows = [row for name in names for row in all_rows[name]]
        lengths = [row[0] for row in rows]
        reasons = Counter(row[2] for row in rows)
        summary = length_metrics(lengths, cap)
        n = len(rows)
        summary.update(
            {
                "family": family,
                "response_cap_tokens": cap,
                "n_caches": len(names),
                "cache_names": names,
                "truncation_rate_pct": 100 * reasons["length"] / n,
                "repetition_rate_pct": 100 * reasons["repetition"] / n,
                "equal_cache_mean_truncation_rate_pct": float(
                    np.mean([cache_rows[name]["truncation_rate_pct"] for name in names])
                ),
                "equal_cache_mean_repetition_rate_pct": float(
                    np.mean([cache_rows[name]["repetition_rate_pct"] for name in names])
                ),
                "truncated_token_mass_share_pct": 100
                * sum(row[0] for row in rows if row[2] == "length")
                / sum(lengths),
            }
        )
        groups[f"{family}|{cap}"] = summary
    return groups


def plot_family_cap_metrics(groups, output):
    import fvstyle as fv

    fv.apply_rc(font="sans", fontsize=9)
    cap_palette = {4096: "vcoral", 7168: "vteal", 16384: "vblue"}
    families = list(FAMILY_ORDER)
    x_for = {family: i for i, family in enumerate(families)}
    metrics = (
        ("size_biased_mean_ratio", "Length-weight amplification", "×", 1.0),
        ("top_decile_token_mass_share_pct", "Token mass from longest 10%", "%", 10.0),
        ("truncation_rate_pct", "Responses reaching training cap", "%", None),
        ("repetition_rate_pct", "Repetition-stop responses", "%", None),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.19, hspace=0.40, wspace=0.20)
    available_caps = sorted({int(row["response_cap_tokens"]) for row in groups.values()})
    cap_offsets = {cap: (index - (len(available_caps) - 1) / 2) * 0.22 for index, cap in enumerate(available_caps)}
    for ax, (key, title, unit, reference) in zip(axes.flat, metrics, strict=True):
        for cap in available_caps:
            selected = [row for row in groups.values() if int(row["response_cap_tokens"]) == cap]
            xs = [x_for[row["family"]] + cap_offsets[cap] for row in selected]
            ys = [row[key] for row in selected]
            ax.scatter(
                xs,
                ys,
                s=56,
                color=fv.HUES[cap_palette[cap]],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
                label=(f"{cap // 1024}K training cap" if ax is axes[0, 0] else "_nolegend_"),
            )
            for x, value in zip(xs, ys, strict=True):
                if key == "repetition_rate_pct" and value < 0.05:
                    continue
                label = f"{value:.2f}×" if unit == "×" else f"{value:.1f}%"
                ax.annotate(
                    label,
                    (x, value),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color=fv.NEUTRALS["vink"],
                )
        if reference is not None:
            ax.axhline(reference, color=fv.NEUTRALS["vmist"], lw=1.0, ls="--", zorder=1)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(range(len(families)), families, rotation=18, ha="right")
        ax.set_xlim(-0.5, len(families) - 0.5)
        ax.margins(y=0.14)
        ax.grid(axis="y", color="#E3E7EA", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel(unit)
    fig.legend(frameon=False, ncol=len(available_caps), loc="upper center", bbox_to_anchor=(0.63, 0.98))
    fig.text(
        0.5,
        0.045,
        "Each point pools saved responses within a method × cap group. R512 and FixedCap"
        " have no training raw cache. Cache sizes are unequal and some caches are partial."
        " Dashed lines show equal-response references.",
        ha="center",
        fontsize=8,
        color=fv.NEUTRALS["baseline"],
    )
    issues = fv.audit(fig, ignore=["print-fit", "facet-ylim-mismatch"])
    if issues:
        print("Figure audit (per-method response length bias):", issues)
    fig.savefig(output, dpi=350)
    plt.close(fig)


def summarize_eval_families(output_dir):
    """Join the established 24K replay cohort with run-level repetition rates."""
    score_dir = analysis_dir("cap_controlled_score_analysis")
    group_data = json.loads((score_dir / "group_summary.json").read_text())
    score_data = json.loads((score_dir / "summary.json").read_text())
    grouped = defaultdict(list)
    for run_name, row in group_data["runs"].items():
        if run_name.lower().startswith("topd-"):
            continue
        grouped[row["family"]].append((row, score_data["models"].get(run_name, {}).get("Math5", {})))
    report = {}
    for family, rows in sorted(grouped.items()):
        means = lambda key, rows=rows: float(np.mean([row[key] for row, _ in rows]))
        bin_names = rows[0][0]["correct_mass_bins_pp"]
        report[family] = {
            "n_runs": len(rows),
            "mean_accuracy_16k_pct": means("accuracy_16k"),
            "mean_accuracy_24k_pct": means("accuracy_24k"),
            "mean_late_clean_correct_pp": means("late_clean_correct_pp"),
            "mean_mean_tokens_k": means("mean_tokens_k"),
            "mean_cap_hit_24k_pct": means("cap_hit_24k_pct"),
            "mean_repetition_24k_pct": float(np.mean([metrics["repetition"] * 100 for _, metrics in rows if metrics])),
            "n_repetition_runs": sum(bool(metrics) for _, metrics in rows),
            "mean_correct_mass_bins_pp": {
                key: float(np.mean([row["correct_mass_bins_pp"][key] for row, _ in rows])) for key in bin_names
            },
        }
    (output_dir / "evaluation_by_family.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = (
        "family",
        "n_runs",
        "mean_accuracy_16k_pct",
        "mean_accuracy_24k_pct",
        "mean_late_clean_correct_pp",
        "mean_mean_tokens_k",
        "mean_cap_hit_24k_pct",
        "mean_repetition_24k_pct",
        "n_repetition_runs",
    )
    with (output_dir / "evaluation_by_family.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for family, row in report.items():
            writer.writerow({key: family if key == "family" else row[key] for key in fields})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=analysis_dir("cap_method_bias_analysis"))
    parser.add_argument("--figure-dir", type=Path, default=MIRROROPD_ROOT / "docs/paper/figures/exp/cap-study")
    args = parser.parse_args()
    caches = discover_caches()
    all_rows = {}
    cache_summaries = {}
    for index, (name, path) in enumerate(caches.items(), start=1):
        rows, cap = read_cache(name, path)
        all_rows[name] = rows
        cache_summaries[name] = summarize_cache(name, path, rows, cap)
        print(f"Loaded {index}/{len(caches)} {name}: {len(rows):,} responses", flush=True)
    groups = aggregate_groups(cache_summaries, all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_families = summarize_eval_families(args.output_dir)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": [
            "One observation is one saved generated response. T is len(response_ids),"
            " verified against the full response_mask.",
            "Under token-mean, a response's scalar mean-loss coefficient relative to"
            " sequence-equal weighting is T_i divided by the batch mean length.",
            "size_biased_mean_ratio equals E[T^2]/E[T]^2 and quantifies response-length bias"
            " in token-proportional sampling.",
            "effective_sequence_weight_fraction is (sum T)^2/(N sum T^2), an effective"
            " fraction for scalar response coefficients, not parameter gradients.",
            "Cap-hit and repetition rates use saved finish_reason. TOP-D and microbench"
            " caches are excluded. Failed/partial caches are included when raw response files remain.",
        ],
        "n_caches": len(cache_summaries),
        "n_responses": sum(row["n_responses"] for row in cache_summaries.values()),
        "caches": cache_summaries,
        "family_cap_groups": groups,
        "evaluation_family_summary_path": "evaluation_by_family.json",
        "n_evaluation_families": len(eval_families),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fields = (
        "cache",
        "family",
        "response_cap_tokens",
        "n_responses",
        "mean_tokens",
        "median_tokens",
        "p90_tokens",
        "p95_tokens",
        "size_biased_mean_ratio",
        "top_decile_token_mass_share_pct",
        "effective_sequence_weight_fraction",
        "truncation_rate_pct",
        "repetition_rate_pct",
        "truncated_token_mass_share_pct",
    )
    with (args.output_dir / "by_cache.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cache_summaries.values():
            writer.writerow({key: row[key] for key in fields})
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    plot_family_cap_metrics(groups, args.figure_dir / "training_length_bias_by_method.png")
    print(f"Wrote {len(cache_summaries)} caches, {report['n_responses']:,} responses, {len(groups)} family-cap groups")


if __name__ == "__main__":
    main()
