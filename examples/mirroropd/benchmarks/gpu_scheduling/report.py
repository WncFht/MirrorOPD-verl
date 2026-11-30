# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render compact comparisons from the scheduling laboratory's measured artifacts.

This does not select a production default. LR=0 actor timings support a steady
reuse-cycle cost estimate, not a completed production training throughput claim.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def cache_comparison(root, output):
    modes = ("replay-whole", "replay-single", "cached-single", "cached-cohort")
    labels = ("Whole, batch 2", "Replay, batch 1", "KV, batch 1", "KV cohort, batch 2")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    evidence = []
    for axis, tag, title in zip(axes, ("small", "large"), ("4B teacher", "30B-A3B teacher"), strict=True):
        for index, mode in enumerate(modes):
            values = []
            for repeat in (0, 1):
                case = root / f"{tag}-{mode}-r{repeat}"
                if not (case / "summary.json").exists():
                    continue
                summary = read(case / "summary.json")
                score = sum(e["end"] - e["start"] for e in read(case / "events.json") if e["phase"] == "score")
                evidence.append(dict(case=str(case), score_seconds=score, **summary))
                values.append(score)
            if len(values) != 2:
                continue
            axis.barh(index, values[1], color="#287D8E", height=0.6)
            axis.scatter(values[0], index, color="#D9933F", marker="D", s=36, zorder=3)
            axis.text(values[1], index + 0.25, f" {values[1]:.3f}s", ha="left", va="center", fontsize=9)
        axis.set(yticks=range(4), yticklabels=labels, xlabel="Scoring wall time (s)", title=title)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.18)
        axis.margins(x=0.22)
    axes[1].plot([], [], color="#287D8E", linewidth=8, label="Second pass")
    axes[1].scatter([], [], color="#D9933F", marker="D", label="First pass")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Identical 16 × 512 tokens | scoring only; excludes activation and final offload", fontsize=12)
    save(fig, output / "cache-scoring.png")
    (output / "cache-scoring.json").write_text(json.dumps(evidence, indent=2) + "\n")


def actor_comparison(roots, output):
    rows = []
    for root in roots:
        for path in root.glob("*/actor/summary.json"):
            actor = read(path)
            if "residency" not in actor:
                continue  # Incremental actor summaries have not completed handoff.
            case = path.parent.parent
            summary = read(case / "summary.json")
            medians = {}
            for flag in (False, True):
                values = [r["seconds"] for r in actor["records"] if not r["warmup"] and r["capture_statistics"] == flag]
                medians[str(flag)] = float(np.median(values)) if values else None
            estimate = None
            residency = actor.get("residency", {})
            staging = residency.get("activation_seconds", 0) + residency.get("finalize_seconds", 0)
            if all(value is not None for value in medians.values()):
                estimate = (
                    summary["activation_plus_collection_seconds"] + staging + medians["True"] + 15 * medians["False"]
                )
            statistics_off_estimate = (
                summary["activation_plus_collection_seconds"] + staging + 16 * medians["False"]
                if medians["False"] is not None
                else None
            )
            actor_exit = read(case / "actor-exit.json") if (case / "actor-exit.json").exists() else None
            actor_wall = actor_exit["ended"] - actor_exit["started"] if actor_exit else None
            rows.append(
                dict(
                    case=str(case),
                    config=actor["config"],
                    actor_cards=actor["world"],
                    applied_updates=sum(r["optimizer_step_applied"] for r in actor["records"]),
                    warm_median_seconds=medians,
                    actor_residency=residency,
                    actor_mode="reuse_block" if residency.get("resident_updates") else "per_update_offload",
                    estimated_reuse16_cycle_seconds=estimate,
                    estimated_reuse16_statistics_off_seconds=statistics_off_estimate,
                    estimate_definition=(
                        "collection activation+collection+actor staging+one warm statistics-on+15 warm statistics-off"
                    ),
                    actor_wall_seconds=actor_wall,
                    actor_non_update_wall_seconds=(
                        max(0, actor_wall - sum(r["seconds"] for r in actor["records"]))
                        if actor_wall is not None
                        else None
                    ),
                    observed_collection_plus_actor_wall_seconds=(
                        summary["activation_plus_collection_seconds"] + actor_wall if actor_wall is not None else None
                    ),
                    cold_constructor_and_transport_excluded_from_estimate=True,
                    production_weight_sync_not_measured=True,
                )
            )
    (output / "actor-cycles.json").write_text(json.dumps(rows, indent=2) + "\n")
    actor_cycle_plots(rows, output)
    reuse_cost_model(rows, output)
    return rows


def reuse_cost_model(rows, output):
    """Predict reuse crossovers from matched fixed-workload phase measurements.

    These are additive projections, not measurements at the projected reuse.
    Keep handoff and statistics protocols separate, and reject ambiguous groups.
    """
    import hashlib

    groups = {}
    for row in rows:
        cfg = row["config"]
        medians = row["warm_median_seconds"]
        if (
            row["actor_mode"] != "reuse_block"
            or row["applied_updates"] < 18
            or cfg.get("budget") is not None
            or cfg.get("chunk", 0) != 0
            or medians["False"] is None
        ):
            continue
        key = tuple(cfg.get(field) for field in ("student", "teacher", "batch", "cap", "actor_statistics", "handoff"))
        groups.setdefault(key, []).append(row)
    results = []
    for key, records in groups.items():
        cards = [r["actor_cards"] for r in records]
        if 8 not in cards or len(set(cards)) != len(cards) or len(cards) < 2:
            continue
        models = []
        for row in sorted(records, key=lambda r: r["actor_cards"], reverse=True):
            medians = row["warm_median_seconds"]
            slope = medians["False"]
            first = medians["True"] if medians["True"] is not None else slope
            intercept = row["estimated_reuse16_statistics_off_seconds"] - 16 * slope + first - slope
            models.append(
                dict(
                    case=row["case"],
                    actor_cards=row["actor_cards"],
                    intercept_seconds=intercept,
                    seconds_per_update=slope,
                    projected_cycle_seconds={str(n): intercept + n * slope for n in (1, 4, 16, 32)},
                    head_activation_recorded="head_activation_seconds" in row["actor_residency"],
                )
            )
        reference = models[0]
        for model in models[1:]:
            difference = model["seconds_per_update"] - reference["seconds_per_update"]
            crossing = (
                (reference["intercept_seconds"] - model["intercept_seconds"]) / difference if difference else None
            )
            model["crossing_with_actor8_reuse"] = crossing if crossing is not None and crossing >= 1 else None
        results.append(
            dict(
                workload=dict(
                    zip(("student", "teacher", "batch", "cap", "actor_statistics", "handoff"), key, strict=True)
                ),
                definition="T(N) = collection + block staging + first-statistics premium + N * warm update",
                measured_reuse_sweep=False,
                excludes="cold construction, transport, production weight sync; see head_activation_recorded",
                models=models,
            )
        )
        fig, axis = plt.subplots(figsize=(8, 4.3), constrained_layout=True)
        reuse = np.arange(1, 33)
        for model, color in zip(models, ("#287D8E", "#D9933F", "#8294B7", "#B25D67"), strict=False):
            axis.plot(
                reuse,
                model["intercept_seconds"] + reuse * model["seconds_per_update"],
                color=color,
                linewidth=2,
                label=f"Actor {model['actor_cards']} GPUs",
            )
        axis.set(xlabel="Reuse updates N", ylabel="Projected warm cycle (s)", xticks=[1, 4, 8, 16, 24, 32])
        axis.set_title(
            f"{Path(key[1]).parent.name} | batch{key[2]}, cap{key[3]}\n"
            "Additive phase model; projected points are not observed reuse runs",
            fontsize=10,
        )
        axis.grid(alpha=0.18)
        axis.legend(frameon=False)
        identity = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
        save(fig, output / f"reuse-model-{identity}.png")
    (output / "reuse-model.json").write_text(json.dumps(results, indent=2) + "\n")


def actor_cycle_plots(rows, output):
    """Compare only matching pair, workload and update-statistics protocol."""
    import hashlib
    import textwrap

    groups = {}
    for row in rows:
        cfg = row["config"]
        if row["applied_updates"] < 18 or row["actor_mode"] != "reuse_block":
            continue
        key = tuple(
            cfg.get(field) for field in ("student", "teacher", "batch", "cap", "budget", "chunk", "actor_statistics")
        )
        groups.setdefault(key, []).append(row)
    for key, records in groups.items():
        fig, axis = plt.subplots(figsize=(12, max(3.5, len(records) * 0.65)), constrained_layout=True)
        left = np.zeros(len(records))
        labels = ["\n".join(textwrap.wrap(Path(r["case"]).name, 36)) for r in records]
        components = [[], [], []]
        for row in records:
            case = read(Path(row["case"]) / "summary.json")
            residency, medians = row["actor_residency"], row["warm_median_seconds"]
            components[0].append(case["activation_plus_collection_seconds"])
            components[1].append(residency["activation_seconds"] + residency["finalize_seconds"])
            components[2].append(15 * medians["False"] + (medians["True"] or medians["False"]))
        for values, color, label in zip(
            components,
            ("#287D8E", "#8294B7", "#D9933F"),
            ("Collection + activation + handoff", "Actor block staging", "16 warm updates"),
            strict=True,
        ):
            axis.barh(labels, values, left=left, color=color, label=label)
            left += values
        for index, value in enumerate(left):
            axis.text(value, index, f" {value:.1f}s", va="center", fontsize=9)
        protocol = "16 stats-off updates" if key[-1] == "off" else "1 stats-on + 15 stats-off updates"
        axis.set_xlabel(f"Estimated warm reuse16 cycle (s) | {protocol}")
        axis.invert_yaxis()
        axis.margins(x=0.15)
        axis.grid(axis="x", alpha=0.18)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
        axis.set_title(
            f"{Path(key[0]).parent.name} → {Path(key[1]).parent.name} | batch{key[2]}, cap{key[3]}, B={key[4]}\n"
            "LR=0; excludes cold actor construction, file/TQ transport and production weight sync",
            fontsize=10,
        )
        identity = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
        save(fig, output / f"actor-cycle-{identity}.png")


def long_comparison(roots, output):
    rows = []
    for root in roots:
        rows.extend(read(root / "summary.json"))
    selected = [r for r in rows if r["config"]["batch"] == 64 and r["config"]["cap"] >= 2048]
    (output / "long-cases.json").write_text(json.dumps(selected, indent=2) + "\n")
    for tag in ("small", "large"):
        group = [r for r in selected if r["name"].startswith(tag)]
        if not group:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(14, max(4, len(group) * 0.3)), constrained_layout=True)
        for axis, field, title in zip(
            axes,
            ("activation_plus_collection_seconds", "generated_but_discarded_tokens", "peak_card_memory_gib"),
            ("Activation + collection + handoff (s)", "Generated but discarded tokens", "Peak device memory (GiB)"),
            strict=True,
        ):
            values = [r.get(field, r["seconds"]) for r in group]
            labels = [r["name"].removeprefix(tag + "-") for r in group]
            colors = ["#D9933F" if r["config"]["budget"] is not None else "#287D8E" for r in group]
            bars = axis.barh(labels, values, color=colors, height=0.65)
            axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
            axis.invert_yaxis()
            axis.set_xlabel(title)
            axis.grid(axis="x", alpha=0.18)
            axis.margins(x=0.2)
            if axis is not axes[0]:
                axis.set_yticklabels([])
        fig.suptitle(
            ("4B" if tag == "small" else "30B-A3B")
            + " teacher | batch64; compare within matching cap / temperature / budget",
            fontsize=12,
        )
        save(fig, output / f"long-{tag}.png")


def placement_comparison(roots, output, *, pairs=False):
    """Compare matching short Graph workloads; preserve both measured passes."""
    rows = [row | dict(analysis=str(root)) for root in roots for row in read(root / "summary.json")]
    groups = (("small", "4B teacher"), ("large", "30B-A3B teacher"))
    if pairs:
        groups = [(root.name, root.name) for root in roots]
        rows = [row | dict(name=Path(row["analysis"]).name + "-" + row["name"]) for row in rows]
    selected = []
    for row in rows:
        cfg = row["config"]
        if (
            row.get("cuda_graph", cfg.get("cuda_graph", False))
            and cfg["batch"] == 64
            and cfg["cap"] == 2048
            and cfg.get("ignore_eos")
            and not cfg.get("actor_steps")
            and not cfg.get("replay")
            and cfg.get("handoff", "release") == "release"
            and cfg.get("offload_policy", "legacy") == "legacy"
            and cfg.get("chunk_policy", "fixed") == "fixed"
            and cfg.get("budget") in (None, 512)
            and (cfg.get("budget") is None or cfg.get("chunk") == 512)
            and (cfg.get("budget") is not None or (cfg.get("stats_mode") == "labels" and not cfg.get("chunk")))
        ):
            selected.append(row)
    (output / "placement-cases.json").write_text(json.dumps(selected, indent=2) + "\n")
    for tag, title in groups:
        for stopping in (False, True):
            group = [
                r for r in selected if r["name"].startswith(tag) and (r["config"]["budget"] is not None) == stopping
            ]
            if not group:
                continue
            layouts = {}
            for row in group:
                cfg = row["config"]
                key = (cfg["placement"], cfg["teacher_count"], cfg.get("teacher_parallel", "fsdp"))
                layouts.setdefault(key, []).append(row)
            fig, axes = plt.subplots(1, 4, figsize=(15, max(3.6, len(layouts) * 0.48)), constrained_layout=True)
            labels = []
            for index, (key, records) in enumerate(layouts.items()):
                placement, count, parallel = key
                label = {
                    "phased": "Staged",
                    "resident_round": "Shared / round",
                    "resident_pipeline": "Shared / pipeline",
                    "split_pipeline": f"Split {8 - count}+{count}",
                }[placement]
                labels.append(f"{label} · {parallel}")
                for ax, field in zip(
                    axes,
                    (
                        "activation_plus_collection_seconds",
                        "peak_card_memory_gib",
                        "mean_util_percent",
                        "low_util_gpu_seconds",
                    ),
                    strict=True,
                ):
                    values = [r[field] for r in records]
                    median = float(np.median(values))
                    color = "#D9933F" if parallel == "replica" else "#287D8E"
                    ax.barh(index, median, height=0.6, color=color, alpha=0.85)
                    ax.errorbar(
                        median,
                        index,
                        xerr=[[median - min(values)], [max(values) - median]],
                        fmt="none",
                        ecolor="#354052",
                        capsize=3,
                    )
                    ax.text(max(values), index, f" {median:.1f}", va="center", fontsize=8)
            for ax, xlabel in zip(
                axes,
                (
                    "Activation + collection + handoff (s)",
                    "Collection peak device memory (GiB)",
                    "Collection mean NVML util (%)",
                    "Collection NVML ≤10% (GPU·s)",
                ),
                strict=True,
            ):
                ax.set(yticks=range(len(labels)), yticklabels=labels if ax is axes[0] else [], xlabel=xlabel)
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=0.15)
                ax.margins(x=0.25)
            subtitle = "chunk512, R budget512" if stopping else "whole responses, hidden labels only"
            fig.suptitle(
                f"{title} | 64 × 2048 cap | {subtitle}\n"
                "Bars: median; whiskers: observed range; cold model construction excluded",
                fontsize=12,
            )
            save(fig, output / f"placements-{tag}-{'stop' if stopping else 'labels'}.png")


def stopping_comparison(roots, output):
    """Keep sampler, cap, layout and offload fixed while varying check policy."""
    for root in roots:
        rows = []
        for row in read(root / "summary.json"):
            cfg = row["config"]
            if (
                cfg["batch"] == 64
                and cfg["cap"] == 2048
                and cfg.get("temperature") == 0
                and cfg.get("ignore_eos")
                and cfg["teacher_count"] == 8
                and cfg["placement"] == "resident_round"
                and cfg.get("teacher_parallel", "fsdp") == "fsdp"
                and cfg.get("offload_policy", "legacy") == "legacy"
                and cfg.get("native_session")
                and cfg.get("score_cache")
                and cfg.get("budget") in (128, 512, 2048)
                and not cfg.get("actor_steps")
            ):
                rows.append(row)
        if not rows:
            continue
        (output / f"stopping-{root.name}.json").write_text(json.dumps(rows, indent=2) + "\n")
        groups = {}
        for row in rows:
            cfg = row["config"]
            policy = cfg.get("chunk_policy", "fixed")
            label = "Adaptive 128–2048" if policy == "budget_rate" else f"Chunk {cfg['chunk']}"
            groups.setdefault(label, {}).setdefault(cfg["budget"], []).append(row)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for label, budgets in groups.items():
            x = sorted(budgets)
            values = (
                [np.median([r["activation_plus_collection_seconds"] for r in budgets[b]]) for b in x],
                [np.median([100 * r["retained_tokens"] / (64 * 2048) for r in budgets[b]]) for b in x],
                [np.median([r["generated_but_discarded_tokens"] for r in budgets[b]]) for b in x],
                [np.median([r["forwarded_tokens"] / max(1, r["generated_tokens"]) for r in budgets[b]]) for b in x],
            )
            for axis, y in zip(axes.flat, values, strict=True):
                axis.plot(x, y, marker="o", label=label)
        for axis, ylabel in zip(
            axes.flat,
            (
                "Activation + collection + handoff (s)",
                "Retained fraction of full cap (%)",
                "Generated but discarded tokens",
                "Scorer forwarded / generated tokens",
            ),
            strict=True,
        ):
            axis.set(
                xscale="log",
                xticks=(128, 512, 2048),
                xticklabels=("128", "512", "2048"),
                xlabel="R budget",
                ylabel=ylabel,
            )
            axis.grid(alpha=0.18)
        axes[0, 0].legend(frameon=False, fontsize=9)
        fig.suptitle(
            f"{root.name} | shared 8-card Graph | native sessions + scorer KV\n"
            "Scheduling cost only; raw HF policy proxy, not verified behavior expectations",
            fontsize=11,
        )
        save(fig, output / f"stopping-{root.name}.png")


def backend_comparison(eager, graph, output):
    """Keep fixed response counts and the same final offload state across backends."""
    datasets = [[row for path in eager for row in read(path / "summary.json")], read(graph / "summary.json")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), constrained_layout=True)
    evidence = []
    for column, tag in enumerate(("small", "large")):
        for row_index, cap in enumerate((2048, 16384)):
            axis = axes[row_index, column]
            for backend, records in enumerate(datasets):
                group = [
                    r
                    for r in records
                    if r["name"].startswith(tag)
                    and r["config"]["placement"] == "resident_round"
                    and r["config"]["cap"] == cap
                    and r["config"]["batch"] == 64
                    and r["config"].get("stats_mode") == "labels"
                    and r["config"].get("ignore_eos")
                    and r["config"]["budget"] is None
                ]
                if not group:
                    continue
                chosen = next((r for r in group if r["name"].endswith("-r1")), group[-1])
                evidence.append(dict(backend=("eager", "graph")[backend], **chosen))
                stage = chosen["stage_seconds"]
                generate, score = stage.get("generation", 0), stage.get("score", 0)
                total = chosen["activation_plus_collection_seconds"]
                left = 0
                for value, color, label in (
                    (generate, "#287D8E", "Decode"),
                    (score, "#D9933F", "Teacher hidden"),
                    (total - generate - score, "#8294B7", "Activation / handoff / other"),
                ):
                    axis.barh(backend, value, left=left, height=0.52, color=color, label=label)
                    left += value
                axis.text(total, backend, f" {total:.1f}s", va="center", fontsize=10)
            axis.set(
                yticks=[0, 1],
                yticklabels=["Eager", "Decode Graph"],
                xlabel="Activation + collection + handoff (s)",
                title=f"{'4B' if tag == 'small' else '30B-A3B'} teacher · 64 × {cap:,} tokens",
            )
            axis.invert_yaxis()
            axis.margins(x=0.18)
            axis.grid(axis="x", alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], loc="outside lower center", ncol=3, frameon=False)
    save(fig, output / "decode-backends.png")
    (output / "decode-backends.json").write_text(json.dumps(evidence, indent=2) + "\n")


def offload_comparison(root, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), constrained_layout=True)
    evidence = []
    for column, tag in enumerate(("small", "large")):
        for row, count in enumerate((8, 1)):
            axis = axes[row, column]
            alias = (root / f"{tag}-scorer{count}-mirror").exists()
            modes = ("mirror", "alias0", "alias1") if alias else ("legacy", "mirror0", "mirror1")
            labels = (
                ["CPU image", "CPU storage reuse, first", "CPU storage reuse, repeat"]
                if alias
                else ["D2H", "CPU image, first", "CPU image, repeat"]
            )
            for index, mode in enumerate(modes):
                case = root / f"{tag}-scorer{count}-{mode}"
                if not (case / "summary.json").exists():
                    continue
                events = read(case / "events.json")
                seconds = sum(e["end"] - e["start"] for e in events if e["phase"] == "handoff_scorer_offload")
                evidence.append(dict(case=str(case), handoff_scorer_seconds=seconds, config=read(case / "config.json")))
                axis.barh(index, seconds, height=0.6, color="#D9933F" if index == 0 else "#287D8E")
                axis.text(seconds, index, f" {seconds:.2f}s", va="center", fontsize=10)
            axis.set(
                yticks=range(3),
                yticklabels=labels,
                xlabel="Scorer offload / restore CPU state (s)",
                title=f"{'4B' if tag == 'small' else '30B-A3B'} · {count} scorer card{'s' if count > 1 else ''}",
            )
            axis.invert_yaxis()
            axis.margins(x=0.22)
            axis.grid(axis="x", alpha=0.15)
    fig.suptitle("Teacher offload policy | includes unchanged student offload; scoring excluded", fontsize=12)
    save(fig, output / "frozen-offload.png")
    (output / "frozen-offload.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--actor", type=Path, action="append", default=[])
    parser.add_argument("--analysis", type=Path, action="append", default=[])
    parser.add_argument("--placements", type=Path, action="append", default=[])
    parser.add_argument("--pair-analysis", type=Path, action="append", default=[])
    parser.add_argument("--backend-eager", type=Path, action="append", default=[])
    parser.add_argument("--backend-graph", type=Path)
    parser.add_argument("--offload", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cache:
        cache_comparison(args.cache, args.output)
    actor_comparison(args.actor, args.output)
    if args.analysis:
        long_comparison(args.analysis, args.output)
    if args.placements:
        placement_comparison(args.placements, args.output)
    if args.pair_analysis:
        placement_comparison(args.pair_analysis, args.output, pairs=True)
        stopping_comparison(args.pair_analysis, args.output)
    if args.backend_eager and args.backend_graph:
        backend_comparison(args.backend_eager, args.backend_graph, args.output)
    if args.offload:
        offload_comparison(args.offload, args.output)


if __name__ == "__main__":
    main()
