# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute fixed-S0-success readouts and render audited LR diagnostics.

Semantic ledger for the figures
* One point is a u160 checkpoint's final-layer AUC change relative to S0.
* AUC is an example-ranking measure for the S0 sample-0 success label.
* FKL uses coral circles and RKL uses teal squares in the main forest plot.
* Error bars are class-stratified test-set bootstrap intervals with fitted
  readouts held fixed. They do not represent training-seed uncertainty.
* In the panel sensitivity plot, each line follows one FKL checkpoint while
  the fit/test sample design changes.

Input records are frozen S0 responses scored once. Model representations are
recomputed from the same prompt or prompt-plus-prefix tokens for each model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from examples.mirroropd import paths

FV_MPL = paths.REPO_ROOT.parent / "dotfiles/.agents/skills/figure-viz/assets/mpl"
if not (FV_MPL / "fvstyle.py").is_file():
    FV_MPL = paths.REPO_ROOT.parent / "antigravity/gemini/config/skills/figure-viz/assets/mpl"
sys.path.insert(0, str(FV_MPL.resolve()))
import fvstyle as fv  # noqa: E402

TASKS = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")
LAYERS = (0, 7, 14, 20, 27)
SEED = 20261215
DEFAULT_SOURCE = paths.analyses_root() / "lr-plateau-20261214/readout-630"
DOCS_ROOT = paths.MIRROROPD_ROOT / "docs/experiments/learning-signal/loss-gradient"
DEFAULT_DATA = DOCS_ROOT / "data/lr-readout-2026-12-15"
DEFAULT_FIGURES = DOCS_ROOT / "figures"

MODEL_ORDER = (
    "fkl1e6u160",
    "fkl3e6u160",
    "fkl1e5u160",
    "fkl1e4u160",
    "rkl1e6u160",
    "rkl2e6u160",
    "rkl3e6u160",
)
MODEL_LABELS = {
    "fkl1e6u160": "FKL 1e-6",
    "fkl3e6u160": "FKL 3e-6",
    "fkl1e5u160": "FKL 1e-5",
    "fkl1e4u160": "FKL 1e-4",
    "rkl1e6u160": "RKL 1e-6",
    "rkl2e6u160": "RKL 2e-6",
    "rkl3e6u160": "RKL 3e-6",
}
SUBSET_IDS = {
    "AMC23": {"all630": None, "hash150": None},
    "AIME24": {"all630": None, "hash150": None},
    "AIME25": {"all630": None, "hash150": None},
    "AIME26": {"all630": None, "hash150": None},
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def load_records(source: Path) -> tuple[dict, dict, dict]:
    settings = json.loads((source / "settings.json").read_text())
    rows = read_jsonl(source / "heldout.jsonl")
    records = {(r["model"], r["subset"], r["view"], int(r["layer"]), r["mode"], r["task"]): r for r in rows}
    required_models = {"s0", *MODEL_ORDER}
    actual_models = {r["model"] for r in rows}
    if actual_models != required_models:
        raise ValueError(f"Unexpected model roster {sorted(actual_models)}")
    for name in required_models:
        identity = settings["models"].get(name)
        if identity is None or int(identity["samples"]) != 630:
            raise ValueError(f"Missing 630-sample model identity for {name}")
    for task in TASKS[1:]:
        record = records["s0", "hash150", "prompt", 27, "cross_task", task]
        ids = set(record["ids"])
        if len(ids) != 30:
            raise ValueError(f"Expected 30 hash-selected IDs for {task}")
        SUBSET_IDS[task]["hash150"] = ids
    return settings, records, {"settings": source / "settings.json", "heldout": source / "heldout.jsonl"}


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("AUC needs both label classes")
    wins = (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
    return float(wins.mean())


def fold_auc(labels: np.ndarray, scores: np.ndarray, folds: np.ndarray) -> float:
    values = [auc(labels[folds == fold], scores[folds == fold]) for fold in np.unique(folds)]
    return float(np.mean(values))


def paired_bootstrap(
    labels: np.ndarray,
    scores: np.ndarray,
    reference: np.ndarray,
    folds: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap labels within each class and evaluation fold with fixed scores."""
    rng = np.random.default_rng(seed)
    values = np.zeros((draws, 2), dtype=float)
    split_values = np.unique(folds)
    for fold in split_values:
        positive = np.flatnonzero((labels == 1) & (folds == fold))
        negative = np.flatnonzero((labels == 0) & (folds == fold))
        if not len(positive) or not len(negative):
            raise ValueError("Each resampled fold requires both label classes")
        pos_draw = rng.multinomial(len(positive), np.full(len(positive), 1 / len(positive)), size=draws)
        neg_draw = rng.multinomial(len(negative), np.full(len(negative), 1 / len(negative)), size=draws)
        for column, prediction in enumerate((scores, reference)):
            wins = (prediction[positive, None] > prediction[None, negative]) + 0.5 * (
                prediction[positive, None] == prediction[None, negative]
            )
            values[:, column] += ((pos_draw @ wins) * neg_draw).sum(1) / (
                len(positive) * len(negative) * len(split_values)
            )
    return values[:, 0], values[:, 0] - values[:, 1]


def arrays(record: dict, indices: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    labels = np.asarray(record["labels"], dtype=int)
    scores = np.asarray(record["scores"], dtype=float)
    folds = np.asarray(record["folds"], dtype=int)
    ids = np.asarray(record["ids"], dtype=str)
    if indices is not None:
        labels, scores, folds, ids = labels[indices], scores[indices], folds[indices], ids[indices]
    if not np.isfinite(scores).all() or (labels < 0).any() or (labels > 1).any():
        raise ValueError("Invalid readout predictions or labels")
    return labels, scores, folds, ids


def select_hash_indices(record: dict, task: str) -> np.ndarray:
    _, _, _, ids = arrays(record)
    keep = SUBSET_IDS[task]["hash150"]
    indices = np.asarray([i for i, qid in enumerate(ids) if qid in keep], dtype=int)
    if len(indices) != 30 or len(set(ids[indices])) != 30:
        raise ValueError(f"Hash panel mismatch for {task}")
    return indices


def measurement(
    records: dict,
    model: str,
    view: str,
    mode: str,
    design: str,
    *,
    draws: int,
) -> dict:
    """Summarize equal-task AUC and paired bootstrap at final hidden layer."""
    candidate_subset = (
        "hash150" if design == "hash_test_fit30" or mode == "within_task" and design == "hash150" else "all630"
    )
    reference_subset = candidate_subset
    tasks = TASKS if mode == "within_task" else TASKS[1:]
    task_values = []
    bootstrap_delta = np.zeros(draws)
    bootstrap_auc = np.zeros(draws)
    positives, counts = [], []
    for task in tasks:
        candidate = records[model, candidate_subset, view, 27, mode, task]
        reference = records["s0", reference_subset, view, 27, mode, task]
        candidate_indices = reference_indices = None
        if design == "hash_test_fit500":
            if mode != "cross_task":
                raise ValueError("500-example fit sensitivity is cross-task only")
            candidate_indices = select_hash_indices(candidate, task)
            reference_indices = select_hash_indices(reference, task)
        cy, cp, cf, ci = arrays(candidate, candidate_indices)
        ry, rp, rf, ri = arrays(reference, reference_indices)
        if not np.array_equal(cy, ry) or not np.array_equal(cf, rf) or not np.array_equal(ci, ri):
            raise ValueError(f"Candidate/reference sample mismatch for {model}/{view}/{mode}/{task}")
        point = fold_auc(cy, cp, cf)
        base = fold_auc(ry, rp, rf)
        task_values.append((task, point, base, len(cy), int(cy.sum())))
        candidate_draw, delta_draw = paired_bootstrap(
            cy,
            cp,
            rp,
            cf,
            draws=draws,
            seed=SEED + TASKS.index(task),
        )
        bootstrap_auc += candidate_draw / len(tasks)
        bootstrap_delta += delta_draw / len(tasks)
        counts.append(len(cy))
        positives.append(int(cy.sum()))
    candidate_auc = float(np.mean([row[1] for row in task_values]))
    reference_auc = float(np.mean([row[2] for row in task_values]))
    auc_lo, auc_hi = np.quantile(bootstrap_auc, [0.025, 0.975])
    delta_lo, delta_hi = np.quantile(bootstrap_delta, [0.025, 0.975])
    method = model[:3] if model != "s0" else "reference"
    if mode == "cross_task":
        train_n = 30 if design == "hash_test_fit30" else 500
    else:
        train_n = "nested CV"
    return {
        "model": model,
        "model_label": "S0" if model == "s0" else MODEL_LABELS[model],
        "objective": method.upper(),
        "view": view,
        "mode": mode,
        "design": design,
        "layer": 27,
        "train_math_n": train_n,
        "evaluation_n": sum(counts),
        "positive_by_task": ";".join(f"{task}={count}" for task, count in zip(tasks, positives, strict=True)),
        "auc": candidate_auc,
        "auc_lo": float(auc_lo),
        "auc_hi": float(auc_hi),
        "s0_auc": reference_auc,
        "delta_auc": candidate_auc - reference_auc,
        "delta_auc_lo": float(delta_lo),
        "delta_auc_hi": float(delta_hi),
        "draws": draws,
        "ci_scope": "fixed predictions; class-stratified bootstrap within task and fold",
        "by_task": task_values,
    }


def build_summary(records: dict, *, draws: int) -> tuple[list[dict], list[dict]]:
    summaries, by_task = [], []
    for model in MODEL_ORDER:
        for view in ("prompt", "prefix"):
            for design in ("all630", "hash_test_fit500", "hash_test_fit30"):
                row = measurement(records, model, view, "cross_task", design, draws=draws)
                summaries.append(row)
                for task, value, base, count, positives in row.pop("by_task"):
                    by_task.append(
                        {
                            "model": model,
                            "objective": row["objective"],
                            "view": view,
                            "mode": "cross_task",
                            "design": design,
                            "layer": 27,
                            "task": task,
                            "n": count,
                            "positives": positives,
                            "auc": value,
                            "s0_auc": base,
                            "delta_auc": value - base,
                        }
                    )
            for design in ("all630", "hash150"):
                row = measurement(records, model, view, "within_task", design, draws=draws)
                summaries.append(row)
                for task, value, base, count, positives in row.pop("by_task"):
                    by_task.append(
                        {
                            "model": model,
                            "objective": row["objective"],
                            "view": view,
                            "mode": "within_task",
                            "design": design,
                            "layer": 27,
                            "task": task,
                            "n": count,
                            "positives": positives,
                            "auc": value,
                            "s0_auc": base,
                            "delta_auc": value - base,
                        }
                    )
    return summaries, by_task


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    keys = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in keys} for row in rows)


def clean_rows(rows: list[dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if key != "by_task"} for row in rows]


def validate_against_source(source: Path, summaries: list[dict], *, draws: int) -> bool:
    source_settings = json.loads((source / "settings.json").read_text())
    reference = {
        (row["model"], row["subset"], row["view"], row["mode"]): row
        for row in csv.DictReader((source / "summary.csv").open())
        if row["layer"] == "27"
    }
    checks = 0
    compare_intervals = draws == int(source_settings["draws"])
    metrics = ["auc", "s0_auc", "delta_auc"]
    if compare_intervals:
        metrics.extend(("auc_lo", "auc_hi", "delta_auc_lo", "delta_auc_hi"))
    for row in summaries:
        if row["design"] not in ("all630", "hash_test_fit30", "hash150"):
            continue
        subset = "all630" if row["design"] == "all630" else "hash150"
        original = reference[row["model"], subset, row["view"], row["mode"]]
        for metric in metrics:
            if not math.isclose(row[metric], float(original[metric]), abs_tol=1e-12):
                raise ValueError(
                    f"{metric} mismatch with source summary for {row['model']}/{row['design']}/{row['view']}"
                )
        checks += 1
    if checks != 56:
        raise ValueError(f"Expected 56 reference checks, got {checks}")
    return compare_intervals


def render_forest(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    theme = fv.apply_rc("paper", font="sans", fontsize=8.5)
    colors = {"FKL": fv.HUES["vcoral"], "RKL": fv.HUES["vteal"]}
    markers = {"FKL": "o", "RKL": "s"}
    panels = (
        ("cross_task", "prompt", "Cross-task · prompt-only", "MATH-500 fit, 130 held-out examples"),
        ("cross_task", "prefix", "Cross-task · 16-token prefix", "MATH-500 fit, 130 held-out examples"),
        ("within_task", "prompt", "Within-task CV · prompt-only", "Nested task-stratified CV, n=630"),
        ("within_task", "prefix", "Within-task CV · 16-token prefix", "Nested task-stratified CV, n=630"),
    )
    model_order = list(MODEL_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.5), sharex=True, constrained_layout=False)
    for ax, (mode, view, title, subtitle) in zip(axes.flat, panels, strict=True):
        selected = [r for r in rows if r["design"] == "all630" and r["mode"] == mode and r["view"] == view]
        for objective in ("FKL", "RKL"):
            group = sorted(
                (row for row in selected if row["objective"] == objective),
                key=lambda row: model_order.index(row["model"]),
            )
            center = np.asarray([row["delta_auc"] for row in group])
            xerr = np.asarray(
                [center - [row["delta_auc_lo"] for row in group], [row["delta_auc_hi"] for row in group] - center]
            )
            ax.errorbar(
                center,
                [model_order.index(row["model"]) for row in group],
                xerr=xerr.astype(float),
                fmt=markers[objective],
                color=colors[objective],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=5,
                capsize=2.2,
                elinewidth=1.0,
                linestyle="none",
                label=objective,
                zorder=3,
            )
        ax.axvline(0, color=fv.HUES["vgray"], linestyle="--", linewidth=0.9, zorder=1)
        ax.set_title(f"{title}\n{subtitle}", pad=7)
        ax.set_yticks(np.arange(len(model_order)), [MODEL_LABELS[name] for name in model_order])
        ax.invert_yaxis()
        ax.set_xlim(-0.17, 0.17)
        ax.set_xlabel("ΔAUC vs S0")
        fv.apply_frame(ax, theme.frame)
        fv.apply_grid(ax, theme.grid)
    axes[0, 0].set_ylabel("u160 checkpoint")
    axes[1, 0].set_ylabel("u160 checkpoint")
    legend = [
        plt.Line2D([], [], color=colors[name], marker=markers[name], linestyle="none", label=name, markersize=5)
        for name in ("FKL", "RKL")
    ]
    fig.legend(handles=legend, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    fig.text(
        0.5,
        0.012,
        "95% class-stratified bootstrap intervals condition on fitted readouts. One training seed.",
        ha="center",
        va="bottom",
        fontsize=7,
        color=fv.HUES["vgray"],
    )
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.10, top=0.88, wspace=0.26, hspace=0.42)
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["print-fit"])
    fv.save(fig, "lr-u160-linear-readout-auc-20261215", output, formats=["png", "pdf", "svg"], close=False)
    plt.close(fig)
    audit_path = output / "lr-u160-linear-readout-auc-20261215.audit.txt"
    audit_path.write_text(f"points={len(rows)}\naudit_issues={len(problems)}\n" + "".join(f"{p}\n" for p in problems))
    if problems:
        raise RuntimeError("Figure audit failed: " + "; ".join(problems))


def render_sensitivity(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    theme = fv.apply_rc("paper", font="sans", fontsize=8.5)
    low_color = fv.HUES["vblue"]
    high_color = fv.HUES["vcoral"]
    categories = ("all test\nMATH-500 fit", "hash test\nMATH-500 fit", "hash test\nMATH-30 fit")
    design_order = ("all630", "hash_test_fit500", "hash_test_fit30")
    model_order = ("fkl1e6u160", "fkl1e4u160")
    colors = {model_order[0]: low_color, model_order[1]: high_color}
    markers = {model_order[0]: "o", model_order[1]: "s"}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, constrained_layout=False)
    for ax, view, title in zip(
        axes, ("prompt", "prefix"), ("Prompt-only readout", "16-token prefix readout"), strict=True
    ):
        for model in model_order:
            selected = [r for r in rows if r["model"] == model and r["view"] == view and r["mode"] == "cross_task"]
            selected = sorted(selected, key=lambda row: design_order.index(row["design"]))
            x = np.asarray([design_order.index(row["design"]) for row in selected], dtype=float)
            x += -0.07 if model == model_order[0] else 0.07
            y = np.asarray([row["delta_auc"] for row in selected])
            lo = np.asarray([row["delta_auc_lo"] for row in selected])
            hi = np.asarray([row["delta_auc_hi"] for row in selected])
            ax.errorbar(
                x,
                y,
                yerr=np.vstack((y - lo, hi - y)),
                fmt=markers[model] + "-",
                color=colors[model],
                markeredgecolor="white",
                markeredgewidth=0.5,
                capsize=2.6,
                linewidth=1.0,
                markersize=5,
                label=MODEL_LABELS[model],
                zorder=3,
            )
        ax.axhline(0, color=fv.HUES["vgray"], linestyle="--", linewidth=0.9, zorder=1)
        ax.set_xticks(np.arange(3), categories)
        ax.set_title(title)
        ax.set_ylabel("ΔAUC vs S0")
        ax.set_xlim(-0.35, 2.35)
        fv.apply_frame(ax, theme.frame)
        fv.apply_grid(ax, theme.grid)
    fig.legend(
        *axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0)
    )
    fig.text(
        0.5,
        0.012,
        "The hash panel fixes 30 test examples per held-out task. "
        "Readouts are refit only in the MATH-500 vs MATH-30 comparison.",
        ha="center",
        va="bottom",
        fontsize=7,
        color=fv.HUES["vgray"],
    )
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.23, top=0.79, wspace=0.16)
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["print-fit"])
    fv.save(fig, "lr-u160-readout-panel-sensitivity-20261215", output, formats=["png", "pdf", "svg"], close=False)
    plt.close(fig)
    audit_path = output / "lr-u160-readout-panel-sensitivity-20261215.audit.txt"
    audit_path.write_text(f"points={len(rows)}\naudit_issues={len(problems)}\n" + "".join(f"{p}\n" for p in problems))
    if problems:
        raise RuntimeError("Figure audit failed: " + "; ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.draws <= 0:
        raise ValueError("draws must be positive")
    settings, records, input_files = load_records(args.source)
    summaries, by_task = build_summary(records, draws=args.draws)
    intervals_validated = validate_against_source(args.source, summaries, draws=args.draws)
    args.data.mkdir(parents=True, exist_ok=True)
    write_csv(args.data / "summary.csv", clean_rows(summaries))
    write_csv(args.data / "by-task-final-layer.csv", by_task)
    sensitivity = [
        row
        for row in clean_rows(summaries)
        if row["model"] in ("fkl1e6u160", "fkl1e4u160")
        and row["mode"] == "cross_task"
        and row["design"] in ("all630", "hash_test_fit500", "hash_test_fit30")
    ]
    write_csv(args.data / "panel-sensitivity.csv", sensitivity)
    provenance = {
        "source": str(args.source.resolve()),
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in input_files.items()},
        "source_scores_sha256": settings["scores_sha256"],
        "source_responses_sha256": settings["responses_sha256"],
        "source_panel_sha256": settings["panel"],
        "models": {name: settings["models"][name] for name in ("s0", *MODEL_ORDER)},
        "label": settings["label"],
        "protocol": settings["protocol"],
        "draws": args.draws,
        "derived_designs": {
            "all630": (
                "Cross-task readout fits on 500 MATH-500 examples and tests the four other tasks. "
                "Within-task readout uses nested stratified CV on all 630 examples."
            ),
            "hash_test_fit500": (
                "Uses the same 500-example MATH-trained cross-task readout and evaluates only the fixed hash-selected "
                "30 examples in each of four held-out tasks."
            ),
            "hash_test_fit30": (
                "Fits the cross-task readout on 30 hash-selected MATH-500 examples and evaluates the same "
                "hash-selected held-out task examples."
            ),
            "hash150": "Within-task nested CV using the fixed hash-selected 30 examples per task.",
        },
        "bootstrap": "Class-stratified within each task and evaluation fold. Scores and fitted readouts are fixed.",
        "reference_validation": (
            "56 original summary entries and 392 AUC, difference and interval values reproduced."
            if intervals_validated
            else "56 original AUC, S0 AUC and delta-AUC point estimates reproduced."
        ),
    }
    (args.data / "settings.json").write_text(json.dumps(provenance, indent=2) + "\n")
    render_forest(summaries, args.figures)
    render_sensitivity(sensitivity, args.figures)
    print(f"Wrote {len(summaries)} summaries and {len(by_task)} task rows", flush=True)


if __name__ == "__main__":
    main()
