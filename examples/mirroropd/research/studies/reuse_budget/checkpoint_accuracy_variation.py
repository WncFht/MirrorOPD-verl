# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit paired checkpoint accuracy changes using fixed-question cluster bootstrap."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCHES = ("MATH-500", "AMC23", "AIME24")
ARMS = ("unweighted", "power25-normalized", "rational3", "r1-polaris", "r1-justrl")


def load_task(task):
    config = json.loads(Path(task["config"]).read_text())
    path = Path(config["output"]) / "scores.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != task["scores_sha256"]:
        raise ValueError(f"Scores changed: {task['label']}")
    grouped = defaultdict(dict)
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["source_id"], row["sample_index"]
        if key in grouped[row["dataset"]]:
            raise ValueError("Duplicate sample")
        grouped[row["dataset"]][key] = row
    for name in BENCHES:
        if len(grouped[name]) != task["datasets"][name]["expected"]:
            raise ValueError("Partial checkpoint evaluation")
    return config, grouped


def compare(before, after, rng, repeats=10000):
    ca, ga = before
    cb, gb = after
    if ca["protocols"] != cb["protocols"] or ca["questions"]["sha256"] != cb["questions"]["sha256"]:
        raise ValueError("Question or generation protocol mismatch")
    bootstrap = np.zeros(repeats)
    result = {}
    canonical_macro = 0
    for name in BENCHES:
        if ga[name].keys() != gb[name].keys():
            raise ValueError("Unpaired samples")
        delta = defaultdict(list)
        improved = worsened = 0
        canonical = []
        for key, a in ga[name].items():
            b = gb[name][key]
            x = b["score"] - a["score"]
            delta[key[0]].append(x)
            improved += x > 0
            worsened += x < 0
            canonical.append(b["canonical_score"] - a["canonical_score"])
        question_changes = np.array([np.mean(delta[k]) for k in sorted(delta)])
        draws = question_changes[rng.integers(0, len(question_changes), (repeats, len(question_changes)))].mean(1)
        bootstrap += 100 * draws / 3
        change = 100 * float(question_changes.mean())
        canonical_macro += 100 * float(np.mean(canonical)) / 3
        result[name] = dict(
            delta_pp=change,
            macro_contribution_pp=change / 3,
            paired_question_ci95_pp=(100 * np.quantile(draws, [0.025, 0.975])).tolist(),
            samples_gained=int(improved),
            samples_lost=int(worsened),
            questions_improved=int((question_changes > 0).sum()),
            questions_worsened=int((question_changes < 0).sum()),
        )
    return dict(
        delta_pp=sum(result[n]["delta_pp"] for n in BENCHES) / 3,
        canonical_delta_pp=canonical_macro,
        ci95_pp=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        datasets=result,
    )


def plot_changes(output, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, arm in zip(axes.flat, output["arms"], strict=False):
        points = arm["comparisons"]
        y = np.array([c["delta_pp"] for c in points])
        lo = np.array([c["ci95_pp"][0] for c in points])
        hi = np.array([c["ci95_pp"][1] for c in points])
        ax.errorbar([c["after"] for c in points], y, yerr=[y - lo, hi - y], fmt="o", capsize=3)
        ax.axhline(0, color="#666666", linestyle="--", linewidth=1)
        ax.set(title=arm["arm"], xlabel="Later checkpoint update", ylabel="Adjacent macro change (pp)")
        ax.grid(axis="y", alpha=0.2)
    for ax in list(axes.flat)[len(output["arms"]) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Adjacent checkpoint changes | paired-question bootstrap 95% intervals\n"
        "Exploratory intervals; no adjustment for selecting the largest drop"
    )
    target = report / "figures"
    target.mkdir(exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(target / f"checkpoint-adjacent-changes.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("examples/mirroropd/docs/experiments/reuse-budget/checkpoint-accuracy"),
    )
    args = parser.parse_args()
    data = json.loads((args.report / "data/results.json").read_text())
    output = dict(seed=20261204, bootstrap_repeats=10000, unit="paired question, stratified by benchmark", arms=[])
    rng = np.random.default_rng(output["seed"])
    for arm in ARMS:
        tasks = sorted(
            [t for t in data["checkpoints"] if t["complete"] and t["label"].startswith(arm + "-update")],
            key=lambda t: int(t["label"].rsplit("update", 1)[1]),
        )
        if len(tasks) < 2:
            continue
        series, comparisons = [], []
        previous = None
        for task in tasks:
            current = load_task(task)
            series.append(
                dict(
                    update=int(task["label"].rsplit("update", 1)[1]),
                    macro=100 * sum(d["correct"] / d["scored"] for d in task["datasets"].values()) / 3,
                    scores_sha256=task["scores_sha256"],
                )
            )
            if previous:
                comparisons.append(
                    dict(
                        before=series[-2]["update"],
                        after=series[-1]["update"],
                        **compare(previous, current, rng),
                    )
                )
            previous = current
        worst = min(comparisons, key=lambda x: x["delta_pp"])
        item = dict(arm=arm, series=series, comparisons=comparisons, largest_observed_drop=worst)
        source = Path(tasks[0]["config"]).parent / "source.json"
        identity = json.loads(source.read_text())
        training = Path(identity["checkpoint"]).parent.parent / "metrics.jsonl"
        if training.exists():
            raw = training.read_bytes()
            selected = {}
            for line in raw.splitlines():
                row = json.loads(line)
                if row["step"] in (0, 96, 480):
                    values = {k: v for k, v in row["data"].items() if k.endswith("/all/question_mean")}
                    selected.setdefault(row["step"], {}).update(values)
            item["training_readouts"] = dict(
                source=str(training), sha256=hashlib.sha256(raw).hexdigest(), values=selected
            )
        output["arms"].append(item)
        print(
            arm,
            "declines",
            sum(c["delta_pp"] < 0 for c in comparisons),
            "worst",
            worst["before"],
            worst["after"],
            round(worst["delta_pp"], 3),
            worst["ci95_pp"],
        )
    path = args.report / "data/nonmonotonic-audit.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    plot_changes(output, args.report)


if __name__ == "__main__":
    main()
