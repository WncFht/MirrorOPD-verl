# Copyright 2026 MirrorOPD-verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rebuild the completed JustRL prefix-budget evidence and figures from local logs."""

import hashlib
import json
import math
from pathlib import Path

import matplotlib

from examples.mirroropd.research.studies.rkl_optimizers.prefix_report_paths import evidence_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[5]
REPORT = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
RUNS = ROOT / "runs"
EVAL = RUNS / "prefix-budget-followup-20261201/justrl50-evaluations"
ARMS = {
    "full": RUNS / "justrl-prefix-longrun-cap16k-160u-20261130/retry2/full",
    "B128": RUNS / "justrl-prefix-longrun-cap16k-160u-20261130/retry2/budget128",
    "B256": RUNS / "prefix-budget-longrun-sweep-20261130/justrl-budget256",
    "B512": RUNS / "prefix-budget-longrun-sweep-20261130/justrl-budget512",
    "B1024": RUNS / "prefix-budget-followup-20261201/justrl-budget1024",
}
DATASETS = ("MATH-500", "AMC23", "AIME24")
BANKS = ("public_initial", "public_teacher")


def read(path):
    return json.loads(path.read_text())


def gap_recovery(result, colors, save):
    """Compare matched checkpoint readouts, retaining the historical baseline protocol."""
    baseline = RUNS / "checkpoint-accuracy-20261129-bases-longitudinal-bsud-quicksilver-glrm-7/checkpoints"
    reference = EVAL / "checkpoints/justrl-full-u016"
    config = read(reference / "evaluation.json")
    questions = read(reference / "questions.json")
    sources = []

    def record(path):
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def scientific_questions(rows):
        return sorted(json.dumps({k: v for k, v in row.items() if k != "id"}, sort_keys=True) for row in rows)

    scores = {}
    ids_equal = {}
    for role, name in (("student", "base-r1-distill-qwen-1.5b"), ("teacher", "teacher-justrl-deepseek-1.5b")):
        folder = baseline / name
        for name in ("evaluation.json", "questions.json", "results/metrics.json", "results/complete.json"):
            record(folder / name)
        other = read(folder / "evaluation.json")
        for key in ("protocols", "generation", "canonical"):
            assert config[key] == other[key], (role, key)
        for ds in DATASETS:
            assert {k: v for k, v in config["datasets"][ds].items() if k != "path"} == {
                k: v for k, v in other["datasets"][ds].items() if k != "path"
            }
        other_questions = read(folder / "questions.json")
        assert scientific_questions(questions) == scientific_questions(other_questions)
        ids_equal[role] = [q["id"] for q in questions] == [q["id"] for q in other_questions]
        complete = read(folder / "results/complete.json")
        assert all(complete[k] == 3120 for k in ("expected", "responses", "scores"))
        metrics = read(folder / "results/metrics.json")
        scores[role] = {ds: metrics[f"canonical/{ds}/avg_at_n"] for ds in DATASETS}
        scores[role]["macro_accuracy"] = sum(scores[role].values()) / len(DATASETS)
    for name in ("evaluation.json", "questions.json"):
        record(reference / name)
    record(evidence_directory(REPORT) / "summary.json")
    outcomes = (*DATASETS, "macro_accuracy")
    gaps = {ds: scores["teacher"][ds] - scores["student"][ds] for ds in outcomes}
    assert all(gap > 0 for gap in gaps.values())
    points = []
    for label, arm in result.items():
        readouts = {p["update"]: p for p in arm["readouts"]}
        for accuracy in arm["accuracy"]:
            u = accuracy["update"]
            points.append(
                {
                    "arm": label,
                    "update": u,
                    "rkl_reduction": {bank: 1 - readouts[u][bank] / readouts[0][bank] for bank in BANKS},
                    "gap_recovery": {ds: (accuracy[ds] - scores["student"][ds]) / gaps[ds] for ds in outcomes},
                }
            )

    def correlation(x, y):
        return {
            "n": len(x),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            # Rationally identical mean accuracies can differ by a floating-point ulp.
            "spearman": float(spearmanr(np.round(x, 12), np.round(y, 12)).statistic),
        }

    statistics = {}
    for bank in BANKS:
        statistics[bank] = {}
        for ds in outcomes:
            x = np.array([p["rkl_reduction"][bank] for p in points])
            y = np.array([p["gap_recovery"][ds] for p in points])
            updates = np.array([p["update"] for p in points])
            centered_x, centered_y = x.copy(), y.copy()
            for u in sorted(set(updates)):
                mask = updates == u
                centered_x[mask] -= x[mask].mean()
                centered_y[mask] -= y[mask].mean()
            final = updates == 160
            statistics[bank][ds] = {
                "pooled": correlation(x, y),
                "within_update_centered": correlation(centered_x, centered_y),
                "final_update": correlation(x[final], y[final]),
                "per_update": {int(u): correlation(x[updates == u], y[updates == u]) for u in sorted(set(updates))},
                "per_arm": {
                    label: correlation(
                        [p["rkl_reduction"][bank] for p in points if p["arm"] == label],
                        [p["gap_recovery"][ds] for p in points if p["arm"] == label],
                    )
                    for label in result
                },
            }
    evidence = {
        "inputs": sources,
        "baselines": scores,
        "score_gaps": gaps,
        "question_content_and_prompt_ids_equal": True,
        "baseline_question_ids_equal_to_checkpoints": ids_equal,
        "sampling_caveat": "Historical question IDs and ID-derived seeds differ; no paired-sample claim.",
        "definition": {
            "rkl_reduction": "1 - RKL(update) / RKL(0), separately for each frozen bank and arm",
            "gap_recovery": "(accuracy(update) - student_accuracy) / (teacher_accuracy - student_accuracy)",
            "macro_accuracy": "Equal-weight mean of three accuracies, then normalize by the macro score gap",
            "within_update_centered": "Subtract the five-arm mean at each update from x and y before correlating",
            "inference": "Descriptive only: repeated checkpoints, one training seed per arm, no independent-n p values",
            "spearman_ties": "Round fractions to 12 decimals before ranking to preserve exact-score ties",
        },
        "points": points,
        "correlations": statistics,
    }
    (evidence_directory(REPORT) / "gap-recovery.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for row, bank in zip(axes, BANKS, strict=True):
        for ax, ds in zip(row, outcomes, strict=True):
            for label in result:
                ps = [p for p in points if p["arm"] == label]
                ax.plot(
                    [100 * p["rkl_reduction"][bank] for p in ps],
                    [100 * p["gap_recovery"][ds] for p in ps],
                    color=colors[label],
                    marker="o",
                    ms=3,
                    lw=0.8,
                    alpha=0.8,
                    label=label,
                )
            stats = statistics[bank][ds]["pooled"]
            ax.set(
                title=(
                    f"{ds.replace('macro_accuracy', 'Equal-weight mean')}\n"
                    f"r={stats['pearson']:+.3f}, rho={stats['spearman']:+.3f}; n=50"
                ),
                xlabel=f"{bank.replace('public_', '')} bank RKL reduction (%)",
                ylabel="Score gap recovery (%)",
            )
            ax.axhline(100, color="black", lw=0.8, ls=":")
    axes[0, 0].legend(fontsize=8)
    save(fig, "gap-recovery.png")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for row, bank in zip(axes, BANKS, strict=True):
        for ax, scope in zip(row, ("pooled", "within_update_centered", "final_update"), strict=True):
            ps = [p for p in points if scope != "final_update" or p["update"] == 160]
            for p in ps:
                x, y = p["rkl_reduction"][bank], p["gap_recovery"]["macro_accuracy"]
                if scope == "within_update_centered":
                    same = [q for q in points if q["update"] == p["update"]]
                    x -= np.mean([q["rkl_reduction"][bank] for q in same])
                    y -= np.mean([q["gap_recovery"]["macro_accuracy"] for q in same])
                ax.scatter(
                    100 * x,
                    100 * y,
                    color=colors[p["arm"]],
                    s=24,
                    label=p["arm"] if p["update"] == 16 else None,
                )
                if scope == "final_update":
                    ax.annotate(p["arm"], (100 * x, 100 * y), xytext=(3, 4), textcoords="offset points", fontsize=8)
            stats = statistics[bank]["macro_accuracy"][scope]
            centered = scope == "within_update_centered"
            ax.set(
                title=(
                    f"{scope.replace('_', ' ')}\n"
                    f"r={stats['pearson']:+.3f}, rho={stats['spearman']:+.3f}; n={stats['n']}"
                ),
                xlabel=f"{bank.replace('public_', '')} RKL reduction ({'deviation, pp' if centered else '%'})",
                ylabel=f"Macro gap recovery ({'deviation, pp' if centered else '%'})",
            )
            if scope == "final_update":
                ax.margins(x=0.15, y=0.15)
    axes[0, 0].legend(fontsize=8)
    save(fig, "gap-recovery-controls.png")
    print("gap_recovery", json.dumps({bank: statistics[bank]["macro_accuracy"] for bank in BANKS}))


def main():
    figures = REPORT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    inputs = []

    def source(path):
        inputs.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    result = {}
    panel_hashes = set()
    protocols = []
    for label, run in ARMS.items():
        metrics = run / "metrics.jsonl"
        source(metrics)
        source(run / "config.yaml")
        panel = run / "evaluation-256-64/events/outer-000/manifest.json"
        source(panel)
        panel_hashes.add(read(panel)["metadata"]["coverage"]["selection_sha256"])
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        readouts = {}
        for row in rows:
            d = row["data"]
            if f"eval/rkl_256_64/{BANKS[0]}/all/question_mean" in d:
                for bank, count in zip(BANKS, (256, 64), strict=True):
                    assert d[f"eval/rkl_256_64/{bank}/all/valid_rows"] == count
                    assert d[f"eval/rkl_256_64/{bank}/all/invalid_rows"] == 0
                    assert math.isfinite(d[f"eval/rkl_256_64/{bank}/all/question_mean"])
                readouts[row["step"]] = {
                    "update": row["step"],
                    **{b: d[f"eval/rkl_256_64/{b}/all/question_mean"] for b in BANKS},
                    "evaluation_seconds": d.get("perf/timing/evaluation_seconds"),
                }
        assert sorted(readouts) == list(range(161)), (label, "missing readouts")
        outers = []
        for row in rows:
            d = row["data"]
            if "perf/timing/outer_step_seconds" not in d:
                continue
            update = int(d["step/optimizer"])
            generated = d["rollout/response_tokens"]
            retained = d.get("distill/prefix_selection/retained_tokens", generated)
            outers.append(
                {
                    "outer": int(d["step/outer"]),
                    "update": update,
                    "generated_tokens": generated,
                    "generated_mean": d["rollout/response_length/mean"],
                    "retained_tokens": retained,
                    "retained_mean": retained / d["rollout/response_count"],
                    "retained_fraction": retained / generated,
                    "outer_seconds": d["perf/timing/outer_step_seconds"],
                    "rollout_seconds": d["perf/timing/rollout_pipeline_seconds"],
                    "update_seconds": d["perf/timing/update_actor_seconds"],
                    "evaluation_seconds": sum(
                        readouts[u]["evaluation_seconds"] for u in range(update - 15, update + 1)
                    ),
                }
            )
        assert len(outers) == 10 and outers[-1]["update"] == 160
        accuracy = []
        slug = "full" if label == "full" else "budget" + label[1:]
        for update in range(16, 161, 16):
            checkpoint = EVAL / "checkpoints" / f"justrl-{slug}-u{update:03d}"
            out = checkpoint / "results"
            complete = read(out / "complete.json")
            assert all(complete[k] == 3120 for k in ("responses", "scores", "expected"))
            for name in ("complete.json", "metrics.json"):
                source(out / name)
            source(checkpoint / "evaluation.json")
            config = read(checkpoint / "evaluation.json")
            protocols.append(
                {
                    **{k: config[k] for k in ("protocols", "datasets", "canonical")},
                    "questions_sha256": config["questions"]["sha256"],
                }
            )
            m = read(out / "metrics.json")
            point = {"update": update, **{ds: m[f"canonical/{ds}/avg_at_n"] for ds in DATASETS}}
            point["macro_accuracy"] = sum(point[ds] for ds in DATASETS) / len(DATASETS)
            accuracy.append(point)
        result[label] = {
            "run": str(run.relative_to(ROOT)),
            "readouts": list(readouts.values()),
            "outers": outers,
            "accuracy": accuracy,
            # In a tie, max keeps the earliest checkpoint in update order.
            "best_macro_checkpoint": max(accuracy, key=lambda point: point["macro_accuracy"]),
        }
    assert len(panel_hashes) == 1, "Heldout panels differ"
    assert all(p == protocols[0] for p in protocols), "Checkpoint evaluation protocols differ"
    evidence_directory(REPORT).joinpath("summary.json").write_text(
        json.dumps({"heldout_selection_sha256": panel_hashes.pop(), "inputs": inputs, "arms": result}, indent=2) + "\n"
    )
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
    colors = dict(zip(ARMS, plt.get_cmap("tab10").colors, strict=False))

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / name, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, ds in zip(axes, DATASETS, strict=True):
        for label, arm in result.items():
            ax.plot(
                [x["update"] for x in arm["accuracy"]],
                [100 * x[ds] for x in arm["accuracy"]],
                marker="o",
                ms=3,
                label=label,
                color=colors[label],
            )
        ax.set(title=ds, xlabel="Applied optimizer updates", ylabel="Canonical mean accuracy (%)")
    axes[0].legend(ncol=2, fontsize=8)
    save(fig, "accuracy.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for label, arm in result.items():
        best = arm["best_macro_checkpoint"]
        axes[0].plot(
            [x["update"] for x in arm["accuracy"]],
            [100 * x["macro_accuracy"] for x in arm["accuracy"]],
            marker="o",
            ms=3,
            color=colors[label],
            label=f"{label}: peak {100 * best['macro_accuracy']:.3f}% @ {best['update']}",
        )
        axes[0].scatter(best["update"], 100 * best["macro_accuracy"], marker="*", s=160, color=colors[label], zorder=5)
    labels = list(result)
    peaks = [100 * result[k]["best_macro_checkpoint"]["macro_accuracy"] for k in labels]
    gains = [value - peaks[0] for value in peaks]
    axes[1].bar(labels, gains, color=[colors[k] for k in labels])
    for index, (label, gain) in enumerate(zip(labels, gains, strict=True)):
        best = result[label]["best_macro_checkpoint"]
        axes[1].annotate(
            f"{peaks[index]:.3f}%\nu{best['update']}\n{gain:+.3f} pp",
            (index, gain),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].set(xlabel="Applied optimizer updates", ylabel="Equal-weight accuracy (%)", title="Three-dataset mean")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set(ylabel="Peak minus full peak (percentage points)", title="Best observed checkpoint per curve")
    axes[1].set_ylim(min(gains) - 0.05, max(gains) + 0.22)
    axes[1].axhline(0, color="black", lw=0.8)
    save(fig, "macro-accuracy.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, bank, title in zip(axes, BANKS, ("Fixed initial bank (256)", "Fixed teacher bank (64)"), strict=True):
        for label, arm in result.items():
            ax.plot(
                [x["update"] for x in arm["readouts"]],
                [x[bank] for x in arm["readouts"]],
                label=label,
                color=colors[label],
            )
        ax.set(title=title, xlabel="Applied optimizer updates", ylabel="Heldout reverse KL", yscale="log")
    axes[0].legend(fontsize=8)
    save(fig, "heldout.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, arm in result.items():
        xs = [x["outer"] for x in arm["outers"]]
        axes[0].plot(xs, [x["generated_mean"] for x in arm["outers"]], color=colors[label], ls="--", alpha=0.6)
        axes[0].plot(xs, [x["retained_mean"] for x in arm["outers"]], color=colors[label], label=label)
        axes[1].plot(
            xs,
            [100 * x["retained_fraction"] for x in arm["outers"]],
            color=colors[label],
            label=label,
            marker="o",
            ms=3,
        )
    axes[0].set(title="Solid: retained; dashed: generated", xlabel="Outer", ylabel="Mean response tokens")
    axes[1].set(title="Retained / generated token count", xlabel="Outer", ylabel="Retention (%)")
    axes[0].legend(ncol=2, fontsize=8)
    save(fig, "prefix.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, arm in result.items():
        axes[0].plot(
            [x["outer"] for x in arm["outers"]],
            [x["outer_seconds"] for x in arm["outers"]],
            label=label,
            color=colors[label],
            marker="o",
            ms=3,
        )
    labels = list(result)
    evaluation = [sum(x["evaluation_seconds"] for x in result[k]["outers"]) / 60 for k in labels]
    update = [sum(x["update_seconds"] - x["evaluation_seconds"] for x in result[k]["outers"]) / 60 for k in labels]
    axes[1].bar(labels, update, label="Update minus heldout readout")
    axes[1].bar(labels, evaluation, bottom=update, label="Heldout readout (inside update)")
    axes[0].set(xlabel="Outer", ylabel="Complete outer wall time (s)")
    axes[1].set(ylabel="Sum over 10 outers (min)")
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].legend(fontsize=8)
    save(fig, "timing.png")
    gap_recovery(result, colors, save)
    for label, arm in result.items():
        o = arm["outers"]
        print(
            label,
            json.dumps(
                {
                    "final_accuracy": arm["accuracy"][-1],
                    "final_rkl": arm["readouts"][-1],
                    "outer_minutes": sum(x["outer_seconds"] for x in o) / 60,
                    "update_minutes": sum(x["update_seconds"] for x in o) / 60,
                    "eval_minutes": sum(x["evaluation_seconds"] for x in o) / 60,
                    "generated": sum(x["generated_tokens"] for x in o),
                    "retained": sum(x["retained_tokens"] for x in o),
                    "last_retention": o[-1]["retained_fraction"],
                }
            ),
        )


if __name__ == "__main__":
    main()
