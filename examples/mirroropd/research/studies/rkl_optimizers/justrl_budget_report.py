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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    REPORT.joinpath("summary.json").write_text(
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
