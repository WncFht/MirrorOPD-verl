"""Read same-run Qwen avg@4 accuracy and fixed-bank RKL at matching checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

BENCHES = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
ARMS = {"E63": "Current rollout", "E64": "Fixed initial rollout", "E65": "Fixed teacher rollout"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[5]
    root = repo / "examples/mirroropd/research-evidence/qwen-four-gpu/formal/training"
    paired, curves, summary = [], [], {}
    provenance = {}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for col, (arm, title) in enumerate(ARMS.items()):
        path = root / arm / "metrics.jsonl"
        provenance[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            data.setdefault(row["step"], {}).update(row["data"])
        points, risk_points = [], []
        for outer, values in sorted(data.items()):
            risk = {}
            for bank in ["public_initial", "public_teacher"]:
                prefix = f"eval/rkl/{bank}/math"
                if prefix + "/question_mean" in values:
                    assert values[prefix + "/valid_rows"] == 64
                    assert values[prefix + "/invalid_rows"] == 0
                    risk[bank] = values[prefix + "/question_mean"]
            if risk:
                assert len(risk) == 2
                entry = dict(arm=arm, outer=outer, update=outer * 16, **risk)
                curves.append(entry)
                risk_points.append(entry)
            if "eval/accuracy/MATH-500/avg_at_n" not in values:
                continue
            assert len(risk) == 2, "Never interpolate RKL to an accuracy checkpoint"
            scores = {}
            for bench in BENCHES:
                prefix = f"eval/accuracy/{bench}"
                questions = {"MATH-500": 500, "AMC23": 40}.get(bench, 30)
                assert values[prefix + "/questions"] == questions
                assert values[prefix + "/samples"] == questions * 4
                scores[bench] = values[prefix + "/avg_at_n"] * 100
            entry = dict(arm=arm, outer=outer, update=outer * 16, n=4, **risk, **scores)
            entry["macro5"] = float(np.mean(list(scores.values())))
            entry["aime_mean"] = float(np.mean([scores[b] for b in BENCHES[2:]]))
            paired.append(entry)
            points.append(entry)
        assert [p["outer"] for p in points] == [0, 20, 40]
        correlations = {}
        for bank in ["public_initial", "public_teacher"]:
            correlations[bank] = {}
            for metric in [*BENCHES, "macro5", "aime_mean"]:
                x, y = [p[bank] for p in points], [p[metric] for p in points]
                correlations[bank][metric] = dict(
                    pearson=float(pearsonr(x, y).statistic), spearman=float(spearmanr(x, y).statistic)
                )
        delta = {
            k: points[-1][k] - points[-2][k]
            for k in ["public_initial", "public_teacher", *BENCHES, "macro5", "aime_mean"]
        }
        summary[arm] = dict(
            title=title,
            paired_checkpoints=3,
            rkl_outers=[p["outer"] for p in risk_points],
            correlations=correlations,
            update320_to640_delta=delta,
        )
        for bank, label, color in [
            ("public_initial", "Initial bank", "#0072B2"),
            ("public_teacher", "Teacher bank", "#D55E00"),
        ]:
            axes[0, col].plot(
                [p["update"] for p in risk_points],
                [p[bank] for p in risk_points],
                "o-",
                label=label,
                color=color,
                markersize=4,
            )
        axes[0, col].set_title(f"{arm}: {title}")
        axes[0, col].set_ylabel("Fixed held-out Math RKL")
        for metric, label, color in [
            ("MATH-500", "MATH500 avg@4", "#0072B2"),
            ("AMC23", "AMC23 avg@4", "#D55E00"),
            ("aime_mean", "AIME24/25/26 mean avg@4", "#009E73"),
            ("macro5", "Five-benchmark macro avg@4", "#CC79A7"),
        ]:
            # Lines connect only observed checkpoints; no intermediate accuracy is inferred.
            axes[1, col].plot(
                [p["update"] for p in points],
                [p[metric] for p in points],
                "o--",
                label=label,
                color=color,
                markersize=5,
            )
        axes[1, col].set_ylabel("Accuracy (%)")
        for ax in axes[:, col]:
            ax.set_xlabel("Applied optimizer updates")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle(
        "Same training run over time: fixed-bank RKL and complete avg@4 benchmarks\n"
        "Accuracy observed only at updates 0 / 320 / 640; dashed lines are visual guides",
        fontsize=13,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("paired-checkpoints", paired), ("rkl-trajectory", curves)]:
        with (args.output / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    payload = dict(
        runs=summary,
        input_sha256=provenance,
        limitations=[
            "Three accuracy nodes per run; not enough for reliable correlation estimation.",
            "Baseline can dominate correlation; only one post-midpoint interval observed.",
            "Same fixed-bank trajectories per run; RKL is question-mean effective-token KL.",
            "All five benchmarks complete with four answers per question; one training seed.",
        ],
    )
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for suffix in ["png", "pdf"]:
        fig.savefig(args.output / f"same-run-trajectories.{suffix}", dpi=180)
    plt.close(fig)
    print(json.dumps(dict(paired=paired, summary=summary), indent=2))


if __name__ == "__main__":
    main()
