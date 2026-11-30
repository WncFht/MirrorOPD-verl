"""Pair audited avg@4 endpoints with fixed held-out RKL, without pooling teachers."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

ARMS = ["S0", "S", "T", "LM", "PM", "TM"]
BENCHES = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def stats(rows, metric):
    x = np.array([r["rkl"] for r in rows])
    y = np.array([r[metric] for r in rows])
    return {
        "n_checkpoints": len(rows),
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "leave_one_out_pearson_range": [
            float(f([pearsonr(np.delete(x, i), np.delete(y, i)).statistic for i in range(len(x))])) for f in [min, max]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[5]
    docs = repo / "examples/mirroropd/docs"
    qp = docs / "experiments/rollout-policy/data/qwen-prefix-final-20261103"
    rp = docs / "progress/data/20261101"
    tp = docs / "experiments/learning-signal/data/topd-online-final-20261103"
    inputs = [
        qp / "accuracy-per-prompt.csv",
        qp / "fixed-risk.csv",
        rp / "rq3-accuracy.csv",
        rp / "rq3-heldout.csv",
        tp / "endpoints.csv",
        tp / "budgets.json",
    ]
    q_scores = read_csv(inputs[0])
    q_risks = read_csv(inputs[1])
    r_scores = read_csv(inputs[2])
    r_risks = read_csv(inputs[3])
    t_scores = read_csv(inputs[4])
    t_budgets = json.loads(inputs[5].read_text())["rows"]
    paired = []
    for arm in ARMS:
        scores = {}
        for bench in BENCHES:
            values = [float(r["avg4"]) for r in q_scores if r["endpoint"] == arm and r["dataset"] == bench]
            assert len(values) == {"MATH-500": 500, "AMC23": 40}.get(bench, 30)
            scores[bench] = float(np.mean(values)) * 100
        scores["macro5"] = float(np.mean(list(scores.values())))
        for bank in ["S0", "Q"]:
            risk = [
                r
                for r in q_risks
                if r["arm"] == arm and r["outer"] == "40" and r["bank"] == bank and r["domain"] == "math"
            ]
            assert len(risk) == 1
            paired.append(
                dict(family="Qwen", arm=arm, seed=42, bank=bank, updates=640, n=4, rkl=float(risk[0]["rkl"]), **scores)
            )
    for arm in ARMS:
        score = next(r for r in r_scores if r["case"] == f"P-{arm}")
        scores = {
            b: float(score[k]) * 100
            for b, k in zip(
                BENCHES + ["macro5"], ["math500", "amc23", "aime24", "aime25", "aime26", "macro5"], strict=True
            )
        }
        assert int(score["questions"]) == 630 and int(score["responses"]) == 2520
        for bank in ["S0", "P"]:
            risk = [
                r
                for r in r_risks
                if r["case"] == f"P-{arm}" and r["outer"] == "40" and r["bank"] == bank and r["domain"] == "math"
            ]
            assert len(risk) == 1
            paired.append(
                dict(
                    family="Polaris", arm=arm, seed=42, bank=bank, updates=640, n=4, rkl=float(risk[0]["rkl"]), **scores
                )
            )
    for row in t_scores:
        key = f"seed{row['seed']}/{row['arm']}"
        budget = t_budgets[key][-1]
        assert budget["outer"] == 8
        paired.append(
            dict(
                family="TOPD",
                arm=row["arm"],
                seed=int(row["seed"]),
                bank="Base",
                updates=128,
                n=4,
                rkl=budget["fixed_heldout_teacher_kl"],
                macro5=float(row["native_macro5_percent"]),
                aime_mean=float(row["native_aime_percent"]),
                official_macro5=float(row["official_macro5_percent"]),
            )
        )
    groups = defaultdict(list)
    for row in paired:
        groups[f"{row['family']}/{row['bank']}"].append(row)
    results = {}
    for name, rows in groups.items():
        metrics = ["macro5", "aime_mean", "official_macro5"] if name.startswith("TOPD") else BENCHES + ["macro5"]
        results[name] = {m: stats(rows, m) for m in metrics}
    topd = groups["TOPD/Base"]
    results["TOPD/within_seed"] = {
        str(seed): {m: stats([r for r in topd if r["seed"] == seed], m) for m in ["macro5", "aime_mean"]}
        for seed in [42, 43, 44]
    }
    # Sensitivity: center both variables within seed; do not count seeds as independent arms.
    centered = []
    for seed in [42, 43, 44]:
        rows = [r for r in topd if r["seed"] == seed]
        means = {k: np.mean([r[k] for r in rows]) for k in ["rkl", "macro5", "aime_mean"]}
        centered.extend({k: r[k] - means[k] for k in means} for r in rows)
    results["TOPD/seed_centered"] = {m: stats(centered, m) for m in ["macro5", "aime_mean"]}
    results["TOPD/excluding_k0"] = {
        m: stats([r for r in topd if r["arm"] != "reuse-k0"], m) for m in ["macro5", "aime_mean"]
    }
    # Joint prompt bootstrap: preserve covariance between the six trained arms.
    rng = np.random.default_rng(20261127)
    boot_macro = np.zeros((5000, len(ARMS)))
    for bench in BENCHES:
        matrices = []
        ids = None
        for arm in ARMS:
            vals = {
                r["prompt_id"]: float(r["avg4"]) for r in q_scores if r["endpoint"] == arm and r["dataset"] == bench
            }
            if ids is None:
                ids = sorted(vals)
            assert set(ids) == set(vals)
            matrices.append([vals[k] for k in ids])
        matrix = np.array(matrices)
        indices = rng.integers(0, len(ids), size=(5000, len(ids)))
        boot_macro += matrix[:, indices].mean(axis=2).T * 100 / 5
    for bank in ["S0", "Q"]:
        x = np.array([r["rkl"] for r in groups[f"Qwen/{bank}"]])
        x = x - x.mean()
        y = boot_macro - boot_macro.mean(axis=1, keepdims=True)
        boot_r = (y @ x) / (np.linalg.norm(x) * np.linalg.norm(y, axis=1))
        results[f"Qwen/{bank}"]["macro5"]["paired_question_bootstrap_95pct"] = np.quantile(
            boot_r, [0.025, 0.975]
        ).tolist()
    args.output.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(r.keys() for r in paired)))
    with (args.output / "paired-endpoints.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired)
    payload = {
        "correlations": results,
        "inputs": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "limits": [
            "Endpoint association at matched update counts, not longitudinal or causal prediction.",
            "Qwen and Polaris: six source arms, one training seed each; all five full benchmarks avg@4.",
            "TOPD: four conditions x three seeds; avg@4, MATH64 not MATH500. "
            "Do not treat 12 as independent conditions.",
            "No untrained baseline or teacher endpoint included; no training KL substituted for held-out RKL.",
            "RKL scale differs by family: Qwen/Polaris fixed H1024; TOPD effective-token mean.",
            "Qwen bootstrap resamples shared questions, holding RKL fixed; "
            "not uncertainty over training seeds or RKL prompts.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8), constrained_layout=True)
    panels = [
        ("Qwen/S0", "macro5", "Qwen: initial bank"),
        ("Qwen/Q", "macro5", "Qwen: teacher bank"),
        ("TOPD/Base", "macro5", "30B -> Base: initial bank"),
        ("Polaris/S0", "macro5", "Polaris: initial bank"),
        ("Polaris/P", "macro5", "Polaris: teacher bank"),
        ("TOPD/Base", "aime_mean", "30B -> Base: AIME only"),
    ]
    colors = dict(zip(ARMS, plt.get_cmap("tab10").colors[:6], strict=True))
    seed_colors = {42: "#0072B2", 43: "#D55E00", 44: "#009E73"}
    markers = {"reuse-k0": "o", "reuse-k05": "s", "reuse-k1": "^", "fresh-k1": "D"}
    for ax, (name, metric, title) in zip(axes.flat, panels, strict=True):
        rows = groups[name]
        for row in rows:
            color = colors.get(row["arm"], seed_colors.get(row["seed"]))
            ax.scatter(
                row["rkl"],
                row[metric],
                color=color,
                s=55,
                marker=markers.get(row["arm"], "o"),
                edgecolors="white",
                zorder=3,
            )
            if row["family"] != "TOPD":
                ax.annotate(
                    row["arm"], (row["rkl"], row[metric]), xytext=(4, 5), textcoords="offset points", fontsize=8
                )
        if name.startswith("TOPD"):
            handles = [
                Line2D([], [], marker="o", color=c, linestyle="", label=f"seed {s}") for s, c in seed_colors.items()
            ]
            handles += [Line2D([], [], marker=m, color="gray", linestyle="", label=a) for a, m in markers.items()]
            ax.legend(handles=handles, loc="upper right", fontsize=7, ncol=2, framealpha=0.8)
        st = results[name][metric]
        ax.set_title(f"{title}\nr={st['pearson']:+.3f}, rho={st['spearman']:+.3f}; n={len(rows)}", fontsize=11)
        ax.set_xlabel("Fixed held-out math RKL (lower is better)")
        ax.set_ylabel("Five-benchmark macro accuracy (%)" if metric == "macro5" else "AIME24/25/26 mean accuracy (%)")
        ax.grid(alpha=0.18)
        ax.margins(0.18)
    fig.suptitle(
        "Does lower fixed-prefix RKL rank higher avg@4 accuracy?\n"
        "Matched trained endpoints; baseline excluded; families kept separate",
        fontsize=14,
    )
    for suffix in ["png", "pdf"]:
        fig.savefig(args.output / f"heldout-accuracy.{suffix}", dpi=180)
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
