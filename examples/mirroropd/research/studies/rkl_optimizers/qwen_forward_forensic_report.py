"""Paired token attribution for independent forward-KL checkpoint readouts."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .qwen_early_alignment import write

REPO = Path(__file__).resolve().parents[5]
OWNER = REPO / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
METRICS = ["rkl", "fkl", "js", "tv", "student_entropy", "teacher_entropy", "low_teacher_mass", "low_teacher_rkl"]


def report(root, *, upload=False):
    from transformers import AutoTokenizer

    source = root / "forensics"
    data = OWNER / "data/prefix-alignment"
    figures = OWNER / "figures/prefix-alignment"
    frames = [pd.read_parquet(p) for p in sorted(source.glob("*-u*.parquet"))]
    all_rows = pd.concat(frames, ignore_index=True)
    initial = all_rows[all_rows.method == "Initial"].set_index(["id", "position"])
    summaries, groups, cases = [], [], []
    plan = json.loads((REPO / "runs/qwen-early-alignment-20261203/plan.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(plan["initial"], local_files_only=True)
    histories = pd.read_parquet(REPO / "runs/qwen-early-alignment-20261203/histories.parquet").set_index("id")
    for (method, update), rows in all_rows.groupby(["method", "update"]):
        paired = rows.set_index(["id", "position"]).join(initial, rsuffix="_initial")
        paired["initial_group"] = np.select(
            [
                (paired.student_top_initial == paired.teacher_top_initial) & (paired.student_max_initial >= 0.99),
                (paired.student_top_initial != paired.teacher_top_initial) & (paired.student_max_initial >= 0.99),
            ],
            ["initial confident agreement", "initial confident disagreement"],
            default="initial uncertain",
        )
        for key in METRICS:
            paired[f"delta_{key}"] = paired[key] - paired[f"{key}_initial"]
        for limit in (10, 100):
            subset = paired[paired.index.get_level_values("position") <= limit]
            for bank, group in subset.groupby("bank"):
                entry = dict(method=method, update=int(update), bank=bank, window=limit, tokens=len(group))
                entry.update({key: float(group[key].mean()) for key in METRICS})
                entry.update({f"delta_{key}": float(group[f"delta_{key}"].mean()) for key in METRICS})
                summaries.append(entry)
                for label, part in group.groupby("initial_group"):
                    groups.append(
                        dict(
                            method=method,
                            update=int(update),
                            bank=bank,
                            window=limit,
                            group=label,
                            tokens=len(part),
                            initial_rkl=part.rkl_initial.mean(),
                            rkl=part.rkl.mean(),
                            fkl=part.fkl.mean(),
                            delta_rkl_sum=part.delta_rkl.sum(),
                            delta_fkl_sum=part.delta_fkl.sum(),
                            delta_entropy=part.delta_student_entropy.mean(),
                            delta_low_teacher_mass=part.delta_low_teacher_mass.mean(),
                        )
                    )
        if method == "Forward Full":
            for direction, selected in [
                ("worse", paired.nlargest(8, "delta_rkl")),
                ("better", paired.nsmallest(8, "delta_rkl")),
            ]:
                for (question, position), row in selected.iterrows():
                    history = histories.loc[question]
                    prefix = list(history.response_ids[: position - 1])
                    case = dict(
                        id=question,
                        position=int(position),
                        update=int(update),
                        direction=direction,
                        bank=row.bank,
                        context=tokenizer.decode(prefix[-60:]),
                        teacher_token=tokenizer.decode([int(row.teacher_top)]),
                        initial_top=tokenizer.decode([int(row.student_top_initial)]),
                        current_top=tokenizer.decode([int(row.student_top)]),
                        initial_group=row.initial_group,
                    )
                    for key in [
                        "rkl",
                        "fkl",
                        "student_entropy",
                        "student_max",
                        "teacher_max",
                        "teacher_top_student_prob",
                        "low_teacher_mass",
                        "low_teacher_rkl",
                    ]:
                        case[key] = float(row[key])
                        case[f"{key}_initial"] = float(row[f"{key}_initial"])
                    case["top_candidates"] = [
                        dict(token=tokenizer.decode([int(i)]), probability=float(p))
                        for i, p in zip(row.top_ids, row.top_probabilities, strict=True)
                    ]
                    cases.append(case)
    summary = pd.DataFrame(summaries)
    attribution = pd.DataFrame(groups)
    summary.to_csv(data / "qwen-forward-forensics-summary.csv", index=False)
    attribution.to_csv(data / "qwen-forward-forensics-groups.csv", index=False)
    write(data / "qwen-forward-forensics-cases.json", cases)
    summary.to_csv(source / "summary.csv", index=False)
    attribution.to_csv(source / "groups.csv", index=False)
    write(source / "cases.json", cases)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row_index, bank in enumerate(["public_initial", "public_teacher"]):
        for col, metric in enumerate(["rkl", "fkl", "student_entropy"]):
            ax = axes[row_index, col]
            for method, color in [("Forward Full", "#c54b35"), ("Reverse Full", "#2878a8")]:
                part = summary[(summary.bank == bank) & (summary.window == 100) & (summary.method == method)]
                baseline = summary[(summary.bank == bank) & (summary.window == 100) & (summary.method == "Initial")]
                part = pd.concat([baseline, part]).sort_values("update")
                ax.plot(part["update"], part[metric], "-o", label=method, color=color)
            ax.set(title=f"{bank}: {metric}", xlabel="Applied updates", ylabel="Mean per position")
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle("Independent CPU FP32: fixed 8 questions/bank, first 100 tokens; exploratory cohort")
    paths = []
    for ext in ["png", "pdf"]:
        path = figures / f"qwen-forward-forensics.{ext}"
        fig.savefig(path, dpi=180)
        paths.append(path)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for index, bank in enumerate(["public_initial", "public_teacher"]):
        for method, color in [("Forward Full", "#c54b35"), ("Reverse Full", "#2878a8")]:
            part = summary[(summary.bank == bank) & (summary.window == 100) & (summary.method == method)]
            base = summary[(summary.bank == bank) & (summary.window == 100) & (summary.method == "Initial")]
            part = pd.concat([base, part]).sort_values("update")
            axes[index, 0].plot(part["update"], part.low_teacher_mass * 100, "-o", color=color, label=method)
        axes[index, 0].set(title=bank, xlabel="Applied updates", ylabel="Student mass on teacher q<1e-4 (%)")
        axes[index, 0].legend()
        endpoint = (
            all_rows[(all_rows.method == "Forward Full") & (all_rows["update"] == 64) & (all_rows.bank == bank)]
            .set_index(["id", "position"])
            .join(initial, rsuffix="_0")
        )
        cutoff = endpoint.fkl_0.quantile(0.95)
        for mask, color, label in [
            (endpoint.fkl_0 < cutoff, "#888888", "Other initial positions"),
            (endpoint.fkl_0 >= cutoff, "#c54b35", "Top 5% initial FKL"),
        ]:
            selected = endpoint[mask]
            axes[index, 1].scatter(
                selected.fkl - selected.fkl_0, selected.rkl - selected.rkl_0, s=12, alpha=0.5, color=color, label=label
            )
        axes[index, 1].axhline(0, color="black", lw=0.7)
        axes[index, 1].axvline(0, color="black", lw=0.7)
        axes[index, 1].set(
            title=f"{bank}: FKL u064", xlabel="FKL change from initial", ylabel="RKL change from initial"
        )
        axes[index, 1].legend()
    fig.suptitle("Fixed 16-question cohort; tail-mass threshold is descriptive, not a training intervention")
    for ext in ["png", "pdf"]:
        fig.savefig(figures / f"qwen-forward-forensics-attribution.{ext}", dpi=180)
    plt.close(fig)
    write(
        source / "report.json",
        dict(
            summaries=summaries,
            cases=len(cases),
            paired_questions=16,
        ),
    )
    if upload:
        import swanlab

        os.environ.pop("SWANLAB_RUN_ID", None)
        swanlab.login(os.environ["SWANLAB_API_KEY"])
        run = swanlab.init(
            project="MirrorOPD-prefix-longrun",
            name="Qwen forward KL forensic readout",
            id="qwenfklforensics20261203",
            resume="allow",
            mode="online",
            on_online_error="raise",
            log_dir=str(root / "forensics-swanlog"),
        )
        swanlab.log(
            {
                "forensics/paired_readout": swanlab.Image(str(paths[0])),
                "forensics/attribution": swanlab.Image(str(figures / "qwen-forward-forensics-attribution.png")),
            }
        )
        write(source / "swanlab.json", dict(url=run.url))
        swanlab.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    report(args.root.resolve(), upload=args.upload)


if __name__ == "__main__":
    main()
