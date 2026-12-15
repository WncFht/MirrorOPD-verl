# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute fixed16 rebound trends without changing frozen inputs.

Semantic ledger: each row is one complete outer, each point is measured bank
RKL after a successful update. Initial Math is the primary state distribution.
Giveback=K16-min(K0..K16), late rise=K16-K8; positive is worse.
Geometric ledger: trend x=outer starting optimizer updates; y=absolute RKL
scaled by 1000, never percentages. Stage curves share inner=0..16 and show
K(inner)-K8 on one common scale. Stop-position curves use K(k)-K16, averaged
within stages; they are retrospective observations on the fixed16 path, not
counterfactual dynamic training results. Lines connect observed discrete points.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def load_rows(path):
    raw = path.read_bytes()
    updates, banks = {}, {}
    key = "eval/rkl/public_initial/dataset/math/question_mean"
    for line in raw.splitlines():
        data = json.loads(line).get("data", {})
        if "step/optimizer" not in data:
            continue
        step = int(data["step/optimizer"])
        if data.get("optim/actor/update_applied") == 1:
            updates[step] = data
        if key in data:
            banks[step] = data[key]
    rows = []
    for end in range(16, max(banks) + 1, 16):
        start = end - 16
        if not all(u in banks for u in range(start, end + 1)):
            continue
        if not all(u in updates for u in range(start + 1, end + 1)):
            continue
        values = [banks[u] for u in range(start, end + 1)]
        best = int(np.argmin(values))
        rows.append(
            dict(
                outer=end // 16,
                start=start,
                end=end,
                stage=0 if start < 200 else 1 if start < 400 else 2 if start < 560 else 3,
                path=values,
                giveback=values[16] - values[best],
                late_rise=values[16] - values[8],
                best_inner=best,
                net_gain=values[0] - values[16],
            )
        )
    return rows, hashlib.sha256(raw).hexdigest()


def summarize(rows):
    result = {}
    groups = {
        "early": [r for r in rows if r["start"] < 200],
        "middle": [r for r in rows if 200 <= r["start"] < 400],
        "late_frozen": [r for r in rows if 400 <= r["start"] < 560],
        "extension": [r for r in rows if r["start"] >= 560],
        "frozen_plateau": [r for r in rows if 200 <= r["start"] < 560],
        "plateau": [r for r in rows if r["start"] >= 200],
    }
    for name, group in groups.items():
        paths = np.array([r["path"] for r in group])
        result[name] = dict(
            n=len(group),
            late8_worse=sum(r["late_rise"] > 0 for r in group),
            mean_late_rise=float(np.mean([r["late_rise"] for r in group])),
            mean_giveback=float(np.mean([r["giveback"] for r in group])),
            median_best_inner=float(np.median([r["best_inner"] for r in group])),
            best_inner_range=[int(paths.argmin(axis=1).min()), int(paths.argmin(axis=1).max())],
            mean_curve_best_inner=int(paths.mean(axis=0).argmin()),
            adjacent_giveback_increased=int(np.sum(np.diff([r["giveback"] for r in group]) > 0)),
            adjacent_giveback_decreased=int(np.sum(np.diff([r["giveback"] for r in group]) < 0)),
            inner8_to12_worse=int(np.sum(paths[:, 12] > paths[:, 8])),
            mean_inner8_to10_gain=float(np.mean(paths[:, 8] - paths[:, 10])),
            stop_diagnostics={
                str(k): dict(
                    better_than16=int(np.sum(paths[:, k] < paths[:, 16])),
                    mean_delta_vs16=float(np.mean(paths[:, k] - paths[:, 16])),
                )
                for k in (4, 8, 10, 12, 16)
            },
        )
    plateau = groups["plateau"]
    differences = np.diff([r["giveback"] for r in plateau])
    result["plateau_adjacent_giveback"] = dict(
        increased=int(sum(differences > 0)),
        decreased=int(sum(differences < 0)),
        unchanged=int(sum(differences == 0)),
    )
    result["plateau_late8_sign_switches"] = int(np.sum(np.diff([r["late_rise"] > 0 for r in plateau]) != 0))
    return result


def plot(rows, output, style):
    sys.path.insert(0, str(style))
    import fvstyle as fv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fv.apply_rc("paper", fontsize=12)
    colors = fv.series_colors("paper", 4)
    gray = fv.NEUTRALS["baseline"]
    stages = ["Start <200 (n=13)", "Start 208–399 (n=12)", "Start 400–559 (n=10)", "Later 560–1264 (n=45)"]
    audit = {}

    def save(fig, stem, caption):
        fig.text(0.5, 0.025, caption, ha="center", color=gray, fontsize="small")
        fig.canvas.draw()
        # Gray paths form one ensemble, intentionally exceeding the series-count limit.
        ignores = [("palette-overflow", 0), ("palette-overflow", 1)] if stem == "stop-position-diagnostic" else []
        problems = fv.audit(fig, scoped_ignore=ignores)
        audit[stem] = [str(p) for p in problems]
        fig.savefig(output / f"{stem}.png", dpi=200)
        fig.savefig(output / f"{stem}.pdf")
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.14, top=0.90, hspace=0.35)
    for stage, color in enumerate(colors[1:], start=1):
        group = [r for r in rows if r["stage"] == stage]
        x = [r["start"] for r in group]
        for ax, field in zip(axes, ("late_rise", "giveback"), strict=True):
            ax.plot(x, [r[field] * 1000 for r in group], "o-", color=color, label=stages[stage])
    axes[0].axhline(0, color=gray, linestyle=":")
    axes[0].set_ylabel("Late-8 change ×1000\nPositive: worse; negative: better")
    axes[1].set_ylabel("Giveback ×1000\nK(16) minus within-batch minimum")
    axes[1].set_xlabel("Optimizer updates at outer start")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize="small")
    save(fig, "rebound-over-training", "One fixed16 run; connected observations do not imply a monotonic trend")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.24, top=0.94, wspace=0.35)
    plateau = [r for r in rows if r["start"] >= 200]
    x = [r["start"] for r in plateau]
    axes[0].plot(x, [r["best_inner"] for r in plateau], "o-", color=colors[0])
    axes[0].set_ylim(0, 17)
    axes[0].set_yticks([0, 4, 8, 12, 16])
    axes[0].set_xlabel("Optimizer updates at outer start")
    axes[0].set_ylabel("Best inner position (retrospective)")
    for stage, color in enumerate(colors):
        paths = np.array([r["path"] for r in rows if r["stage"] == stage])
        curve = np.mean(paths - paths[:, 8, None], axis=0)
        axes[1].plot(range(8, 17), curve[8:] * 1000, "o-", color=color, label=stages[stage])
    axes[1].set_xlabel("Inner updates completed")
    axes[1].set_ylabel("RKL change relative to inner8 ×1000")
    axes[1].set_xticks([8, 10, 12, 14, 16])
    axes[1].axhline(0, color=gray, linestyle=":")
    axes[1].legend(loc="lower left")
    save(
        fig,
        "turning-points-and-stages",
        "Retrospective minima; stage curves average outers equally, without adaptive continuation",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.26, top=0.92, wspace=0.25)
    for ax, low, high, title in zip(
        axes, (208, 560), (560, 1280), ("Frozen window: start208–544", "Later window: start560–1264"), strict=True
    ):
        paths = np.array([r["path"] for r in rows if low <= r["start"] < high])
        for index, path in enumerate(paths):
            ax.plot(
                range(4, 17),
                (path[4:] - path[16]) * 1000,
                color=gray,
                alpha=0.28,
                label="Individual outers" if index == 0 else "_nolegend_",
            )
        mean = (paths - paths[:, 16, None]).mean(axis=0)
        ax.plot(range(4, 17), mean[4:] * 1000, "o-", color=colors[1], label="Stage mean")
        ax.axhline(0, color=gray, linestyle=":")
        ax.set_title(title)
        ax.set_xlabel("Observed position k on fixed16 path")
        ax.set_xticks([4, 8, 10, 12, 16])
    axes[0].set_ylabel("RKL(k) − RKL(16), ×1000\nNegative: better than inner16")
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right")
    save(
        fig,
        "stop-position-diagnostic",
        "Gray: individual outers; orange: mean. Truncated paths are not fixed-reuse training results",
    )
    (output / "figure-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")


def cost_summary(path):
    fields = [
        "outer_step_seconds",
        "inner_bank_evaluation_seconds",
        "update_actor_seconds",
        "rollout_pipeline_seconds",
        "teacher_forward_seconds",
        "teacher_transfer_seconds",
    ]
    values = {field: [] for field in fields}
    for line in path.read_bytes().splitlines():
        data = json.loads(line).get("data", {})
        for field in fields:
            key = f"perf/timing/{field}"
            if key in data:
                values[field].append(data[key])
    totals = {key: float(sum(v)) for key, v in values.items()}
    outer, diagnostic = totals["outer_step_seconds"], totals["inner_bank_evaluation_seconds"]
    per_update = (totals["update_actor_seconds"] - diagnostic) / 1280
    per_outer_other = (outer - totals["update_actor_seconds"]) / 80
    return dict(
        timing_totals_seconds=totals,
        diagnostic_fraction=diagnostic / outer,
        outer_gpu_hours_4gpu=outer * 4 / 3600,
        diagnostic_gpu_hours_4gpu=diagnostic * 4 / 3600,
        residual_gpu_hours_4gpu=(outer - diagnostic) * 4 / 3600,
        approximate_actor_seconds_per_update=per_update,
        approximate_nonactor_seconds_per_outer=per_outer_other,
        illustrative_C16_seconds=per_outer_other + 16 * per_update,
        illustrative_C8_seconds=per_outer_other + 8 * per_update,
        caveat="Nested timers; subtraction is a historical residual, not a measured no-probe training run",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[5])
    parser.add_argument("--style", type=Path, required=True)
    args = parser.parse_args()
    base = args.repo / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank"
    source = (
        args.repo
        / "examples/mirroropd/research-evidence/reuse-and-optimizers"
        / "fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"
    )
    output = base / "within-outer/trend-analysis"
    output.mkdir(exist_ok=True)
    rows, sha = load_rows(source)
    if len(rows) != 80 or rows[-1]["end"] != 1280:
        raise ValueError("Expected the complete 80-outer/update1280 cohort")
    if sha != "dbb128915ec4ecb0ce7dd6c8300c70db1370fd482e5f1aad8e132118b1e6a390":
        raise ValueError("Original metrics changed; revalidate the expanded analysis input")
    result = dict(
        source=str(source.relative_to(args.repo)),
        sha256=sha,
        statistics=summarize(rows),
        costs=cost_summary(source),
    )
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    fields = [k for k in rows[0] if k != "path"]
    with (output / "outer-trends.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    plot(rows, output, args.style)
    print(json.dumps(result["statistics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
