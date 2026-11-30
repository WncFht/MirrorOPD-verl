"""Summarize existing actor timings; does not execute training or a GPU benchmark."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize(path):
    raw = path.read_bytes()
    rows = [json.loads(line)["data"] for line in raw.splitlines() if line.strip()]
    evaluations = defaultdict(float)
    updates = defaultdict(int)
    for row in rows:
        if "step/inner" in row:
            evaluations[row["step/outer"]] += row.get("perf/timing/evaluation_seconds", 0)
        if row.get("optim/actor/update_applied") == 1:
            updates[row["step/outer"]] += 1
    points = []
    for row in rows:
        if "perf/timing/update_actor_seconds" not in row:
            continue
        outer = row["step/outer"]
        reuse = int(row["reuse/used"])
        if updates[outer] != reuse:
            raise ValueError(f"{path}: outer {outer} has {updates[outer]} updates, expected {reuse}")
        actor = row["perf/timing/update_actor_seconds"]
        points.append(
            dict(
                outer=outer,
                reuse=reuse,
                input_tokens=row["rollout/total_tokens"],
                response_tokens=row["rollout/response_tokens"],
                actor_block_seconds=actor,
                outer_seconds=row["perf/timing/outer_step_seconds"],
                nonactor_seconds=row["perf/timing/outer_step_seconds"] - actor,
                inner_evaluation_seconds=evaluations[outer],
                residual_seconds_per_update=(actor - evaluations[outer]) / reuse,
            )
        )
    x = np.array([p["input_tokens"] / 100000 for p in points])
    y = np.array([p["residual_seconds_per_update"] for p in points])
    result = dict(
        source=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        completed_outer_count=len(points),
        successful_updates=sum(updates.values()),
        outers_without_timer=sorted(set(updates) - {p["outer"] for p in points}),
        input_tokens_min_median_max=[float(x.min() * 100000), float(np.median(x) * 100000), float(x.max() * 100000)],
        residual_seconds_min_median_max=[float(y.min()), float(np.median(y)), float(y.max())],
        points=points,
    )
    if len(points) > 2:
        intercept, slope = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        result["descriptive_ols"] = dict(
            intercept_seconds=float(intercept),
            seconds_per_100k_input_tokens=float(slope),
            pearson=float(np.corrcoef(x, y)[0, 1]),
            r_squared=float(np.corrcoef(x, y)[0, 1] ** 2),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    output = args.repo / "examples/mirroropd/docs/infra/performance/full-vocab/data/update-horizon"
    output.mkdir(parents=True, exist_ok=True)
    results = {
        run: summarize(args.repo / "runs/reuse-compare-20261124" / run / "metrics.jsonl")
        for run in ("reuse8", "fork8", "long0")
    }
    result = dict(
        caveat="Actor block minus nested inner evaluation timers; readout/RPC overhead remains. "
        "Cross-batch OLS is observational, not the causal speedup of prefix cropping. "
        "Reuse8 changes evaluation protocol during the run; long0 is one batch, not a length sweep.",
        runs=results,
        historical_small_batch=dict(
            source="../aggregate-future-20261104/actor-paired-summary.json",
            short_response_tokens=512,
            long_response_tokens=8192,
            short_seconds=4.821,
            long_seconds=5.572,
            short_saving_fraction=1 - 4.821 / 5.572,
            caveat="Different token budgets and engine calls across lengths; noisy offloaded 2-GPU batch8 benchmark.",
        ),
    )
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, color in (("reuse8", "#2563eb"), ("fork8", "#d97706"), ("long0", "#059669")):
        run = results[name]
        points = run["points"]
        x = np.array([p["input_tokens"] / 1000 for p in points])
        y = np.array([p["residual_seconds_per_update"] for p in points])
        axes[0].scatter(x, y, label=f"{name} (n={len(x)})", alpha=0.7, color=color, s=24)
    axes[0].set(xlabel="Input tokens per batch (thousands)", ylabel="Residual actor seconds / update")
    axes[0].legend()
    axes[0].set_title("8 GPUs: natural batch variation")
    axes[1].bar(["64-token prefix", "1024-token prefix"], [4.821, 5.572], color=["#059669", "#2563eb"])
    axes[1].set(ylabel="Actor seconds (median)", title="2 GPUs, batch8: existing cropped inputs", ylim=(0, 6.5))
    fig.savefig(output / "timing.png", dpi=180)
    fig.savefig(output / "timing.pdf")
    print(json.dumps({k: {f: v for f, v in r.items() if f != "points"} for k, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
