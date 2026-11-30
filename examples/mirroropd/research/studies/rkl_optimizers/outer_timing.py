"""Analyze recorded outer timers without double-counting per-update evaluation."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def describe(values):
    a = np.asarray(values, dtype=float)
    return dict(
        n=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        min=float(a.min()),
        max=float(a.max()),
        p90=float(np.quantile(a, 0.9)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.run / "power25_reuse16/metrics.jsonl"
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    evaluations = defaultdict(list)
    for row in records:
        d = row["data"]
        if "perf/timing/evaluation_seconds" in d and "step/inner" in d:
            evaluations[int(d["step/outer"])].append(d["perf/timing/evaluation_seconds"])
    rows = []
    for row in records:
        d = row["data"]
        if "perf/timing/outer_step_seconds" not in d:
            continue
        outer = int(d["step/outer"])
        evals = evaluations[outer]
        assert len(evals) == 16, f"Incomplete eval timers in outer {outer}"
        t = {k.removeprefix("perf/timing/"): v for k, v in d.items() if k.startswith("perf/timing/")}
        entry = dict(
            outer=outer,
            update=row["step"],
            total=t["outer_step_seconds"],
            rollout=t["rollout_pipeline_seconds"],
            rollout_batch=t["rollout_batch_seconds"],
            teacher_transfer=t["teacher_transfer_seconds"],
            teacher_forward=t["teacher_forward_seconds"],
            actor_inclusive=t["update_actor_seconds"],
            evaluation=sum(evals),
            actor_excluding_evaluation=t["update_actor_seconds"] - sum(evals),
            weight_sync=t["update_weights_seconds"],
            checkpoint=t.get("save_checkpoint_seconds", 0),
            request_min=d["perf/request_latency/generate_sequences/min_seconds"],
            request_mean=d["perf/request_latency/generate_sequences/mean_seconds"],
            request_max=d["perf/request_latency/generate_sequences/max_seconds"],
            response_length_mean=d["rollout/response_length/mean"],
            response_length_max=d["rollout/response_length/max"],
            length_stop_fraction=d["rollout/finish_reason/length_fraction"],
        )
        entry["other"] = entry["total"] - sum(
            entry[k]
            for k in ["rollout", "teacher_transfer", "teacher_forward", "actor_inclusive", "weight_sync", "checkpoint"]
        )
        entry["update_excluding_eval_mean"] = entry["actor_excluding_evaluation"] / 16
        entry["update_including_eval_mean"] = entry["actor_inclusive"] / 16
        entry["request_max_minus_mean"] = entry["request_max"] - entry["request_mean"]
        rows.append(entry)
    steady = [r for r in rows if r["outer"] > 1]
    recent = steady[-10:]
    stats = {
        name: {k: describe([r[k] for r in subset]) for k in rows[0] if k not in ["outer", "update"]}
        for name, subset in [("steady", steady), ("recent10", recent)]
    }
    remaining = []
    log = args.run / "queue-worker.log"
    for match in re.finditer(r"pending: (\d+), running: (\d+), finished: (\d+), failure: (\d+)", log.read_text()):
        remaining.append(
            dict(zip(["pending", "running", "finished", "failure"], map(int, match.groups()), strict=True))
        )
    # ReplayBuffer logs these once after ~60s of polling, not at percentile completion times.
    payload = dict(
        run=str(args.run),
        metrics_sha256=hashlib.sha256(raw).hexdigest(),
        complete_outers=[r["outer"] for r in rows],
        first_outer=rows[0],
        statistics=stats,
        evaluation_per_update=describe([t for r in steady for t in evaluations[r["outer"]]]),
        checkpoints=[{k: r[k] for k in ["outer", "update", "checkpoint"]} for r in rows if r["checkpoint"]],
        progress_poll_after_about60s=remaining,
        limits=[
            "Exclude outer1 warmup: rollout_batch and driver pipeline windows differ there.",
            "Actor timer contains 16 sequential evaluations. Subtract their measured timers before dividing by 16.",
            "Actor excluding eval still includes RPC, transfer, metrics and logging overhead; not GPU kernel time.",
            "Per-request min/mean/max latencies exist; no per-request completion list or latency quantiles persisted.",
            "Max minus mean is a latency dispersion diagnostic, not the last 10 percent drain time.",
            "Completion poll is sampled after roughly60 seconds; it does not identify P50/P90/P99 completion times.",
        ],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "outer-timing.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    names = [
        "rollout",
        "teacher_transfer",
        "teacher_forward",
        "actor_excluding_evaluation",
        "evaluation",
        "weight_sync",
        "checkpoint",
        "other",
    ]
    labels = [
        "Rollout",
        "Teacher transfer",
        "Teacher forward",
        "16 updates (excl. eval)",
        "16 held-out evaluations",
        "Weight sync",
        "Checkpoint",
        "Other",
    ]
    bottom = 0
    for name, label in zip(names, labels, strict=True):
        value = stats["recent10"][name]["mean"]
        axes[0].barh([0], [value], left=bottom, label=f"{label}: {value:.1f}s")
        bottom += value
    axes[0].set_title(f"Recent {len(recent)} complete outers: {bottom:.1f}s mean")
    axes[0].set_xlabel("Wall time (seconds)")
    axes[0].set_yticks([])
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2)
    for key, label in [
        ("request_min", "Fastest request"),
        ("request_mean", "Mean request"),
        ("request_max", "Slowest request"),
        ("rollout", "Driver rollout stage"),
    ]:
        axes[1].plot([r["outer"] for r in steady], [r[key] for r in steady], "o-", label=label, markersize=3)
    axes[1].set_title("Real request latency range; not completion percentiles")
    axes[1].set_xlabel("Outer")
    axes[1].set_ylabel("Seconds")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    for suffix in ["png", "pdf"]:
        fig.savefig(args.output / f"outer-timing.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(dict(recent10=stats["recent10"], evaluation=payload["evaluation_per_update"]), indent=2))


if __name__ == "__main__":
    main()
