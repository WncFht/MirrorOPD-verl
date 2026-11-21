# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read native update and paired heldout artifacts; produce reproducible summaries."""

import json
import re

import matplotlib
import numpy as np
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import OUTPUT as ROOT
from .paths import RUN


def main():
    updates = []
    for outer in range(1, 51):
        records = pq.read_table(RUN / f"evaluation/updates/actor-outer-{outer:03d}.parquet").to_pylist()
        if len(records) != 16:
            raise ValueError(f"Incomplete optimizer records at {outer}")
        for inner, row in enumerate(records):
            m = dict(row["metrics"])
            updates.append(dict(outer=outer, inner_preupdate=inner, **m))
    heldout = {
        x["outer"]: x["metrics"] for x in map(json.loads, (RUN / "heldout-metrics.jsonl").read_text().splitlines())
    }
    if set(heldout) != set(range(51)):
        raise ValueError("Missing heldout outer")
    rkl_key = "optim/actor/distillation_loss"
    log = (RUN / "supervisor.log").read_text(errors="replace")
    lengths = {
        int(o): float(v) for o, v in re.findall(r"step/outer:(\d+) - rollout/response_length/mean:([0-9.]+)", log)
    }
    train = []
    for outer in range(1, 51):
        u = [x for x in updates if x["outer"] == outer]
        train.append(
            dict(
                outer=outer,
                first=u[0][rkl_key],
                last=u[-1][rkl_key],
                mean=float(np.mean([x[rkl_key] for x in u])),
                length=lengths.get(outer),
            )
        )
    baseline = pq.read_table(RUN / "evaluation/events/outer-000/rkl.parquet").to_pylist()
    final = pq.read_table(RUN / "evaluation/events/outer-050/rkl.parquet").to_pylist()
    base = {(x["bank"], x["id"]): x for x in baseline}
    groups = {}
    rng = np.random.default_rng(42)
    for bank in ("public_initial", "public_teacher"):
        for source in ("DAPO", "MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"):
            rows = [x for x in final if x["bank"] == bank and x["dataset"] == source]
            b = np.array([base[bank, x["id"]]["rkl_sum"] / base[bank, x["id"]]["tokens"] for x in rows])
            f = np.array([x["rkl_sum"] / x["tokens"] for x in rows])
            change = f - b
            boots = change[rng.integers(len(rows), size=(5000, len(rows)))].mean(1)
            groups[f"{bank}/{source}"] = dict(
                n=len(rows),
                initial=float(b.mean()),
                final=float(f.mean()),
                reduction_percent=float(100 * (1 - f.mean() / b.mean())),
                median=float(np.median(f)),
                p90=float(np.quantile(f, 0.9)),
                improved_fraction=float(np.mean(change < 0)),
                paired_change=float(change.mean()),
                paired_bootstrap_ci95=np.quantile(boots, [0.025, 0.975]).tolist(),
                token_mean=sum(x["rkl_sum"] for x in rows) / sum(x["tokens"] for x in rows),
            )
    accuracy = {}
    for outer in (0, 10, 20, 30, 40, 50):
        folder = RUN / ("bootstrap/initial-accuracy" if outer == 0 else f"evaluation/events/outer-{outer:03d}/accuracy")
        rows = [x for p in folder.glob("scores/*.parquet") for x in pq.read_table(p).to_pylist()]
        rows = [x for x in rows if x["dataset"] == "MATH-500"]
        accuracy[outer] = dict(n=len(rows), accuracy=sum(x["score"] for x in rows) / len(rows))
    out = dict(
        training=train,
        heldout_by_source=groups,
        math_accuracy=accuracy,
        snapshots={
            o: {k: v for k, v in heldout[o].items() if k.endswith("/all/question_mean")}
            for o in (0, 10, 20, 29, 30, 31, 40, 50)
        },
        fresh_math={
            o: heldout[o]["eval/rkl/public_current/dataset/MATH-500/question_mean"] for o in (0, 10, 20, 30, 40, 50)
        },
        updates=updates,
        interpretation=(
            "Each training observation is pre-update on reused sampled histories; "
            "last means before inner update16, not after it."
        ),
    )
    (ROOT / "training-analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    for key in ("first", "last", "mean"):
        ax.plot(range(1, 51), [x[key] for x in train], label=key)
    ax.set(title="Training RKL on each reused batch", xlabel="Outer", ylabel="Token mean reverse KL")
    ax.legend()
    ax = axes[0, 1]
    for bank in ("public_initial", "public_teacher"):
        ax.plot(range(51), [heldout[o][f"eval/rkl/{bank}/all/question_mean"] for o in range(51)], label=bank)
    ax.plot(list(accuracy), [out["fresh_math"][o] for o in accuracy], "o--", label="current student MATH128")
    ax.set(title="Fixed histories vs fresh current histories", xlabel="Outer", ylabel="Question mean reverse KL")
    ax.legend()
    for ax, bank in zip(axes[1], ("public_initial", "public_teacher"), strict=True):
        for source in ("DAPO", "MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"):
            ax.plot(
                range(51),
                [heldout[o][f"eval/rkl/{bank}/dataset/{source}/question_mean"] for o in range(51)],
                label=source,
            )
        ax.set(title=bank, xlabel="Outer", ylabel="Question mean reverse KL")
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"training-heldout.{ext}", dpi=160)
    print(
        json.dumps(
            {
                "training": [train[i - 1] for i in (1, 10, 20, 29, 30, 31, 40, 50)],
                "snapshots": out["snapshots"],
                "accuracy": accuracy,
                "sources": groups,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
