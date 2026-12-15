# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit training-only features against future fixed16 bank changes offline.

At decision after eight optimizer updates, only pre-update theta0..theta7
training records are used. Fixed heldout RKL appears solely in offline labels.
Scalar gradient norms do not reconstruct mirror, Armijo, or secant residuals.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
SOURCE = (
    REPO
    / "examples/mirroropd/research-evidence/reuse-and-optimizers"
    / "fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"
)
ALIGNED = REPO / "runs/tim-aligned-full-vocab-50outer-20261122/metrics.jsonl"
OUTPUT = (
    REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank/stopping-signals/data/training-signals.json"
)
GRAD_KEY = "optim/actor/grad_norm_preclip"
LOSS_KEY = "distill/teacher_rkl"
BANK_KEY = "eval/rkl/public_initial/dataset/math/question_mean"
EXPECTED_SHA = "dbb128915ec4ecb0ce7dd6c8300c70db1370fd482e5f1aad8e132118b1e6a390"
FORMULAS = {
    "gradient_norm_now": "G7",
    "gradient_norm_relative": "G7/G0",
    "gradient_norm_relative_change": "(G7-G5)/G5",
    "loss_drop_observed": "L0-L7",
    "recent_descent_per_update": "(L5-L7)/2",
    "recent_over_early_descent": "((L5-L7)/2)/((L0-L3)/3)",
    "loss_second_difference": "L7-2*L6+L5",
    "recent_descent_over_gradient_squared": "((L5-L7)/2)/(G7**2)",
    "gradient_norm_difference_bound": "abs(G7-G6), only a lower bound on norm(g7-g6)",
    "head_recent_descent": "(head_L5-head_L7)/2",
    "tail_recent_descent": "(tail_L5-tail_L7)/2",
}


def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def audit_metrics(path):
    raw = path.read_bytes()
    keys, count = set(), 0
    for line in raw.splitlines():
        record = json.loads(line)
        data = record.get("data", record)
        if data.get("optim/actor/update_applied") == 1:
            count += 1
            keys.update(data)
    selected = sorted(key for key in keys if key.startswith(("distill/", "optim/actor/")))
    return dict(
        source=str(path.relative_to(REPO)),
        sha256=hashlib.sha256(raw).hexdigest(),
        successful_updates=count,
        observed_training_keys=selected,
    )


def main():
    raw = SOURCE.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA:
        raise ValueError("Historical source changed")
    updates, bank = {}, {}
    for line in raw.splitlines():
        data = json.loads(line).get("data", {})
        step = int(data.get("step/optimizer", -1))
        if data.get("optim/actor/update_applied") == 1:
            if step in updates:
                raise ValueError("Duplicate optimizer update")
            updates[step] = data
        if BANK_KEY in data:
            if step in bank:
                raise ValueError("Duplicate bank state")
            bank[step] = data[BANK_KEY]
    if set(updates) != set(range(1, 1281)) or set(bank) != set(range(1281)):
        raise ValueError("Incomplete source")
    groups = {}
    for name, low, high in (
        ("early_13", 0, 208),
        ("old_platform_22", 208, 560),
        ("extension_45", 560, 1280),
    ):
        rows = []
        for start in range(low, high, 16):
            observed = [updates[start + j] for j in range(1, 9)]
            loss = np.array([d[LOSS_KEY] for d in observed])
            grad = np.array([d[GRAD_KEY] for d in observed])
            recent = (loss[5] - loss[7]) / 2
            head = [d["distill/teacher_rkl_position/p00_10/mean"] for d in observed]
            tail = [d["distill/teacher_rkl_position/p90_100/mean"] for d in observed]
            features = dict(
                zip(
                    FORMULAS,
                    (
                        grad[7],
                        grad[7] / grad[0],
                        (grad[7] - grad[5]) / grad[5],
                        loss[0] - loss[7],
                        recent,
                        recent / ((loss[0] - loss[3]) / 3),
                        loss[7] - 2 * loss[6] + loss[5],
                        recent / grad[7] ** 2,
                        abs(grad[7] - grad[6]),
                        (head[5] - head[7]) / 2,
                        (tail[5] - tail[7]) / 2,
                    ),
                    strict=True,
                )
            )
            rows.append(
                dict(
                    outer_start=start,
                    features={k: float(v) for k, v in features.items()},
                    offline_future_change=bank[start + 16] - bank[start + 8],
                )
            )
        label = np.array([row["offline_future_change"] for row in rows])
        statistics = {}
        for feature in FORMULAS:
            values = np.array([row["features"][feature] for row in rows])
            statistics[feature] = dict(
                pearson=corr(values, label),
                minimum=float(values.min()),
                maximum=float(values.max()),
            )
        groups[name] = dict(
            n=len(rows),
            harmful_future_count=int(sum(label > 0)),
            feature_statistics=statistics,
            rows=rows,
        )
    missing = [
        "logit variance or log(p/T) second moments",
        "RKL logit derivative norm",
        "parameter update norm",
        "Adam first/second moment summaries",
        "gradient vectors, consecutive gradient dot products, or parameter steps",
    ]
    result = dict(
        source=str(SOURCE.relative_to(REPO)),
        source_sha256=sha,
        grad_key=GRAD_KEY,
        loss_key=LOSS_KEY,
        offline_bank_key=BANK_KEY,
        definitions=dict(
            decision="After eight successful optimizer updates of the same outer",
            indexing="Lj,Gj evaluated before update j+1; only j=0..7 available",
            future_label="K16-K8; positive means remaining eight updates harmed the fixed bank",
            formulas=FORMULAS,
        ),
        groups=groups,
        original_metric_audit=audit_metrics(SOURCE),
        aligned_metric_audit=audit_metrics(ALIGNED),
        missing_from_both_training_logs=missing,
        limitations=[
            "No heldout value enters any online feature; labels are used offline only",
            "One correlated training trajectory, no independent seeds or fitted control policy",
            "Scalar gradient norm changes are not mirror descent or secant residuals",
            "AdamW and clipping invalidate eta*gradient_norm_squared as actual predicted decrease",
            "Original kappa=0 eta=1 full-vocab OPD; aligned run changes execution and has outer-level heldout",
            "Training loss drops remain descriptive; no causal prediction or counterfactual refresh claim",
        ],
    )
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({name: group["feature_statistics"] for name, group in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
