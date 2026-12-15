# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Retrospective development-bank stopping on an unchanged fixed16 trajectory.

This uses only observations available at each decision. It does not simulate
future refreshed rollouts, optimizer state changes, probe costs, or task scores.
The epsilon=0 rule is a transparent illustrative candidate, not calibrated noise.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / "examples/mirroropd"
SOURCE = (
    ROOT
    / "research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116"
    / "training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"
)
MAIN = "eval/rkl/public_initial/dataset/math/question_mean"
DEV = "eval/rkl/public_initial/dataset/development_math/question_mean"


def main():
    raw = SOURCE.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != "dbb128915ec4ecb0ce7dd6c8300c70db1370fd482e5f1aad8e132118b1e6a390":
        raise ValueError("Historical source changed")
    banks, updates = {}, {}
    for line in raw.splitlines():
        data = json.loads(line).get("data", {})
        step = int(data.get("step/optimizer", -1))
        if MAIN in data:
            banks[step] = data
        if data.get("optim/actor/update_applied") == 1:
            updates[step] = data
    if set(banks) != set(range(1281)) or set(updates) != set(range(1, 1281)):
        raise ValueError("Incomplete fixed16 history")
    rows, groups = [], {}
    for start in range(0, 1280, 16):
        stop, previous = 16, 4
        for k in (8, 10, 12, 14):
            if banks[start + k][DEV] > banks[start + previous][DEV]:
                stop = k
                break
            previous = k
        rows.append(
            dict(
                start=start,
                used=stop,
                main_delta_vs16=banks[start + stop][MAIN] - banks[start + 16][MAIN],
            )
        )
    for name, lo, hi in (("early", 0, 208), ("frozen_plateau", 208, 560), ("extension", 560, 1280)):
        selected = [row for row in rows if lo <= row["start"] < hi]
        starts = [row["start"] for row in selected]
        paths = np.array([[banks[s + k][MAIN] for k in range(17)] for s in starts])
        dev = np.array([[banks[s + k][DEV] for k in range(17)] for s in starts])
        loss_drop = np.array(
            [updates[s + 1]["distill/teacher_rkl"] - updates[s + 16]["distill/teacher_rkl"] for s in starts]
        )
        change = np.array([row["main_delta_vs16"] for row in selected])
        groups[name] = dict(
            n=len(selected),
            mean_reuse=float(np.mean([row["used"] for row in selected])),
            stop_histogram={str(k): sum(row["used"] == k for row in selected) for k in (8, 10, 12, 14, 16)},
            main_better_than16=int(sum(change < 0)),
            main_worse_than16=int(sum(change > 0)),
            main_equal_to16=int(sum(change == 0)),
            main_mean_delta_vs16=float(change.mean()),
            fixed12_mean_delta_vs16=float(np.mean(paths[:, 12] - paths[:, 16])),
            train_drop_giveback_pearson=float(np.corrcoef(loss_drop, paths[:, 16] - paths.min(axis=1))[0, 1]),
            dev_main_inner8to12_sign_agreement=int(sum((dev[:, 12] > dev[:, 8]) == (paths[:, 12] > paths[:, 8]))),
            dev_main_inner8to12_pearson=float(np.corrcoef(dev[:, 12] - dev[:, 8], paths[:, 12] - paths[:, 8])[0, 1]),
        )
    result = dict(
        source=str(SOURCE.relative_to(REPO)),
        sha256=sha,
        rule=(
            "Score fixed initial development_math at inner4,8,10,12,14; "
            "stop at first strict increase from previous check; min8 max16 epsilon0; keep current weights"
        ),
        interpretation=(
            "Retrospective states only; no refreshed training, cost savings, "
            "noise calibration or independent generalization claim"
        ),
        dev_questions=int(banks[0][DEV.replace("question_mean", "rows")]),
        groups=groups,
        rows=rows,
    )
    output = ROOT / "docs/experiments/reuse-budget/inner-bank/stopping-signals/data/signal-replay.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
