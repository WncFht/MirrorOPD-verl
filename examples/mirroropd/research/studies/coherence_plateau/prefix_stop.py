# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay random stopping on archived full trajectories, integrating out the threshold."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("runs/prefix-budget-followup-20261201")
QWEN = ROOT / "qwen4bi-full5-signals-top16/checkpoints/prefix-statistics"
JUST = ROOT / "top16-signal-priority/justrl-replay/rows"
COLUMNS = ["expected_delta", "rkl", "entropy"]


def load_batches():
    rows = []
    for path in sorted(JUST.glob("row-*.npz")):
        with np.load(path) as data:
            rows.append([data[k] for k in COLUMNS])
    assert len(rows) == 48
    yield "JustRL", rows
    for i in range(1, 6):
        rows, seen = [], set()
        for path in sorted((QWEN / f"outer-{i:06d}").glob("*/statistics.parquet")):
            table = pq.read_table(path, columns=["trajectory_hash", *COLUMNS])
            for row in table.to_pylist():
                assert row["trajectory_hash"] not in seen
                seen.add(row["trajectory_hash"])
                rows.append([row[k] for k in COLUMNS])
        assert len(rows) == 64
        yield f"Qwen{i}", rows


def replay(rows, block=256):
    output = []
    for row in rows:
        cost, kl, entropy = np.asarray(row, dtype=float)
        assert np.isfinite(row).all() and len(cost) >= 2
        n = len(cost)
        w = np.exp(-np.r_[0.0, np.maximum(cost[:-1], 0).cumsum()] / 512)
        # A block starts if and only if its first position survives. Generate through its end.
        decoded = w[::block] @ np.diff(np.r_[np.arange(0, n, block), n])
        assert w.sum() - 1e-8 <= decoded <= min(n, w.sum() + block - 1) + 1e-8
        # E[length^2] from survival probabilities, conditional on this potential trajectory.
        variance = w @ np.arange(1, 2 * n, 2) - w.sum() ** 2
        k = max(1, n // 10)
        output.append(
            [
                n,
                w.sum(),
                decoded,
                w[-1],
                variance,
                kl.sum(),
                w @ kl,
                entropy[-k:].mean() - entropy[:k].mean(),
                kl[-k:].mean() - kl[:k].mean(),
            ]
        )
    n, mass, decode, last, var, full, weighted, dh, dk = np.array(output).T
    return dict(
        count=len(rows),
        tokens=int(n.sum()),
        kept=mass.sum() / n.sum(),
        decode=decode.sum() / n.sum(),
        final_position=last.mean(),
        batch_length_cv=var.sum() ** 0.5 / mass.sum(),
        full_rkl=full.sum() / n.sum(),
        weighted_rkl=weighted.sum() / mass.sum(),
        between=(mass @ (full / n)) / mass.sum() - full.sum() / n.sum(),
        within=(weighted.sum() - (mass @ (full / n))) / mass.sum(),
        entropy_change=dh.mean(),
        rkl_change=dk.mean(),
    )


if __name__ == "__main__":
    print(json.dumps({k: replay(rows) for k, rows in load_batches()}, indent=2, allow_nan=False))
