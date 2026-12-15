# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Online scalar reporting from complete teacher/current action traces."""

from pathlib import Path

import numpy as np

from .teacher_behavior_length import TraceReadout

THRESHOLDS = (0.5, 1, 2, 4, 8, 16, 32, 128, 256, 512)


def stopping_metrics(records, thresholds=THRESHOLDS):
    """Include the crossing token; no hit retains actual length (right censored)."""
    metrics = {"prefix_stopping/responses": len(records)}
    if not records:
        raise ValueError("No complete response traces")
    lengths = np.array([len(r["response_token_ids"]) for r in records])
    if np.any(lengths <= 0):
        raise ValueError("Empty response")
    metrics["prefix_stopping/full_length_mean"] = float(lengths.mean())
    for space, qkey, pkey in (
        ("native", "teacher_logprob", "current_logprob"),
        ("legal", "teacher_legal_logprob", "current_legal_logprob"),
    ):
        differences = []
        for record, length in zip(records, lengths, strict=True):
            q, p = np.asarray(record[qkey], dtype=np.float64), np.asarray(record[pkey], dtype=np.float64)
            if q.shape != (length,) or p.shape != q.shape or not np.isfinite(q - p).all():
                raise ValueError("Incomplete/nonfinite paired action logs")
            differences.append(q - p)
        for mode in ("one_sided", "two_sided", "absolute_increments"):
            for threshold in thresholds:
                if threshold <= 0:
                    raise ValueError("Threshold must be positive")
                retained, hits = [], []
                for diff in differences:
                    sums = np.cumsum(diff)
                    signal = np.cumsum(np.abs(diff)) if mode == "absolute_increments" else sums
                    crossed = signal < -threshold if mode == "one_sided" else np.abs(signal) > threshold
                    indices = np.flatnonzero(crossed)
                    hits.append(bool(len(indices)))
                    retained.append(int(indices[0]) + 1 if len(indices) else len(diff))
                retained = np.asarray(retained)
                stem = f"prefix_stopping/{space}/{mode}/a{threshold:g}"
                metrics.update(
                    {
                        f"{stem}/retained_mean": float(retained.mean()),
                        f"{stem}/retained_p25": float(np.quantile(retained, 0.25)),
                        f"{stem}/retained_median": float(np.median(retained)),
                        f"{stem}/retained_p75": float(np.quantile(retained, 0.75)),
                        f"{stem}/hit_fraction": float(np.mean(hits)),
                        f"{stem}/retained_fraction_mean": float(np.mean(retained / lengths)),
                        f"{stem}/token_saving_fraction": float(1 - retained.sum() / lengths.sum()),
                    }
                )
    return metrics


class PrefixStoppingReadout(TraceReadout):
    """Aggregate all ranks' pre-update traces into the ordinary SwanLab log."""

    def on_optimizer_update(self, trainer):
        before = trainer.actor_optimizer_step - 1
        folder = Path(trainer.config.trainer.default_local_dir).parent / "student-traces"
        paths = sorted((folder / f"before-update-{before:06d}").glob("*.npz"))
        expected = int(trainer.config.data.train_batch_size)
        if len(paths) != expected:
            raise ValueError(f"Prefix capture incomplete before update{before}: {len(paths)}/{expected}")
        records = []
        for path in paths:
            with np.load(path) as data:
                record = {key: data[key].copy() for key in data.files}
            if int(record["optimizer_step_before"]) != before:
                raise ValueError("Wrong trace optimizer coordinate")
            records.append(record)
        metrics = super().on_optimizer_update(trainer)
        metrics.update(stopping_metrics(records))
        cap = int(trainer.config.actor_rollout_ref.rollout.response_length)
        metrics["prefix_stopping/training_response_cap"] = cap
        metrics["prefix_stopping/cap_reached_fraction"] = float(
            np.mean([len(record["response_token_ids"]) == cap for record in records])
        )
        metrics["prefix_stopping/optimizer_step_before"] = before
        metrics["prefix_stopping/outer"] = before // trainer.reuse_controller.current + 1
        metrics["prefix_stopping/inner_before"] = before % trainer.reuse_controller.current
        return metrics
