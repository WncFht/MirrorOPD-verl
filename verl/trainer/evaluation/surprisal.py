# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in teacher-only readout, compact artifacts and offline prefix metrics."""

import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pyarrow as pa
import torch
import transfer_queue as tq

from verl.workers.rollout.lifecycle import UnsafeDrainError

from .artifacts import ArtifactStore, identity
from .execution import NativeEvaluationExecution
from .native import put_fixed_rows

TEACHER_STATISTICS = pa.schema(
    [
        ("id", pa.string()),
        ("trajectory_hash", pa.string()),
        ("response_mask", pa.list_(pa.bool_())),
        ("teacher_logprob", pa.list_(pa.float32())),
        ("teacher_entropy", pa.list_(pa.float32())),
        ("teacher_varentropy", pa.list_(pa.float32())),
    ],
    metadata={b"verl.evaluation.teacher_statistics": b"1"},
)


@dataclass(frozen=True)
class TeacherStatisticsBudget:
    token_chunk: int = 128
    vocab_chunk: int = 8192
    window_tokens: int = 65536
    window_rows: int = 32

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in asdict(self).values()):
            raise ValueError("Positive integer teacher statistics budgets required")


@dataclass(frozen=True)
class PrefixScoreConfig:
    kappa: float = 0.0
    sigma_min: float = 1e-3
    uncertainty_window: int = 16

    def __post_init__(self):
        if not math.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError("kappa must be finite and nonnegative")
        if not math.isfinite(self.sigma_min) or self.sigma_min <= 0:
            raise ValueError("sigma_min must be finite and positive")
        if type(self.uncertainty_window) is not int or self.uncertainty_window < 1:
            raise ValueError("Positive integer uncertainty window required")


def prefix_scores(logprob, entropy, varentropy, *, config=None):
    """Full observed path, no mask compaction: H/variance have T+1 states.

    State i predicts action i; state T is after the final action. All sums are
    FP64. Relative anomaly is NaN where H=0. Zero-probability actions retain +inf
    excess; no clipping silently changes the distribution or prefix ranking.
    """
    config = PrefixScoreConfig() if config is None else config
    lp, h, variance = (np.asarray(x, dtype=np.float64) for x in (logprob, entropy, varentropy))
    if lp.ndim != 1 or h.shape != (len(lp) + 1,) or variance.shape != h.shape:
        raise ValueError("Expected T action scores and T+1 entropy/variance states")
    if (
        np.isnan(lp).any()
        or (lp > 0).any()
        or not np.isfinite(h).all()
        or not np.isfinite(variance).all()
        or (h < 0).any()
        or (variance < 0).any()
    ):
        raise ValueError("Invalid teacher statistics")
    excess = -lp - h[:-1]
    cumulative = np.cumsum(excess)
    drifted = np.cumsum(excess - config.kappa)
    current = drifted - np.minimum.accumulate(np.minimum(drifted, 0))
    maximum = np.maximum.accumulate(current)
    n = np.arange(1, len(lp) + 1)
    begin = np.maximum(0, n - config.uncertainty_window)
    post_sum = np.concatenate(([0.0], np.cumsum(h[1:])))
    relative = np.full(len(lp), np.nan)
    np.divide(excess, h[:-1], out=relative, where=h[:-1] > 0)
    return {
        "excess": excess,
        "standardized": excess / np.maximum(np.sqrt(variance[:-1]), config.sigma_min),
        "relative": relative,
        "typicality": np.abs(excess),
        "cumulative": cumulative,
        "positive_cumulative": np.cumsum(np.maximum(excess, 0)),
        "absolute_cumulative": np.cumsum(np.abs(excess)),
        "current": current,
        "maximum": maximum,
        "uncertainty": (post_sum[n] - post_sum[begin]) / (n - begin),
    }


def _windows(rows, budget):
    window, tokens = [], 0
    seen = set()
    for row in rows:
        if not row.get("id") or row["id"] in seen:
            raise ValueError("Missing or duplicate teacher scoring trajectory ID")
        seen.add(row["id"])
        size = len(row["prompt_ids"]) + len(row["response_ids"])
        if size > budget.window_tokens:
            raise ValueError("One trajectory exceeds the teacher scoring token window")
        if window and (len(window) >= budget.window_rows or tokens + size > budget.window_tokens):
            yield window
            window, tokens = [], 0
        window.append(row)
        tokens += size
    if window:
        yield window


def surprisal_metrics(rows, *, config=None):
    """Explicit sequence means and coverage; prefix alarms require intact paths.

    Masked/tool trajectories retain all primitive states, but are excluded from
    prefix-alarm aggregates. Token diagnostics still use their original masks.
    Return scalar logger keys; never log per-token arrays to experiment trackers.
    """
    config = PrefixScoreConfig() if config is None else config
    total_rows = valid_rows = selected_tokens = full_paths = 0
    aggregates = {}
    token_values = {}
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError("Duplicate teacher metric trajectory ID")
        seen.add(row["id"])
        total_rows += 1
        values = prefix_scores(row["teacher_logprob"], row["teacher_entropy"], row["teacher_varentropy"], config=config)
        mask = np.asarray(row["response_mask"], dtype=bool)
        if mask.shape != values["excess"].shape:
            raise ValueError("Teacher statistics mask length mismatch")
        selected_tokens += int(mask.sum())
        if not mask.any():
            continue
        valid_rows += 1
        values.update(
            entropy=np.asarray(row["teacher_entropy"], dtype=np.float64)[:-1],
            varentropy=np.asarray(row["teacher_varentropy"], dtype=np.float64)[:-1],
            surprisal=-np.asarray(row["teacher_logprob"], dtype=np.float64),
        )
        for name in ("entropy", "varentropy", "surprisal", "excess", "standardized", "relative", "typicality"):
            aggregates.setdefault(name + "_sequence_mean", []).append(float(values[name][mask].mean()))
            token_values.setdefault(name, []).append(values[name][mask])
        if mask.all():
            full_paths += 1
            for name in (
                "cumulative",
                "positive_cumulative",
                "absolute_cumulative",
                "current",
                "maximum",
                "uncertainty",
            ):
                aggregates.setdefault(name + "_final_sequence_mean", []).append(float(values[name][-1]))
    metrics = dict(
        rows=total_rows,
        valid_rows=valid_rows,
        selected_tokens=selected_tokens,
        full_paths=full_paths,
        **asdict(config),
    )
    for name, values in aggregates.items():
        finite = all(math.isfinite(value) for value in values)
        metrics[name + "_finite_rows"] = sum(math.isfinite(value) for value in values)
        if finite:
            metrics[name] = math.fsum(values) / len(values)
            for quantile in (0.5, 0.9, 0.99):
                metrics[f"{name}_p{quantile * 100:g}"] = float(np.quantile(values, quantile))
    for name, arrays in token_values.items():
        values = np.concatenate(arrays)
        finite = np.isfinite(values)
        metrics[name + "_finite_tokens"] = int(finite.sum())
        if finite.all():
            metrics[name + "_token_mean"] = float(values.mean())
            for quantile in (0.5, 0.9, 0.99):
                metrics[f"{name}_token_p{quantile * 100:g}"] = float(np.quantile(values, quantile))
    if "excess" in token_values:
        metrics["excess_positive_token_fraction"] = float(np.mean(np.concatenate(token_values["excess"]) > 0))
    return {"eval/teacher_surprisal/" + name: value for name, value in metrics.items()}


def capture_teacher_statistics(trainer, rows, *, output, teacher_identity, budget=None):
    """Publish one immutable artifact; caller parks rollout before this call.

    ``teacher_identity`` binds model/tokenizer content and forward numerics, not
    paths or labels. No actor forward, optimizer step, generation, or queue work.
    Failure leaves an active artifact for diagnosis, never a false completion.
    """
    budget = TeacherStatisticsBudget() if budget is None else budget
    if set(teacher_identity) != {"model", "tokenizer", "forward"} or not all(teacher_identity.values()):
        raise ValueError("Explicit teacher model/tokenizer/forward content identities required")
    metadata = {
        "teacher": teacher_identity,
        "distribution": {"support": "complete_lm_head", "temperature": 1.0, "transforms": [], "log_base": "e"},
        "alignment": "entropy_and_varentropy_T_plus_1_action_logprob_T",
        "reduction": "max_relative_weighted_moments_fp64_v1",
        "storage_dtype": "float32",
        "budget": asdict(budget),
    }
    metadata["measure_id"] = identity({key: value for key, value in metadata.items() if key != "budget"})
    store = ArtifactStore.create(output, kind="teacher_statistics", metadata=metadata)
    execution = NativeEvaluationExecution(trainer)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    step = trainer.actor_optimizer_step
    started = time.monotonic()
    active_rpc = begun = False
    count = tokens = windows = 0
    timing = {}
    try:
        active_rpc = True
        trainer.actor_rollout_wg.begin_rkl_readout(audit_state=False)
        active_rpc, begun = False, True
        for window in _windows(rows, budget):
            meta, by_key = put_fixed_rows(window, trainer.global_steps)
            try:
                meta = execution.balance(meta)
                meta.extra_info = dict(meta.extra_info or {}) | {
                    "teacher_statistics": {"token_chunk": budget.token_chunk, "vocab_chunk": budget.vocab_chunk}
                }
                active_rpc = True
                execution.score_teacher(meta, timing)
                active_rpc = False
                keys = [key for key, tag in zip(meta.keys, meta.tags, strict=True) if not tag.get("is_padding")]
                if len(keys) != len(by_key) or set(keys) != set(by_key):
                    raise ValueError("Teacher balancing changed logical trajectories")
                names = ["teacher_logprob", "teacher_entropy", "teacher_varentropy"]
                values = tq.kv_batch_get(keys=keys, partition_id=meta.partition_id, select_fields=names)
                result = []
                for i, key in enumerate(keys):
                    row = by_key[key]
                    arrays = {name: values[name][i].tolist() for name in names}
                    length = len(row["response_ids"])
                    if any(len(arrays[name]) != length + (name != "teacher_logprob") for name in names):
                        raise ValueError("Teacher state/action alignment mismatch")
                    # Validate the compact primitives before publishing them.
                    prefix_scores(*(arrays[name] for name in names))
                    mask = row.get("response_mask", [1] * length)
                    result.append(
                        {
                            "id": row["id"],
                            "trajectory_hash": identity([row["prompt_ids"], row["response_ids"], mask]),
                            "response_mask": list(map(bool, mask)),
                            **arrays,
                        }
                    )
                    count += 1
                    tokens += length
            finally:
                if not active_rpc:
                    tq.kv_clear(keys=list(meta.keys), partition_id=meta.partition_id)
            # Each window is bounded; no pending GPU work while writing to disk.
            store.write_rows(f"statistics/part-{windows:05d}.parquet", result, schema=TEACHER_STATISTICS)
            windows += 1
        if trainer.actor_optimizer_step != step:
            raise RuntimeError("Teacher readout advanced optimizer")
    except BaseException as exc:
        if active_rpc:
            raise UnsafeDrainError(
                "Teacher RPC did not settle; do not switch models or clear its TQ partition"
            ) from exc
        raise
    finally:
        try:
            if begun and not active_rpc:
                trainer.actor_rollout_wg.end_rkl_readout()
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
    store.finish(metadata={"rows": count, "tokens": tokens, "seconds": time.monotonic() - started, "timing": timing})
    return store
