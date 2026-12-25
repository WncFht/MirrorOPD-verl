# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib multi-worker spawn pool, GPU token resolution, and LPT scheduling."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

from examples.mirroropd.launchers.runtime import (
    resolve_visible_gpu_tokens,
    run_pool_fail_fast,
)

T = TypeVar("T")


def exclusive_lock(path: str | os.PathLike[str], *args: Any, **kwargs: Any):
    """Acquire an exclusive cross-process lock via Layer 1 ``launchers.runtime``."""
    from examples.mirroropd.launchers.runtime import exclusive_lock as _runtime_exclusive_lock

    return _runtime_exclusive_lock(path, *args, **kwargs)


def _validate_nonneg_int(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def local_cuda_device(
    visible_ordinal: int = 0,
    *,
    gpu_tokens: Sequence[str] | None = None,
    cuda_available: bool | None = None,
) -> str:
    """Return the process-local PyTorch device string (``'cuda:<ordinal>'`` or ``'cpu'``)."""
    ordinal = _validate_nonneg_int(visible_ordinal, "visible_ordinal", minimum=0)
    if gpu_tokens is not None:
        if len(gpu_tokens) == 0:
            return "cpu"
        if ordinal >= len(gpu_tokens):
            raise ValueError(
                f"visible_ordinal={ordinal} out of range for {len(gpu_tokens)} visible GPU token(s): {list(gpu_tokens)}"
            )
    if cuda_available is None:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        if not has_cuda:
            return "cpu"
        device_count = int(torch.cuda.device_count())
        if device_count <= 0:
            return "cpu"
        if ordinal >= device_count:
            raise ValueError(f"visible_ordinal={ordinal} out of range for {device_count} visible CUDA device(s)")
        return f"cuda:{ordinal}"
    return f"cuda:{ordinal}" if cuda_available else "cpu"


def configure_worker_device(
    *,
    allow_tf32: bool = False,
    cpu_threads: int | None = None,
) -> dict[str, Any]:
    """Lazily import ``torch`` and configure matmul TF32 precision and CPU thread count."""
    import torch

    tf32 = bool(allow_tf32)
    precision = "high" if tf32 else "highest"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision(precision)
    if cpu_threads is not None:
        threads = _validate_nonneg_int(cpu_threads, "cpu_threads", minimum=1)
        torch.set_num_threads(threads)
    return {
        "allow_tf32": tf32,
        "float32_matmul_precision": precision,
        "cpu_threads": int(torch.get_num_threads()),
    }


def compute_shard_count(num_items: int, max_workers: int) -> int:
    """Return the active shard count bounded by both item count and worker cap."""
    _validate_nonneg_int(num_items, "num_items", minimum=0)
    _validate_nonneg_int(max_workers, "max_workers", minimum=1)
    return min(num_items, max_workers)


def split_interleaved(items: Sequence[T], num_shards: int) -> list[list[T]]:
    """Distribute ``items`` round-robin across up to ``num_shards`` non-empty shards."""
    _validate_nonneg_int(num_shards, "num_shards", minimum=1)
    if not items:
        return []
    n = min(len(items), num_shards)
    shards: list[list[T]] = [[] for _ in range(n)]
    for idx, item in enumerate(items):
        shards[idx % n].append(item)
    return shards


def _quadratic_cost(raw_lengths: int | float | Iterable[int | float], alpha: float, beta: float) -> float:
    if isinstance(raw_lengths, bool):
        raise ValueError(f"Expected numeric length(s), got bool {raw_lengths!r}")
    if isinstance(raw_lengths, int | float):
        length = float(raw_lengths)
        if not math.isfinite(length) or length < 0.0:
            raise ValueError(f"Length must be finite and non-negative, got {raw_lengths!r}")
        return alpha * length + beta * length * length
    total = 0.0
    for entry in raw_lengths:
        if isinstance(entry, bool) or not isinstance(entry, int | float):
            raise ValueError(f"Expected numeric length entry, got {entry!r}")
        length = float(entry)
        if not math.isfinite(length) or length < 0.0:
            raise ValueError(f"Length must be finite and non-negative, got {entry!r}")
        total += alpha * length + beta * length * length
    return total


def sort_lpt_quadratic(
    items: Sequence[T],
    lengths_fn: Callable[[T], int | float | Iterable[int | float]],
    alpha: float = 1.0,
    beta: float = 0.0,
) -> list[T]:
    """Return ``items`` sorted descending by ``alpha * L + beta * L**2`` with stable tie-breaking."""
    a = float(alpha)
    b = float(beta)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"alpha and beta must be finite, got alpha={alpha!r}, beta={beta!r}")
    scored = [(-_quadratic_cost(lengths_fn(item), a, b), idx, item) for idx, item in enumerate(items)]
    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [item for _, _, item in scored]


__all__ = [
    "compute_shard_count",
    "configure_worker_device",
    "exclusive_lock",
    "local_cuda_device",
    "resolve_visible_gpu_tokens",
    "run_pool_fail_fast",
    "sort_lpt_quadratic",
    "split_interleaved",
]
