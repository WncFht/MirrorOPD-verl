# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA event synchronization and timing helpers for native benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _validate_counts(warmup: int, repeats: int) -> tuple[int, int]:
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    return warmup, repeats


def sync_time_ms(fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 5) -> tuple[float, float]:
    """Return ``(median_ms, peak_allocated_mib)`` using per-iteration CUDA events."""
    warmup_n, repeat_n = _validate_counts(warmup, repeats)
    import torch

    for _ in range(warmup_n):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    for _ in range(repeat_n):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    median_ms = times[len(times) // 2]
    peak_mib = float(torch.cuda.max_memory_allocated()) / (1024**2)
    return median_ms, peak_mib


def benchmark_cuda_fn(fn: Callable[[], Any], *, warmup: int = 3, repeats: int = 20) -> dict[str, float]:
    """Return batched ``milliseconds`` and ``additional_peak_mib`` above baseline allocation."""
    warmup_n, repeat_n = _validate_counts(warmup, repeats)
    import torch

    for _ in range(warmup_n):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat_n):
        fn()
    end.record()
    end.synchronize()
    return {
        "milliseconds": float(start.elapsed_time(end)) / repeat_n,
        "additional_peak_mib": float(torch.cuda.max_memory_allocated() - baseline) / (1024**2),
    }
