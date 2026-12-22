# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib multi-worker spawn pool, GPU token resolution, and LPT scheduling."""

from __future__ import annotations

import math
import multiprocessing
import os
import queue
import re
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeVar

T = TypeVar("T")

_MISSING = object()
_GPU_TOKEN_RE = re.compile(r"^(?:\d+|(?:MIG-)?GPU-[A-Za-z0-9-]+)$")
_HIDDEN_GPU_SENTINELS = frozenset({"-1", "NoDevFiles"})


def exclusive_lock(path: str | os.PathLike[str], *args: Any, **kwargs: Any):
    """Acquire an exclusive cross-process lock via Layer 1 ``launchers.runtime``."""
    from examples.mirroropd.launchers.runtime import exclusive_lock as _lock

    return _lock(path, *args, **kwargs)


def _validate_nonneg_int(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def resolve_visible_gpu_tokens(
    requested: int | None = None,
    *,
    env_value: str | None = None,
) -> list[str]:
    """Parse ``CUDA_VISIBLE_DEVICES`` (indices or GPU UUIDs) and validate count if requested."""
    if requested is not None:
        _validate_nonneg_int(requested, "requested", minimum=0)
        if requested == 0:
            return []

    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if env_value is None else env_value
    if raw is None:
        if requested is None:
            return []
        return [str(i) for i in range(requested)]

    stripped = raw.strip()
    if not stripped or stripped in _HIDDEN_GPU_SENTINELS:
        if requested is not None:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES hides all devices ({raw!r})")
        return []

    tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
    if any(tok in _HIDDEN_GPU_SENTINELS for tok in tokens):
        if requested is not None:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES hides devices ({raw!r})")
        return []
    for tok in tokens:
        if not _GPU_TOKEN_RE.match(tok):
            raise ValueError(f"Invalid GPU token {tok!r} in CUDA_VISIBLE_DEVICES={raw!r}")
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"Duplicate GPU tokens in CUDA_VISIBLE_DEVICES: {tokens}")
    if requested is not None:
        if len(tokens) < requested:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES has only {len(tokens)}: {tokens}")
        return tokens[:requested]
    return tokens


def local_cuda_device(
    visible_ordinal: int = 0,
    *,
    gpu_tokens: Sequence[str] | None = None,
    cuda_available: bool | None = None,
) -> str:
    """Return the process-local PyTorch device string (``'cuda:<ordinal>'`` or ``'cpu'``).

    ``CUDA_VISIBLE_DEVICES`` masks visible devices into contiguous local ordinals
    ``0..N-1`` inside the current process regardless of physical GPU indices or UUIDs
    (e.g. ``CUDA_VISIBLE_DEVICES=5`` or ``GPU-<uuid>`` both expose ``'cuda:0'``).
    Never construct ``f'cuda:{gpu_token}'`` from physical tokens.
    """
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


def _pool_worker_entry(index: int, worker_fn: Callable[[Any], Any], payload: Any, result_queue: Any) -> None:
    try:
        value = worker_fn(payload)
    except BaseException as exc:
        tb = traceback.format_exc()
        try:
            result_queue.put((index, False, f"{type(exc).__name__}: {exc}", tb))
        finally:
            result_queue.close()
            result_queue.join_thread()
        raise SystemExit(1) from exc
    result_queue.put((index, True, value, None))
    result_queue.close()
    result_queue.join_thread()


def _terminate_and_reap(procs: Sequence[Any], term_timeout: float = 5.0) -> None:
    started = [proc for proc in procs if proc.pid is not None]
    for proc in started:
        if proc.is_alive():
            proc.terminate()
    deadline = time.monotonic() + max(0.0, float(term_timeout))
    for proc in started:
        if proc.is_alive():
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            proc.join(timeout=0.0)
    for proc in started:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)


def _normalize_env_overrides(
    env_overrides: Mapping[str, str | None] | Sequence[Mapping[str, str | None] | None] | None,
    count: int,
) -> list[Mapping[str, str | None] | None]:
    if env_overrides is None:
        return [None] * count
    if isinstance(env_overrides, Mapping):
        return [env_overrides] * count
    overrides_list = list(env_overrides)
    if len(overrides_list) != count:
        raise ValueError(f"env_overrides length ({len(overrides_list)}) must match payloads length ({count})")
    for idx, entry in enumerate(overrides_list):
        if entry is not None and not isinstance(entry, Mapping):
            raise TypeError(f"env_overrides[{idx}] must be a mapping or None, got {type(entry).__name__}")
    return overrides_list


def _drain_results(
    result_queue: Any,
    results: dict[int, Any],
    *,
    timeout: float | None = None,
) -> tuple[int, str, str] | None:
    first_call = True
    while True:
        try:
            if first_call and timeout is not None and timeout > 0.0:
                idx, ok, value, tb = result_queue.get(timeout=timeout)
            else:
                idx, ok, value, tb = result_queue.get_nowait()
        except queue.Empty:
            return None
        first_call = False
        if not ok:
            return idx, str(value), str(tb or "")
        results[idx] = value


def run_pool_fail_fast(
    worker_fn: Callable[[Any], Any],
    payloads: Sequence[Any],
    *,
    env_overrides: Mapping[str, str | None] | Sequence[Mapping[str, str | None] | None] | None = None,
    start_method: str = "spawn",
    poll_interval: float = 0.05,
    task_queue: Any = None,
    term_timeout: float = 5.0,
) -> list[Any]:
    """Run one worker process per payload with fail-fast termination and guaranteed env restoration."""
    payload_list = list(payloads)
    if not payload_list:
        return []
    if not math.isfinite(poll_interval) or poll_interval <= 0.0:
        raise ValueError(f"poll_interval must be finite and > 0, got {poll_interval!r}")
    if not math.isfinite(term_timeout) or term_timeout < 0.0:
        raise ValueError(f"term_timeout must be finite and >= 0, got {term_timeout!r}")

    per_worker_env = _normalize_env_overrides(env_overrides, len(payload_list))
    ctx = multiprocessing.get_context(start_method)
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(target=_pool_worker_entry, args=(idx, worker_fn, payload, result_queue), name=f"worker-{idx}")
        for idx, payload in enumerate(payload_list)
    ]

    started_procs: list[Any] = []
    results: dict[int, Any] = {}
    succeeded = False
    queues = [result_queue] + ([task_queue] if task_queue is not None else [])

    try:
        for proc, overrides in zip(procs, per_worker_env, strict=True):
            saved: dict[str, Any] = {}
            try:
                if overrides:
                    for key, value in overrides.items():
                        saved[key] = os.environ.get(key, _MISSING)
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = str(value)
                proc.start()
                started_procs.append(proc)
            finally:
                for key, old_value in saved.items():
                    if old_value is _MISSING:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_value

        while any(proc.is_alive() for proc in started_procs):
            failure = _drain_results(result_queue, results)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            for idx, proc in enumerate(started_procs):
                if not proc.is_alive() and proc.exitcode not in (0, None):
                    failure = _drain_results(result_queue, results, timeout=0.05)
                    if failure is not None:
                        f_idx, err, tb = failure
                        raise RuntimeError(f"Worker {f_idx} failed (exitcode={proc.exitcode}): {err}\n{tb}".rstrip())
                    raise RuntimeError(f"Worker {idx} ({proc.name}) failed early with exitcode={proc.exitcode}")
            time.sleep(poll_interval)

        # Drain any buffered results before joining and verify all workers succeeded cleanly.
        deadline = time.monotonic() + 1.0
        while len(results) < len(payload_list):
            failure = _drain_results(result_queue, results, timeout=0.05)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            if time.monotonic() >= deadline or any(proc.exitcode not in (0, None) for proc in started_procs):
                break

        for proc in started_procs:
            proc.join()

        bad = [(idx, proc.name, proc.exitcode) for idx, proc in enumerate(started_procs) if proc.exitcode != 0]
        if bad:
            failure = _drain_results(result_queue, results)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            raise RuntimeError(f"Worker failure: {bad}")

        if len(results) != len(payload_list):
            missing = [idx for idx in range(len(payload_list)) if idx not in results]
            raise RuntimeError(f"Workers exited without returning results for indices: {missing}")

        succeeded = True
        return [results[idx] for idx in range(len(payload_list))]
    finally:
        if not succeeded:
            for q in queues:
                q.cancel_join_thread()
                q.close()
            _terminate_and_reap(started_procs, term_timeout=term_timeout)
        else:
            for q in queues:
                q.close()
                q.join_thread()
