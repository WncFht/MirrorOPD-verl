# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Lease coordinator, target preparation/publication, bounded supervision, and pool orchestration."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, runtime
from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers.eval_pool_protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HEARTBEAT_TIMEOUT_S,
    DEFAULT_SCORE_TIMEOUT_S,
    DEFAULT_WORKER_IDLE_TIMEOUT_S,
    DEFAULT_WORKER_POLL_INTERVAL_S,
    LONG_CAP,
    LONG_CHUNK,
    LONG_SEQUENCES,
    MAX_CHUNK,
    RETRIES,
    StaleAttemptError,
    _Handler,
    _Server,
)
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.standalone import _check_output_binding, input_binding, validate_rows

eval_lock_path = evaluation.eval_lock_path


def chunk_size(remaining: int, gpus: int, max_chunk: int = MAX_CHUNK) -> int:
    return max(1, min(max_chunk, remaining // (2 * gpus)))


def _long_pool(protocols: Mapping[str, Any]) -> bool:
    return any(p.max_new_tokens >= LONG_CAP for p in protocols.values())


def _pool_generation(protocols: Mapping[str, Any]) -> Any:
    """Limit the unstealable tail on long-context runs, preserving the actual sampling protocol."""
    base = evaluation.generation_config_for_protocols(protocols)
    if _long_pool(protocols):
        live = min(LONG_SEQUENCES, base.max_num_seqs)
        window = min(base.request_window, live + LONG_CHUNK)
        return replace(base, max_num_seqs=live, request_window=window)
    return replace(base, request_window=min(base.request_window, max(base.max_num_seqs, 2 * MAX_CHUNK)))


def lpt_slots(
    questions: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, Any],
    protocols: Mapping[str, Any],
    pending: Any,
) -> list[tuple[Any, ...]]:
    prompt_len = {(q["dataset"], q["id"]): len(q["prompt_ids"]) for q in questions}

    def priority(key: tuple[Any, ...]) -> tuple[Any, ...]:
        spec = datasets[key[0]]
        protocol = protocols[spec.protocol]
        return (
            -spec.n * protocol.max_new_tokens,
            -protocol.max_new_tokens,
            -prompt_len.get(key[:2], 0),
            key[0],
            key[1],
            key[2],
        )

    return sorted(pending, key=priority)


@dataclass
class Target:
    name: str
    step: str
    model: str
    suite: str
    tmp: bool = False
    output: Path | None = None
    questions: list[dict[str, Any]] = field(default_factory=list)
    datasets: dict[str, Any] = field(default_factory=dict)
    protocols: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    model_files: list[tuple[str, int, int, int]] = field(default_factory=list)
    immutable_model: bool = False
    rows: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    _pending: deque[tuple[Any, ...]] = field(default_factory=deque, repr=False)
    _pending_set: set[tuple[Any, ...]] = field(default_factory=set, repr=False)
    finalizing: bool = False
    finalized: bool = False
    initial_rows: int = 0
    started_at: float | None = None
    progress_at: float = 0.0
    generated_tokens: int = 0

    @property
    def pending(self) -> deque[tuple[Any, ...]]:
        return self._pending

    @pending.setter
    def pending(self, slots: Iterable[tuple[Any, ...]]) -> None:
        self._pending = deque(slots)
        self._pending_set = set(self._pending)


@dataclass(frozen=True)
class _Lease:
    lease_id: str
    target_index: int
    worker_id: str
    attempt_id: int
    slots: tuple[tuple[Any, ...], ...]


def _slot(row: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return evaluation.slot3(row)


def _progress(target: Target, phase: str) -> dict[str, Any]:
    now = time.time()
    return {
        "phase": phase,
        "started_at": target.started_at,
        "updated_at": now,
        "elapsed": now - target.started_at if target.started_at is not None else 0.0,
        "initial_rows": target.initial_rows,
        "generated": len(target.rows),
        "new_tokens": target.generated_tokens,
        "expected": sum(target.datasets[q["dataset"]].n for q in target.questions),
    }


class Coordinator:
    """Thread-safe lease coordinator with attempt fencing, separate liveness/progress watchdogs, and O(1) requeue."""

    def __init__(self, targets: Sequence[Target], gpus: int) -> None:
        self.targets = list(targets)
        self.gpus = gpus
        self.lock = threading.Lock()
        self.work_cond = threading.Condition(self.lock)
        self.leases: dict[str, _Lease] = {}
        self.retries: dict[tuple[int, tuple[Any, ...]], int] = {}
        self.writers: dict[int, Any] = {}
        self.server: Any = None
        self._attempt_seq = 0
        self._lease_seq = 0
        self._active_attempts: dict[str, int] = {}
        self._attempt_last_heartbeat: dict[tuple[str, int], float] = {}
        self._attempt_last_progress: dict[tuple[str, int], float] = {}
        self._finished_leases: dict[str, tuple[str, int, int]] = {}
        self.terminal_error: Exception | None = None

    def _close_writer(self, target_index: int) -> None:
        stream = self.writers.pop(target_index, None)
        if stream is not None:
            stream.close()

    def close(self) -> None:
        with self.lock:
            for index in list(self.writers):
                self._close_writer(index)
            self.work_cond.notify_all()

    def _touch_heartbeat_locked(self, worker_id: str, attempt_id: int) -> None:
        self._attempt_last_heartbeat[(worker_id, attempt_id)] = time.monotonic()

    def _touch_progress_locked(self, worker_id: str, attempt_id: int) -> None:
        now = time.monotonic()
        self._attempt_last_heartbeat[(worker_id, attempt_id)] = now
        self._attempt_last_progress[(worker_id, attempt_id)] = now

    def attempt_last_heartbeat(self, worker_id: str, attempt_id: int) -> float | None:
        with self.lock:
            return self._attempt_last_heartbeat.get((worker_id, attempt_id))

    def attempt_last_progress(self, worker_id: str, attempt_id: int) -> float | None:
        with self.lock:
            return self._attempt_last_progress.get((worker_id, attempt_id))

    def attempt_idle_reason(
        self,
        worker_id: str,
        attempt_id: int,
        *,
        timeout_s: float,
        heartbeat_timeout_s: float | None = None,
    ) -> tuple[str, float] | None:
        """Return ``('progress' | 'heartbeat', limit_s)`` if the attempt timed out, else None."""
        eff_hb_timeout = (
            min(DEFAULT_HEARTBEAT_TIMEOUT_S, timeout_s) if heartbeat_timeout_s is None else heartbeat_timeout_s
        )
        now = time.monotonic()
        with self.lock:
            last_hb = self._attempt_last_heartbeat.get((worker_id, attempt_id))
            last_prog = self._attempt_last_progress.get((worker_id, attempt_id))
            if last_hb is None or last_prog is None:
                return None
            if (now - last_prog) >= timeout_s:
                return ("progress", timeout_s)
            if (now - last_hb) >= eff_hb_timeout:
                return ("heartbeat", eff_hb_timeout)
            return None

    def is_attempt_idle(
        self,
        worker_id: str,
        attempt_id: int,
        *,
        timeout_s: float,
        heartbeat_timeout_s: float | None = None,
    ) -> bool:
        """Return True if process liveness (heartbeat) OR real claim/row/finish progress timed out."""
        return (
            self.attempt_idle_reason(
                worker_id,
                attempt_id,
                timeout_s=timeout_s,
                heartbeat_timeout_s=heartbeat_timeout_s,
            )
            is not None
        )

    def register_attempt(self, worker_id: str) -> int:
        with self.lock:
            self._attempt_seq += 1
            self._active_attempts[worker_id] = self._attempt_seq
            self._touch_progress_locked(worker_id, self._attempt_seq)
            return self._attempt_seq

    def fail_all(self, exc: Exception) -> None:
        """Record a terminal pool failure and wake all waiting GPU supervisor threads immediately."""
        with self.lock:
            if self.terminal_error is None:
                self.terminal_error = exc
            self.work_cond.notify_all()

    def heartbeat(self, worker_id: str, *, attempt_id: int | None = None) -> dict[str, Any]:
        """Refresh liveness timestamp ONLY (never resets the real-progress idle watchdog)."""
        with self.lock:
            if self.terminal_error is not None:
                raise self.terminal_error
            eff_attempt = self._resolve_attempt_locked(worker_id, attempt_id)
            self._touch_heartbeat_locked(worker_id, eff_attempt)
            return {"ok": True, "attempt_id": eff_attempt}

    def abort_attempt(
        self,
        worker_id: str,
        *,
        attempt_id: int | None = None,
        reason: str = "Worker aborted",
    ) -> dict[str, Any]:
        with self.lock:
            eff_attempt = self._resolve_attempt_locked(worker_id, attempt_id)
            self._touch_progress_locked(worker_id, eff_attempt)
            if self.terminal_error is None:
                self.terminal_error = RuntimeError(reason)
            self.work_cond.notify_all()
            return {"ok": True}

    def _resolve_attempt_locked(self, worker_id: str, attempt_id: int | None) -> int:
        active = self._active_attempts.get(worker_id)
        if attempt_id is None:
            if active is None:
                self._attempt_seq += 1
                self._active_attempts[worker_id] = self._attempt_seq
                return self._attempt_seq
            return active
        if type(attempt_id) is not int or attempt_id <= 0:
            raise StaleAttemptError(f"Invalid attempt_id={attempt_id!r} for worker {worker_id!r}")
        if active is None:
            raise StaleAttemptError(f"Unregistered attempt_id={attempt_id} for worker {worker_id!r}")
        if attempt_id != active:
            raise StaleAttemptError(
                f"Stale attempt_id={attempt_id} for worker {worker_id!r}; active attempt is {active}"
            )
        return attempt_id

    def _verify_lease_fence_locked(self, lease_id: str, attempt_id: int | None) -> _Lease:
        lease = self.leases.get(lease_id)
        if lease is None:
            finished = self._finished_leases.get(lease_id)
            if finished is not None:
                worker_id, finished_attempt, _target_idx = finished
                active = self._active_attempts.get(worker_id)
                if active != finished_attempt or (attempt_id is not None and attempt_id != finished_attempt):
                    raise StaleAttemptError(
                        f"Stale attempt_id={attempt_id} for finished lease {lease_id}; active={active}"
                    )
            raise KeyError(f"Unknown or closed lease: {lease_id}")
        active = self._active_attempts.get(lease.worker_id)
        if active != lease.attempt_id:
            raise StaleAttemptError(
                f"Lease {lease_id} belongs to superseded attempt {lease.attempt_id}; active attempt is {active}"
            )
        if attempt_id is not None and attempt_id != lease.attempt_id:
            raise StaleAttemptError(f"Stale attempt_id={attempt_id} for lease {lease_id}; expected {lease.attempt_id}")
        return lease

    def request(
        self,
        target_index: int,
        worker_id: str,
        attempt_id: int | None = None,
    ) -> dict[str, Any] | None:
        with self.lock:
            if self.terminal_error is not None:
                raise self.terminal_error
            eff_attempt = self._resolve_attempt_locked(worker_id, attempt_id)
            self._touch_progress_locked(worker_id, eff_attempt)
            target = self.targets[target_index]
            if not target._pending:
                return None
            if target.started_at is None:
                target.started_at = time.time()
            limit = LONG_CHUNK if _long_pool(target.protocols) else MAX_CHUNK
            count = chunk_size(len(target._pending), self.gpus, limit)
            batch = tuple(target._pending.popleft() for _ in range(count))
            target._pending_set.difference_update(batch)
            self._lease_seq += 1
            lease_id = f"{worker_id}:a{eff_attempt}:{self._lease_seq}"
            self.leases[lease_id] = _Lease(
                lease_id=lease_id,
                target_index=target_index,
                worker_id=worker_id,
                attempt_id=eff_attempt,
                slots=batch,
            )
            return {"lease": lease_id, "slots": list(batch), "attempt_id": eff_attempt}

    def accept_row(
        self,
        lease_id: str,
        row: dict[str, Any],
        *,
        attempt_id: int | None = None,
    ) -> dict[str, Any]:
        key = _slot(row)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        progress_snapshot: tuple[Path, dict[str, Any]] | None = None
        with self.lock:
            if self.terminal_error is not None:
                raise self.terminal_error
            lease = self._verify_lease_fence_locked(lease_id, attempt_id)
            self._touch_progress_locked(lease.worker_id, lease.attempt_id)
            if key not in lease.slots:
                raise ValueError("Worker returned a slot outside its lease")
            target = self.targets[lease.target_index]
            if target.inputs and target.inputs.get("model"):
                expected_id = evaluation.canonical_row_id(target.inputs["model"], key)
                if row.get("id") != expected_id:
                    raise ValueError(f"Worker returned non-canonical row ID for slot {key!r}")
            if key in target.rows:
                if target.rows[key] != row:
                    raise ValueError("Conflicting response for an acknowledged slot")
                return {"ok": True, "duplicate": True}
            if target.output is not None:
                if lease.target_index not in self.writers:
                    self.writers[lease.target_index] = (target.output / "responses.jsonl").open(
                        "a", encoding="utf-8", buffering=262144
                    )
                stream = self.writers[lease.target_index]
                stream.write(line)
                stream.flush()
            target.rows[key] = row
            target.generated_tokens += row["response_tokens"]
            now = time.monotonic()
            if target.output is not None and target.started_at is not None and now - target.progress_at >= 30:
                target.progress_at = now
                progress_snapshot = (target.output / "pool-progress.json", _progress(target, "generate"))
        if progress_snapshot is not None:
            runtime.write_json_atomic(progress_snapshot[0], progress_snapshot[1])
        return {"ok": True, "duplicate": False}

    def _requeue_leases_locked(self, leases_to_release: Sequence[_Lease]) -> None:
        """Atomically return ALL uncommitted slots to the front of pending (preserving LPT order) in O(1)/slot."""
        uncommitted: list[tuple[int, tuple[Any, ...]]] = []
        seen: set[tuple[int, tuple[Any, ...]]] = set()
        for lease in leases_to_release:
            self.leases.pop(lease.lease_id, None)
            self._finished_leases[lease.lease_id] = (lease.worker_id, lease.attempt_id, lease.target_index)
            target = self.targets[lease.target_index]
            for key in lease.slots:
                pair = (lease.target_index, key)
                if key in target.rows or pair in seen:
                    continue
                seen.add(pair)
                uncommitted.append(pair)

        exhausted: list[tuple[int, tuple[Any, ...]]] = []
        for target_index, key in reversed(uncommitted):
            retry_key = (target_index, key)
            self.retries[retry_key] = self.retries.get(retry_key, 0) + 1
            target = self.targets[target_index]
            if key not in target._pending_set:
                target._pending.appendleft(key)
                target._pending_set.add(key)
            if self.retries[retry_key] > RETRIES:
                exhausted.append(retry_key)

        self.work_cond.notify_all()
        if exhausted:
            err = RuntimeError(f"Evaluation slot exceeded retry limit: {exhausted[-1]}")
            self.terminal_error = err
            raise err

    def finish(self, lease_id: str, *, attempt_id: int | None = None) -> dict[str, Any]:
        with self.lock:
            if lease_id in self._finished_leases and lease_id not in self.leases:
                worker_id, finished_attempt, _target_idx = self._finished_leases[lease_id]
                active = self._active_attempts.get(worker_id)
                if active != finished_attempt or (attempt_id is not None and attempt_id != finished_attempt):
                    raise StaleAttemptError(
                        f"Stale attempt_id={attempt_id} for finished lease {lease_id}; active={active}"
                    )
                self._touch_progress_locked(worker_id, finished_attempt)
                return {"ok": True, "duplicate": True}
            lease = self._verify_lease_fence_locked(lease_id, attempt_id)
            self._touch_progress_locked(lease.worker_id, lease.attempt_id)
            self._requeue_leases_locked([lease])
            return {"ok": True, "duplicate": False}

    def recover_worker(self, worker_id: str, *, attempt_id: int | None = None) -> list[tuple[int, tuple[Any, ...]]]:
        """Atomically requeue all uncommitted leases held by ``worker_id`` (optionally scoped to ``attempt_id``)."""
        with self.lock:
            matching = [
                lease
                for lease in self.leases.values()
                if lease.worker_id == worker_id and (attempt_id is None or lease.attempt_id == attempt_id)
            ]
            if attempt_id is not None and self._active_attempts.get(worker_id) == attempt_id:
                self._attempt_seq += 1
                self._active_attempts[worker_id] = self._attempt_seq
            requeued = [
                (lease.target_index, key)
                for lease in matching
                for key in lease.slots
                if key not in self.targets[lease.target_index].rows
            ]
            if matching:
                self._requeue_leases_locked(matching)
            else:
                self.work_cond.notify_all()
            return requeued

    def lease_target_index(self, lease_id: str) -> int | None:
        with self.lock:
            lease = self.leases.get(lease_id)
            if lease is not None:
                return lease.target_index
            finished = self._finished_leases.get(lease_id)
            return finished[2] if finished is not None else None


def _target_output_dir(target: Target) -> Path:
    if target.output is not None:
        return Path(target.output).expanduser().resolve()
    return paths.eval_dir(target.name, target.step, target.suite, tmp=target.tmp).resolve()


def _prepare(target: Target) -> None:
    out = paths.eval_dir(target.name, target.step, target.suite, tmp=target.tmp)
    export_dir = checkpoints.canonical_hf_dir(paths.ckpt_dir(target.name, target.step, tmp=target.tmp))
    resolved = evaluation.resolve_model_path(target.model, export_dir=export_dir)
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)

    if target.inputs.get("model") and target.model_files:
        model_id = str(target.inputs["model"])
        file_inventory = evaluation.verify_model_manifest(resolved, target.model_files)
    else:
        before_inventory = evaluation._file_inventory_tuples(resolved)
        model_id = checkpoint_identity(resolved)
        file_inventory = evaluation._file_inventory_tuples(resolved)
        if before_inventory != file_inventory:
            raise ValueError(f"Model files changed while preparing pool target: {resolved}")

    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    binding = input_binding(inputs, datasets, protocols)
    target.model = str(resolved)
    out.mkdir(parents=True, exist_ok=True)
    _check_output_binding(out, binding)
    target.output = out
    target.questions, target.datasets, target.protocols, target.inputs = questions, datasets, protocols, inputs
    target.model_files = file_inventory
    target.immutable_model = evaluation.is_immutable_model_dir(resolved)
    response_path = out / "responses.jsonl"
    existing = records(response_path, repair=True)
    done, expected = validate_rows(existing, questions, datasets, protocols)
    evaluation._validate_canonical_rows(
        existing,
        model_identity=model_id,
        questions=questions,
        datasets=datasets,
        protocols=protocols,
    )
    target.rows = {_slot(row): row for row in existing}
    target.initial_rows = len(existing)
    target.pending = lpt_slots(questions, datasets, protocols, expected - done)
    dump(out / "inputs.json", binding)
    evaluation.write_eval_meta(
        out,
        name=target.name,
        step=target.step,
        suite=target.suite,
        model_path=resolved,
        model_identity=model_id,
        model_files=file_inventory,
    )


def _publish(target: Target) -> None:
    observed, expected = validate_rows(list(target.rows.values()), target.questions, target.datasets, target.protocols)
    if observed != expected:
        raise RuntimeError("Target generation ended with missing response slots")
    if target.inputs and target.inputs.get("model"):
        model_id = target.inputs["model"]
        for key, row in target.rows.items():
            if row["id"] != evaluation.canonical_row_id(model_id, key):
                raise ValueError(f"Evaluation response belongs to a different model or slot: {key}")
    assert target.output is not None
    runtime.write_text_atomic(
        target.output / "responses.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in target.rows.values()),
    )
    runtime.write_json_atomic(target.output / "pool-progress.json", _progress(target, "generated"))


def _scores_complete(target: Target) -> bool:
    """Strictly read-only verification that scores, metrics, summary, and complete markers match."""
    assert target.output is not None
    if target.inputs and target.inputs.get("model"):
        return evaluation.is_eval_complete(
            target.output,
            questions=target.questions,
            datasets=target.datasets,
            protocols=target.protocols,
            model_identity=target.inputs["model"],
            questions_hash=target.inputs.get("questions"),
        )
    return evaluation.verify_score_artifacts(target.output, {k: r["id"] for k, r in target.rows.items()})


def _terminate_processes(procs: Sequence[Any], *, grace_s: float = 5.0) -> None:
    """Terminate and reap all still-running subprocesses, escalating to SIGKILL after ``grace_s``."""
    alive = [proc for proc in procs if proc.poll() is None]
    for proc in alive:
        try:
            proc.terminate()
        except OSError:
            pass
    kill_deadline = time.monotonic() + grace_s
    for proc in alive:
        if proc.poll() is not None:
            continue
        remaining = max(0.0, kill_deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
            continue
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
            proc.wait(timeout=grace_s)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _wait_for_worker_attempt(
    proc: Any,
    *,
    coordinator: Coordinator,
    worker_id: str,
    attempt_id: int,
    worker_idle_timeout_s: float,
    heartbeat_timeout_s: float | None,
    poll_interval_s: float,
) -> tuple[int, tuple[str, float] | None]:
    """Bounded worker supervision: kill & report reason when liveness or progress watchdogs expire."""
    while True:
        code = proc.poll()
        if code is not None:
            return int(code), None
        if coordinator.terminal_error is not None:
            _terminate_processes([proc])
            final = proc.poll()
            return int(final) if final is not None else -15, None
        timeout_info = coordinator.attempt_idle_reason(
            worker_id,
            attempt_id,
            timeout_s=worker_idle_timeout_s,
            heartbeat_timeout_s=heartbeat_timeout_s,
        )
        if timeout_info is not None:
            _terminate_processes([proc])
            final = proc.poll()
            return int(final) if final is not None else -9, timeout_info
        try:
            return int(proc.wait(timeout=poll_interval_s)), None
        except subprocess.TimeoutExpired:
            continue


def _verify_target_before_publish(target: Target) -> None:
    expected_model_id = target.inputs.get("model") if target.inputs else None
    if not expected_model_id:
        return
    model_dir = Path(target.model).expanduser().resolve()
    if not model_dir.is_dir() or not evaluation._has_hf_weights(model_dir):
        return
    if target.model_files:
        evaluation.verify_model_manifest(model_dir, target.model_files)
    elif checkpoint_identity(model_dir) != expected_model_id:
        raise ValueError(f"Target model content drifted before publication: {model_dir}")


def _wait_for_score_procs(
    score_procs: Sequence[Any],
    *,
    timeout_s: float = DEFAULT_SCORE_TIMEOUT_S,
) -> list[int]:
    """Wait for all CPU scoring subprocesses under one bounded wall-clock deadline."""
    if not score_procs:
        return []
    deadline = time.monotonic() + timeout_s
    codes: list[int] = []
    timed_out = False
    for proc in score_procs:
        code = proc.poll()
        if code is not None:
            codes.append(int(code))
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        try:
            codes.append(int(proc.wait(timeout=remaining)))
        except subprocess.TimeoutExpired:
            timed_out = True
            break
    if timed_out:
        _terminate_processes(score_procs, grace_s=min(5.0, max(0.5, timeout_s)))
        remaining_count = len(score_procs) - len(codes)
        raise RuntimeError(
            f"CPU evaluation scoring timed out after {timeout_s}s "
            f"({remaining_count}/{len(score_procs)} subprocess(es) unfinished)"
        )
    return codes


def run_pool(
    targets: Sequence[Target],
    *,
    gpus: int = 8,
    workers: int = 16,
    score: bool = True,
    worker_idle_timeout_s: float = DEFAULT_WORKER_IDLE_TIMEOUT_S,
    score_timeout_s: float = DEFAULT_SCORE_TIMEOUT_S,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    heartbeat_timeout_s: float | None = None,
) -> None:
    if gpus < 1 or workers < 1 or not targets:
        raise ValueError("Pool requires targets, GPUs, and workers")
    if not math.isfinite(worker_idle_timeout_s) or worker_idle_timeout_s <= 0:
        raise ValueError(f"worker_idle_timeout_s must be positive, got {worker_idle_timeout_s!r}")
    if not math.isfinite(score_timeout_s) or score_timeout_s <= 0:
        raise ValueError(f"score_timeout_s must be positive, got {score_timeout_s!r}")
    outputs = [_target_output_dir(t) for t in targets]
    if len(set(outputs)) != len(targets):
        raise ValueError("Duplicate evaluation output in pool")
    gpu_ids = evaluation._visible_gpu_ids(gpus)
    if heartbeat_interval_s <= 0 and heartbeat_timeout_s is None:
        heartbeat_timeout_s = worker_idle_timeout_s
    eff_hb_timeout = (
        min(DEFAULT_HEARTBEAT_TIMEOUT_S, worker_idle_timeout_s) if heartbeat_timeout_s is None else heartbeat_timeout_s
    )
    poll_interval_s = min(DEFAULT_WORKER_POLL_INTERVAL_S, max(0.01, min(worker_idle_timeout_s, eff_hb_timeout) / 10.0))

    sorted_outputs = sorted(outputs, key=lambda p: str(eval_lock_path(p)))
    with ExitStack() as stack:
        for out in sorted_outputs:
            stack.enter_context(evaluation.eval_output_lock(out))

        coordinator = Coordinator(targets, gpus)
        score_procs: list[subprocess.Popen[Any]] = []
        score_lock = threading.Lock()
        server = _Server(("127.0.0.1", 0), _Handler)
        server.coordinator = coordinator
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        address = server.server_address

        def finalize_if_ready(target_index: int) -> None:
            target = targets[target_index]
            with coordinator.lock:
                if coordinator.terminal_error is not None:
                    raise coordinator.terminal_error
                active = any(lease.target_index == target_index for lease in coordinator.leases.values())
                if target.finalized or target.finalizing or target._pending or active:
                    return
                target.finalizing = True

            published = False
            try:
                server.drain_handlers(target_index=target_index)
                with coordinator.lock:
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
                    active = any(lease.target_index == target_index for lease in coordinator.leases.values())
                    if target.finalized or target._pending or active:
                        return
                    coordinator._close_writer(target_index)
                _verify_target_before_publish(target)
                _publish(target)
                published = True
            finally:
                with coordinator.lock:
                    if published:
                        target.finalized = True
                    target.finalizing = False
                    coordinator.work_cond.notify_all()

            scored = score and target.initial_rows == len(target.rows) and _scores_complete(target)
            if len(targets) > 1:
                target.rows.clear()
            if not score or scored:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            payload: dict[str, Any] = dict(
                model=target.model,
                suite=target.suite,
                name=target.name,
                step=target.step,
                tmp=target.tmp,
                workers=workers,
                _lock_held=True,
            )
            if target.immutable_model and target.inputs.get("model") and target.model_files:
                payload["immutable"] = True
                payload["immutable_manifest"] = [
                    target.inputs["model"],
                    [list(entry) for entry in target.model_files],
                ]
            command = [
                sys.executable,
                "-m",
                "examples.mirroropd.launchers.eval_pool",
                "--score-payload",
                json.dumps(payload),
            ]
            with score_lock:
                score_procs.append(subprocess.Popen(command, env=env))

        failures: list[Exception] = []
        failure_lock = threading.Lock()

        def prepare_guarded(target: Target) -> None:
            try:
                _prepare(target)
            except Exception as exc:
                coordinator.fail_all(exc)
                raise

        def supervise_guarded(index: int, gpu: str) -> None:
            try:
                supervise(index, gpu)
            except Exception as exc:
                coordinator.fail_all(exc)
                with failure_lock:
                    failures.append(exc)

        def run_target_worker(index: int, gpu: str, target_index: int) -> None:
            target = targets[target_index]
            worker_id = f"gpu{index}-target{target_index}"
            worker_failures = 0
            while True:
                with coordinator.lock:
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
                    if not target._pending:
                        break
                attempt_id = coordinator.register_attempt(worker_id)
                immutable_manifest = (
                    [target.inputs["model"], [list(entry) for entry in target.model_files]]
                    if target.inputs.get("model") and target.model_files
                    else None
                )
                payload = {
                    "target_data": dict(
                        name=target.name,
                        step=target.step,
                        model=target.model,
                        suite=target.suite,
                        tmp=target.tmp,
                        inputs=target.inputs,
                    ),
                    "address": address,
                    "worker_id": worker_id,
                    "target_index": target_index,
                    "gpu": gpu,
                    "workers": workers,
                    "attempt_id": attempt_id,
                    "immutable_manifest": immutable_manifest,
                    "immutable_model": bool(target.immutable_model and immutable_manifest is not None),
                    "heartbeat_interval_s": heartbeat_interval_s,
                }
                command = [
                    sys.executable,
                    "-m",
                    "examples.mirroropd.launchers.eval_pool",
                    "--worker-payload",
                    json.dumps(payload),
                ]
                proc = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
                code, timeout_info = _wait_for_worker_attempt(
                    proc,
                    coordinator=coordinator,
                    worker_id=worker_id,
                    attempt_id=attempt_id,
                    worker_idle_timeout_s=worker_idle_timeout_s,
                    heartbeat_timeout_s=heartbeat_timeout_s,
                    poll_interval_s=poll_interval_s,
                )
                coordinator.recover_worker(worker_id, attempt_id=attempt_id)
                if coordinator.terminal_error is not None:
                    raise coordinator.terminal_error
                if not code and timeout_info is None:
                    break
                worker_failures += 1
                if worker_failures > RETRIES:
                    if timeout_info is not None:
                        kind, limit_s = timeout_info
                        reason = f"{kind} timed out after {limit_s}s"
                    else:
                        reason = f"exited with code {code}"
                    raise RuntimeError(f"GPU {gpu} evaluation worker exceeded retry limit ({reason})")
            finalize_if_ready(target_index)

        def supervise(index: int, gpu: str) -> None:
            for target_index in range(len(targets)):
                prepared[target_index].result()
                with coordinator.lock:
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
                    has_pending = bool(targets[target_index]._pending)
                    has_active = any(lease.target_index == target_index for lease in coordinator.leases.values())
                if not has_pending:
                    if not has_active:
                        finalize_if_ready(target_index)
                    continue
                run_target_worker(index, gpu, target_index)

            while True:
                requeued_target: int | None = None
                ready_to_finalize: list[int] = []
                with coordinator.lock:
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
                    any_active = False
                    for target_index, target in enumerate(targets):
                        if target._pending:
                            requeued_target = target_index
                            break
                        active = any(lease.target_index == target_index for lease in coordinator.leases.values())
                        if active:
                            any_active = True
                        elif not target.finalized and not target.finalizing:
                            ready_to_finalize.append(target_index)
                    if requeued_target is None and not ready_to_finalize:
                        if not any_active:
                            return
                        coordinator.work_cond.wait(timeout=poll_interval_s)
                        continue
                for target_index in ready_to_finalize:
                    finalize_if_ready(target_index)
                if requeued_target is not None:
                    run_target_worker(index, gpu, requeued_target)

        pool_failed = False
        score_codes: list[int] = []
        prep_workers = min(len(targets), max(2, min(4, os.cpu_count() or 2)))
        try:
            with ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="eval-prepare") as executor:
                prepared = [executor.submit(prepare_guarded, target) for target in targets]
                threads = [threading.Thread(target=supervise_guarded, args=(i, gpu)) for i, gpu in enumerate(gpu_ids)]
                for item in threads:
                    item.start()
                for item in threads:
                    item.join()
            if failures:
                raise failures[0]
            if coordinator.terminal_error is not None:
                raise coordinator.terminal_error
            server.drain_handlers()
            for target_index in range(len(targets)):
                finalize_if_ready(target_index)
            if not all(target.finalized for target in targets):
                raise RuntimeError("Evaluation workers finished with pending requests or active leases")
        except BaseException:
            pool_failed = True
            raise
        finally:
            server.shutdown()
            try:
                server.drain_handlers(timeout=5.0)
            except TimeoutError:
                pass
            server.server_close()
            thread.join(timeout=5.0)
            coordinator.close()
            if pool_failed:
                _terminate_processes(score_procs, grace_s=5.0)
            else:
                score_codes = _wait_for_score_procs(score_procs, timeout_s=score_timeout_s)
        if any(score_codes):
            raise RuntimeError(f"CPU evaluation scoring failed with exit codes: {score_codes}")
