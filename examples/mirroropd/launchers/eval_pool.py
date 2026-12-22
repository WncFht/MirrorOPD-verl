# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Barrier-free multi-checkpoint evaluation with attempt-fenced persistent framed TCP and locks."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import checkpoints, runtime
from examples.mirroropd.launchers import eval as evaluation
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.offline import OfflineCheckpointEngine
from verl.trainer.evaluation.standalone import _check_output_binding, input_binding, validate_rows

MAX_CHUNK = 128
LONG_CHUNK = 32
LONG_SEQUENCES = 128
LONG_CAP = 24576
RETRIES = 2
DEFAULT_WORKER_IDLE_TIMEOUT_S = 1800.0
DEFAULT_WORKER_POLL_INTERVAL_S = 1.0
DEFAULT_SCORE_TIMEOUT_S = 1800.0

_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES = 64 * 1024 * 1024


class StaleAttemptError(RuntimeError):
    """Raised when a worker frame belongs to a superseded attempt_id."""


def _read_exact(stream: Any, length: int, *, allow_eof: bool = False) -> bytes | None:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            if allow_eof and not chunks:
                return None
            raise EOFError("Unexpected EOF while reading framed eval_pool message")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _write_frame(stream: Any, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(body) > _MAX_FRAME_BYTES:
        raise ValueError(f"Frame exceeds maximum size ({len(body)} > {_MAX_FRAME_BYTES})")
    stream.write(_FRAME_HEADER.pack(len(body)))
    stream.write(body)
    stream.flush()


def _read_frame(stream: Any, *, allow_eof: bool = False) -> tuple[bool, Any]:
    header = _read_exact(stream, _FRAME_HEADER.size, allow_eof=allow_eof)
    if header is None:
        return False, None
    (size,) = _FRAME_HEADER.unpack(header)
    if size <= 0 or size > _MAX_FRAME_BYTES:
        raise ValueError(f"Invalid frame size: {size}")
    body = _read_exact(stream, size, allow_eof=False)
    assert body is not None
    return True, json.loads(body.decode("utf-8"))


class PoolClient:
    """Persistent, ordered, length-prefixed framed TCP client for one worker attempt."""

    def __init__(self, address: tuple[str, int], *, timeout: float = 300.0) -> None:
        self.address = (str(address[0]), int(address[1]))
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._stream: Any = None
        self.connect_count = 0

    def _connect(self) -> None:
        self.close()
        sock = socket.create_connection(self.address, timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._stream = sock.makefile("rwb")
        self.connect_count += 1

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
            self._stream = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> PoolClient:
        self._connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def call(self, payload: Mapping[str, Any], *, retry_on_disconnect: bool = False) -> Any:
        attempts = 2 if retry_on_disconnect else 1
        last_exc: Exception | None = None
        for idx in range(attempts):
            try:
                if self._stream is None:
                    self._connect()
                _write_frame(self._stream, payload)
                ok, result = _read_frame(self._stream, allow_eof=False)
                if not ok:
                    raise EOFError("Connection closed before response frame")
                if isinstance(result, dict) and "error" in result:
                    if result.get("stale_attempt"):
                        raise StaleAttemptError(result["error"])
                    raise RuntimeError(result["error"])
                return result
            except (ConnectionError, EOFError, BrokenPipeError, TimeoutError, OSError) as exc:
                last_exc = exc
                self.close()
                if idx + 1 >= attempts:
                    raise
        assert last_exc is not None
        raise last_exc


def _rpc(address: tuple[str, int], payload: Mapping[str, Any]) -> Any:
    """One-shot framed RPC helper (used by tests and standalone callers)."""
    with PoolClient(address) as client:
        return client.call(payload)


eval_lock_path = evaluation.eval_lock_path


def chunk_size(remaining: int, gpus: int, max_chunk: int = MAX_CHUNK) -> int:
    return max(1, min(max_chunk, remaining // (2 * gpus)))


def _long_pool(protocols: Mapping[str, Any]) -> bool:
    return any(p.max_new_tokens >= LONG_CAP for p in protocols.values())


def _pool_generation(protocols: Mapping[str, Any]) -> Any:
    """Limit the unstealable tail on long-context runs, preserving the actual sampling protocol."""
    base = evaluation.BF16_FAST_GENERATION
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
    pending: list[tuple[Any, ...]] = field(default_factory=list)
    finalizing: bool = False
    finalized: bool = False
    initial_rows: int = 0
    started_at: float | None = None
    progress_at: float = 0.0
    generated_tokens: int = 0


@dataclass(frozen=True)
class _Lease:
    lease_id: str
    target_index: int
    worker_id: str
    attempt_id: int
    slots: tuple[tuple[Any, ...], ...]


def _slot(row: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return evaluation.slot3(row)


class Coordinator:
    """Thread-safe lease coordinator with attempt fencing, idempotent ACKs, and atomic requeue."""

    def __init__(self, targets: Sequence[Target], gpus: int) -> None:
        self.targets = list(targets)
        self.gpus = gpus
        self.lock = threading.Lock()
        self.leases: dict[str, _Lease] = {}
        self.retries: dict[tuple[int, tuple[Any, ...]], int] = {}
        self.writers: dict[int, Any] = {}
        self.server: Any = None
        self._attempt_seq = 0
        self._lease_seq = 0
        self._active_attempts: dict[str, int] = {}
        self._attempt_last_activity: dict[tuple[str, int], float] = {}
        self._finished_leases: dict[str, tuple[str, int, int]] = {}
        self.terminal_error: RuntimeError | None = None

    def _close_writer(self, target_index: int) -> None:
        stream = self.writers.pop(target_index, None)
        if stream is not None:
            stream.close()

    def close(self) -> None:
        with self.lock:
            for index in list(self.writers):
                self._close_writer(index)

    def _touch_attempt_locked(self, worker_id: str, attempt_id: int) -> None:
        self._attempt_last_activity[(worker_id, attempt_id)] = time.monotonic()

    def touch_attempt(self, worker_id: str, attempt_id: int) -> None:
        """Record fresh RPC/heartbeat activity for ``(worker_id, attempt_id)``."""
        with self.lock:
            self._touch_attempt_locked(worker_id, attempt_id)

    def attempt_last_activity(self, worker_id: str, attempt_id: int) -> float | None:
        with self.lock:
            return self._attempt_last_activity.get((worker_id, attempt_id))

    def has_active_leases(self, worker_id: str, attempt_id: int | None = None) -> bool:
        with self.lock:
            return any(
                lease.worker_id == worker_id and (attempt_id is None or lease.attempt_id == attempt_id)
                for lease in self.leases.values()
            )

    def is_attempt_idle(self, worker_id: str, attempt_id: int, *, timeout_s: float) -> bool:
        with self.lock:
            last = self._attempt_last_activity.get((worker_id, attempt_id))
            if last is None:
                return False
            return (time.monotonic() - last) >= timeout_s

    def register_attempt(self, worker_id: str) -> int:
        """Issue a monotonically increasing ``attempt_id`` fence for ``worker_id``."""
        with self.lock:
            self._attempt_seq += 1
            self._active_attempts[worker_id] = self._attempt_seq
            self._touch_attempt_locked(worker_id, self._attempt_seq)
            return self._attempt_seq

    def heartbeat(self, worker_id: str, *, attempt_id: int | None = None) -> dict[str, Any]:
        with self.lock:
            if self.terminal_error is not None:
                raise self.terminal_error
            eff_attempt = self._resolve_attempt_locked(worker_id, attempt_id)
            self._touch_attempt_locked(worker_id, eff_attempt)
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
            self._touch_attempt_locked(worker_id, eff_attempt)
            if self.terminal_error is None:
                self.terminal_error = RuntimeError(reason)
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
            self._touch_attempt_locked(worker_id, eff_attempt)
            target = self.targets[target_index]
            if not target.pending:
                return None
            if target.started_at is None:
                target.started_at = time.time()
            limit = LONG_CHUNK if _long_pool(target.protocols) else MAX_CHUNK
            count = chunk_size(len(target.pending), self.gpus, limit)
            batch = tuple(target.pending[:count])
            del target.pending[:count]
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
        with self.lock:
            if self.terminal_error is not None:
                raise self.terminal_error
            lease = self._verify_lease_fence_locked(lease_id, attempt_id)
            self._touch_attempt_locked(lease.worker_id, lease.attempt_id)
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
                # Keep one writer per target and flush before acknowledging the RPC.
                if lease.target_index not in self.writers:
                    self.writers[lease.target_index] = (target.output / "responses.jsonl").open("a", encoding="utf-8")
                stream = self.writers[lease.target_index]
                stream.write(line)
                stream.flush()
            target.rows[key] = row
            target.generated_tokens += row["response_tokens"]
            now = time.monotonic()
            if target.output is not None and target.started_at is not None and now - target.progress_at >= 30:
                target.progress_at = now
                dump(
                    target.output / "pool-progress.json",
                    _progress(target, "generate"),
                )
            return {"ok": True, "duplicate": False}

    def _requeue_leases_locked(self, leases_to_release: Sequence[_Lease]) -> None:
        """Atomically return ALL uncommitted slots across ``leases_to_release`` before raising on exhaustion."""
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
        for target_index, key in uncommitted:
            retry_key = (target_index, key)
            self.retries[retry_key] = self.retries.get(retry_key, 0) + 1
            if key not in self.targets[target_index].pending:
                self.targets[target_index].pending.append(key)
            if self.retries[retry_key] > RETRIES:
                exhausted.append(retry_key)

        if exhausted:
            err = RuntimeError(f"Evaluation slot exceeded retry limit: {exhausted[0]}")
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
                self._touch_attempt_locked(worker_id, finished_attempt)
                return {"ok": True, "duplicate": True}
            lease = self._verify_lease_fence_locked(lease_id, attempt_id)
            self._touch_attempt_locked(lease.worker_id, lease.attempt_id)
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
            # Fence the dead attempt so late TCP handlers from that attempt cannot write after recovery.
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
            return requeued

    def lease_target_index(self, lease_id: str) -> int | None:
        with self.lock:
            lease = self.leases.get(lease_id)
            if lease is not None:
                return lease.target_index
            finished = self._finished_leases.get(lease_id)
            return finished[2] if finished is not None else None

    def active(self, target_index: int) -> bool:
        with self.lock:
            return any(lease.target_index == target_index for lease in self.leases.values())


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server = self.server
        bound_targets: set[int] = set()
        if hasattr(server, "_enter_handler"):
            server._enter_handler()
        try:
            while True:
                try:
                    ok, request = _read_frame(self.rfile, allow_eof=True)
                except (ConnectionError, EOFError, BrokenPipeError, OSError):
                    break
                if not ok:
                    break
                if hasattr(server, "_record_request"):
                    server._record_request()
                try:
                    if not isinstance(request, dict):
                        raise ValueError("Request frame must be a JSON object")
                    operation = request.get("op")
                    attempt_id = request.get("attempt_id")
                    if operation == "claim":
                        target_index = int(request["target"])
                        if hasattr(server, "_bind_handler_target"):
                            server._bind_handler_target(target_index, bound_targets)
                        result = server.coordinator.request(target_index, request["worker"], attempt_id=attempt_id)
                    elif operation == "row":
                        target_idx = server.coordinator.lease_target_index(request["lease"])
                        if target_idx is not None and hasattr(server, "_bind_handler_target"):
                            server._bind_handler_target(target_idx, bound_targets)
                        result = server.coordinator.accept_row(
                            request["lease"],
                            request["row"],
                            attempt_id=attempt_id,
                        )
                    elif operation == "finish":
                        target_idx = server.coordinator.lease_target_index(request["lease"])
                        if target_idx is not None and hasattr(server, "_bind_handler_target"):
                            server._bind_handler_target(target_idx, bound_targets)
                        result = server.coordinator.finish(request["lease"], attempt_id=attempt_id)
                    elif operation == "heartbeat":
                        result = server.coordinator.heartbeat(request["worker"], attempt_id=attempt_id)
                    elif operation == "abort":
                        result = server.coordinator.abort_attempt(
                            request["worker"],
                            attempt_id=attempt_id,
                            reason=str(request.get("reason", "Worker aborted")),
                        )
                    else:
                        raise ValueError("Unknown coordinator operation")
                    _write_frame(self.wfile, result)
                except StaleAttemptError as exc:
                    _write_frame(self.wfile, {"error": str(exc), "stale_attempt": True})
                except Exception as exc:
                    _write_frame(self.wfile, {"error": str(exc)})
        except (ConnectionError, BrokenPipeError, OSError):
            pass
        finally:
            if hasattr(server, "_exit_handler"):
                server._exit_handler(bound_targets)


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, server_address: tuple[str, int], RequestHandlerClass: type[_Handler]) -> None:
        self._handler_cond = threading.Condition()
        self._active_handlers = 0
        self._handlers_by_target: dict[int, int] = {}
        self.accepted_connections = 0
        self.handled_requests = 0
        self.coordinator: Coordinator | None = None
        super().__init__(server_address, RequestHandlerClass)

    def _enter_handler(self) -> None:
        with self._handler_cond:
            self._active_handlers += 1
            self.accepted_connections += 1

    def _record_request(self) -> None:
        with self._handler_cond:
            self.handled_requests += 1

    def _bind_handler_target(self, target_index: int, bound: set[int]) -> None:
        if target_index in bound:
            return
        with self._handler_cond:
            bound.add(target_index)
            self._handlers_by_target[target_index] = self._handlers_by_target.get(target_index, 0) + 1

    def _exit_handler(self, bound: set[int]) -> None:
        with self._handler_cond:
            for target_index in bound:
                current = self._handlers_by_target.get(target_index, 0)
                if current > 0:
                    self._handlers_by_target[target_index] = current - 1
            self._active_handlers -= 1
            self._handler_cond.notify_all()

    def drain_handlers(self, *, target_index: int | None = None, timeout: float = 30.0) -> None:
        """Wait until all in-flight TCP handler threads (overall or for ``target_index``) exit."""
        deadline = time.monotonic() + timeout
        with self._handler_cond:
            while True:
                count = (
                    self._handlers_by_target.get(target_index, 0) if target_index is not None else self._active_handlers
                )
                if count <= 0:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for {count} in-flight eval_pool TCP handler(s) to drain")
                self._handler_cond.wait(timeout=remaining)


def _worker_main(
    target_data: dict[str, Any],
    address: tuple[str, int],
    worker_id: str,
    target_index: int,
    gpu: str,
    workers: int,
    attempt_id: int | None = None,
    immutable_manifest: Sequence[Any] | None = None,
    immutable_model: bool = False,
) -> None:
    target = Target(**target_data)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    resolved = evaluation.resolve_model_path(target.model)
    if not os.environ.get("VLLM_PLUGINS"):
        plugins = runtime.detect_vllm_plugins(resolved)
        if plugins:
            os.environ["VLLM_PLUGINS"] = plugins
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)

    verified_inventory: list[tuple[str, int, int, int]] | None = None
    if immutable_model and immutable_manifest is not None and evaluation.is_immutable_model_dir(resolved):
        manifest_id, manifest_files = immutable_manifest
        model_id, verified_inventory = evaluation.resolve_model_identity(
            resolved,
            immutable_manifest=(manifest_id, manifest_files),
            immutable=True,
        )
    else:
        model_id = checkpoint_identity(resolved)
        if immutable_manifest is not None and model_id != immutable_manifest[0]:
            raise ValueError(f"Pool worker checkpoint content drifted from controller manifest: {resolved}")

    def _verify_model_integrity() -> None:
        if verified_inventory is not None:
            evaluation.verify_model_manifest(resolved, verified_inventory)
        elif checkpoint_identity(resolved) != model_id:
            raise ValueError(f"Pool worker model content drifted during generation: {resolved}")

    inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
    if target.inputs and inputs != target.inputs:
        raise ValueError("Pool worker checkpoint or question inventory changed")
    lookup = {(q["dataset"], q["id"]): q for q in questions}
    tokenizer_cls = __import__("transformers", fromlist=["AutoTokenizer"]).AutoTokenizer
    tokenizer = tokenizer_cls.from_pretrained(resolved, local_files_only=True)
    generation = _pool_generation(protocols)
    runtime_meta = generation.metadata()
    runtime_record = {"time": time.time(), "phase": "generate", **runtime_meta}
    runtime_id = identity(runtime_record)
    engine = OfflineCheckpointEngine(resolved, tokenizer, generation)
    try:
        # Post-load drift verification across both immutable manifests and mutable checkpoints.
        _verify_model_integrity()

        started = time.monotonic()
        tokens = 0
        completed = 0
        key_to_lease: dict[tuple[Any, ...], str] = {}
        lease_remaining: dict[str, int] = {}

        with PoolClient(address) as client:

            def send(payload: dict[str, Any], *, retry_on_disconnect: bool = False) -> Any:
                if attempt_id is not None:
                    payload = {**payload, "attempt_id": attempt_id}
                return client.call(payload, retry_on_disconnect=retry_on_disconnect)

            def verify_before_finish() -> None:
                try:
                    _verify_model_integrity()
                except Exception as exc:
                    try:
                        send({"op": "abort", "worker": worker_id, "reason": str(exc)})
                    except Exception:
                        pass
                    raise

            def requests():
                while lease_data := send({"op": "claim", "worker": worker_id, "target": target_index}):
                    lease = lease_data["lease"]
                    batch = [tuple(key) for key in lease_data["slots"]]
                    if not batch:
                        verify_before_finish()
                        send({"op": "finish", "lease": lease}, retry_on_disconnect=True)
                        continue
                    lease_remaining[lease] = len(batch)
                    for key in batch:
                        key_to_lease[key] = lease
                        q = lookup[key[:2]]
                        yield identity(key), key, q["prompt_ids"], protocols[datasets[key[0]].protocol].sampling(*key)

            stream = engine.generate(requests())
            try:
                for key, prediction in stream:
                    q = lookup[key[:2]]
                    protocol = protocols[datasets[q["dataset"]].protocol]
                    ids = list(prediction.token_ids)
                    row = dict(
                        id=evaluation.canonical_row_id(inputs["model"], key),
                        source_id=q["id"],
                        dataset=q["dataset"],
                        domain=q["domain"],
                        sample_index=key[2],
                        seed=protocol.sample_seed(*key),
                        protocol_id=protocol.protocol_id,
                        runtime_id=runtime_id,
                        response_ids=ids,
                        response_tokens=len(ids),
                        finish_reason=prediction.finish_reason,
                        stop_reason=prediction.stop_reason,
                        text=tokenizer.decode(ids, skip_special_tokens=False),
                        terminal_tokens=[tokenizer.eos_token, tokenizer.pad_token],
                    )
                    lease = key_to_lease.pop(key)
                    send({"op": "row", "lease": lease, "row": row}, retry_on_disconnect=True)
                    tokens += len(ids)
                    completed += 1
                    lease_remaining[lease] -= 1
                    if lease_remaining[lease] == 0:
                        lease_remaining.pop(lease)
                        # Verify model integrity BEFORE acknowledging lease completion so drift
                        # invalidates the lease before target publication can proceed.
                        verify_before_finish()
                        send({"op": "finish", "lease": lease}, retry_on_disconnect=True)
            finally:
                stream.close()
    finally:
        engine.close()

    print(
        "[eval_pool] "
        + json.dumps(
            dict(
                name=target.name,
                step=target.step,
                worker=worker_id,
                attempt_id=attempt_id,
                gpu=gpu,
                runtime_id=runtime_id,
                runtime=runtime_record,
                rows=completed,
                tokens=tokens,
                stream_seconds=time.monotonic() - started,
                startup=getattr(engine, "startup_timing", {}),
                timing=getattr(engine, "timing", {}),
            )
        ),
        flush=True,
    )


def _worker_entry() -> None:
    payload = json.loads(sys.argv[2])
    _worker_main(**payload)


def _score_target(payload: Mapping[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    kwargs = dict(payload)
    lock_held = bool(kwargs.pop("_lock_held", False))
    if lock_held:
        kwargs["_lock_held"] = True
    out = evaluation.run_eval(**kwargs, phase="score", gpus=1)
    if out is not None:
        required = ("complete.json", "metrics.json", "scores.jsonl", "summary.json")
        if not all((out / name).is_file() for name in required):
            raise RuntimeError(f"Scoring did not publish all artifacts at {out}")


def _score_entry() -> None:
    _score_target(json.loads(sys.argv[2]))


def _target_output_dir(target: Target) -> Path:
    if target.output is not None:
        return Path(target.output).expanduser().resolve()
    return paths.eval_dir(target.name, target.step, target.suite, tmp=target.tmp).resolve()


def _prepare(target: Target) -> None:
    out = paths.eval_dir(target.name, target.step, target.suite, tmp=target.tmp)
    export_dir = checkpoints.canonical_hf_dir(paths.ckpt_dir(target.name, target.step, tmp=target.tmp))
    resolved = evaluation.resolve_model_path(target.model, export_dir=export_dir)
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)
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
    target.rows = {_slot(row): row for row in existing}
    target.initial_rows = len(existing)
    target.pending = lpt_slots(questions, datasets, protocols, expected - done)
    dump(out / "inputs.json", binding)

    existing_created_at: str | None = None
    meta_path = out / "meta.json"
    if meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(old_meta, dict) and isinstance(old_meta.get("created_at"), str):
                existing_created_at = old_meta["created_at"]
        except (OSError, json.JSONDecodeError):
            pass
    dump(
        meta_path,
        {
            "name": target.name,
            "step": str(target.step),
            "suite": target.suite,
            "model_path": str(resolved),
            "model_identity": model_id,
            "model_files": [list(entry) for entry in file_inventory],
            "created_at": existing_created_at or datetime.now(timezone.utc).isoformat(),
        },
    )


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
    path = target.output / "responses.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", buffering=1024 * 1024) as stream:
        for row in target.rows.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
    dump(target.output / "pool-progress.json", _progress(target, "generated"))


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
    required = ("metrics.json", "summary.json", "scores.jsonl", "complete.json")
    if not all((target.output / name).is_file() for name in required):
        return False
    expected = sum(target.datasets[q["dataset"]].n for q in target.questions)
    try:
        complete = json.loads((target.output / "complete.json").read_text(encoding="utf-8"))
        summary = json.loads((target.output / "summary.json").read_text(encoding="utf-8"))
        metrics = json.loads((target.output / "metrics.json").read_text(encoding="utf-8"))
        if not isinstance(complete, dict) or not isinstance(summary, dict) or not summary or summary != metrics:
            return False
        if not all(
            type(complete.get(k)) is int and complete[k] == expected for k in ("scores", "responses", "expected")
        ):
            return False
        scores = records(target.output / "scores.jsonl", repair=False)
        return len(scores) == expected and {_slot(r): r["id"] for r in scores} == {
            k: r["id"] for k, r in target.rows.items()
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _terminate_process(proc: Any, *, grace_s: float = 5.0) -> None:
    """Terminate a wedged or aborted worker subprocess cleanly, escalating to SIGKILL if needed."""
    try:
        if hasattr(proc, "terminate"):
            proc.terminate()
        elif hasattr(proc, "kill"):
            proc.kill()
    except OSError:
        return
    if hasattr(proc, "wait"):
        try:
            proc.wait(timeout=grace_s)
            return
        except (subprocess.TimeoutExpired, TypeError):
            pass
    try:
        if hasattr(proc, "kill"):
            proc.kill()
        if hasattr(proc, "wait"):
            proc.wait(timeout=grace_s)
    except (OSError, subprocess.TimeoutExpired, TypeError):
        pass


def _wait_for_worker_attempt(
    proc: Any,
    *,
    coordinator: Coordinator,
    worker_id: str,
    attempt_id: int,
    worker_idle_timeout_s: float,
    poll_interval_s: float,
) -> tuple[int, bool]:
    """Bounded worker supervision: kill & flag workers wedged beyond ``worker_idle_timeout_s``."""
    if not hasattr(proc, "poll"):
        return int(proc.wait()), False

    while True:
        code = proc.poll()
        if code is not None:
            return int(code), False
        if coordinator.terminal_error is not None:
            _terminate_process(proc)
            final = proc.poll()
            return int(final) if final is not None else -15, False
        if coordinator.is_attempt_idle(worker_id, attempt_id, timeout_s=worker_idle_timeout_s):
            _terminate_process(proc)
            final = proc.poll()
            return int(final) if final is not None else -9, True
        try:
            return int(proc.wait(timeout=poll_interval_s)), False
        except subprocess.TimeoutExpired:
            continue


def _verify_target_before_publish(target: Target) -> None:
    expected_model_id = target.inputs.get("model") if target.inputs else None
    if not expected_model_id:
        return
    model_dir = Path(target.model).expanduser().resolve()
    if not model_dir.is_dir() or not evaluation._has_hf_weights(model_dir):
        return
    if target.immutable_model and target.model_files and evaluation.is_immutable_model_dir(model_dir):
        evaluation.verify_model_manifest(model_dir, target.model_files)
    elif checkpoint_identity(model_dir) != expected_model_id:
        raise ValueError(f"Target model content drifted before publication: {model_dir}")


def _terminate_processes(procs: Sequence[Any], *, grace_s: float = 5.0) -> None:
    """Terminate and reap all still-running subprocesses, escalating to SIGKILL after ``grace_s``."""
    alive = [proc for proc in procs if not hasattr(proc, "poll") or proc.poll() is None]
    for proc in alive:
        try:
            if hasattr(proc, "terminate"):
                proc.terminate()
            elif hasattr(proc, "kill"):
                proc.kill()
        except OSError:
            pass
    kill_deadline = time.monotonic() + grace_s
    for proc in alive:
        if hasattr(proc, "poll") and proc.poll() is not None:
            continue
        remaining = max(0.0, kill_deadline - time.monotonic())
        if hasattr(proc, "wait"):
            try:
                proc.wait(timeout=remaining)
                continue
            except (subprocess.TimeoutExpired, TypeError):
                pass
        try:
            if hasattr(proc, "kill"):
                proc.kill()
            if hasattr(proc, "wait"):
                proc.wait(timeout=grace_s)
        except (OSError, subprocess.TimeoutExpired, TypeError):
            pass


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
        if not hasattr(proc, "poll"):
            codes.append(int(proc.wait()))
            continue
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
        grace_s = min(5.0, max(0.5, timeout_s))
        _terminate_processes(score_procs, grace_s=grace_s)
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
    poll_interval_s = min(DEFAULT_WORKER_POLL_INTERVAL_S, max(0.01, worker_idle_timeout_s / 10.0))

    # Acquire the common Layer-1 writer-exclusion lock in canonical sorted order (avoid AB-BA deadlocks).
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
                if target.finalized or target.finalizing or target.pending or active:
                    return
                target.finalizing = True

            # Wait for all in-flight TCP handlers touching this target to drain BEFORE publishing!
            try:
                if hasattr(server, "drain_handlers"):
                    server.drain_handlers(target_index=target_index)
                with coordinator.lock:
                    if coordinator.terminal_error is not None:
                        target.finalizing = False
                        raise coordinator.terminal_error
                    active = any(lease.target_index == target_index for lease in coordinator.leases.values())
                    if target.finalized or target.pending or active:
                        target.finalizing = False
                        return
                    coordinator._close_writer(target_index)
                    target.finalized = True
            except Exception:
                with coordinator.lock:
                    target.finalizing = False
                raise

            _verify_target_before_publish(target)
            _publish(target)
            scored = score and target.initial_rows == len(target.rows) and _scores_complete(target)
            # CPU grading consumes the published file; release Python token lists for multi-target runs.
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

        def supervise_guarded(index: int, gpu: str) -> None:
            try:
                supervise(index, gpu)
            except Exception as exc:
                with failure_lock:
                    failures.append(exc)

        def supervise(index: int, gpu: str) -> None:
            for target_index, target in enumerate(targets):
                prepared[target_index].result()
                if not target.pending:
                    finalize_if_ready(target_index)
                    continue
                worker_id = f"gpu{index}-target{target_index}"
                worker_failures = 0
                while True:
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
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
                    }
                    command = [
                        sys.executable,
                        "-m",
                        "examples.mirroropd.launchers.eval_pool",
                        "--worker-payload",
                        json.dumps(payload),
                    ]
                    proc = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
                    code, timed_out = _wait_for_worker_attempt(
                        proc,
                        coordinator=coordinator,
                        worker_id=worker_id,
                        attempt_id=attempt_id,
                        worker_idle_timeout_s=worker_idle_timeout_s,
                        poll_interval_s=poll_interval_s,
                    )
                    coordinator.recover_worker(worker_id, attempt_id=attempt_id)
                    if coordinator.terminal_error is not None:
                        raise coordinator.terminal_error
                    if not code and not timed_out:
                        break
                    worker_failures += 1
                    if worker_failures > RETRIES:
                        reason = (
                            f"timed out after {worker_idle_timeout_s}s idle"
                            if timed_out
                            else f"exited with code {code}"
                        )
                        raise RuntimeError(f"GPU {gpu} evaluation worker exceeded retry limit ({reason})")
                finalize_if_ready(target_index)

        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-prepare") as executor:
                prepared = [executor.submit(_prepare, target) for target in targets]
                threads = [threading.Thread(target=supervise_guarded, args=(i, gpu)) for i, gpu in enumerate(gpu_ids)]
                for item in threads:
                    item.start()
                for item in threads:
                    item.join()
            if failures:
                raise failures[0]
            if coordinator.terminal_error is not None:
                raise coordinator.terminal_error
            if hasattr(server, "drain_handlers"):
                server.drain_handlers()
            for target_index in range(len(targets)):
                finalize_if_ready(target_index)
            if not all(target.finalized for target in targets):
                raise RuntimeError("Evaluation workers finished with pending requests or active leases")
        finally:
            server.shutdown()
            if hasattr(server, "drain_handlers"):
                try:
                    server.drain_handlers(timeout=5.0)
                except TimeoutError:
                    pass
            server.server_close()
            thread.join(timeout=5.0)
            coordinator.close()
            score_codes = _wait_for_score_procs(score_procs, timeout_s=score_timeout_s)
        if any(score_codes):
            raise RuntimeError(f"CPU evaluation scoring failed with exit codes: {score_codes}")


def _parse_target(value: str) -> Target:
    fields = value.split(":")
    if len(fields) != 4:
        raise argparse.ArgumentTypeError("target must be name:step:model:suite")
    return Target(fields[0], fields[1], fields[2], fields[3])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--targets-json", type=Path)
    parser.add_argument("--target", action="append", type=_parse_target, default=[])
    parser.add_argument("--tmp", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--worker-idle-timeout", type=float, default=DEFAULT_WORKER_IDLE_TIMEOUT_S)
    parser.add_argument("--score-timeout", type=float, default=DEFAULT_SCORE_TIMEOUT_S)
    parser.add_argument("--worker-payload")
    parser.add_argument("--score-payload")
    args = parser.parse_args(argv)
    if args.worker_payload:
        _worker_entry()
        return 0
    if args.score_payload:
        _score_entry()
        return 0
    targets = list(args.target)
    if args.targets_json:
        payload = json.loads(args.targets_json.read_text(encoding="utf-8"))
        targets.extend(Target(**item) for item in payload)
    for target in targets:
        target.tmp = target.tmp or args.tmp
    run_pool(
        targets,
        gpus=args.gpus,
        workers=args.workers,
        worker_idle_timeout_s=args.worker_idle_timeout,
        score_timeout_s=args.score_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
