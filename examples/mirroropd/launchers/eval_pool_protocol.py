# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Framed TCP wire protocol, thread-safe persistent client, and per-RPC-draining server for eval_pool."""

from __future__ import annotations

import json
import socket
import socketserver
import struct
import threading
import time
from collections.abc import Mapping
from typing import Any

MAX_CHUNK = 128
LONG_CHUNK = 32
LONG_SEQUENCES = 128
LONG_CAP = 24576
RETRIES = 2
DEFAULT_WORKER_IDLE_TIMEOUT_S = 1800.0
DEFAULT_WORKER_POLL_INTERVAL_S = 1.0
DEFAULT_SCORE_TIMEOUT_S = 1800.0
DEFAULT_HEARTBEAT_INTERVAL_S = 30.0
DEFAULT_HEARTBEAT_TIMEOUT_S = 120.0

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
    """Thread-safe persistent, ordered, length-prefixed framed TCP client for one worker attempt."""

    def __init__(self, address: tuple[str, int], *, timeout: float = 300.0) -> None:
        self.address = (str(address[0]), int(address[1]))
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._stream: Any = None
        self._closed = False
        self.connect_count = 0

    def _connect_locked(self) -> None:
        self._close_locked()
        sock = socket.create_connection(self.address, timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._stream = sock.makefile("rwb")
        self.connect_count += 1

    def _close_locked(self) -> None:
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

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_locked()

    def __enter__(self) -> PoolClient:
        with self._lock:
            self._closed = False
            self._connect_locked()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def call(self, payload: Mapping[str, Any], *, retry_on_disconnect: bool = False) -> Any:
        attempts = 2 if retry_on_disconnect else 1
        last_exc: Exception | None = None
        with self._lock:
            for idx in range(attempts):
                if self._closed:
                    raise ConnectionError("PoolClient is closed")
                try:
                    if self._stream is None:
                        self._connect_locked()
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
                    self._close_locked()
                    if idx + 1 >= attempts:
                        raise
        assert last_exc is not None
        raise last_exc


def _rpc(address: tuple[str, int], payload: Mapping[str, Any]) -> Any:
    """One-shot framed RPC helper."""
    with PoolClient(address) as client:
        return client.call(payload)


def _request_target_index(coordinator: Any, request: Any) -> int | None:
    if not isinstance(request, dict):
        return None
    op = request.get("op")
    if op == "claim" and "target" in request:
        return int(request["target"])
    if op in {"row", "finish"} and "lease" in request:
        return coordinator.lease_target_index(request["lease"])
    return None


class _Handler(socketserver.StreamRequestHandler):
    """Persistent framed TCP request handler counting in-flight RPC frames, not socket lifetime."""

    def handle(self) -> None:
        server = self.server
        server._record_connection()
        try:
            while True:
                try:
                    ok, request = _read_frame(self.rfile, allow_eof=True)
                except (ConnectionError, EOFError, BrokenPipeError, OSError):
                    break
                if not ok:
                    break
                entered = False
                target_index: int | None = None
                try:
                    if not isinstance(request, dict):
                        raise ValueError("Request frame must be a JSON object")
                    target_index = _request_target_index(server.coordinator, request)
                    server._enter_rpc(target_index)
                    entered = True
                    operation = request.get("op")
                    attempt_id = request.get("attempt_id")
                    if operation == "claim":
                        result = server.coordinator.request(
                            int(request["target"]), request["worker"], attempt_id=attempt_id
                        )
                    elif operation == "row":
                        result = server.coordinator.accept_row(
                            request["lease"],
                            request["row"],
                            attempt_id=attempt_id,
                        )
                    elif operation == "finish":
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
                finally:
                    if entered:
                        server._exit_rpc(target_index)
        except (ConnectionError, BrokenPipeError, OSError):
            pass


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, server_address: tuple[str, int], RequestHandlerClass: type[_Handler]) -> None:
        self._rpc_cond = threading.Condition()
        self._active_rpcs = 0
        self._rpcs_by_target: dict[int, int] = {}
        self.accepted_connections = 0
        self.handled_requests = 0
        self.coordinator: Any = None
        super().__init__(server_address, RequestHandlerClass)

    def _record_connection(self) -> None:
        with self._rpc_cond:
            self.accepted_connections += 1

    def _enter_rpc(self, target_index: int | None = None) -> None:
        with self._rpc_cond:
            self._active_rpcs += 1
            self.handled_requests += 1
            if target_index is not None:
                self._rpcs_by_target[target_index] = self._rpcs_by_target.get(target_index, 0) + 1

    def _exit_rpc(self, target_index: int | None = None) -> None:
        with self._rpc_cond:
            if target_index is not None:
                current = self._rpcs_by_target.get(target_index, 0)
                if current > 0:
                    self._rpcs_by_target[target_index] = current - 1
            if self._active_rpcs > 0:
                self._active_rpcs -= 1
            self._rpc_cond.notify_all()

    def drain_handlers(self, *, target_index: int | None = None, timeout: float = 30.0) -> None:
        """Wait until all in-flight RPC frames (overall or for ``target_index``) finish."""
        deadline = time.monotonic() + timeout
        with self._rpc_cond:
            while True:
                count = self._rpcs_by_target.get(target_index, 0) if target_index is not None else self._active_rpcs
                if count <= 0:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for {count} in-flight eval_pool RPC(s) to drain")
                self._rpc_cond.wait(timeout=remaining)
