# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Atomic artifacts with explicit input fingerprints, streaming hashes, and verified receipts."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from examples.mirroropd.research.core.io import dump as write
from examples.mirroropd.research.core.io import read


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def canonical_json_digest(value: Any) -> str:
    """SHA-256 of canonical standard-spaced JSON, kept separate from compact ``fingerprint`` for Job 22 receipts."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class StreamingHashWriter:
    """Non-seekable binary writer wrapper that computes a cryptographic digest while writing."""

    def __init__(self, target: Any, *, algorithm: str = "sha256") -> None:
        if isinstance(target, str | os.PathLike):
            self._stream = Path(target).open("wb")
            self._owns_stream = True
        else:
            self._stream = target
            self._owns_stream = False
        self._hasher = hashlib.new(algorithm)
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        view = memoryview(data)
        written = self._stream.write(view)
        if written is None:
            written = view.nbytes
        if written > 0:
            self._hasher.update(view.cast("B")[:written])
            self.bytes_written += written
        return int(written)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if hasattr(self._stream, "flush"):
            self._stream.flush()

    def tell(self) -> int:
        return self.bytes_written

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def digest(self) -> bytes:
        return self._hasher.digest()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def close(self) -> None:
        self.flush()
        if self._owns_stream:
            self._stream.close()

    def __enter__(self) -> StreamingHashWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class StreamingHashReader:
    """Non-seekable binary reader wrapper that computes a cryptographic digest while reading."""

    def __init__(
        self,
        source: Any,
        *,
        algorithm: str = "sha256",
        expected_digest: str | None = None,
    ) -> None:
        if isinstance(source, str | os.PathLike):
            self._stream = Path(source).open("rb")
            self._owns_stream = True
        else:
            self._stream = source
            self._owns_stream = False
        self._hasher = hashlib.new(algorithm)
        self._expected_digest = expected_digest
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if chunk:
            self._hasher.update(chunk)
            self.bytes_read += len(chunk)
        return chunk

    def readinto(self, buffer: bytearray | memoryview) -> int:
        count = self._stream.readinto(buffer)
        if count is None:
            return 0
        if count > 0:
            self._hasher.update(memoryview(buffer).cast("B")[:count])
            self.bytes_read += count
        return int(count)

    def readline(self, size: int = -1) -> bytes:
        chunk = self._stream.readline(size)
        if chunk:
            self._hasher.update(chunk)
            self.bytes_read += len(chunk)
        return chunk

    def tell(self) -> int:
        return self.bytes_read

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def digest(self) -> bytes:
        return self._hasher.digest()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def verify(self, expected: str | None = None) -> str:
        target = self._expected_digest if expected is None else expected
        if target is None:
            raise ValueError("Expected digest must be provided to verify a StreamingHashReader")
        actual = self.hexdigest()
        if actual != target:
            raise ValueError(f"Streaming digest mismatch: expected {target}, got {actual}")
        return actual

    def close(self) -> None:
        if self._owns_stream:
            self._stream.close()

    def __enter__(self) -> StreamingHashReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None and self._expected_digest is not None:
                self.verify(self._expected_digest)
        finally:
            self.close()


def atomic_write_hashed(
    path: str | os.PathLike[str],
    write_fn: Callable[[StreamingHashWriter], Any],
) -> tuple[Path, str]:
    """Write ``path`` atomically via a temporary file while streaming its SHA-256 digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=target.name + ".",
            suffix=".tmp",
            delete=False,
        ) as raw:
            temporary = Path(raw.name)
            with StreamingHashWriter(raw) as writer:
                write_fn(writer)
                writer.flush()
                digest = writer.hexdigest()
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target, digest


def _normalize_children(children: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(children, Mapping):
        raise TypeError(f"children must be a mapping of relpath -> sha256, got {type(children).__name__}")
    normalized: dict[str, str] = {}
    for raw_rel, digest in children.items():
        rel = Path(str(raw_rel))
        if not str(raw_rel) or rel.is_absolute() or ".." in rel.parts or rel == Path("."):
            raise ValueError(f"Invalid child relative path: {raw_rel!r}")
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"Invalid child digest for {raw_rel!r}: {digest!r}")
        normalized[rel.as_posix()] = digest
    return normalized


def receipt(directory, inputs, *, children: Mapping[str, str] | None = None, **result):
    payload = dict(fingerprint=fingerprint(inputs), inputs=inputs, completed_at=time.time(), **result)
    if children is not None:
        payload["children"] = _normalize_children(children)
    write(Path(directory) / "complete.json", payload)


def complete(directory, inputs, *, verify_children: bool = False):
    root = Path(directory)
    path = root / "complete.json"
    if not path.exists():
        return False
    stored = read(path)
    if stored["fingerprint"] != fingerprint(inputs):
        raise ValueError(f"Artifact identity mismatch: {directory}")
    if verify_children:
        children = stored.get("children")
        if not isinstance(children, Mapping):
            raise ValueError(f"Artifact receipt missing children manifest: {directory}")
        resolved_root = root.resolve(strict=True)
        for relpath, expected_sha in _normalize_children(children).items():
            child = root / relpath
            if not child.exists():
                raise ValueError(f"Missing artifact child {relpath!r} under {directory}")
            if not child.is_file() or child.is_symlink():
                raise ValueError(f"Invalid artifact child {relpath!r} under {directory}")
            if not child.resolve(strict=True).is_relative_to(resolved_root):
                raise ValueError(f"Artifact child escapes directory {directory}: {relpath!r}")
            actual_sha = file_hash(child)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Artifact child digest mismatch for {relpath!r} under {directory}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
    return True
