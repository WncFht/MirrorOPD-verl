# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Atomic JSON records and recoverable append-only evaluation output."""

import json
import time
from pathlib import Path

from .artifacts import _atomic_json

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _loads_line(line):
    if _orjson is not None:
        return _orjson.loads(line)
    return json.loads(line)


_DECODE_ERRORS = (json.JSONDecodeError, UnicodeDecodeError) + (
    (_orjson.JSONDecodeError,) if _orjson is not None else ()
)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, value)


def records(path, *, repair=False):
    path = Path(path)
    if not path.exists():
        return []
    result = []
    offset = 0
    with path.open("rb") as stream:
        for line in stream:
            try:
                if line.strip():
                    result.append(_loads_line(line))
            except _DECODE_ERRORS:
                if not repair or line.endswith(b"\n"):
                    raise
                backup = path.with_name(path.name + f".incomplete-{time.time_ns()}")
                backup.write_bytes(line)
                with path.open("r+b") as writable:
                    writable.truncate(offset)
                dump(path.with_name("append-repair.json"), dict(valid_records=len(result), backup=str(backup)))
                break
            if repair and not line.endswith(b"\n"):
                # A complete final JSON value also needs a delimiter before
                # the next append, even if the previous writer lost its newline.
                with path.open("ab") as writable:
                    writable.write(b"\n")
            offset += len(line)
    return result
