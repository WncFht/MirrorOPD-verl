# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Atomic artifacts with explicit input fingerprints and immutable completion receipts."""

import hashlib
import json
import time
from pathlib import Path

from examples.mirroropd.research.core.io import dump as write
from examples.mirroropd.research.core.io import read


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def receipt(directory, inputs, **result):
    write(
        Path(directory) / "complete.json",
        dict(fingerprint=fingerprint(inputs), inputs=inputs, completed_at=time.time(), **result),
    )


def complete(directory, inputs):
    path = Path(directory) / "complete.json"
    if not path.exists():
        return False
    stored = read(path)
    if stored["fingerprint"] != fingerprint(inputs):
        raise ValueError(f"Artifact identity mismatch: {directory}")
    return True
