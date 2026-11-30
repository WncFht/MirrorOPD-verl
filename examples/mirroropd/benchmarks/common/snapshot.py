# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Content identities for source bundles built by the shared source freezer."""

import hashlib
from pathlib import Path


def source_hashes(source):
    """Identify every frozen source by bundle-relative path, including production dependencies."""
    source = Path(source)
    return {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
