# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared output-path, LD_LIBRARY_PATH, and evaluation-metric helpers for benchmarks."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def safe_output(
    path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Validate benchmark output directory; rejects ``/tmp`` unless explicitly scoped via ``allowed_root``."""
    resolved = Path(path).expanduser().resolve()
    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Output {resolved} must be inside allowed_root {root}")
        return resolved
    if resolved.is_relative_to(Path("/tmp").resolve()):
        raise ValueError("Output must be outside the system temporary directory")
    return resolved


def extra_metrics(
    scored: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, Any],
    *,
    canonical: bool = True,
    primary_sample0: Sequence[str] = (),
) -> dict[str, float]:
    """Compute canonical math avg@n and primary sample-0 avg@1 benchmark metrics."""
    metrics: dict[str, float] = {}
    for name, spec in datasets.items():
        rows = [s for s in scored if s["dataset"] == name]
        if canonical and spec.verifier == "math":
            metrics[f"canonical/{name}/avg_at_n"] = sum(r["canonical_score"] for r in rows) / len(rows)
        if name in primary_sample0:
            first = [r for r in rows if r["sample_index"] == 0]
            metrics[f"four_domain_primary/{name}/avg_at_1"] = sum(r["score"] for r in first) / len(first)
    return metrics


def build_ld_library_path(python_exe: Path, existing: str | None = None) -> str:
    """Construct ``LD_LIBRARY_PATH`` prepending local CUDA compat and NVIDIA driver libs."""
    entries: list[str] = []
    compat_dir = python_exe.parent.parent / "cuda-compat/usr/local/cuda-13.0/compat"
    if compat_dir.is_dir():
        entries.append(str(compat_dir))
    entries.extend(["/usr/local/nvidia/lib", "/usr/local/nvidia/lib64"])
    prior = os.environ.get("LD_LIBRARY_PATH", "") if existing is None else existing
    if prior:
        entries.append(prior)
    return ":".join(part for part in entries if part)
