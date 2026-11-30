# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Freeze the benchmark package so extracted helpers cannot drift mid-run."""

import hashlib
import os
import shutil
from pathlib import Path


def freeze_benchmarks(destination, *, production_sources=()):
    """Copy Python sources and record hashes; never overwrite an existing bundle.

    The package overlay is executable via PYTHONPATH. Flat worker/actor copies
    retain the existing laboratory subprocess paths. Production modules remain
    in the checkout and are fingerprinted separately, as in historical runs.
    """
    destination = Path(destination)
    destination.mkdir()
    package = Path(__file__).resolve().parents[1]
    overlay = destination / "examples/mirroropd/benchmarks"
    identities = {}
    for source in sorted(package.rglob("*.py")):
        relative = source.relative_to(package)
        target = overlay / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        name = "examples/mirroropd/benchmarks/" + relative.as_posix()
        identities[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ("worker.py", "actor.py"):
        shutil.copy2(overlay / "gpu_scheduling" / name, destination / name)
    for source in production_sources:
        source = Path(source)
        identities[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    return identities


def snapshot_environment(snapshot, environment):
    """Return a child environment selecting the immutable benchmark overlay."""
    result = dict(environment)
    paths = [str(Path(snapshot).resolve())]
    if result.get("PYTHONPATH"):
        paths.append(result["PYTHONPATH"])
    result["PYTHONPATH"] = os.pathsep.join(paths)
    return result
