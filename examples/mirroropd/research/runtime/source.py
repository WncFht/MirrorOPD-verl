# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute workers from a real source snapshot, keeping workspace data external."""

import os
import shutil
from pathlib import Path


def freeze(repo, destination, *, packages=("research", "assets", "rewards", "launchers", "tools")):
    """Freeze production code and explicitly selected project packages, including untracked sources."""
    repo, destination = Path(repo), Path(destination)
    allowed = {"research", "assets", "rewards", "launchers", "tools", "benchmarks"}
    if not set(packages) <= allowed:
        raise ValueError(f"Unknown source packages: {set(packages) - allowed}")
    destination.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules"
    )
    shutil.copytree(repo / "verl", destination / "verl", ignore=ignore)
    target = destination / "examples/mirroropd"
    target.mkdir(parents=True)
    for relative in ("examples/__init__.py", "examples/mirroropd/__init__.py"):
        source = repo / relative
        if source.exists():
            shutil.copy2(source, destination / relative)
    for directory in packages:
        origin = repo / "examples/mirroropd" / directory
        if origin.exists():
            shutil.copytree(origin, target / directory, ignore=ignore)
    for script in (repo / "examples/mirroropd").glob("*.sh"):
        shutil.copy2(script, target / script.name)
    return destination


def environment(source, workspace):
    """Ensure child imports and external resource paths refer to different explicit roots."""
    return dict(
        os.environ,
        PYTHONPATH=str(Path(source).resolve()),
        MIRROROPD_WORKSPACE=str(Path(workspace).resolve()),
        PYTHONDONTWRITEBYTECODE="1",
    )
