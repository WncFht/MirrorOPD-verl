# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute workers from a real source snapshot, keeping workspace data external."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import uuid
from collections.abc import Iterable, MutableMapping
from pathlib import Path
from typing import Any

_SOURCE_MARKER = Path("verl/trainer/ppo/v1/trainer_base.py")
_RAY_PYTHONPATH_KEY = "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH"
_RAY_WORKSPACE_KEY = "ray_kwargs.ray_init.runtime_env.env_vars.MIRROROPD_WORKSPACE"
_AF_UNIX_MAX_BYTES = 107
_SHORT_TEMP_TARGET_BYTES = 40
_RETIRED_CREDENTIAL_SCRIPTS: tuple[str, ...] = (
    "run_math5_n32_eval.py",
    "run_ood3_eval.py",
    "run_remaining_queue_u160.py",
    "run_vanish_vs_tv_u240.py",
)


def freeze(repo, destination, *, packages=("research", "assets", "launchers", "tools")):
    """Freeze production code and explicitly selected project packages, including untracked sources."""
    repo, destination = Path(repo), Path(destination)
    allowed = {"research", "assets", "launchers", "tools", "benchmarks"}
    if not set(packages) <= allowed:
        raise ValueError(f"Unknown source packages: {set(packages) - allowed}")
    destination.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns(
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        *_RETIRED_CREDENTIAL_SCRIPTS,
    )
    shutil.copytree(repo / "verl", destination / "verl", ignore=ignore)
    target = destination / "examples/mirroropd"
    target.mkdir(parents=True)
    for relative in ("examples/__init__.py", "examples/mirroropd/__init__.py", "examples/mirroropd/paths.py"):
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


def _is_omegaconf_config(obj: Any) -> bool:
    return type(obj).__module__.startswith("omegaconf.")


def _rebind_pythonpath(previous: str, source: Path) -> str:
    dependencies = [p for p in previous.split(os.pathsep) if p and not (Path(p) / _SOURCE_MARKER).is_file()]
    return os.pathsep.join(dict.fromkeys([str(source), *dependencies]))


def bind_runtime_source(
    env: Any,
    source_root: str | os.PathLike[str],
    workspace_root: str | os.PathLike[str] | None = None,
) -> str:
    """Bind worker/Ray imports to ``source_root`` while preserving external dependencies.

    Accepts an OmegaConf config (updating ``ray_kwargs.ray_init.runtime_env.env_vars``),
    a nested dict containing ``ray_kwargs``, or a flat environment mapping such as a copy
    of ``os.environ``. Returns the resulting ``PYTHONPATH`` string.
    """
    source = Path(source_root).resolve()
    if not (source / _SOURCE_MARKER).is_file():
        raise ValueError(f"Training source is incomplete: {source}")
    resolved_workspace = str(Path(workspace_root).resolve()) if workspace_root is not None else None

    if _is_omegaconf_config(env):
        from omegaconf import OmegaConf

        previous = OmegaConf.select(env, _RAY_PYTHONPATH_KEY, default="") or ""
        bound = _rebind_pythonpath(str(previous), source)
        OmegaConf.update(env, _RAY_PYTHONPATH_KEY, bound, force_add=True)
        if resolved_workspace is not None:
            OmegaConf.update(env, _RAY_WORKSPACE_KEY, resolved_workspace, force_add=True)
        return bound

    if not isinstance(env, MutableMapping):
        raise TypeError(f"Expected a mutable mapping or OmegaConf config, got {type(env).__name__}")

    if "ray_kwargs" in env and isinstance(env["ray_kwargs"], MutableMapping):
        ray_init = env["ray_kwargs"].setdefault("ray_init", {})
        runtime_env = ray_init.setdefault("runtime_env", {})
        env_vars = runtime_env.setdefault("env_vars", {})
        previous = str(env_vars.get("PYTHONPATH") or "")
        bound = _rebind_pythonpath(previous, source)
        env_vars["PYTHONPATH"] = bound
        if resolved_workspace is not None:
            env_vars["MIRROROPD_WORKSPACE"] = resolved_workspace
        return bound

    previous = str(env.get("PYTHONPATH") or "")
    bound = _rebind_pythonpath(previous, source)
    env["PYTHONPATH"] = bound
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if resolved_workspace is not None:
        env["MIRROROPD_WORKSPACE"] = resolved_workspace
    return bound


def short_ray_temp(
    prefix: str = "opd-ray-",
    base: str | os.PathLike[str] | None = None,
    *,
    key: str | None = None,
) -> str:
    """Return a short Ray temp directory path safely under Linux's 107-byte AF_UNIX limit."""
    if not isinstance(prefix, str) or not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
        raise ValueError(f"Invalid short_ray_temp prefix: {prefix!r}")
    root = Path("/tmp") if base is None else Path(base).resolve()
    tag = hashlib.sha256(f"{root}:{key}".encode()).hexdigest()[:12] if key is not None else uuid.uuid4().hex[:10]
    candidate = root / f"{prefix}{tag}"
    if base is None and len(str(candidate).encode("utf-8")) > _SHORT_TEMP_TARGET_BYTES:
        prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:6]
        candidate = root / f"r-{prefix_hash}-{tag[:8]}"
    rendered = str(candidate)
    if len(rendered.encode("utf-8")) >= _AF_UNIX_MAX_BYTES:
        raise ValueError(
            f"Ray temp path length ({len(rendered.encode('utf-8'))} bytes) exceeds AF_UNIX limit: {rendered}"
        )
    return rendered


def verify_source(
    snapshot_dir: str | os.PathLike[str],
    required_paths: Iterable[str | os.PathLike[str]] = (),
) -> Path:
    """Verify a frozen source snapshot directory and required files without symlink escapes."""
    root = Path(snapshot_dir)
    if not root.exists() and not root.is_symlink():
        raise FileNotFoundError(f"Frozen source snapshot does not exist: {root}")
    if root.is_symlink():
        raise ValueError(f"Frozen source snapshot must not be a symlink: {root}")
    if not root.is_dir():
        raise ValueError(f"Frozen source snapshot is not a directory: {root}")

    resolved_root = root.resolve(strict=True)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = current / name
            if entry.is_symlink():
                try:
                    resolved_entry = entry.resolve(strict=True)
                except OSError as exc:
                    raise ValueError(f"Broken symlink in frozen source snapshot: {entry}") from exc
                if not resolved_entry.is_relative_to(resolved_root):
                    raise ValueError(f"Symlink escape in frozen source snapshot: {entry} -> {resolved_entry}")

    for raw_rel in required_paths:
        rel = Path(raw_rel)
        if not str(raw_rel) or rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid required relative path: {raw_rel!r}")
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError(f"Frozen source path must not traverse or be a symlink: {cursor}")
        if not cursor.exists():
            raise FileNotFoundError(f"Missing required frozen source file: {cursor}")
        st = cursor.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Required frozen source path is not a regular file: {cursor}")
        resolved_target = cursor.resolve(strict=True)
        if not resolved_target.is_relative_to(resolved_root):
            raise ValueError(f"Required frozen source path escapes snapshot root: {cursor}")

    return resolved_root
