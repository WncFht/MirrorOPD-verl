# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical repository, external store, model, benchmark, and secret paths."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROROPD_ROOT = Path(__file__).resolve().parent


def file_sha256(path: str | os.PathLike[str], *, chunk_size: int = 1 << 20) -> str:
    """Stream-compute the lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_text_atomic(path: str | os.PathLike[str], content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write text to ``path`` using a random sibling temp file and ``os.fsync``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def write_json_atomic(
    path: str | os.PathLike[str],
    payload: Any,
    *,
    indent: int = 2,
    allow_nan: bool = False,
) -> Path:
    """Atomically serialize ``payload`` as UTF-8 JSON with ``os.fsync`` and ``os.replace``."""
    return write_text_atomic(
        path,
        json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=allow_nan) + "\n",
    )


def set_readonly_tree(root: str | os.PathLike[str], *, include_dirs: bool = False) -> None:
    """Best-effort chmod finalized published files to ``0o444`` (and optionally dirs to ``0o555``)."""
    base = Path(root)
    dirs: list[Path] = [base] if include_dirs else []
    for entry in base.rglob("*"):
        if entry.is_symlink():
            continue
        if entry.is_dir():
            if include_dirs:
                dirs.append(entry)
        elif entry.is_file():
            try:
                os.chmod(entry, 0o444)
            except OSError:
                pass
    for directory in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            os.chmod(directory, 0o555)
        except OSError:
            pass


def make_writable_tree(root: str | os.PathLike[str]) -> None:
    """Best-effort restore owner write bits before cleaning up a failed staging directory."""
    base = Path(root)
    if not base.exists():
        return
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
    for entry in base.rglob("*"):
        if entry.is_symlink():
            continue
        try:
            os.chmod(entry, 0o700 if entry.is_dir() else 0o600)
        except OSError:
            pass


def workspace_root() -> Path:
    if os.environ.get("MIRROROPD_WORKSPACE"):
        return Path(os.environ["MIRROROPD_WORKSPACE"]).expanduser().resolve()
    git = REPO_ROOT / ".git"
    if git.is_file():
        # A linked worktree stores its shared Git directory in commondir.
        git_dir = REPO_ROOT / git.read_text().strip().removeprefix("gitdir: ")
        common = git_dir / "commondir"
        if common.is_file():
            return (git_dir / common.read_text().strip()).resolve().parent.parent
    return REPO_ROOT.parent


def model_root() -> Path:
    """Return the pretrained HuggingFace model hub root (``$MODEL_ROOT`` or ``<workspace>/model``).

    Contrast with :func:`models_root` / :func:`model_dir`, which store training experiment
    outputs under ``<store>/models``. Prefer :func:`pretrained_model_root` in new call sites.
    """
    return Path(os.environ.get("MODEL_ROOT") or workspace_root() / "model").expanduser().resolve()


def pretrained_model_root() -> Path:
    """Explicit alias for :func:`model_root` (pretrained hub at ``<workspace>/model``, NOT ``<store>/models``)."""
    return model_root()


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT") or workspace_root() / "data").expanduser().resolve()


def benchmarks_root() -> Path:
    return data_root() / "benchmarks"


def store_root() -> Path:
    return Path(os.environ.get("MIRROROPD_STORE") or workspace_root() / "mirroropd_store").expanduser().resolve()


def tmp_root() -> Path:
    return store_root() / "tmp"


def models_root() -> Path:
    """Return the training run root (``<store>/models``), distinct from :func:`pretrained_model_root`."""
    return store_root() / "models"


def analyses_root() -> Path:
    return store_root() / "analyses"


def _contained(base: Path, *names: str) -> Path:
    for name in names:
        part = Path(str(name))
        if not str(name) or part.is_absolute() or ".." in part.parts or part == Path("."):
            raise ValueError(f"Invalid storage name: {name!r}")
    target = base.joinpath(*map(str, names))
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Storage path escapes {base}: {target}")
    return target


def _step_label(step: str | int) -> str:
    value = str(step).removeprefix("u")
    if not value.isdecimal():
        raise ValueError(f"Invalid update step: {step!r}")
    return f"u{int(value)}"


def model_dir(exp_name: str, *, tmp: bool = False) -> Path:
    base = tmp_root() if tmp else models_root()
    return _contained(base, exp_name)


def ckpt_dir(exp_name: str, step: str | int, *, tmp: bool = False) -> Path:
    label = _step_label(step)
    return _contained(model_dir(exp_name, tmp=tmp), "ckpts", label)


def eval_dir(exp_name: str, step: str | int, suite: str, *, tmp: bool = False) -> Path:
    label = _step_label(step)
    return _contained(model_dir(exp_name, tmp=tmp), "evals", label, suite)


def analysis_dir(name: str, *, tmp: bool = False) -> Path:
    base = tmp_root() if tmp else analyses_root()
    return _contained(base, name)


def tmp_dir(name: str) -> Path:
    return _contained(tmp_root(), name)


def load_swanlab_key(env: Mapping[str, str] | None = None) -> str:
    """Resolve SwanLab API key from environment or workspace .secrets at runtime."""
    env = os.environ if env is None else env
    env_key = env.get("SWANLAB_API_KEY", "").strip()
    if env_key:
        return env_key
    secrets_dir = (
        Path(env["MIRROROPD_WORKSPACE"]).expanduser().resolve() if env.get("MIRROROPD_WORKSPACE") else workspace_root()
    ) / ".secrets"
    for filename in ("swanlab_api_key", "swanlab.env"):
        candidate = secrets_dir / filename
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                if key.strip() in {"SWANLAB_API_KEY", "api_key"}:
                    val = value.strip().strip('"').strip("'")
                    if val:
                        return val
            elif filename == "swanlab_api_key":
                return line
    raise RuntimeError(
        "SWANLAB_API_KEY is required for formal runs; set SWANLAB_API_KEY or place it in "
        f"{secrets_dir / 'swanlab_api_key'}"
    )
