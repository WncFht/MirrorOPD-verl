# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical repository, external store, model, benchmark, and secret paths."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROROPD_ROOT = Path(__file__).resolve().parent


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
    return Path(os.environ.get("MODEL_ROOT") or workspace_root() / "model").expanduser().resolve()


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT") or workspace_root() / "data").expanduser().resolve()


def benchmarks_root() -> Path:
    return data_root() / "benchmarks"


def store_root() -> Path:
    return Path(os.environ.get("MIRROROPD_STORE") or workspace_root() / "mirroropd_store").expanduser().resolve()


def tmp_root() -> Path:
    return store_root() / "tmp"


def models_root() -> Path:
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
