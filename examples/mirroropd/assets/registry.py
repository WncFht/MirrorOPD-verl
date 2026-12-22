# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical model registry, storage paths, and local loading layout resolution."""

from __future__ import annotations

import argparse
import copy
import json
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd import paths

REGISTRY = Path(__file__).with_name("model_registry.json")

__all__ = [
    "REGISTRY",
    "asset_name",
    "available_model",
    "hub_directory",
    "main",
    "model_entry",
    "registered_model",
    "registry",
    "rollout_model_path",
]


def _resolve_root(root: str | Path | None) -> Path:
    return Path(root).expanduser() if root is not None else paths.pretrained_model_root()


def _load_registry(registry_path: str | Path | None = None) -> dict[str, Any]:
    return registry() if registry_path is None else registry(path=registry_path)


def _entry_names(entry: dict[str, Any]) -> tuple[str, ...]:
    names = [entry["id"]] if entry.get("id") else []
    names.extend(name for name in entry.get("aliases", ()) if name)
    return tuple(names)


def _relative_asset_path(entry: dict[str, Any]) -> Path:
    raw = entry.get("path")
    if raw is None:
        return hub_directory(entry["repo"], entry["revision"], entry.get("subfolder"), root=Path("."))
    path = Path(raw)
    if path.is_absolute():
        workspace_model = paths.workspace_root() / "model"
        if path.is_relative_to(workspace_model):
            return path.relative_to(workspace_model)
        return path.relative_to(paths.model_root())
    if path.parts[:1] == ("model",):
        return Path(*path.parts[1:])
    return path


def hub_directory(
    repo: str,
    revision: str,
    subfolder: str | None = None,
    *,
    root: str | Path | None = None,
) -> Path:
    """Build the canonical Hub directory for an explicit repo and pinned revision."""
    parts = repo.split("/")
    if len(parts) != 2 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in {".", ".."} for part in parts):
        raise ValueError("Model repository must be an explicit organization/name")
    if not re.fullmatch(r"[a-f0-9]{40}|content-[a-f0-9]{64}", revision):
        raise ValueError("Model revision must be an immutable commit or declared content identity")
    path = _resolve_root(root) / "hub" / "--".join(parts) / revision
    if subfolder is not None:
        relative = Path(subfolder)
        if not subfolder or relative.is_absolute() or not relative.parts or ".." in relative.parts or "\\" in subfolder:
            raise ValueError("Model subfolder must be a safe relative path")
        path /= relative
    return path


_REGISTRY_CACHE: dict[Path, tuple[tuple[int, int, int, int], dict[str, Any]]] = {}


def _cached_registry(path: str | Path | None = None) -> dict[str, Any]:
    resolved = Path(path or REGISTRY).expanduser().resolve()
    st = resolved.stat()
    stat_key = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    cached = _REGISTRY_CACHE.get(resolved)
    if cached is not None and cached[0] == stat_key:
        return cached[1]
    data = json.loads(resolved.read_text(encoding="utf-8"))
    _REGISTRY_CACHE[resolved] = (stat_key, data)
    return data


def registry(*, path: str | Path | None = None) -> dict[str, Any]:
    """Load the model registry JSON document (stat-cached; returns an isolated copy)."""
    return copy.deepcopy(_cached_registry(path))


def model_entry(alias: str, *, registry_path: str | Path | None = None) -> dict[str, Any]:
    """Return the unique registered asset for an explicit alias or canonical ID."""
    matches = [entry for entry in _load_registry(registry_path)["models"] if alias and alias in _entry_names(entry)]
    if len(matches) != 1:
        raise ValueError(f"Model alias must identify exactly one asset: {alias!r} ({len(matches)} matches)")
    return matches[0]


def registered_model(
    alias: str,
    *,
    root: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> Path:
    """Return the canonical storage path, independently of installed model layouts."""
    relative = _relative_asset_path(model_entry(alias, registry_path=registry_path))
    return _resolve_root(root) / relative


def available_model(
    alias: str,
    *,
    root: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> Path:
    """Prefer canonical storage; allow an unpinned alias to select its unique flat directory.

    Missing assets retain their canonical path for offline command planning. Explicit
    IDs, pinned revisions, and subfolder variants never fall back. Existing canonical
    entries, including broken symlinks or incomplete directories, remain selected so
    errors stay visible. A flat directory's revision is not inferred from its alias.
    """
    entry = model_entry(alias, registry_path=registry_path)
    canonical = registered_model(alias, root=root, registry_path=registry_path)
    revision = entry.get("revision")
    revision_pinned = bool(revision) and (revision in Path(alias).parts or alias.endswith(f"@{revision}"))
    if (
        canonical.exists()
        or canonical.is_symlink()
        or alias == entry.get("id")
        or revision_pinned
        or entry.get("subfolder")
        or not entry.get("repo")
    ):
        return canonical
    name = entry["repo"].split("/")[-1]
    if name not in entry.get("aliases", ()):
        return canonical
    flat = _resolve_root(root) / name
    if not flat.is_dir():
        return canonical
    # A shared repository basename must not guess between revisions or variants.
    if model_entry(name, registry_path=registry_path) != entry:
        raise ValueError(f"Ambiguous unversioned model directory: {flat}; select an explicit path or model ID")
    warnings.warn(
        f"Using unversioned model directory {flat} for alias {alias!r}; "
        f"registered revision {revision} has not been verified. "
        f"Use model ID {entry.get('id')!r} to require canonical storage at {canonical}.",
        stacklevel=2,
    )
    return flat


def asset_name(path: str | Path, *, registry_path: str | Path | None = None) -> str:
    """Read a model's human name from its registered identity rather than a revision directory."""
    original = Path(path).expanduser()
    workspace_model = paths.workspace_root() / "model"
    current_model_root = paths.model_root()
    if original.is_absolute():
        candidates = {original, original.resolve()}
    else:
        candidates = {
            paths.workspace_root() / original,
            (paths.workspace_root() / original).resolve(),
            current_model_root / original,
            (current_model_root / original).resolve(),
        }
    roots = {current_model_root, workspace_model}
    for entry in _load_registry(registry_path)["models"]:
        relative = _relative_asset_path(entry)
        variants = set()
        for root in roots:
            candidate = root / relative
            variants.add(candidate)
            variants.add(candidate.resolve())
        if candidates & variants:
            repo = entry.get("repo")
            if repo:
                name = repo.split("/")[-1]
                return f"{name} / {entry['subfolder']}" if entry.get("subfolder") else name
    return original.name


def rollout_model_path(value: str | Path) -> str:
    """Application resolver injected by launchers after Hydra config parsing."""
    from verl.experimental.rollout_policy.models import local_model_path

    raw = str(value)
    path = Path(value).expanduser()
    if not path.is_dir():
        if path.is_absolute() or raw.startswith((".", "~")):
            raise FileNotFoundError(f"Local model directory does not exist: {path}")
        path = available_model(raw)
    return local_model_path(str(path))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", required=True, help="registered model alias or canonical ID")
    parser.add_argument("--model-root", type=Path, help="override model asset root directory")
    parser.add_argument("--canonical", action="store_true", help="print canonical storage without layout fallback")
    args = parser.parse_args(argv)
    resolver = registered_model if args.canonical else available_model
    print(resolver(args.alias, root=args.model_root))


if __name__ == "__main__":
    main()
