# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Late-bound runtime wrapper, node-local virtualenv sync, environment hygiene, and cross-process locks."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from examples.mirroropd import paths

_POOL_MISSING = object()
_GPU_TOKEN_RE = re.compile(r"^(?:\d+|(?:MIG-)?GPU-[A-Za-z0-9-]+)$")
_HIDDEN_GPU_SENTINELS = frozenset({"-1", "NoDevFiles"})

RAY_AMBIENT_EXACT_VARS = frozenset({"RAY_ADDRESS", "RAY_NAMESPACE", "RAY_JOB_ID"})
RAY_ADDRESS_PREFIX = "RAY_ADDRESS_"
VENV_MANAGED_SENTINEL = ".mirroropd-venv-managed"
_VENV_LAYOUT_VERSION = "cuda-symlink-v1"
_STATIC_CUDA_TOP_DIRS = ("cuda-toolkit-*", "cuda-compat")
_STATIC_CUDA_SITE_DIRS = ("nvidia", "nvidia_cutlass_dsl")

write_text_atomic = paths.write_text_atomic
write_json_atomic = paths.write_json_atomic


def to_plain(obj: Any, *, resolve: bool = False, stringify_paths: bool = False) -> Any:
    """Convert OmegaConf configs and nested containers to plain Python objects."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            if resolve:
                try:
                    obj = OmegaConf.to_container(obj, resolve=True)
                except Exception:
                    obj = OmegaConf.to_container(obj, resolve=False)
            else:
                obj = OmegaConf.to_container(obj, resolve=False)
    except ImportError:
        pass
    if stringify_paths and isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {
            (str(k) if stringify_paths else k): to_plain(v, resolve=resolve, stringify_paths=stringify_paths)
            for k, v in obj.items()
        }
    if isinstance(obj, list | tuple):
        return [to_plain(v, resolve=resolve, stringify_paths=stringify_paths) for v in obj]
    return obj


class _UnmanagedVenvDirError(ValueError):
    """Raised when a virtualenv sync target is an existing unmanaged non-empty directory."""


@contextmanager
def exclusive_lock(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Acquire an advisory exclusive ``flock`` on ``path`` without truncating existing content."""
    lock_path = Path(path).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_path
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


class _ReentrantLockEntry:
    """Thread-reentrant wrapper around one cross-process :func:`exclusive_lock`."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._rlock = threading.RLock()
        self._depth = 0
        self._cm: Any = None

    def acquire(self) -> None:
        self._rlock.acquire()
        try:
            if self._depth == 0:
                cm = exclusive_lock(self.lock_path)
                cm.__enter__()
                self._cm = cm
            self._depth += 1
        except BaseException:
            self._rlock.release()
            raise

    def release(self) -> None:
        try:
            self._depth -= 1
            if self._depth == 0 and self._cm is not None:
                cm = self._cm
                self._cm = None
                cm.__exit__(None, None, None)
        finally:
            self._rlock.release()


_REENTRANT_LOCKS_GUARD = threading.Lock()
_REENTRANT_LOCKS: dict[Path, _ReentrantLockEntry] = {}


@contextmanager
def reentrant_exclusive_lock(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Acquire a cross-process exclusive ``flock`` on ``path`` that is reentrant within one thread."""
    lock_path = Path(path).expanduser().resolve()
    with _REENTRANT_LOCKS_GUARD:
        entry = _REENTRANT_LOCKS.get(lock_path)
        if entry is None:
            entry = _ReentrantLockEntry(lock_path)
            _REENTRANT_LOCKS[lock_path] = entry
    entry.acquire()
    try:
        yield lock_path
    finally:
        entry.release()


def default_venv_src(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared project virtualenv source directory."""
    env_map = os.environ if env is None else env
    raw = env_map.get("MIRROROPD_VENV_SRC", "").strip()
    if raw:
        return Path(raw).expanduser()
    return paths.REPO_ROOT / ".venv-vllm028"


def default_venv_dst(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the node-local virtualenv mirror destination directory."""
    env_map = os.environ if env is None else env
    raw = env_map.get("MIRROROPD_VENV_DST", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path("/tmp/mirroropd-venv-vllm028")


def _build_venv_stamp(src: Path) -> str:
    resolved_src = src.expanduser().resolve()
    parts: list[str] = [f"layout:{_VENV_LAYOUT_VERSION}", f"src:{resolved_src}"]
    for candidate in (resolved_src / "pyvenv.cfg", paths.REPO_ROOT / "uv.lock"):
        if candidate.exists():
            st = candidate.stat()
            parts.append(f"{candidate.name}:{st.st_mtime_ns}:{st.st_size}")
    site_digest = hashlib.sha256()
    has_site_meta = False
    for site_dir in sorted(resolved_src.glob("lib/python*/site-packages")):
        if not site_dir.is_dir():
            continue
        has_site_meta = True
        site_st = site_dir.stat()
        site_digest.update(f"dir:{site_dir.relative_to(resolved_src)}:{site_st.st_mtime_ns}\n".encode())
        for dist_info in sorted(site_dir.glob("*.dist-info")):
            try:
                st = dist_info.stat()
            except OSError:
                continue
            site_digest.update(f"{dist_info.name}:{st.st_mtime_ns}:{st.st_size}\n".encode())
    if has_site_meta:
        parts.append(f"site:{site_digest.hexdigest()[:16]}")
    return "|".join(parts)


def _rewrite_venv_shebangs(src_raw: Path, src_resolved: Path, dst_resolved: Path) -> None:
    """Rewrite copied ``bin/*`` script shebangs (including ``#!/bin/sh`` ``exec`` line-2 wrappers)."""
    bin_dir = dst_resolved / "bin"
    if not bin_dir.is_dir():
        return
    new_prefix = str(dst_resolved).encode("utf-8")
    old_prefixes = tuple(
        sorted(
            {str(src_raw.expanduser().absolute()).encode("utf-8"), str(src_resolved).encode("utf-8")} - {new_prefix},
            key=len,
            reverse=True,
        )
    )
    if not old_prefixes:
        return
    for entry in bin_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            with entry.open("rb") as fh:
                if fh.read(2) != b"#!":
                    continue
                line1 = b"#!" + fh.readline()
                line2 = fh.readline() if line1.startswith(b"#!/bin/sh") else b""
                header = line1 + line2
                if not any(prefix in header for prefix in old_prefixes):
                    continue
                rest = fh.read()
        except OSError:
            continue
        for prefix in old_prefixes:
            header = header.replace(prefix, new_prefix)
        mode = entry.stat().st_mode
        entry.write_bytes(header + rest)
        os.chmod(entry, mode)


def _symlink_static_cuda_dirs(src_resolved: Path, dst_resolved: Path) -> None:
    """Symlink large read-only CUDA directories into ``dst_resolved`` and prune stale dangling symlinks."""
    expected: set[Path] = set()
    candidates: list[Path] = []
    for pattern in _STATIC_CUDA_TOP_DIRS:
        candidates.extend(sorted(src_resolved.glob(pattern)))
    for site_dir in sorted(src_resolved.glob("lib/python*/site-packages")):
        for name in _STATIC_CUDA_SITE_DIRS:
            cand = site_dir / name
            if cand.exists():
                candidates.append(cand)
    for src_entry in candidates:
        if not src_entry.is_dir():
            continue
        dst_entry = dst_resolved / src_entry.relative_to(src_resolved)
        expected.add(dst_entry)
        if dst_entry.is_symlink():
            if dst_entry.resolve() == src_entry.resolve():
                continue
            dst_entry.unlink()
        elif dst_entry.exists():
            shutil.rmtree(dst_entry)
        dst_entry.parent.mkdir(parents=True, exist_ok=True)
        dst_entry.symlink_to(src_entry, target_is_directory=True)

    # Prune stale or dangling CUDA symlinks left over from an earlier source layout.
    stale_candidates = [p for pattern in _STATIC_CUDA_TOP_DIRS for p in dst_resolved.glob(pattern)]
    for site_dir in dst_resolved.glob("lib/python*/site-packages"):
        for name in _STATIC_CUDA_SITE_DIRS:
            stale_candidates.append(site_dir / name)
    for dst_entry in stale_candidates:
        if dst_entry not in expected and dst_entry.is_symlink():
            dst_entry.unlink()


def _forbidden_venv_roots() -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = [
        ("filesystem root", Path("/")),
        ("system temp root", Path("/tmp").resolve()),
        ("workspace root", paths.workspace_root().resolve()),
        ("repository root", paths.REPO_ROOT.resolve()),
        ("store root", paths.store_root().resolve()),
        ("tmp root", paths.tmp_root().resolve()),
        ("model root", paths.model_root().resolve()),
        ("data root", paths.data_root().resolve()),
    ]
    try:
        roots.append(("home directory", Path.home().resolve()))
    except RuntimeError:
        pass
    return roots


def validate_venv_sync_paths(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
) -> tuple[Path, Path]:
    """Validate ``src`` and ``dst`` before any destructive ``rsync --delete`` mirror operation.

    Refuses symlinks as destination, system/home/workspace/repo/store roots (or their parents),
    overlapping ``src``/``dst`` paths, and any existing non-empty directory lacking the
    ``.mirroropd-venv-managed`` ownership sentinel.
    """
    src_raw = Path(src).expanduser()
    dst_raw = Path(dst).expanduser()
    if dst_raw.is_symlink():
        raise ValueError(f"Refusing symlink MIRROROPD_VENV_DST: {dst_raw}")

    src_resolved = src_raw.resolve()
    dst_resolved = dst_raw.resolve()

    for label, forbidden in _forbidden_venv_roots():
        if dst_resolved == forbidden or forbidden.is_relative_to(dst_resolved):
            raise ValueError(
                f"Refusing unsafe MIRROROPD_VENV_DST={dst_resolved} (matches or contains {label} {forbidden})"
            )

    if (
        dst_resolved == src_resolved
        or dst_resolved.is_relative_to(src_resolved)
        or src_resolved.is_relative_to(dst_resolved)
    ):
        raise ValueError(f"Refusing overlapping virtualenv sync paths: src={src_resolved} dst={dst_resolved}")

    if dst_resolved.exists():
        if not dst_resolved.is_dir():
            raise ValueError(f"Refusing non-directory MIRROROPD_VENV_DST: {dst_resolved}")
        sentinel = dst_resolved / VENV_MANAGED_SENTINEL
        if not sentinel.is_file() and any(dst_resolved.iterdir()):
            raise _UnmanagedVenvDirError(
                f"Refusing unmanaged non-empty MIRROROPD_VENV_DST={dst_resolved}; "
                f"destination must not exist, be empty, or contain {VENV_MANAGED_SENTINEL}"
            )

    return src_resolved, dst_resolved


def ensure_local_venv(
    src: str | os.PathLike[str] | None = None,
    dst: str | os.PathLike[str] | None = None,
) -> Path:
    """Sync ``src`` virtualenv to node-local ``dst`` when missing or stale; fall back to ``src`` on I/O error."""
    src_path = default_venv_src() if src is None else Path(src).expanduser()
    dst_path = default_venv_dst() if dst is None else Path(dst).expanduser()
    src_resolved, dst_resolved = validate_venv_sync_paths(src_path, dst_path)

    if not (src_resolved / "bin" / "python").exists():
        return src_resolved

    stamp = _build_venv_stamp(src_resolved)
    stamp_file = dst_resolved / ".sync_stamp"
    sentinel_file = dst_resolved / VENV_MANAGED_SENTINEL
    if (
        sentinel_file.is_file()
        and (dst_resolved / "bin" / "python").exists()
        and stamp_file.is_file()
        and stamp_file.read_text(encoding="utf-8").strip() == stamp
    ):
        return dst_resolved

    lock_path = dst_resolved.parent / f"{dst_resolved.name}.sync.lock"
    try:
        with exclusive_lock(lock_path):
            if (
                sentinel_file.is_file()
                and (dst_resolved / "bin" / "python").exists()
                and stamp_file.is_file()
                and stamp_file.read_text(encoding="utf-8").strip() == stamp
            ):
                return dst_resolved
            dst_resolved.mkdir(parents=True, exist_ok=True)
            write_text_atomic(sentinel_file, "mirroropd-managed-venv\n")
            exclude_args = [f"--exclude=/{pattern}" for pattern in _STATIC_CUDA_TOP_DIRS] + [
                f"--exclude=/lib/python*/site-packages/{name}" for name in _STATIC_CUDA_SITE_DIRS
            ]
            subprocess.run(
                [
                    "rsync",
                    "-a",
                    "--delete",
                    f"--filter=P {VENV_MANAGED_SENTINEL}",
                    *exclude_args,
                    "--info=stats1",
                    f"{src_resolved}/",
                    f"{dst_resolved}/",
                ],
                check=True,
            )
            _symlink_static_cuda_dirs(src_resolved, dst_resolved)
            _rewrite_venv_shebangs(src_path, src_resolved, dst_resolved)
            write_text_atomic(stamp_file, stamp + "\n")
        return dst_resolved
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"[runtime] Warning: failed to sync {src_resolved} -> {dst_resolved} ({exc}); "
            f"falling back to {src_resolved}"
        )
        return src_resolved


def resolve_python(
    src: str | os.PathLike[str] | None = None,
    dst: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the node-local virtualenv Python if enabled and available, else the current interpreter."""
    env_map = os.environ if env is None else env
    if env_map.get("MIRROROPD_DISABLE_LOCAL_VENV", "").strip().lower() in {"1", "true", "yes"}:
        return Path(sys.executable)
    src_path = default_venv_src(env_map) if src is None else Path(src).expanduser()
    explicit_dst = dst is not None or bool(env_map.get("MIRROROPD_VENV_DST", "").strip())
    dst_path = default_venv_dst(env_map) if dst is None else Path(dst).expanduser()
    try:
        venv_dir = ensure_local_venv(src=src_path, dst=dst_path)
    except _UnmanagedVenvDirError as exc:
        if explicit_dst:
            raise
        shared_py = src_path / "bin" / "python"
        fallback = shared_py if shared_py.exists() else Path(sys.executable)
        print(
            f"[runtime] Warning: {exc}; falling back to {fallback} without modifying {dst_path}",
            file=sys.stderr,
        )
        return fallback
    candidate = venv_dir / "bin" / "python"
    return candidate if candidate.exists() else Path(sys.executable)


def clean_ray_env(
    env: MutableMapping[str, str] | Mapping[str, str], *, local_guard: bool = False
) -> MutableMapping[str, str]:
    """Strip ambient Ray cluster variables unless explicit ``local_guard=True`` is active."""
    result: MutableMapping[str, str] = env if isinstance(env, MutableMapping) else dict(env)
    if not local_guard:
        for key in list(result):
            if key in RAY_AMBIENT_EXACT_VARS or key.startswith(RAY_ADDRESS_PREFIX):
                result.pop(key, None)
    return result


def _contains_fusion_plugin(value: Any) -> bool:
    if isinstance(value, str):
        return "MirrorOPDFusion" in value or "mirroropd_fusion" in value
    if isinstance(value, Mapping):
        return any(_contains_fusion_plugin(v) for v in value.values())
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return any(_contains_fusion_plugin(item) for item in value)
    return False


def detect_vllm_plugins(target: str | os.PathLike[str] | None) -> str:
    """Infer required ``VLLM_PLUGINS`` by parsing an HF model ``config.json`` or YAML/JSON config."""
    if target is None:
        return ""
    candidate = Path(target).expanduser()
    if candidate.is_dir():
        for name in ("config.json", "hf/config.json", "huggingface/config.json"):
            if (candidate / name).is_file():
                candidate = candidate / name
                break
        else:
            return ""
    if not candidate.is_file():
        return ""
    text = candidate.read_text(encoding="utf-8", errors="ignore")
    suffix = candidate.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return ""
        return "mirroropd_fusion" if _contains_fusion_plugin(payload) else ""
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml

            payload = yaml.safe_load(text)
        except Exception:
            return ""
        return "mirroropd_fusion" if _contains_fusion_plugin(payload) else ""
    return ""


def apply_runtime_env(
    plugin_target: str | os.PathLike[str] | None = None,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Apply standard runtime environment defaults and inferred vLLM plugins."""
    target_env = os.environ if env is None else env
    target_env.setdefault("PYTHONUNBUFFERED", "1")
    target_env.setdefault("PYTHONPATH", str(paths.REPO_ROOT))
    target_env.setdefault("RAY_enable_worker_prestart", "1")
    target_env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if not target_env.get("VLLM_PLUGINS"):
        detected = detect_vllm_plugins(plugin_target)
        if detected:
            target_env["VLLM_PLUGINS"] = detected
    return dict(target_env) if target_env is os.environ else target_env


def maybe_reexec_local_venv(
    argv: Sequence[str],
    *,
    no_local_venv: bool = False,
    module: str = "examples.mirroropd.launchers.runtime",
) -> bool:
    """Re-exec into the node-local virtualenv if needed, marking active and reexec env flags."""
    if no_local_venv or os.environ.get("MIRROROPD_LOCAL_VENV_ACTIVE") == "1":
        return False
    resolved = resolve_python()
    if resolved.absolute() != Path(sys.executable).absolute():
        reexec_env = dict(
            os.environ,
            MIRROROPD_LOCAL_VENV_ACTIVE="1",
            MIRROROPD_LOCAL_VENV_REEXEC="1",
        )
        os.execve(str(resolved), [str(resolved), "-m", module, *argv], reexec_env)
        return True
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Late-bound runtime CLI for MirrorOPD train/export/eval tasks")
    parser.add_argument("--no-local-venv", action="store_true", help="Do not re-exec into the node-local virtualenv")
    sub = parser.add_subparsers(dest="action", required=True)

    p_train = sub.add_parser(
        "train",
        help="Delegate training composition, policy, binding, and launch to train.run_train",
    )
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--config-json", type=Path, default=None)
    p_train.add_argument("--config-yaml", type=Path, default=None)
    p_train.add_argument("--smoke-profile", default=None)
    p_train.add_argument("--tmp", action="store_true")
    p_train.add_argument("--parent", default=None)
    p_train.add_argument("--model-path", default=None)
    p_train.add_argument("--teacher-model-path", default=None)
    p_train.add_argument("--local-guard", action="store_true")
    p_train.add_argument("--allow-inner-readout", action="store_true")
    p_train.add_argument("--dry-run", action="store_true")
    p_train.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("overrides", nargs="*", help="Extra Hydra overrides")

    p_export = sub.add_parser("export", help="Idempotently export an FSDP checkpoint to canonical HF weights")
    p_export.add_argument("--src", type=Path, required=True)
    p_export.add_argument("--dst", type=Path, default=None)
    p_export.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_eval = sub.add_parser("eval", help="Delegate single-target evaluation to launchers.eval")
    p_eval.add_argument("--model", type=Path, required=True)
    p_eval.add_argument(
        "--suite",
        choices=[
            "math5_n32",
            "ood3",
            "all",
            "math5_thinking_32k",
            "math5_thinking_32k_curve",
            "ood3_thinking_32k",
            "all_thinking_32k",
        ],
        required=True,
    )
    p_eval.add_argument("--name", required=True)
    p_eval.add_argument("--step", required=True)
    p_eval.add_argument("--phase", choices=["all", "generate", "score"], default="all")
    p_eval.add_argument("--gpus", type=int, default=1)
    p_eval.add_argument("--workers", type=int, default=16)
    p_eval.add_argument("--seed-from", type=Path, default=None)
    p_eval.add_argument("--tmp", action="store_true")
    p_eval.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=True)

    p_pool = sub.add_parser("eval-pool", help="Delegate multi-target evaluation to launchers.eval_pool")
    p_pool.add_argument("--gpus", type=int, default=8)
    p_pool.add_argument("--target", action="append", default=[])
    p_pool.add_argument("--targets-json", type=Path, default=None)
    p_pool.add_argument("--workers", type=int, default=16)
    p_pool.add_argument("--worker-idle-timeout", type=float, default=None)
    p_pool.add_argument("--score-timeout", type=float, default=None)
    p_pool.add_argument("--tmp", action="store_true")

    p_boot = sub.add_parser("bootstrap", help="Run verl.trainer.evaluation.bootstrap inside node-local venv")
    p_boot.add_argument("--config", type=Path, required=True)
    p_boot.add_argument("--producer", choices=("initial", "teacher", "source", "finalize"), required=True)
    p_boot.add_argument("--tensor-parallel", type=int, default=1)
    p_boot.add_argument("--resume-generation", type=Path, default=None)

    return parser


def default_hq_dir() -> Path | None:
    """Resolve the active HyperQueue server directory from env, cluster_tools state, or workspace default."""
    env_dir = os.environ.get("HQ_SERVER_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    state_root = paths.workspace_root() / "cluster_tools" / "state"
    if state_root.is_dir():
        candidates = sorted(p for p in state_root.glob("*/hq") if p.is_dir())
        if candidates:
            return candidates[0]
    candidate = paths.workspace_root() / ".hq-server"
    return candidate if candidate.exists() else None


def resolve_visible_gpu_tokens(
    requested: int | None = None,
    *,
    env_value: str | None = None,
) -> list[str]:
    """Parse ``CUDA_VISIBLE_DEVICES`` (indices or GPU UUIDs) and validate count if requested."""
    if requested is not None:
        if isinstance(requested, bool) or not isinstance(requested, int) or requested < 0:
            raise ValueError(f"requested must be an integer >= 0, got {requested!r}")
        if requested == 0:
            return []

    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if env_value is None else env_value
    if raw is None:
        if requested is None:
            return []
        return [str(i) for i in range(requested)]

    stripped = raw.strip()
    if not stripped or stripped in _HIDDEN_GPU_SENTINELS:
        if requested is not None:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES hides all devices ({raw!r})")
        return []

    tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
    if any(tok in _HIDDEN_GPU_SENTINELS for tok in tokens):
        if requested is not None:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES hides devices ({raw!r})")
        return []
    for tok in tokens:
        if not _GPU_TOKEN_RE.match(tok):
            raise ValueError(f"Invalid GPU token {tok!r} in CUDA_VISIBLE_DEVICES={raw!r}")
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"Duplicate GPU tokens in CUDA_VISIBLE_DEVICES: {tokens}")
    if requested is not None:
        if len(tokens) < requested:
            raise RuntimeError(f"Requested {requested} GPUs but CUDA_VISIBLE_DEVICES has only {len(tokens)}: {tokens}")
        return tokens[:requested]
    return tokens


def _pool_worker_entry(index: int, worker_fn: Callable[[Any], Any], payload: Any, result_queue: Any) -> None:
    try:
        value = worker_fn(payload)
    except BaseException as exc:
        tb = traceback.format_exc()
        try:
            result_queue.put((index, False, f"{type(exc).__name__}: {exc}", tb))
        finally:
            result_queue.close()
            result_queue.join_thread()
        raise SystemExit(1) from exc
    result_queue.put((index, True, value, None))
    result_queue.close()
    result_queue.join_thread()


def _terminate_and_reap(procs: Sequence[Any], term_timeout: float = 5.0) -> None:
    started = [proc for proc in procs if proc.pid is not None]
    for proc in started:
        if proc.is_alive():
            proc.terminate()
    deadline = time.monotonic() + max(0.0, float(term_timeout))
    for proc in started:
        if proc.is_alive():
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            proc.join(timeout=0.0)
    for proc in started:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)


def _normalize_pool_env_overrides(
    env_overrides: Mapping[str, str | None] | Sequence[Mapping[str, str | None] | None] | None,
    count: int,
) -> list[Mapping[str, str | None] | None]:
    if env_overrides is None:
        return [None] * count
    if isinstance(env_overrides, Mapping):
        return [env_overrides] * count
    overrides_list = list(env_overrides)
    if len(overrides_list) != count:
        raise ValueError(f"env_overrides length ({len(overrides_list)}) must match payloads length ({count})")
    for idx, entry in enumerate(overrides_list):
        if entry is not None and not isinstance(entry, Mapping):
            raise TypeError(f"env_overrides[{idx}] must be a mapping or None, got {type(entry).__name__}")
    return overrides_list


def _drain_pool_results(
    result_queue: Any,
    results: dict[int, Any],
    *,
    timeout: float | None = None,
) -> tuple[int, str, str] | None:
    first_call = True
    while True:
        try:
            if first_call and timeout is not None and timeout > 0.0:
                idx, ok, value, tb = result_queue.get(timeout=timeout)
            else:
                idx, ok, value, tb = result_queue.get_nowait()
        except queue.Empty:
            return None
        first_call = False
        if not ok:
            return idx, str(value), str(tb or "")
        results[idx] = value


def run_pool_fail_fast(
    worker_fn: Callable[[Any], Any],
    payloads: Sequence[Any],
    *,
    env_overrides: Mapping[str, str | None] | Sequence[Mapping[str, str | None] | None] | None = None,
    start_method: str = "spawn",
    poll_interval: float = 0.05,
    task_queue: Any = None,
    term_timeout: float = 5.0,
) -> list[Any]:
    """Run one worker process per payload with fail-fast termination and guaranteed env restoration."""
    payload_list = list(payloads)
    if not payload_list:
        return []
    if not math.isfinite(poll_interval) or poll_interval <= 0.0:
        raise ValueError(f"poll_interval must be finite and > 0, got {poll_interval!r}")
    if not math.isfinite(term_timeout) or term_timeout < 0.0:
        raise ValueError(f"term_timeout must be finite and >= 0, got {term_timeout!r}")

    per_worker_env = _normalize_pool_env_overrides(env_overrides, len(payload_list))
    ctx = multiprocessing.get_context(start_method)
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(target=_pool_worker_entry, args=(idx, worker_fn, payload, result_queue), name=f"worker-{idx}")
        for idx, payload in enumerate(payload_list)
    ]

    started_procs: list[Any] = []
    results: dict[int, Any] = {}
    succeeded = False
    queues = [result_queue] + ([task_queue] if task_queue is not None else [])

    try:
        for proc, overrides in zip(procs, per_worker_env, strict=True):
            saved: dict[str, Any] = {}
            try:
                if overrides:
                    for key, value in overrides.items():
                        saved[key] = os.environ.get(key, _POOL_MISSING)
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = str(value)
                proc.start()
                started_procs.append(proc)
            finally:
                for key, old_value in saved.items():
                    if old_value is _POOL_MISSING:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_value

        while any(proc.is_alive() for proc in started_procs):
            failure = _drain_pool_results(result_queue, results)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            for idx, proc in enumerate(started_procs):
                if not proc.is_alive() and proc.exitcode not in (0, None):
                    failure = _drain_pool_results(result_queue, results, timeout=0.05)
                    if failure is not None:
                        f_idx, err, tb = failure
                        raise RuntimeError(f"Worker {f_idx} failed (exitcode={proc.exitcode}): {err}\n{tb}".rstrip())
                    raise RuntimeError(f"Worker {idx} ({proc.name}) failed early with exitcode={proc.exitcode}")
            time.sleep(poll_interval)

        deadline = time.monotonic() + 1.0
        while len(results) < len(payload_list):
            failure = _drain_pool_results(result_queue, results, timeout=0.05)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            if time.monotonic() >= deadline or any(proc.exitcode not in (0, None) for proc in started_procs):
                break

        for proc in started_procs:
            proc.join()

        bad = [(idx, proc.name, proc.exitcode) for idx, proc in enumerate(started_procs) if proc.exitcode != 0]
        if bad:
            failure = _drain_pool_results(result_queue, results)
            if failure is not None:
                idx, err, tb = failure
                raise RuntimeError(f"Worker {idx} failed: {err}\n{tb}".rstrip())
            raise RuntimeError(f"Worker failure: {bad}")

        if len(results) != len(payload_list):
            missing = [idx for idx in range(len(payload_list)) if idx not in results]
            raise RuntimeError(f"Workers exited without returning results for indices: {missing}")

        succeeded = True
        return [results[idx] for idx in range(len(payload_list))]
    finally:
        if not succeeded:
            for q in queues:
                q.cancel_join_thread()
                q.close()
            _terminate_and_reap(started_procs, term_timeout=term_timeout)
        else:
            for q in queues:
                q.close()
                q.join_thread()


def run_bootstrap(
    *,
    config: Path,
    producer: str,
    tensor_parallel: int = 1,
    resume_generation: Path | None = None,
) -> int:
    """Invoke ``verl.trainer.evaluation.bootstrap`` with node-local ``py_executable`` rewritten cleanly."""
    import yaml

    clean_ray_env(os.environ)
    apply_runtime_env(plugin_target=config)
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    cfg_data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    rt_env = ((cfg_data.get("ray_kwargs") or {}).get("ray_init") or {}).get("runtime_env")
    if isinstance(rt_env, dict):
        rt_env["py_executable"] = str(Path(sys.executable).expanduser().absolute())
        env_vars = rt_env.setdefault("env_vars", {})
        if isinstance(env_vars, dict):
            env_vars.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    with tempfile.TemporaryDirectory(prefix="mirroropd-boot-") as tmp_dir:
        local_cfg = Path(tmp_dir) / "config.yaml"
        local_cfg.write_text(yaml.safe_dump(cfg_data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        boot_argv = [
            "verl.trainer.evaluation.bootstrap",
            "--config",
            str(local_cfg),
            "--producer",
            producer,
            "--tensor-parallel",
            str(int(tensor_parallel)),
        ]
        if resume_generation is not None:
            boot_argv.extend(["--resume-generation", str(Path(resume_generation).expanduser().resolve())])
        from verl.trainer.evaluation import bootstrap as verl_bootstrap

        prev_argv = sys.argv
        sys.argv = boot_argv
        try:
            verl_bootstrap.main()
        finally:
            sys.argv = prev_argv
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    if args.action == "train" and args.config_json is not None and args.config_yaml is not None:
        parser.error("--config-json and --config-yaml are mutually exclusive")

    maybe_reexec_local_venv(raw_argv, no_local_venv=args.no_local_venv)

    if args.action == "export":
        apply_runtime_env()
        from examples.mirroropd.launchers import checkpoints

        dst = args.dst if args.dst is not None else checkpoints.canonical_hf_dir(args.src)
        if args.skip_if_done and checkpoints.is_hf_export_complete(args.src, dst):
            print(f"[runtime] skip export (already complete): {dst}")
            return 0
        checkpoints.export_hf(args.src, dst)
        return 0

    if args.action == "eval":
        apply_runtime_env(args.model)
        from examples.mirroropd.launchers import eval as evaluation

        if args.skip_if_done and evaluation.should_skip_eval(
            args.model,
            suite=args.suite,
            name=args.name,
            step=args.step,
            tmp=args.tmp,
        ):
            out_dir = paths.eval_dir(args.name, args.step, args.suite, tmp=args.tmp)
            print(f"[runtime] skip eval (authoritatively verified): {out_dir}")
            return 0
        evaluation.run_eval(
            model=args.model,
            suite=args.suite,
            name=args.name,
            step=args.step,
            phase=args.phase,
            seed_from=args.seed_from,
            tmp=args.tmp,
            workers=args.workers,
            gpus=args.gpus,
        )
        return 0

    if args.action == "eval-pool":
        apply_runtime_env()
        from examples.mirroropd.launchers import eval_pool

        pool_args = ["--gpus", str(args.gpus), "--workers", str(args.workers)]
        for target in args.target:
            pool_args.extend(["--target", target])
        if args.targets_json is not None:
            pool_args.extend(["--targets-json", str(args.targets_json)])
        if args.worker_idle_timeout is not None:
            pool_args.extend(["--worker-idle-timeout", str(args.worker_idle_timeout)])
        if args.score_timeout is not None:
            pool_args.extend(["--score-timeout", str(args.score_timeout)])
        if args.tmp:
            pool_args.append("--tmp")
        eval_pool.main(pool_args)
        return 0

    if args.action == "bootstrap":
        return run_bootstrap(
            config=args.config,
            producer=args.producer,
            tensor_parallel=args.tensor_parallel,
            resume_generation=args.resume_generation,
        )

    if args.action == "train":
        config_source = args.config_yaml or args.config_json
        apply_runtime_env()
        from examples.mirroropd.launchers import train

        # Delegate ALL composition, validation, overrides, completion binding, and skip/recovery
        # strictly once to train.run_train() — zero premature skip checks in runtime.py.
        fallback_tmp_cfg: dict[str, Any] | None = None
        if config_source is None and args.smoke_profile is None:
            if not args.tmp:
                parser.error("formal training requires --config-yaml or --config-json")
            exp_dir = paths.model_dir(args.name, tmp=True).resolve()
            fallback_tmp_cfg = {
                "trainer": {
                    "logger": ["console"],
                    "default_local_dir": str(exp_dir / "ckpts"),
                    "rollout_data_dir": str(exp_dir / "rollouts"),
                }
            }

        train.run_train(
            args.name,
            fallback_tmp_cfg,
            config_json=args.config_json,
            config_yaml=args.config_yaml,
            smoke_profile=args.smoke_profile,
            tmp=args.tmp,
            parent=args.parent,
            model_path=args.model_path,
            teacher_model_path=args.teacher_model_path,
            local_guard=args.local_guard,
            allow_inner_readout=args.allow_inner_readout,
            overrides=args.overrides,
            skip_if_done=args.skip_if_done,
            dry_run=args.dry_run,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
