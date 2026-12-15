# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Mirror the project virtualenv to node-local storage (/tmp) to eliminate network-FS import storms."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from examples.mirroropd import paths

REPO_ROOT = paths.REPO_ROOT
DEFAULT_SRC = REPO_ROOT / ".venv-vllm028"
DEFAULT_DST = Path("/tmp/venv-vllm028")


def _build_stamp(src: Path) -> str:
    parts: list[str] = []
    for candidate in (src / "pyvenv.cfg", REPO_ROOT / "uv.lock"):
        if candidate.exists():
            st = candidate.stat()
            parts.append(f"{candidate.name}:{st.st_mtime_ns}:{st.st_size}")
    return "|".join(parts)


def ensure_local_venv(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> Path:
    """Sync ``src`` virtualenv to ``dst`` when missing or stale; fall back to ``src`` on error."""
    if not (src / "bin/python").exists():
        return src
    stamp = _build_stamp(src)
    stamp_file = dst / ".sync_stamp"
    if (dst / "bin/python").exists() and stamp_file.exists() and stamp_file.read_text().strip() == stamp:
        return dst

    lock_path = dst.parent / f"{dst.name}.sync.lock"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            if (dst / "bin/python").exists() and stamp_file.exists() and stamp_file.read_text().strip() == stamp:
                return dst
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["rsync", "-a", "--delete", "--info=stats1", f"{src}/", f"{dst}/"],
                check=True,
            )
            stamp_file.write_text(stamp + "\n")
        return dst
    except Exception as exc:
        print(f"[local_venv] Warning: failed to sync {src} -> {dst} ({exc}); falling back to {src}")
        return src


def resolve_python(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> Path:
    """Return the local-venv Python executable if available, else the current Python."""
    if os.environ.get("MIRROROPD_DISABLE_LOCAL_VENV", "") in {"1", "true", "TRUE"}:
        return Path(sys.executable)
    venv_dir = ensure_local_venv(src=src, dst=dst)
    candidate = venv_dir / "bin" / "python"
    return candidate if candidate.exists() else Path(sys.executable)


def main() -> None:
    resolved = ensure_local_venv()
    print(f"[local_venv] Active venv: {resolved}")


if __name__ == "__main__":
    main()
