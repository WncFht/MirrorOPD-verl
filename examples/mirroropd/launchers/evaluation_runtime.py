# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Deployment defaults for the repository's standalone evaluation launcher."""

import os
from pathlib import Path

from examples.mirroropd.paths import REPO_ROOT as ROOT

PYTHON = Path(os.environ.get("MIRROR_EVAL_PYTHON", str(ROOT / ".venv-vllm028/bin/python")))
COMPAT = str(PYTHON.parent.parent / "cuda-compat/usr/local/cuda-13.0/compat")


def runtime_env(root):
    return dict(
        LD_LIBRARY_PATH=COMPAT + ":/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
        PYTHONPATH=str(ROOT),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        VLLM_CACHE_ROOT=str(root / "cache/vllm"),
        TRITON_CACHE_DIR=str(root / "cache/triton"),
        TORCHINDUCTOR_CACHE_DIR=str(root / "cache/inductor"),
    )
