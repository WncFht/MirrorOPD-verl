# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render offline FKL figures with python -m examples.mirroropd.research.studies.offline_fkl.plotting.<module>."""

import os

from examples.mirroropd.paths import MIRROROPD_ROOT, workspace_root
from examples.mirroropd.research.core.plotting import load_style

DOCS = MIRROROPD_ROOT / "docs"
STUDY = DOCS / "experiments/offline-fkl-warmup"
OUT_DIR = STUDY / "figures"


def figure_style():
    """Allow FIGURE_VIZ_MPL to override the workspace's shared plotting style."""
    return load_style(os.environ.get("FIGURE_VIZ_MPL") or workspace_root() / ".agents/skills/figure-viz/assets/mpl")
