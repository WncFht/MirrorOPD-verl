# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical 6-figure plotting suite for the ``offline_fkl`` scaling & warmup study.

Run all figures via::

    python -m examples.mirroropd.research offline_fkl.plotting

Or select specific figures::

    python -m examples.mirroropd.research offline_fkl.plotting fig1 fig6 --out-dir /tmp/figs
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from examples.mirroropd.paths import MIRROROPD_ROOT
from examples.mirroropd.research.core.plotting import load_style

DOCS = MIRROROPD_ROOT / "docs"
STUDY = DOCS / "experiments" / "offline-fkl-warmup"
OUT_DIR = STUDY / "figures"

FIGURES: dict[str, tuple[str, str, str]] = {
    "fig1": (
        "fig1_static_vs_online_powerlaw",
        "fig1_static_vs_online_powerlaw",
        "Static vs. non-stationary power laws, reuse sweep S, and unified-RKL clock gamma*",
    ),
    "fig2": (
        "fig2_stitched_warmup_and_handoff",
        "fig2_stitched_warmup_and_handoff",
        "Stitched Warmup -> OPD trajectories on cumulative LR time tau & bank-switch handoff decomposition",
    ),
    "fig3": (
        "fig3_rollout_switch_rails",
        "fig3_rollout_switch_rails",
        "Rollout-specific power-law rails & rapid reversible rail-hopping (Inst RKL/FKL + T30B M0/M2)",
    ),
    "fig4": (
        "fig4_rollout_mixtures_3regimes",
        "fig4_rollout_mixtures_3regimes",
        "Six rollout sources & 50/50 mixtures across 3 teacher-student overlap regimes (18 runs)",
    ),
    "fig5": (
        "fig5_ema_and_sequence_length_drift",
        "fig5_ema_and_sequence_length_drift",
        "EMA rollout interpolation & per-token illusion vs. sequence-level length drift",
    ),
    "fig6": (
        "fig6_stationary_2x2_and_ood3",
        "fig6_stationary_2x2_and_ood3",
        "Stationary S=1 2x2 matrix ({T,S0} x {FKL,RKL}): Math5 Strict, gradient variance floor, and OOD3",
    ),
}


def figure_style():
    """Load the workspace's ``fvstyle`` plotting theme."""
    return load_style()


def run_figure_cli(
    render_fn: Callable[..., list[Path]],
    description: str,
    argv: Sequence[str] | None = None,
) -> int:
    """Standard ``--out-dir`` / ``--dpi`` CLI wrapper for standalone canonical figure modules."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"Output directory (default: {OUT_DIR})")
    parser.add_argument("--dpi", type=int, default=220, help="PNG output DPI (default: 220)")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = render_fn(out_dir=out_dir, dpi=args.dpi)
    print(f"rendered -> {', '.join(str(p) for p in written)}")
    return 0


__all__ = ["DOCS", "FIGURES", "OUT_DIR", "STUDY", "figure_style", "run_figure_cli"]
