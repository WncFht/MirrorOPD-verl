# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CLI dispatcher for the canonical 6-figure ``offline_fkl`` plotting suite."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from pathlib import Path

from examples.mirroropd.research.studies.offline_fkl.plotting import FIGURES, OUT_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offline_fkl.plotting",
        description="Render the canonical 6-figure offline_fkl paper suite with fv.audit verification.",
    )
    parser.add_argument(
        "figures",
        nargs="*",
        help=f"Figure keys to render (default: all). Choices: {', '.join(FIGURES)}",
    )
    parser.add_argument("--list", action="store_true", help="List available canonical figures and exit")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"Output directory (default: {OUT_DIR})")
    parser.add_argument("--dpi", type=int, default=220, help="PNG output DPI (default: 220)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        for key, (mod_name, stem, desc) in FIGURES.items():
            print(f"{key}  {stem}.{{png,pdf}}  [{mod_name}]  {desc}")
        return 0

    selected = list(args.figures) if args.figures else list(FIGURES.keys())
    unknown = [k for k in selected if k not in FIGURES]
    if unknown:
        raise SystemExit(f"Unknown figure key(s) {unknown}; valid keys: {list(FIGURES)}")

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg = "examples.mirroropd.research.studies.offline_fkl.plotting"
    for key in selected:
        mod_name = FIGURES[key][0]
        mod = importlib.import_module(f"{pkg}.{mod_name}")
        written = mod.render(out_dir=out_dir, dpi=args.dpi)
        print(f"[{key}] rendered -> {', '.join(str(p) for p in written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
