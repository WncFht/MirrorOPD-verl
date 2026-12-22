# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Load the external figure style explicitly, only when rendering is requested."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def load_style(path=None):
    value = path or os.environ.get("FIGURE_VIZ_MPL")
    if not value:
        raise ValueError("Set FIGURE_VIZ_MPL to the figure-viz assets/mpl directory")
    directory = Path(value).resolve()
    package_init = directory / "fvstyle" / "__init__.py"
    module_file = directory / "fvstyle.py"
    if package_init.is_file():
        target = package_init.resolve()
        search_locations: list[str] | None = [str((directory / "fvstyle").resolve())]
    elif module_file.is_file():
        target = module_file.resolve()
        search_locations = None
    else:
        raise ValueError(f"No fvstyle module under {directory}")

    existing = sys.modules.get("fvstyle")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == target:
            return existing

    spec = importlib.util.spec_from_file_location(
        "fvstyle",
        target,
        submodule_search_locations=search_locations,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build module spec for fvstyle at {target}")

    module = importlib.util.module_from_spec(spec)
    previous = {
        name: sys.modules.pop(name) for name in list(sys.modules) if name == "fvstyle" or name.startswith("fvstyle.")
    }
    sys.modules["fvstyle"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for name in list(sys.modules):
            if name == "fvstyle" or name.startswith("fvstyle."):
                sys.modules.pop(name, None)
        sys.modules.update(previous)
        raise
    return module


def save_figure(fig, path, caption, caption_size=8):
    import matplotlib.pyplot as plt

    fv = load_style()
    fig.text(0.5, 0.025, caption, ha="center", fontsize=caption_size, color=fv.NEUTRALS["baseline"])
    fig.canvas.draw()
    problems = fv.audit(fig, print_slot=fig.get_figwidth())
    for p in fv.format_audit_lines(problems):
        print(path.name + ": " + p)
    path.with_suffix(".audit.txt").write_text(
        "\n".join(fv.format_audit_lines(problems)) + "\n" if problems else "PASS: fv.audit(fig) returned no issues.\n"
    )
    if any(fv.problem_severity(p) == "error" for p in problems):
        raise RuntimeError("Figure audit failed")
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + extension), dpi=180, facecolor=fv.NEUTRALS["paper"])
    plt.close(fig)
