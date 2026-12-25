# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified paper-style plotting helpers and figure-viz style loader.

Pure-stdlib at module import time (passes ``python3 -S``); ``matplotlib`` is imported lazily
only when rendering or saving figures.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.mirroropd import paths


@dataclass(frozen=True)
class PaperTheme:
    """Resolved semantic palette tokens from ``fvstyle``."""

    fv: Any
    teal: str
    orange: str
    coral: str
    violet: str
    green: str
    blue: str
    gray: str
    ink: str
    mist: str
    paper: str


def default_style_dir() -> Path:
    """Resolve the workspace's ``figure-viz`` matplotlib style directory."""
    env = os.environ.get("FIGURE_VIZ_MPL", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (paths.workspace_root() / ".agents" / "skills" / "figure-viz" / "assets" / "mpl").resolve()


def load_style(path: str | os.PathLike[str] | None = None) -> Any:
    """Load external ``fvstyle`` via ``importlib.util`` without mutating ``sys.path``."""
    raw = str(path).strip() if path is not None else os.environ.get("FIGURE_VIZ_MPL", "").strip()
    if raw:
        directory = Path(raw).expanduser().resolve()
    else:
        candidate = default_style_dir()
        if not candidate.is_dir():
            raise ValueError("Set FIGURE_VIZ_MPL to the figure-viz assets/mpl directory")
        directory = candidate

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


def apply_paper_style(
    theme: str = "paper",
    *,
    style_dir: str | os.PathLike[str] | None = None,
    font: str | None = None,
    fontsize: float | None = None,
    rc_overrides: Mapping[str, Any] | None = None,
) -> PaperTheme:
    """Apply ``fvstyle`` theme and return semantic palette tokens."""
    import matplotlib.pyplot as plt

    fv = load_style(style_dir)
    rc_kwargs: dict[str, Any] = {}
    if font is not None:
        rc_kwargs["font"] = font
    if fontsize is not None:
        rc_kwargs["fontsize"] = fontsize
    fv.apply_rc(theme, **rc_kwargs)
    if rc_overrides:
        plt.rcParams.update(dict(rc_overrides))
    series = fv.series_colors(theme, 4)
    return PaperTheme(
        fv=fv,
        teal=series[0],
        orange=series[1],
        coral=series[2],
        violet=series[3],
        green=fv.HUES["vgreen"],
        blue=fv.HUES["vblue"],
        gray=fv.NEUTRALS["baseline"],
        ink=fv.NEUTRALS["vink"],
        mist=fv.NEUTRALS["vmist"],
        paper=fv.NEUTRALS["paper"],
    )


def style_ax(ax: Any, theme_or_mist: PaperTheme | str, *, grid_which: str = "major") -> None:
    """Apply standard paper frame (no top/right spines, dotted mist grid)."""
    mist = theme_or_mist.mist if isinstance(theme_or_mist, PaperTheme) else str(theme_or_mist)
    ax.grid(True, which=grid_which, ls=":", lw=0.6, color=mist)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def format_axes(
    ax: Any,
    *,
    log_x: bool = True,
    log_y: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    xticks: Sequence[float] | None = None,
    xlabels: Sequence[str] | None = None,
    yticks: Sequence[float] | None = None,
    yfmt: str | None = None,
) -> None:
    """Configure log/linear scales, limits, and clean tick labels without minor clutter."""
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if xlabels is not None:
        ax.set_xticklabels(list(xlabels))
    if log_x:
        ax.xaxis.set_minor_formatter(NullFormatter())
    if yticks is not None:
        ax.set_yticks(list(yticks))
    if yfmt is not None:
        ax.yaxis.set_major_formatter(FormatStrFormatter(yfmt))
    if log_y:
        ax.yaxis.set_minor_formatter(NullFormatter())


def save_figure(
    fig: Any,
    path: str | os.PathLike[str],
    caption: str = "",
    caption_size: float = 8.0,
    *,
    caption_y: float = 0.012,
    dpi: int = 220,
    formats: Sequence[str] = ("png", "pdf"),
    audit: bool = True,
    audit_ignore: Sequence[str] = ("facet-ylim-mismatch",),
    write_audit_txt: bool = False,
    style_dir: str | os.PathLike[str] | None = None,
    save_kwargs: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Attach optional caption, run ``fv.audit(fig)``, export vector/raster formats, and close ``fig``."""
    import matplotlib.pyplot as plt

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fv = load_style(style_dir)
    if caption:
        fig.text(
            0.5,
            caption_y,
            caption,
            ha="center",
            va="bottom",
            fontsize=caption_size,
            color=fv.NEUTRALS["baseline"],
        )
    fig.canvas.draw()

    if audit:
        ignore_list = list(audit_ignore) if audit_ignore else None
        problems = (
            fv.audit(fig, ignore=ignore_list, print_slot=fig.get_figwidth())
            if ignore_list
            else fv.audit(fig, print_slot=fig.get_figwidth())
        )
        lines = fv.format_audit_lines(problems) if hasattr(fv, "format_audit_lines") else [str(p) for p in problems]
        for line in lines:
            print(f"{out_path.name}: {line}")
        if write_audit_txt:
            out_path.with_suffix(".audit.txt").write_text(
                "\n".join(lines) + "\n" if lines else "PASS: fv.audit(fig) returned no issues.\n",
                encoding="utf-8",
            )
        has_error = any(
            (fv.problem_severity(p) == "error")
            if hasattr(fv, "problem_severity")
            else (str(p).startswith("ERR") or getattr(p, "severity", "") == "error")
            for p in problems
        )
        if has_error:
            plt.close(fig)
            raise RuntimeError(f"Figure audit failed for {out_path.name}: {lines}")

    extra = dict(save_kwargs) if save_kwargs else {}
    extra.setdefault("facecolor", fv.NEUTRALS["paper"])
    written: list[Path] = []
    for ext in formats:
        dest = out_path.with_suffix(f".{ext.lstrip('.')}")
        kw = dict(extra)
        if ext.lstrip(".").lower() == "png":
            kw.setdefault("dpi", dpi)
        fig.savefig(dest, **kw)
        written.append(dest)
    plt.close(fig)
    return written


__all__ = [
    "PaperTheme",
    "apply_paper_style",
    "default_style_dir",
    "format_axes",
    "load_style",
    "save_figure",
    "style_ax",
]
