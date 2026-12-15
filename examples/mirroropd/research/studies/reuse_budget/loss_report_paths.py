# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical prose ownership for loss/gradient reports and stable evidence links."""

import os
import re
from pathlib import Path

from examples.mirroropd.paths import REPO_ROOT

ROOT = REPO_ROOT
DOCS = ROOT / "examples/mirroropd/docs/experiments"
OWNER = DOCS / "learning-signal/loss-gradient"
LEGACY = DOCS / "reuse-budget/prefix-budget"


def rebase_links(text, source, target):
    """Keep relative Markdown destinations pointing to the same evidence after a move."""
    source, target = Path(source), Path(target)

    def replace(match):
        destination = match.group(1)
        if destination.startswith(("#", "/")) or "://" in destination or destination.startswith("mailto:"):
            return match.group(0)
        path, sep, fragment = destination.partition("#")
        rebased = os.path.relpath((source.parent / path).resolve(), target.parent)
        return "](" + rebased + (sep + fragment if sep else "") + ")"

    return re.sub(r"\]\(([^\s)]+)\)", replace, text)


def report_input(name):
    """Editable evidence input; RQ prose is compiled separately from legacy publishers."""
    source = Path(__file__).with_name("report_templates") / "rq-evidence" / (name + ".in")
    return source if source.exists() else OWNER / name


def refresh_rq_reports():
    """Recompile report owners after editing the retained evidence templates."""
    from .qwen_rq_report import render

    render()


def replace_report_section(path, marker, content):
    """Replace a bounded generated section while preserving surrounding editorial prose."""
    path = Path(path)
    if path.parent == OWNER:
        path = report_input(path.name)
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    text = path.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or ambiguous report section: {path} / {marker}")
    before, rest = text.split(start)
    _, after = rest.split(end)
    path.write_text(before + start + "\n\n" + content.strip() + "\n\n" + end + after)
    if path.parent.name == "rq-evidence":
        refresh_rq_reports()


def annotate_figures(path):
    """Restore setting and denominator captions after updating generated figure blocks."""
    import json

    path = Path(path)
    if path.parent == OWNER:
        path = report_input(path.name)
    captions = json.loads((Path(__file__).with_name("report_templates") / "figure-captions.json").read_text())
    text = path.read_text()
    pattern = r"(!\[[^\]]*\]\(([^)]+)\))(?:\n\n\*\*读图与\s*setting。\*\* [^\n]*)?"

    def annotate(match):
        caption = captions.get(Path(match.group(2)).stem)
        if caption is None:
            return match.group(0)
        return match.group(1) + "\n\n**读图与 setting。** " + caption

    path.write_text(re.sub(pattern, annotate, text))
    if path.parent.name == "rq-evidence":
        refresh_rq_reports()
