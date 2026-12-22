# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check maintained MirrorOPD docs without importing training dependencies.

Python source links labelled with a qualified symbol, e.g. [LossContext.aggregate],
are checked against AST definitions. Filename labels link to the whole file.
Markdown coverage is intentionally limited to inline links, ATX headings and HTML
id anchors used by this library; historical pages are targets, not audited sources.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from examples.mirroropd.paths import REPO_ROOT as ROOT

from . import doc_checks, policy

DOCS = Path("examples/mirroropd/docs")
RESEARCH_EVIDENCE = Path("examples/mirroropd/research-evidence")
ARCHIVE_EVIDENCE = Path("examples/mirroropd/docs/archive/evidence")
EVIDENCE_MANIFEST = Path("examples/mirroropd/docs/archive/evidence-manifest.json")
LINK = re.compile(r"!?\[([^\]\n]+)\]\((<[^>]+>|[^)\n]+)\)")
SYMBOL = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
ARTIFACT_SUFFIXES = frozenset(
    {
        ".json",
        ".jsonl",
        ".gz",
        ".csv",
        ".log",
        ".txt",
        ".pdf",
        ".tex",
        ".parquet",
        ".pt",
    }
)


def markdown_parts(text):
    """Return prose with source line numbers preserved, and fenced Python examples."""
    prose, examples, block = [], [], []
    fence = None
    language = ""
    start = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None and match:
            fence, language, start = match[1], match[2].strip(), line_number + 1
            block = []
            prose.append("")
        elif fence is not None:
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                if language == "python":
                    examples.append((start, "\n".join(block)))
                fence = None
            else:
                block.append(line)
            prose.append("")
        else:
            prose.append(line)
    if fence is not None:
        raise ValueError(f"unclosed code fence at line {start - 1}")
    return "\n".join(prose), examples


def markdown_anchors(text):
    return doc_checks.markdown_anchors(text)


def python_symbols(text):
    symbols = set()

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                name = prefix + child.name
                symbols.add(name)
                visit(child, name + ".")
            else:
                visit(child, prefix)

    visit(ast.parse(text))
    return symbols


def maintained_pages(root):
    return policy.markdown_files(root)


def references(prose):
    """Keep display labels for AST checks; parse reference links and authored HTML."""
    tokens = doc_checks.markdown_parser().parse(prose)
    for token in tokens:
        children = token.children or []
        for index, child in enumerate(children):
            if child.type == "link_open":
                label = []
                for following in children[index + 1 :]:
                    if following.type == "link_close":
                        break
                    if following.type in {"text", "code_inline"}:
                        label.append(following.content)
                yield "".join(label), child.attrGet("href"), (token.map or [0])[0] + 1
            elif child.type == "image":
                yield child.content, child.attrGet("src"), (token.map or [0])[0] + 1
    for target in doc_checks.html_references(tokens).links:
        yield "", target, 1


def load_evidence_manifest(source: Path | str | Mapping, *, root: Path) -> frozenset[str]:
    """Load and validate an external archive manifest mapping repo-relative paths to records."""
    if isinstance(source, Mapping):
        data = source
    else:
        manifest_path = Path(source)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("entries"), Mapping):
        raise ValueError("Evidence manifest must be a JSON object with an 'entries' mapping")
    entries: set[str] = set()
    for raw_key, record in data["entries"].items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"Invalid evidence manifest entry key: {raw_key!r}")
        if not isinstance(record, Mapping):
            raise ValueError(f"Evidence manifest record for {raw_key!r} must be an object")
        pure = PurePosixPath(raw_key)
        if pure.is_absolute() or ".." in pure.parts or not pure.parts:
            raise ValueError(f"Evidence manifest key must be a safe repo-relative path: {raw_key!r}")
        entries.add(pure.as_posix())
    return frozenset(entries)


def _resolve_root(pages: list[Path], root: Path | None) -> Path:
    if root is not None:
        return Path(root).resolve()
    live_root = ROOT.resolve()
    resolved_pages = [page.resolve() for page in pages]
    if resolved_pages and all(page.is_relative_to(live_root) for page in resolved_pages):
        return live_root
    if resolved_pages:
        return Path(os.path.commonpath([str(page.parent) for page in resolved_pages]))
    return live_root


def check_pages(pages, root=None, *, evidence_manifest=None):
    page_list = [Path(page) for page in pages]
    resolved_root = _resolve_root(page_list, root)
    if evidence_manifest is not None:
        manifest_entries: frozenset[str] | None = load_evidence_manifest(evidence_manifest, root=resolved_root)
    else:
        default_manifest = resolved_root / EVIDENCE_MANIFEST
        manifest_entries = (
            load_evidence_manifest(default_manifest, root=resolved_root) if default_manifest.is_file() else None
        )

    docs_root = resolved_root / DOCS
    run_roots = (resolved_root / "runs", resolved_root.parent / "runs")
    outside = tuple(resolved_root.parent / name for name in ("wandb-logs", "MirrorOPD", "model", "models", "runs"))

    errors, source_cache, anchor_cache = [], {}, {}
    counts = {"pages": 0, "local_links": 0, "symbols": 0, "python_examples": 0, "unavailable_evidence": 0}

    def unavailable(destination: Path) -> bool:
        allowed_evidence = any(destination.is_relative_to(base) for base in outside)
        relative = destination.relative_to(resolved_root) if destination.is_relative_to(resolved_root) else None
        artifact = destination.suffix in ARTIFACT_SUFFIXES
        if relative is not None and relative.is_relative_to(RESEARCH_EVIDENCE):
            local_artifact = True if manifest_entries is None else relative.as_posix() in manifest_entries
        else:
            local_artifact = relative is not None and (
                (bool(relative.parts) and relative.parts[0] in {"outputs", "runs"})
                or (artifact and ("data" in relative.parts or relative.is_relative_to(ARCHIVE_EVIDENCE)))
            )
        if allowed_evidence or local_artifact:
            counts["unavailable_evidence"] += 1
            return True
        return False

    for page in page_list:
        counts["pages"] += 1
        resolved_page = page.resolve()
        try:
            prose, examples = markdown_parts(resolved_page.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{page}: {exc}")
            continue
        for line, example in examples:
            counts["python_examples"] += 1
            try:
                compile(example, str(page), "exec")
            except SyntaxError as exc:
                errors.append(f"{page}:{line + (exc.lineno or 1) - 1}: invalid Python: {exc.msg}")
        for label, target, line in references(prose):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            counts["local_links"] += 1
            path = (resolved_page.parent / unquote(parsed.path)).resolve() if parsed.path else resolved_page
            if resolved_page.is_relative_to(docs_root) and any(path.is_relative_to(base) for base in run_roots):
                errors.append(f"{page}:{line}: 研究文档请引用专题数据或 research-evidence：{target}")
                continue
            error = doc_checks.check_link(
                resolved_root,
                resolved_page,
                target,
                anchor_cache,
                external_roots=outside,
                missing=unavailable,
            )
            if (
                error is None
                and path.is_file()
                and path.suffix == ".py"
                and not label.endswith(".py")
                and SYMBOL.fullmatch(label)
            ):
                counts["symbols"] += 1
                if path not in source_cache:
                    source_cache[path] = python_symbols(path.read_text(encoding="utf-8"))
                if label not in source_cache[path]:
                    error = f"missing Python definition {label}: {target}"
            if error:
                error = error.replace("本地链接不存在：", "missing local target: ").replace(
                    "章节锚点不存在：", "missing Markdown anchor: "
                )
                errors.append(f"{page}:{line}: {error}")
    return counts, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--evidence-manifest",
        type=Path,
        default=None,
        help="Optional archive evidence manifest JSON (auto-detected under --root when omitted)",
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Explicit Markdown pages; defaults to maintained library")
    args = parser.parse_args()
    resolved_root = args.root.resolve()
    pages = (
        [p if p.is_absolute() else resolved_root / p for p in args.paths]
        if args.paths
        else maintained_pages(resolved_root)
    )
    counts, errors = check_pages(pages, root=resolved_root, evidence_manifest=args.evidence_manifest)
    for error in errors:
        print(error)
    print("MirrorOPD docs: " + ", ".join(f"{value} {key}" for key, value in counts.items()) + f", {len(errors)} errors")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
