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
SYMBOL = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
BASH_FENCE_LANGS = frozenset({"sh", "bash", "shell", "zsh"})
RETIRED_DOC_TOKENS = (
    "run_math_opd_ablation_fsdp2.sh",
    "run_code_deepseek_r1_1_5b_fsdp2.sh",
    "run_if_deepseek_r1_1_5b_fsdp2.sh",
    "run_math_validation_fsdp2.sh",
    "local_venv.py",
    "run_task.py",
    "assets.paths",
    "research/legacy/",
    "file:///",
)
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


def _extract_markdown_sections(text: str):
    """Return prose (with line numbers preserved), fenced Python examples, and fenced shell blocks."""
    prose, python_examples, shell_blocks, block = [], [], [], []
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
                lang_key = language.split()[0].lower() if language else ""
                if lang_key == "python":
                    python_examples.append((start, "\n".join(block)))
                elif lang_key in BASH_FENCE_LANGS:
                    shell_blocks.append((start, list(block)))
                fence = None
            else:
                block.append(line)
            prose.append("")
        else:
            prose.append(line)
    if fence is not None:
        raise ValueError(f"unclosed code fence at line {start - 1}")
    return "\n".join(prose), python_examples, shell_blocks


def markdown_parts(text):
    """Return prose with source line numbers preserved, and fenced Python examples."""
    prose, python_examples, _ = _extract_markdown_sections(text)
    return prose, python_examples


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
    """Keep display labels for AST checks; parse reference links and authored HTML with real line numbers."""
    tokens = doc_checks.markdown_parser().parse(prose)
    for token in tokens:
        line_no = (token.map or [0])[0] + 1
        if token.type == "html_block":
            parser = doc_checks.HTMLReferences()
            parser.feed(token.content)
            parser.close()
            for target in parser.links:
                yield "", target, line_no
            continue
        children = token.children or []
        for index, child in enumerate(children):
            if child.type == "link_open":
                label = []
                for following in children[index + 1 :]:
                    if following.type == "link_close":
                        break
                    if following.type in {"text", "code_inline"}:
                        label.append(following.content)
                yield "".join(label), child.attrGet("href"), line_no
            elif child.type == "image":
                yield child.content, child.attrGet("src"), line_no
            elif child.type == "html_inline":
                parser = doc_checks.HTMLReferences()
                parser.feed(child.content)
                parser.close()
                for target in parser.links:
                    yield "", target, line_no


def _check_retired_active_doc_refs(
    page: Path,
    resolved_page: Path,
    resolved_root: Path,
    prose: str,
    shell_blocks: list[tuple[int, list[str]]],
) -> list[str]:
    """Flag retired scripts/paths in backticks or bash fences under active docs/infra/ and docs/settings/."""
    if not resolved_page.is_relative_to(resolved_root):
        return []
    rel = resolved_page.relative_to(resolved_root)
    if "archive" in rel.parts or not (rel.is_relative_to(DOCS / "infra") or rel.is_relative_to(DOCS / "settings")):
        return []

    found: list[str] = []
    for line_no, line in enumerate(prose.splitlines(), 1):
        if not line or "ff7b2ecd0:" in line:
            continue
        spans = INLINE_CODE_RE.findall(line)
        if not spans:
            continue
        for token in RETIRED_DOC_TOKENS:
            if any(token in span for span in spans):
                found.append(f"{page}:{line_no}: retired path/script in active doc backticks: {token}")
    for start_line, lines in shell_blocks:
        for offset, line in enumerate(lines):
            if "ff7b2ecd0:" in line:
                continue
            for token in RETIRED_DOC_TOKENS:
                if token in line:
                    found.append(
                        f"{page}:{start_line + offset}: retired path/script in active doc shell block: {token}"
                    )
    return found


def _validate_manifest_entry(raw_key: object, record: object, *, archive_root: str) -> str:
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise ValueError(f"Invalid evidence manifest entry key: {raw_key!r}")
    pure = PurePosixPath(raw_key)
    if pure.is_absolute() or ".." in pure.parts or ".." in raw_key.split("/") or not pure.parts:
        raise ValueError(f"Evidence manifest key must be a safe repo-relative path: {raw_key!r}")
    if not isinstance(record, Mapping):
        raise ValueError(f"Evidence manifest record for {raw_key!r} must be an object")

    archive_path = record.get("archive_path")
    archive_prefix = f"{archive_root}/"
    if (
        not isinstance(archive_path, str)
        or not archive_path.strip()
        or archive_path != archive_path.strip()
        or not archive_path.startswith(archive_prefix)
        or len(archive_path) == len(archive_prefix)
        or archive_path.endswith("/")
    ):
        raise ValueError(
            f"Evidence manifest record for {raw_key!r} has invalid 'archive_path': {archive_path!r} "
            f"(expected non-empty path starting with {archive_prefix!r})"
        )
    archive_pure = PurePosixPath(archive_path)
    if archive_pure.is_absolute() or ".." in archive_pure.parts or ".." in archive_path.split("/"):
        raise ValueError(
            f"Evidence manifest 'archive_path' for {raw_key!r} must not traverse parents: {archive_path!r}"
        )

    status = record.get("status")
    if status != "archived":
        raise ValueError(f"Evidence manifest record for {raw_key!r} must have status 'archived', got {status!r}")

    kind = record.get("kind")
    if kind not in {"file", "dir"}:
        raise ValueError(f"Evidence manifest record for {raw_key!r} must have kind 'file' or 'dir', got {kind!r}")

    if "size_bytes" not in record or "sha256" not in record:
        raise ValueError(f"Evidence manifest record for {raw_key!r} must define 'size_bytes' and 'sha256'")
    size_bytes = record["size_bytes"]
    sha256 = record["sha256"]

    if kind == "file":
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError(
                f"Evidence manifest file record for {raw_key!r} must have non-negative int 'size_bytes', "
                f"got {size_bytes!r}"
            )
        if not isinstance(sha256, str) or not SHA256_HEX.fullmatch(sha256):
            raise ValueError(
                f"Evidence manifest file record for {raw_key!r} must have 64-char lowercase hex 'sha256', "
                f"got {sha256!r}"
            )
    elif size_bytes is not None or sha256 is not None:
        raise ValueError(
            f"Evidence manifest dir record for {raw_key!r} must have null 'size_bytes' and 'sha256', "
            f"got size_bytes={size_bytes!r}, sha256={sha256!r}"
        )

    return pure.as_posix()


def load_evidence_manifest(source: Path | str | Mapping, *, root: Path) -> frozenset[str]:
    """Load and strictly validate an external archive manifest mapping repo-relative paths to records."""
    if isinstance(source, Mapping):
        data = source
    else:
        manifest_path = Path(source)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Evidence manifest must be a JSON object")

    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"Evidence manifest 'version' must be 1, got {version!r}")

    archive_root = data.get("archive_root")
    if not isinstance(archive_root, str) or not archive_root.strip() or archive_root != archive_root.strip():
        raise ValueError(f"Evidence manifest 'archive_root' must be a non-empty string, got {archive_root!r}")
    archive_root_pure = PurePosixPath(archive_root)
    if (
        archive_root_pure.is_absolute()
        or ".." in archive_root_pure.parts
        or ".." in archive_root.split("/")
        or not archive_root_pure.parts
        or archive_root.endswith("/")
    ):
        raise ValueError(f"Evidence manifest 'archive_root' must be a safe relative path, got {archive_root!r}")

    raw_entries = data.get("entries")
    if not isinstance(raw_entries, Mapping):
        raise ValueError("Evidence manifest must be a JSON object with an 'entries' mapping")

    entries: set[str] = set()
    for raw_key, record in raw_entries.items():
        entries.add(_validate_manifest_entry(raw_key, record, archive_root=archive_root))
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
            load_evidence_manifest(default_manifest, root=resolved_root) if default_manifest.exists() else None
        )

    docs_root = resolved_root / DOCS
    run_roots = (resolved_root / "runs", resolved_root.parent / "runs")
    outside = tuple(
        resolved_root.parent / name
        for name in ("wandb-logs", "MirrorOPD", "model", "models", "runs", "mirroropd_store")
    )

    errors, source_cache, anchor_cache = [], {}, {}
    counts = {"pages": 0, "local_links": 0, "symbols": 0, "python_examples": 0, "unavailable_evidence": 0}

    def unavailable(destination: Path) -> bool:
        allowed_evidence = any(destination.is_relative_to(base) for base in outside)
        relative = destination.relative_to(resolved_root) if destination.is_relative_to(resolved_root) else None
        artifact = destination.suffix in ARTIFACT_SUFFIXES
        if relative is not None and relative.is_relative_to(RESEARCH_EVIDENCE):
            local_artifact = manifest_entries is not None and relative.as_posix() in manifest_entries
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
            prose, examples, shell_blocks = _extract_markdown_sections(resolved_page.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{page}: {exc}")
            continue
        errors.extend(_check_retired_active_doc_refs(page, resolved_page, resolved_root, prose, shell_blocks))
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
                if (
                    manifest_entries is None
                    and not path.exists()
                    and path.is_relative_to(resolved_root)
                    and path.relative_to(resolved_root).is_relative_to(RESEARCH_EVIDENCE)
                ):
                    error = (
                        f"missing evidence manifest ({EVIDENCE_MANIFEST.as_posix()}) "
                        f"for absent research-evidence target: {target}"
                    )
                else:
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
    try:
        counts, errors = check_pages(pages, root=resolved_root, evidence_manifest=args.evidence_manifest)
    except (OSError, ValueError) as exc:
        print(f"MirrorOPD docs error: {exc}")
        return 1
    for error in errors:
        print(error)
    print("MirrorOPD docs: " + ", ".join(f"{value} {key}" for key, value in counts.items()) + f", {len(errors)} errors")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
