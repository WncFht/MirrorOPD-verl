# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoped maintenance entry; explicit formatting and read-only staged checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _locate_repo_root(start: Path) -> Path:
    current = start.resolve()
    while True:
        if (current / "examples/mirroropd/paths.py").is_file():
            return current
        if current.parent == current:
            raise RuntimeError(f"Could not locate repository root from {start}")
        current = current.parent


def _ensure_repo_on_path() -> None:
    try:
        if importlib.util.find_spec("examples.mirroropd.paths") is not None:
            return
    except ModuleNotFoundError:
        pass
    sys.path.insert(0, str(_locate_repo_root(Path(__file__))))


if __package__:
    from examples.mirroropd.paths import REPO_ROOT as REPO

    from . import check_docs, contracts, policy
else:
    _ensure_repo_on_path()
    from examples.mirroropd.paths import REPO_ROOT as REPO
    from examples.mirroropd.tools.maintenance import check_docs, contracts, policy

TOOL = Path(__file__).resolve().parent


def run(command, *, root, input=None, timeout=180):
    """Use argument arrays and propagate failure, including missing dependencies."""
    try:
        result = subprocess.run(command, cwd=root, input=input, text=True, timeout=timeout, check=False)
        return result.returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Maintenance command failed: {error}", file=sys.stderr)
        return 2


def format_paths(root, paths, write=False):
    return run(
        ["node", str(TOOL / "format.cjs"), "--write" if write else "--check"],
        root=root,
        input=json.dumps([str(p) for p in paths]),
    )


def lint_paths(root, paths):
    executable = TOOL / "node_modules/markdownlint-cli2/markdownlint-cli2-bin.mjs"
    # Pass explicit inputs; never let an empty glob turn this into an empty success.
    return run(["node", str(executable), "--config", str(TOOL / "markdownlint.cjs"), *map(str, paths)], root=root)


def check(root, *, history=None):
    resolved_root = Path(root).resolve()
    paths = policy.markdown_files(resolved_root)
    status = 0
    for action in (lambda: format_paths(resolved_root, paths), lambda: lint_paths(resolved_root, paths)):
        status = max(status, action())
    counts, errors = check_docs.check_pages(paths, root=resolved_root)
    rule_errors, warnings = contracts.check(resolved_root, history)
    for warning in warnings:
        print("REVIEW:", warning)
    for error in errors + rule_errors:
        print("ERROR:", error)
    print("Document coverage:", ", ".join(f"{key}={value}" for key, value in counts.items()))
    if counts.get("unavailable_evidence"):
        print("Referenced external/frozen artifacts unavailable here were not validated for content or existence.")
    return max(status, int(bool(errors or rule_errors)))


def staged(repo):
    """Check the index without stashing, formatting, or changing its entries."""
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="mirroropd-index-") as temp:
        snapshot = Path(temp)
        subprocess.run(
            ["git", "checkout-index", "--all", "--prefix", str(snapshot) + os.sep], cwd=repo, env=env, check=True
        )
        return check(snapshot, history=repo)


def _discover_test_files(root: Path) -> list[Path]:
    files: list[Path] = []
    canonical = root / "tests/examples/test_docs_maintenance_on_cpu.py"
    if canonical.is_file():
        files.append(canonical)
    legacy_dir = root / policy.COMPONENT / "tools/maintenance/tests"
    if legacy_dir.is_dir():
        files.extend(sorted(p for p in legacy_dir.glob("test*.py") if p.is_file()))
    return files


def run_tests(root: Path) -> int:
    """Discover and run maintenance tests; fail explicitly if zero tests are collected."""
    resolved_root = Path(root).resolve()
    test_files = _discover_test_files(resolved_root)
    if not test_files:
        print(f"No maintenance test files discovered under {resolved_root}", file=sys.stderr)
        return 1

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    loaded_names: list[str] = []
    try:
        for index, test_file in enumerate(test_files):
            module_name = f"_mirroropd_maintenance_test_{id(suite)}_{index}_{test_file.stem}"
            spec = importlib.util.spec_from_file_location(module_name, test_file)
            if spec is None or spec.loader is None:
                print(f"Could not load maintenance test module: {test_file}", file=sys.stderr)
                return 1
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            loaded_names.append(module_name)
            spec.loader.exec_module(module)
            suite.addTests(loader.loadTestsFromModule(module))

        if suite.countTestCases() == 0:
            print(f"Zero maintenance test cases collected under {resolved_root}", file=sys.stderr)
            return 1

        result = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        for module_name in loaded_names:
            sys.modules.pop(module_name, None)

    if result.testsRun == 0:
        print(f"Zero maintenance tests executed under {resolved_root}", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("format", "check", "list", "test"))
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.staged:
            if args.action != "check" or args.paths:
                parser.error("--staged only accepts a complete read-only check")
            return staged(root)
        if args.action == "check":
            if args.paths:
                parser.error("check covers all maintained documents")
            return check(root, history=root)
        if args.action == "test":
            return run_tests(root)
        paths = policy.markdown_files(root, args.paths)
        if args.action == "list":
            print("\n".join(str(p.relative_to(root)) for p in paths))
            return 0
        return format_paths(root, paths, write=True)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Maintenance failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
