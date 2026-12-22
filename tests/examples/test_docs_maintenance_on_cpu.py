# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified CPU tests for MirrorOPD documentation checks and maintenance contracts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import pytest
except ModuleNotFoundError:
    pytest = None  # type: ignore[assignment]

if pytest is not None:
    pytest.importorskip("mdit_py_plugins")

import yaml  # noqa: E402

from examples.mirroropd.paths import REPO_ROOT as REPO  # noqa: E402
from examples.mirroropd.tools.maintenance import check_docs, contracts, doc_checks, pipeline, policy  # noqa: E402

_ARCHIVE_ROOT = "archive/research-evidence-20261222"
_VALID_SHA256 = "0123456789abcdef" * 4


def _file_record(rel_path: str, *, size_bytes: int = 1024, sha256: str = _VALID_SHA256) -> dict:
    return {
        "archive_path": f"{_ARCHIVE_ROOT}/{rel_path}",
        "kind": "file",
        "size_bytes": size_bytes,
        "sha256": sha256,
        "status": "archived",
    }


def _dir_record(rel_path: str) -> dict:
    return {
        "archive_path": f"{_ARCHIVE_ROOT}/{rel_path}",
        "kind": "dir",
        "size_bytes": None,
        "sha256": None,
        "status": "archived",
    }


def _manifest(entries: dict) -> dict:
    return {
        "version": 1,
        "archive_root": _ARCHIVE_ROOT,
        "entries": entries,
    }


class MaintenancePipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.component = self.root / policy.COMPONENT
        self.component.mkdir(parents=True)

    def write(self, name, text):
        path = self.component / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def fixture(self):
        self.write("README.md", "# Fixture\n")
        self.write("AGENTS.md", "# Rules\n")
        self.write("docs/AGENTS.md", "# Document rules\n")
        self.write(".agents/notes/README.md", "# Notes\n")
        for name in policy.REQUIRED_SKILLS:
            self.write(f".agents/skills/{name}/SKILL.md", f"---\nname: {name}\ndescription: Fixture.\n---\n\n# Skill\n")
            self.write(
                f".agents/skills/{name}/agents/openai.yaml",
                "interface:\n  display_name: fixture\n  short_description: fixture\n",
            )
        result = pipeline.format_paths(self.root, policy.markdown_files(self.root), write=True)
        self.assertEqual(result, 0)

    def _clean_git_env(self):
        env = dict(os.environ)
        for key in (
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_COMMON_DIR",
            "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        ):
            env.pop(key, None)
        return env

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args],
            env=self._clean_git_env(),
            text=True,
        )

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "examples.mirroropd.tools.maintenance.pipeline", *args, "--root", str(self.root)],
            cwd=REPO,
            env=self._clean_git_env(),
            text=True,
            capture_output=True,
        )

    def test_scope_includes_hidden_untracked_and_rejects_frozen(self):
        current = self.write("docs/current.md", "# Current\n")
        hidden = self.write(".agents/references/current.md", "# Rule\n")
        frozen = self.write("docs/archive/old.md", "# Old\n")
        source = self.write("docs/literature/sources/raw.md", "# Original\n")
        self.assertEqual(set(policy.markdown_files(self.root)), {current, hidden})
        for path in (frozen, source, self.root / "missing.md"):
            with self.assertRaises(ValueError):
                policy.markdown_files(self.root, [path])
        self.write("docs/link.md", "# x\n").unlink()
        (self.component / "docs/link.md").symlink_to(current)
        with self.assertRaises(ValueError):
            policy.markdown_files(self.root, [self.component / "docs/link.md"])

    def test_empty_scan_fails(self):
        with self.assertRaises(ValueError):
            policy.markdown_files(self.root)
        self.assertNotEqual(self.command("check").returncode, 0)

    def test_reference_links_html_directory_and_escaped_scope(self):
        page = self.write(
            "docs/page.md", '# Page\n\n[中文][ref]\n\n[ref]: other.md#中文-api\n\n<a href="guide/#guide">Guide</a>\n'
        )
        self.write("docs/other.md", "# 中文 `API`\n")
        self.write("docs/guide/README.md", "# Guide\n")
        _, errors = check_docs.check_pages([page], root=self.root)
        self.assertEqual(errors, [])
        page.write_text(page.read_text(encoding="utf-8").replace("#中文-api", "#missing"), encoding="utf-8")
        _, errors = check_docs.check_pages([page], root=self.root)
        self.assertTrue(any("anchor" in error for error in errors))
        self.assertIsNotNone(doc_checks.check_link(self.root, page, "../../../../escape.md", {}))

    def test_heading_collisions_html_and_code_literals(self):
        text = '# A\n# A-1\n# A\n<a name="legacy"></a>\n```html\n<a id="fake"></a>\n```\n'
        self.assertEqual(doc_checks.markdown_anchors(text), {"a", "a-1", "a-2", "legacy"})

    def test_unavailable_external_evidence_is_reported_not_claimed_verified(self):
        page = self.write("README.md", "# Scope\n\n[evidence](../../../wandb-logs/missing.json)\n")
        counts, errors = check_docs.check_pages([page], root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(counts["unavailable_evidence"], 1)
        page.write_text("# Scope\n\n[source](missing.py)\n", encoding="utf-8")
        self.assertTrue(check_docs.check_pages([page], root=self.root)[1])

    def test_missing_frozen_artifacts_do_not_hide_missing_navigation(self):
        page = self.write("docs/page.md", "# Evidence\n\n[history](archive/evidence/run/history.jsonl)\n")
        counts, errors = check_docs.check_pages([page], root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(counts["unavailable_evidence"], 1)
        for target in ("archive/evidence/run/README.md", "archive/evidence/run/plot.svg"):
            page.write_text(f"# Evidence\n\n[reference]({target})\n", encoding="utf-8")
            self.assertTrue(check_docs.check_pages([page], root=self.root)[1])

    def test_formatter_preserves_code_math_and_attributes_and_is_idempotent(self):
        text = (
            '# 中文English\n\n中文English正文。\n\n```python\nx = "中文English"\n'
            "# preserve $$ and $& literally\n```\n\n$$\np_\\theta = 1e-6 + \\text{中文English}\n$$\n"
            '\n<a id="中文English"></a>\n'
        )
        page = self.write("docs/format.md", text)
        self.assertNotEqual(pipeline.format_paths(self.root, [page]), 0)
        self.assertEqual(pipeline.format_paths(self.root, [page], write=True), 0)
        after = page.read_text(encoding="utf-8")
        for literal in ('x = "中文English"', "p_\\theta = 1e-6 + \\text{中文English}", 'id="中文English"'):
            self.assertIn(literal, after)
        self.assertIn("中文 English 正文", after)
        self.assertEqual(after.count("$$"), 3)
        self.assertIn("# preserve $$ and $& literally", after)
        self.assertEqual(pipeline.format_paths(self.root, [page]), 0)
        self.assertEqual(page.read_text(encoding="utf-8"), after)

    def test_lint_rejects_real_markdown_violation(self):
        page = self.write("docs/lint.md", "# First\n\n# Second\n")
        self.assertNotEqual(pipeline.lint_paths(self.root, [page]), 0)

    def test_footnote_description_is_not_a_destination(self):
        page = self.write("docs/footnote.md", "# Page\n\nClaim.[^ref]\n\n[^ref]: 同一版本。[源码](other.md)\n")
        self.write("docs/other.md", "# Source\n")
        self.assertEqual(check_docs.check_pages([page], root=self.root)[1], [])

    def test_hook_dependencies_match_local_parser_requirements(self):
        config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hook = next(h for group in config["repos"] for h in group["hooks"] if h["id"] == "check-mirroropd-docs")
        expected = set((pipeline.TOOL / "requirements.txt").read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(hook["additional_dependencies"]), expected)
        self.assertIn("--staged", hook["entry"])

    def test_hooks_preserve_frozen_python_but_check_active_tools(self):
        config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hooks = {hook["id"]: hook for group in config["repos"] for hook in group["hooks"]}
        for name in ("ruff", "ruff-format", "mypy", "check-license", "compileall"):
            exclude = hooks[name]["exclude"]
            self.assertRegex("examples/mirroropd/docs/archive/source.py", exclude)
            self.assertRegex("examples/mirroropd/docs/literature/sources/model.py", exclude)
            self.assertIsNone(
                re.search(exclude, "examples/mirroropd/research/studies/production/analyze_equal_budget.py")
            )
            self.assertIsNone(re.search(exclude, "examples/mirroropd/tools/maintenance/check_docs.py"))

    def test_rules_hard_limit_and_missing_skill_fail(self):
        self.fixture()
        self.assertEqual(contracts.check(self.root)[0], [])
        self.write("AGENTS.md", "x" * 5000)
        self.assertTrue(any("exceeds" in e for e in contracts.check(self.root)[0]))
        (self.component / ".agents/skills/maintain-docs/SKILL.md").unlink()
        self.assertTrue(any("maintain-docs" in e for e in contracts.check(self.root)[0]))

    def test_staged_bad_worktree_fixed_and_reverse_preserve_index(self):
        self.fixture()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        page = self.component / "README.md"
        bad, good = "# Fixture\n\n[missing](missing.md)\n", "# Fixture\n"
        page.write_text(bad, encoding="utf-8")
        self.git("add", ".")
        staged_before = self.git("ls-files", "--stage")
        page.write_text(good, encoding="utf-8")
        result = self.command("check", "--staged")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.git("ls-files", "--stage"), staged_before)
        self.assertEqual(page.read_text(encoding="utf-8"), good)
        self.git("add", ".")
        page.write_text(bad, encoding="utf-8")
        result = self.command("check", "--staged")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(page.read_text(encoding="utf-8"), bad)

    def test_staged_root_isolates_snapshot_checks_and_manifest(self):
        self.fixture()
        manifest = _manifest(
            {
                "examples/mirroropd/research-evidence/exp1/metrics.json": _file_record("exp1/metrics.json"),
            }
        )
        manifest_path = self.write("docs/archive/evidence-manifest.json", json.dumps(manifest) + "\n")
        doc = self.write(
            "docs/note.md",
            "# Note\n\n[metrics](../research-evidence/exp1/metrics.json)\n",
        )
        self.assertEqual(pipeline.format_paths(self.root, [doc], write=True), 0)
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("add", ".")
        self.git("commit", "-qm", "baseline")

        # Delete manifest only in the working tree; staged snapshot still has it and passes,
        # while the working-tree check fails closed with an explicit missing-manifest error.
        manifest_path.unlink()
        ok = self.command("check", "--staged")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertIn("unavailable_evidence=1", ok.stdout)

        bad_missing_manifest = self.command("check")
        self.assertNotEqual(bad_missing_manifest.returncode, 0, bad_missing_manifest.stdout)
        self.assertIn("missing evidence manifest", bad_missing_manifest.stdout)

        # Stage a link to an unlisted broken Python file inside research-evidence: must fail against staged manifest.
        doc.write_text("# Note\n\n[broken](../research-evidence/exp1/unlisted.py)\n", encoding="utf-8")
        self.assertEqual(pipeline.format_paths(self.root, [doc], write=True), 0)
        self.git("add", str(doc.relative_to(self.root)))
        bad_unlisted = self.command("check", "--staged")
        self.assertNotEqual(bad_unlisted.returncode, 0, bad_unlisted.stdout)
        self.assertIn("unlisted.py", bad_unlisted.stdout)

        # Stage a docs link pointing to <snapshot>/runs/: must trigger DOCS check against snapshot root.
        doc.write_text("# Note\n\n[run](../../../runs/exp.json)\n", encoding="utf-8")
        self.assertEqual(pipeline.format_paths(self.root, [doc], write=True), 0)
        self.git("add", str(doc.relative_to(self.root)))
        bad_runs = self.command("check", "--staged")
        self.assertNotEqual(bad_runs.returncode, 0, bad_runs.stdout)
        self.assertIn("research-evidence", bad_runs.stdout)

    def test_corrupt_evidence_manifest_fails_pipeline_check(self):
        self.fixture()
        corrupt = _manifest(
            {
                "examples/mirroropd/research-evidence/exp1/metrics.json": _file_record(
                    "exp1/metrics.json",
                    sha256="NOT-A-VALID-SHA256",
                ),
            }
        )
        self.write("docs/archive/evidence-manifest.json", json.dumps(corrupt) + "\n")
        doc = self.write("docs/note.md", "# Note\n\n[metrics](../research-evidence/exp1/metrics.json)\n")
        self.assertEqual(pipeline.format_paths(self.root, [doc], write=True), 0)
        result = self.command("check")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("sha256", result.stderr)

    def test_sealed_note_cannot_be_rewritten_with_its_manifest(self):
        self.fixture()
        name = "archived/process/2026-10-01-choice.md"
        original = "# Agent Note: Choice\n\nStatus: implemented\nArchived: 2026-10-01\n\nOriginal reason.\n"
        note = self.write(".agents/notes/" + name, original)
        manifest = self.write(
            ".agents/notes/archive-seals.json",
            json.dumps({"version": 1, "files": {name: hashlib.sha256(note.read_bytes()).hexdigest()}}),
        )
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("add", ".")
        self.git("commit", "-qm", "baseline")
        note.write_text(original.replace("Original", "Changed"), encoding="utf-8")
        manifest.write_text(
            json.dumps({"version": 1, "files": {name: hashlib.sha256(note.read_bytes()).hexdigest()}}),
            encoding="utf-8",
        )
        errors, _ = contracts.check(self.root, self.root)
        self.assertTrue(any("Previously sealed" in error for error in errors))

    def test_empty_test_discovery_fails_and_module_cli_lists_pages(self):
        empty_result = self.command("test")
        self.assertNotEqual(empty_result.returncode, 0, empty_result.stdout)

        empty_test = self.root / "tests/examples/test_docs_maintenance_on_cpu.py"
        empty_test.parent.mkdir(parents=True, exist_ok=True)
        empty_test.write_text("# Intentionally defines zero test cases.\n", encoding="utf-8")
        zero_cases = self.command("test")
        self.assertNotEqual(zero_cases.returncode, 0, zero_cases.stdout)

        self.write("README.md", "# Fixture\n")
        module_list = self.command("list")
        self.assertEqual(module_list.returncode, 0, module_list.stderr)
        self.assertEqual(module_list.stdout.strip().splitlines(), ["examples/mirroropd/README.md"])


class CheckDocsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_valid_links_symbols_and_examples(self):
        source = self.tmp_path / "source.py"
        source.write_text(
            "raise RuntimeError('must not import')\nclass Worker:\n    def update(self): pass\n",
            encoding="utf-8",
        )
        target = self.tmp_path / "target.md"
        target.write_text('# 接口\n## 输入与输出\n## 输入与输出\n<a id="explicit"></a>\n', encoding="utf-8")
        page = self.tmp_path / "page.md"
        page.write_text(
            "[Worker.update](source.py)\n[中文](target.md#输入与输出-1)\n[显式](target.md#explicit)\n"
            "```python\nx = 1\n```\n```text\n[ignored](missing.md)\n```\n",
            encoding="utf-8",
        )
        counts, errors = check_docs.check_pages([page])
        self.assertEqual(errors, [])
        self.assertEqual(
            counts,
            {"pages": 1, "local_links": 3, "symbols": 1, "python_examples": 1, "unavailable_evidence": 0},
        )

    def test_missing_target_anchor_and_qualified_symbol_are_errors(self):
        (self.tmp_path / "source.py").write_text("class Other:\n    def update(self): pass\n", encoding="utf-8")
        (self.tmp_path / "target.md").write_text("# Existing\n", encoding="utf-8")
        page = self.tmp_path / "page.md"
        page.write_text(
            "[broken](missing.md)\n[anchor](target.md#missing)\n[Worker.update](source.py)\n",
            encoding="utf-8",
        )
        _, errors = check_docs.check_pages([page])
        self.assertEqual(len(errors), 3)
        self.assertIn("missing local target", errors[0])
        self.assertIn("missing Markdown anchor", errors[1])
        self.assertIn("missing Python definition Worker.update", errors[2])

    def test_invalid_python_reports_example_line(self):
        page = self.tmp_path / "page.md"
        page.write_text("# Example\n\n```python\nif :\n```\n", encoding="utf-8")
        _, errors = check_docs.check_pages([page])
        self.assertEqual(len(errors), 1)
        self.assertIn(f"{page}:4: invalid Python", errors[0])

    def test_unclosed_fence_is_an_error(self):
        page = self.tmp_path / "page.md"
        page.write_text("# Example\n```python\nx = 1\n", encoding="utf-8")
        _, errors = check_docs.check_pages([page])
        self.assertEqual(len(errors), 1)
        self.assertIn("unclosed code fence at line 2", errors[0])

    def test_default_library_includes_untracked_authored_documents(self):
        subprocess.run(["git", "init", "-q", str(self.tmp_path)], check=True)
        directory = self.tmp_path / "examples/mirroropd/docs/infra/architecture"
        directory.mkdir(parents=True)
        tracked = directory / "tracked.md"
        tracked.write_text("# Ready\n", encoding="utf-8")
        (directory / "draft.md").write_text("[unfinished](missing.md)\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.tmp_path), "add", str(tracked)], check=True)
        for excluded in ("archive", "literature/sources", "infra/numerics/data"):
            source = self.tmp_path / "examples/mirroropd/docs" / excluded / "frozen.md"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("[original](missing.md)\n", encoding="utf-8")
        pages = check_docs.maintained_pages(self.tmp_path)
        self.assertEqual(set(pages), {tracked.resolve(), (directory / "draft.md").resolve()})
        _, errors = check_docs.check_pages(pages)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing.md", errors[0])

    def test_ignored_local_output_does_not_hide_missing_source(self):
        subprocess.run(["git", "init", "-q", str(self.tmp_path)], check=True)
        (self.tmp_path / ".gitignore").write_text("/outputs/\n", encoding="utf-8")
        page = self.tmp_path / "page.md"
        page.write_text("[local evidence](outputs/run/README.md)\n[source](missing.md)\n", encoding="utf-8")
        with mock.patch.object(check_docs, "ROOT", self.tmp_path):
            _, errors = check_docs.check_pages([page])
        self.assertEqual(len(errors), 1)
        self.assertIn("missing.md", errors[0])

    def test_evidence_manifest_auto_detected_allows_listed_and_rejects_unlisted_py(self):
        manifest_path = self.tmp_path / check_docs.EVIDENCE_MANIFEST
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                _manifest(
                    {
                        "examples/mirroropd/research-evidence/exp1/metrics.json": _file_record(
                            "exp1/metrics.json",
                            size_bytes=1024,
                        ),
                        "examples/mirroropd/research-evidence/exp1/snapshot.py": _file_record(
                            "exp1/snapshot.py",
                            size_bytes=512,
                        ),
                        "examples/mirroropd/research-evidence/exp1/bundle": _dir_record("exp1/bundle"),
                    }
                )
            ),
            encoding="utf-8",
        )
        page = self.tmp_path / "examples/mirroropd/docs/report.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            "# Report\n\n"
            "[metrics](../research-evidence/exp1/metrics.json)\n"
            "[Runner.step](../research-evidence/exp1/snapshot.py)\n"
            "[bundle](../research-evidence/exp1/bundle)\n",
            encoding="utf-8",
        )
        counts, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(errors, [])
        self.assertEqual(counts["unavailable_evidence"], 3)

        page.write_text(
            "# Report\n\n[unlisted](../research-evidence/exp1/unlisted.py)\n",
            encoding="utf-8",
        )
        counts, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(counts["unavailable_evidence"], 0)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing local target", errors[0])
        self.assertIn("unlisted.py", errors[0])

    def test_evidence_manifest_explicit_mapping_and_validation(self):
        page = self.tmp_path / "examples/mirroropd/docs/report.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            "# Report\n\n[log](../research-evidence/run2/history.jsonl)\n[dir](../research-evidence/run2/logs)\n",
            encoding="utf-8",
        )
        manifest = _manifest(
            {
                "examples/mirroropd/research-evidence/run2/history.jsonl": _file_record(
                    "run2/history.jsonl",
                    size_bytes=0,
                ),
                "examples/mirroropd/research-evidence/run2/logs": _dir_record("run2/logs"),
            }
        )
        counts, errors = check_docs.check_pages([page], root=self.tmp_path, evidence_manifest=manifest)
        self.assertEqual(errors, [])
        self.assertEqual(counts["unavailable_evidence"], 2)

        page.write_text("# Report\n\n[missing](../research-evidence/run2/missing.py)\n", encoding="utf-8")
        _, errors = check_docs.check_pages([page], root=self.tmp_path, evidence_manifest=manifest)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing.py", errors[0])

        entry_key = "examples/mirroropd/research-evidence/run2/history.jsonl"
        bad_manifests = [
            {"version": 1, "archive_root": _ARCHIVE_ROOT},
            {"version": 2, "archive_root": _ARCHIVE_ROOT, "entries": {}},
            {"version": True, "archive_root": _ARCHIVE_ROOT, "entries": {}},
            {"version": 1, "archive_root": "", "entries": {}},
            {"version": 1, "archive_root": "../escape", "entries": {}},
            {"version": 1, "archive_root": f"{_ARCHIVE_ROOT}/", "entries": {}},
            _manifest({"../escape.json": _file_record("escape.json")}),
            _manifest({entry_key: "not-a-dict"}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "archive_path": ""}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "archive_path": "other/run2/history.jsonl"}}),
            _manifest(
                {entry_key: {**_file_record("run2/history.jsonl"), "archive_path": f"{_ARCHIVE_ROOT}/../escape.jsonl"}}
            ),
            _manifest(
                {entry_key: {k: v for k, v in _file_record("run2/history.jsonl").items() if k != "archive_path"}}
            ),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "status": "pending"}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "kind": "symlink"}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "size_bytes": -1}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "size_bytes": True}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "size_bytes": None}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "sha256": _VALID_SHA256.upper()}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "sha256": "deadbeef"}}),
            _manifest({entry_key: {**_file_record("run2/history.jsonl"), "sha256": None}}),
            _manifest({entry_key: {**_dir_record("run2/logs"), "size_bytes": 0}}),
            _manifest({entry_key: {**_dir_record("run2/logs"), "sha256": _VALID_SHA256}}),
            _manifest({entry_key: {k: v for k, v in _dir_record("run2/logs").items() if k != "sha256"}}),
        ]
        for bad_manifest in bad_manifests:
            with self.subTest(bad_manifest=bad_manifest):
                with self.assertRaises(ValueError):
                    check_docs.check_pages([page], root=self.tmp_path, evidence_manifest=bad_manifest)

    def test_missing_evidence_manifest_fails_closed_for_research_evidence(self):
        page = self.tmp_path / "examples/mirroropd/docs/report.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("# Report\n\n[legacy](../research-evidence/exp1/data.json)\n", encoding="utf-8")
        counts, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(counts["unavailable_evidence"], 0)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing evidence manifest", errors[0])
        self.assertIn("data.json", errors[0])

    def test_explicit_root_never_consults_live_root(self):
        page = self.tmp_path / "examples/mirroropd/docs/report.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("# Report\n\n[external](../../../../wandb-logs/run.json)\n", encoding="utf-8")
        with mock.patch.object(check_docs, "ROOT", Path("/nonexistent/live/repo")):
            counts, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(errors, [])
        self.assertEqual(counts["unavailable_evidence"], 1)

        page.write_text("# Report\n\n[run](../../../runs/exp.json)\n", encoding="utf-8")
        with mock.patch.object(check_docs, "ROOT", Path("/nonexistent/live/repo")):
            _, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(len(errors), 1)
        self.assertIn("research-evidence", errors[0])

    def test_pipeline_negative_signal_returncode_is_never_treated_as_success(self):
        self.assertEqual(pipeline._normalize_returncode(0), 0)
        self.assertEqual(pipeline._normalize_returncode(-9), 137)
        self.assertEqual(pipeline._normalize_returncode(2), 2)
        doc = self.tmp_path / "examples/mirroropd/README.md"
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text("# Readme\n", encoding="utf-8")
        with (
            mock.patch.object(pipeline, "format_paths", return_value=-9),
            mock.patch.object(pipeline, "lint_paths", return_value=0),
            mock.patch.object(check_docs, "check_pages", return_value=({"pages": 1}, [])),
            mock.patch.object(contracts, "check", return_value=([], [])),
        ):
            self.assertEqual(pipeline.check(self.tmp_path), 137)

    def test_html_link_line_numbers_mirroropd_store_and_active_doc_retired_scanner(self):
        # 1. HTML link error reports real line number (not line 1) and mirroropd_store is an allowed external root.
        page = self.tmp_path / "examples/mirroropd/docs/infra/guide.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            "# Guide\n\n"
            "[store](../../../../../mirroropd_store/models/exp/metrics.json)\n\n"
            '<a href="missing_html_target.md">Broken HTML</a>\n',
            encoding="utf-8",
        )
        counts, errors = check_docs.check_pages([page], root=self.tmp_path)
        self.assertEqual(counts["unavailable_evidence"], 1)
        self.assertEqual(len(errors), 1)
        self.assertIn(f"{page}:5:", errors[0])

        # 2. Active docs/infra/ and docs/settings/ flag retired scripts/paths in backticks & bash blocks,
        #    while skipping archive/ and ff7b2ecd0:-annotated lines.
        infra_doc = self.tmp_path / "examples/mirroropd/docs/infra/launch.md"
        infra_doc.write_text(
            "# Launch\n\n"
            "Use `run_math_opd_ablation_fsdp2.sh` or `local_venv.py`.\n"
            "Historical commit `ff7b2ecd0:examples/mirroropd/launchers/run_task.py` is allowed.\n"
            "```bash\n"
            "bash run_math_validation_fsdp2.sh\n"
            "# ff7b2ecd0: research/legacy/old.py\n"
            "```\n",
            encoding="utf-8",
        )
        _, infra_errors = check_docs.check_pages([infra_doc], root=self.tmp_path)
        joined = "\n".join(infra_errors)
        self.assertIn(f"{infra_doc}:3:", joined)
        self.assertIn("run_math_opd_ablation_fsdp2.sh", joined)
        self.assertIn("local_venv.py", joined)
        self.assertIn(f"{infra_doc}:6:", joined)
        self.assertIn("run_math_validation_fsdp2.sh", joined)
        self.assertNotIn("run_task.py", joined)
        self.assertNotIn("research/legacy/", joined)

        settings_doc = self.tmp_path / "examples/mirroropd/docs/settings/env.md"
        settings_doc.parent.mkdir(parents=True, exist_ok=True)
        settings_doc.write_text("# Env\n\nBad `assets.paths` and `file:///tmp/x`.\n", encoding="utf-8")
        _, settings_errors = check_docs.check_pages([settings_doc], root=self.tmp_path)
        self.assertEqual(len(settings_errors), 2)

        archive_doc = self.tmp_path / "examples/mirroropd/docs/infra/archive/old.md"
        archive_doc.parent.mkdir(parents=True, exist_ok=True)
        archive_doc.write_text("# Old\n\n`run_task.py` and `local_venv.py`\n", encoding="utf-8")
        _, archive_errors = check_docs.check_pages([archive_doc], root=self.tmp_path)
        self.assertEqual(archive_errors, [])


if __name__ == "__main__":
    unittest.main()
