# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Global architectural guardrails for the active examples/mirroropd package tree."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from examples.mirroropd.paths import MIRROROPD_ROOT, REPO_ROOT
from examples.mirroropd.research.__main__ import CURATED_COMMANDS as _CURATED_COMMANDS

_SKIP_TOP_DIRS = frozenset({"docs", ".agents", "research-evidence", "outputs", "__pycache__"})
_SKIP_ANY_DIRS = frozenset({"__pycache__", "node_modules", ".pytest_cache", ".ruff_cache", ".mypy_cache"})

# Three distinct layers intentionally expose their own domain-scoped policy.py module.
_ALLOWED_DUPLICATE_BASENAMES: dict[str, frozenset[str]] = {
    "policy.py": frozenset(
        {
            "launchers/policy.py",
            "research/studies/diagnostics/policy.py",
            "tools/maintenance/policy.py",
        }
    ),
}

# Upstream MIT-adapted maintenance helpers carry DeepSeek MIT headers (see check_license.py).
_MIT_MAINTENANCE_FILES = frozenset(
    {
        "tools/maintenance/doc_checks.py",
        "tools/maintenance/notes_guard.py",
    }
)

_ACTIVE_STUDIES = ("offline_fkl", "coherence_plateau", "diagnostics")

_RETIRED_FQNS = (
    "examples.mirroropd.assets.paths",
    "examples/mirroropd/rewards/reward.py",
    "TrainingSurprisalReadout",
    "NativeRKLProbe",
    "ScientificReadout",
)

_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|wandb_v1_[A-Za-z0-9]{20,})\b"
)
_SECRET_LINE_RE = re.compile(
    r"(?:SWANLAB_API_KEY|WANDB_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|HF_TOKEN)"
    r"\s*(?:=|:)\s*['\"][A-Za-z0-9_\-]{16,}['\"]"
)
_SECRET_KEY_NAMES = frozenset(
    {
        "SWANLAB_API_KEY",
        "WANDB_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
    }
)
_SECRET_PLACEHOLDERS = frozenset({"REDACTED", "[REDACTED]", "DUMMY", "TEST", "EXAMPLE"})


def _iter_active_py_files() -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(MIRROROPD_ROOT):
        rel_dir = Path(dirpath).relative_to(MIRROROPD_ROOT)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if name not in _SKIP_ANY_DIRS and not (rel_dir == Path(".") and name in _SKIP_TOP_DIRS)
        ]
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                files.append(Path(dirpath) / filename)
    return files


def _imported_and_referenced_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel_parts = path.relative_to(MIRROROPD_ROOT).parts[:-1]
    package = "examples.mirroropd" + ("" if not rel_parts else "." + ".".join(rel_parts))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            module = importlib.util.resolve_name(module, package) if node.level else module
            mods.append(module)
            mods.extend(module + "." + alias.name for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("examples.mirroropd.") and re.fullmatch(r"[A-Za-z_0-9.]+", node.value):
                mods.append(node.value)
    return mods


def _matches_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _forbidden_prefixes(rel: str) -> tuple[str, ...]:
    if rel == "paths.py" or rel.startswith("assets/"):
        return (
            "examples.mirroropd.launchers",
            "examples.mirroropd.tools",
            "examples.mirroropd.research",
            "examples.mirroropd.benchmarks",
        )
    if rel.startswith("launchers/"):
        return (
            "examples.mirroropd.tools",
            "examples.mirroropd.research",
            "examples.mirroropd.benchmarks",
        )
    if rel.startswith("tools/maintenance/"):
        return (
            "examples.mirroropd.launchers",
            "examples.mirroropd.research",
            "examples.mirroropd.benchmarks",
        )
    if rel.startswith("research/core/"):
        return (
            "examples.mirroropd.research.runtime",
            "examples.mirroropd.research.backends",
            "examples.mirroropd.research.studies",
            "examples.mirroropd.benchmarks",
            "examples.mirroropd.tools",
        )
    if rel.startswith("research/runtime/"):
        return (
            "examples.mirroropd.research.backends",
            "examples.mirroropd.research.studies",
            "examples.mirroropd.benchmarks",
            "examples.mirroropd.tools",
        )
    if rel.startswith("research/backends/"):
        return (
            "examples.mirroropd.research.studies",
            "examples.mirroropd.benchmarks",
            "examples.mirroropd.tools",
        )
    if rel.startswith("research/studies/"):
        parts = Path(rel).parts
        if len(parts) >= 3 and parts[2] in _ACTIVE_STUDIES:
            study = parts[2]
            other_studies = tuple(f"examples.mirroropd.research.studies.{s}" for s in _ACTIVE_STUDIES if s != study)
            return (*other_studies, "examples.mirroropd.benchmarks", "examples.mirroropd.tools")
        return ("examples.mirroropd.benchmarks", "examples.mirroropd.tools")
    if rel.startswith("research/"):
        return ("examples.mirroropd.benchmarks", "examples.mirroropd.tools")
    if rel.startswith("benchmarks/"):
        return ("examples.mirroropd.tools",)
    return ()


def _find_literal_secrets(source: str) -> list[int]:
    """Return 1-based line numbers containing literal API keys or secrets (never env-var lookups)."""
    hits: set[int] = set()
    for lineno, line in enumerate(source.splitlines(), 1):
        if _SECRET_LINE_RE.search(line) and "REDACTED" not in line and "load_swanlab_key" not in line:
            hits.add(lineno)

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SECRET_PREFIX_RE.search(node.value):
                hits.add(node.lineno)
        elif (
            isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ):
            val = node.value.value.strip()
            if len(val) >= 16 and val.upper() not in _SECRET_PLACEHOLDERS and " " not in val:
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.upper() in _SECRET_KEY_NAMES:
                        hits.add(node.lineno)
                    elif (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.slice, ast.Constant)
                        and isinstance(target.slice.value, str)
                        and target.slice.value.upper() in _SECRET_KEY_NAMES
                    ):
                        hits.add(node.lineno)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and k.value.upper() in _SECRET_KEY_NAMES
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, str)
                ):
                    val = v.value.strip()
                    if len(val) >= 16 and val.upper() not in _SECRET_PLACEHOLDERS and " " not in val:
                        hits.add(v.lineno)
    return sorted(hits)


# ---------------------------------------------------------------------------
# Guardrail 1: Strict 4-layer one-way dependency DAG
# ---------------------------------------------------------------------------


def test_guardrail_1_strict_four_layer_one_way_dag() -> None:
    violations: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        forbidden = _forbidden_prefixes(rel)
        if not forbidden:
            continue
        for mod in _imported_and_referenced_modules(path):
            if any(_matches_prefix(mod, prefix) for prefix in forbidden):
                violations.append(f"{rel} -> {mod}")
    assert not violations, "Four-layer DAG violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# Guardrail 2: Zero .parents[ outside paths.py
# ---------------------------------------------------------------------------


def test_guardrail_2_no_parents_index_outside_paths_py() -> None:
    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        if rel == "paths.py":
            continue
        if ".parents[" in path.read_text(encoding="utf-8"):
            offenders.append(rel)
    assert not offenders, "Hardcoded .parents[N] outside paths.py:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 3: Zero hardcoded /mnt/ paths
# ---------------------------------------------------------------------------


def test_guardrail_3_no_hardcoded_mnt_paths() -> None:
    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "/mnt/" in line:
                offenders.append(f"{rel}:{lineno}")
    assert not offenders, "Hardcoded /mnt/ path found:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 4: Zero sys.path mutation
# ---------------------------------------------------------------------------


def test_guardrail_4_no_sys_path_mutation() -> None:
    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "sys.path.insert" in line or "sys.path.append" in line:
                offenders.append(f"{rel}:{lineno}")
    assert not offenders, "sys.path mutation found:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 5: Zero literal secrets / API keys
# ---------------------------------------------------------------------------


def test_guardrail_5_no_literal_secrets_or_api_keys() -> None:
    # Self-check: detector catches literal keys while allowing runtime env lookups.
    assert _find_literal_secrets('SWANLAB_API_KEY = "abcd1234efgh5678ijkl"\n') == [1]
    assert _find_literal_secrets('env = {"SWANLAB_API_KEY": "abcd1234efgh5678ijkl"}\n') == [1]
    assert _find_literal_secrets('key = os.environ.get("SWANLAB_API_KEY", "").strip()\n') == []

    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno in _find_literal_secrets(path.read_text(encoding="utf-8")):
            offenders.append(f"{rel}:{lineno}")
    assert not offenders, "Literal API key/secret found:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 6: No duplicate Python module basenames
# ---------------------------------------------------------------------------


def test_guardrail_6_no_duplicate_module_basenames() -> None:
    by_basename: dict[str, list[str]] = defaultdict(list)
    for path in _iter_active_py_files():
        if path.name in {"__init__.py", "__main__.py"}:
            continue
        by_basename[path.name].append(path.relative_to(MIRROROPD_ROOT).as_posix())

    duplicates = {
        name: sorted(paths)
        for name, paths in by_basename.items()
        if len(paths) > 1 and set(paths) != _ALLOWED_DUPLICATE_BASENAMES.get(name)
    }
    assert not duplicates, f"Duplicate module basenames found: {duplicates}"


# ---------------------------------------------------------------------------
# Guardrail 7: Hydra / callback policy whitelist & zero retired FQN references
# ---------------------------------------------------------------------------


def test_guardrail_7_hydra_callback_policy_whitelist_and_no_retired_fqns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from examples.mirroropd.launchers.policy import (
        COORDINATOR_TARGET,
        PER_INNER_TARGET,
        validate_run_policy,
    )

    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    def _formal_cfg(target: str, extra_eval: dict | None = None) -> dict:
        evaluation = {
            "_target_": target,
            "output": str(store / "models/exp/eval"),
            "bootstrap": str(store / "models/exp/bootstrap"),
            "datasets": [
                {
                    "name": "math500",
                    "domain": "math",
                    "path": str(store / "models/exp/math500.parquet"),
                    "verifier": "math",
                    "n": 1,
                    "protocol": "public",
                    "panel_ids": ["q0"],
                }
            ],
            "protocols": {"public": {"temperature": 1.0, "max_new_tokens": 512, "prompt_limit": 256}},
            "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
        }
        if extra_eval:
            evaluation.update(extra_eval)
        return {
            "trainer": {
                "use_v1": True,
                "logger": ["console", "swanlab"],
                "default_local_dir": str(store / "models/exp/ckpts"),
                "rollout_data_dir": str(store / "models/exp/rollouts"),
                "evaluation": evaluation,
            }
        }

    # Accepted formal evaluation targets.
    validate_run_policy(_formal_cfg(COORDINATOR_TARGET), mode="formal", env={"SWANLAB_MODE": "cloud"})
    validate_run_policy(_formal_cfg(PER_INNER_TARGET), mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Retired PerInnerReadout options rejected.
    with pytest.raises(ValueError, match="compact_panel"):
        validate_run_policy(
            _formal_cfg(PER_INNER_TARGET, {"compact_panel": True}),
            mode="formal",
            env={"SWANLAB_MODE": "cloud"},
        )
    with pytest.raises(ValueError, match="branch_start_update"):
        validate_run_policy(
            _formal_cfg(PER_INNER_TARGET, {"branch_start_update": 10}),
            mode="formal",
            env={"SWANLAB_MODE": "cloud"},
        )

    # Retired callback targets and non-whitelisted FQNs rejected.
    for retired_target in (
        "examples.mirroropd.research.studies.rkl_optimizers.training_surprisal.TrainingSurprisalReadout",
        "examples.mirroropd.benchmarks.profile.native_evaluation.NativeRKLProbe",
        "examples.mirroropd.research.studies.rollout_sources.prefix_fusion.callback.ScientificReadout",
        "examples.mirroropd.assets.paths.rollout_model_path",
        "examples/mirroropd/rewards/reward.py",
    ):
        with pytest.raises(ValueError, match="trainer.evaluation._target_"):
            validate_run_policy(_formal_cfg(retired_target), mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Zero AST imports or literal strings referencing retired FQNs across active source files.
    stale_refs: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            candidates: list[str] = []
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                candidates = [mod, *(f"{mod}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                candidates = [node.value]
            for text in candidates:
                for retired in _RETIRED_FQNS:
                    if retired in text:
                        stale_refs.append(f"{rel}:{getattr(node, 'lineno', 0)} -> {retired}")
    assert not stale_refs, "Retired FQN references remain in active source:\n" + "\n".join(stale_refs)


# ---------------------------------------------------------------------------
# Guardrail 8: AST-resolved intra-mirroropd imports, CURATED_COMMANDS, stdlib CLI
# ---------------------------------------------------------------------------


def _collect_top_level_exports(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in stmts:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        names.add(sub.id)
        elif isinstance(node, ast.If):
            names |= _collect_top_level_exports(node.body)
            names |= _collect_top_level_exports(node.orelse)
        elif isinstance(node, ast.Try):
            names |= _collect_top_level_exports(node.body)
            for handler in node.handlers:
                names |= _collect_top_level_exports(handler.body)
            names |= _collect_top_level_exports(node.orelse)
            names |= _collect_top_level_exports(node.finalbody)
        elif isinstance(node, ast.With | ast.AsyncWith):
            names |= _collect_top_level_exports(node.body)
    return names


def _dotted_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_attr_name(node.value)
        if parent is not None:
            return f"{parent}.{node.attr}"
    return None


def _function_arg_names(args: ast.arguments) -> set[str]:
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _find_unresolved_intra_package_imports(
    trees: dict[str, tuple[str, ast.Module]],
    exports: dict[str, set[str]],
    *,
    prefix: str = "examples.mirroropd",
) -> list[tuple[str, int, str]]:
    failures: list[tuple[str, int, str]] = []

    def _resolve_import_node(
        mod_name: str,
        pkg_name: str,
        node: ast.Import | ast.ImportFrom,
        aliases: dict[str, str],
        bare_imports: set[str],
    ) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = alias.name
                if not _matches_prefix(target, prefix):
                    continue
                if target not in exports:
                    failures.append((mod_name, node.lineno, f"import {target}"))
                elif alias.asname:
                    aliases[alias.asname] = target
                else:
                    bare_imports.add(target)
            return

        raw_mod = ("." * node.level) + (node.module or "")
        try:
            target_mod = importlib.util.resolve_name(raw_mod, pkg_name) if node.level else raw_mod
        except ValueError as exc:
            failures.append((mod_name, node.lineno, f"from {raw_mod} import ... ({exc})"))
            return
        if not _matches_prefix(target_mod, prefix):
            return
        if target_mod not in exports:
            failures.append((mod_name, node.lineno, f"from {target_mod} import ..."))
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            child = f"{target_mod}.{alias.name}"
            if child in exports:
                aliases[alias.asname or alias.name] = child
            elif alias.name not in exports[target_mod]:
                failures.append((mod_name, node.lineno, f"from {target_mod} import {alias.name}"))

    def _walk_scope(
        mod_name: str,
        pkg_name: str,
        stmts: list[ast.stmt],
        parent_aliases: dict[str, str],
        parent_bare: set[str],
    ) -> None:
        aliases = dict(parent_aliases)
        bare_imports = set(parent_bare)

        def _collect_scope_imports(body: list[ast.stmt]) -> None:
            for stmt in body:
                if isinstance(stmt, ast.Import | ast.ImportFrom):
                    _resolve_import_node(mod_name, pkg_name, stmt, aliases, bare_imports)
                elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    continue
                else:
                    for child in ast.iter_child_nodes(stmt):
                        if isinstance(child, ast.stmt):
                            _collect_scope_imports([child])
                        elif isinstance(child, ast.excepthandler):
                            _collect_scope_imports(child.body)
                        elif isinstance(child, ast.match_case):
                            _collect_scope_imports(child.body)

        _collect_scope_imports(stmts)

        def _visit_expr(expr: ast.AST) -> None:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Attribute):
                    if isinstance(sub.value, ast.Name):
                        owner = aliases.get(sub.value.id)
                        if owner and sub.attr not in exports[owner] and f"{owner}.{sub.attr}" not in exports:
                            failures.append((mod_name, sub.lineno, f"{owner}.{sub.attr}"))
                    else:
                        dotted = _dotted_attr_name(sub.value)
                        if (
                            dotted in bare_imports
                            and sub.attr not in exports[dotted]
                            and f"{dotted}.{sub.attr}" not in exports
                        ):
                            failures.append((mod_name, sub.lineno, f"{dotted}.{sub.attr}"))

        def _visit_stmt(stmt: ast.stmt) -> None:
            if isinstance(stmt, ast.Import | ast.ImportFrom):
                return
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                for dec in stmt.decorator_list:
                    _visit_expr(dec)
                for default in (*stmt.args.defaults, *(d for d in stmt.args.kw_defaults if d is not None)):
                    _visit_expr(default)
                if stmt.returns is not None:
                    _visit_expr(stmt.returns)
                child_aliases = {k: v for k, v in aliases.items() if k not in _function_arg_names(stmt.args)}
                _walk_scope(mod_name, pkg_name, stmt.body, child_aliases, bare_imports)
                return
            if isinstance(stmt, ast.ClassDef):
                for expr in (*stmt.decorator_list, *stmt.bases, *(kw.value for kw in stmt.keywords)):
                    _visit_expr(expr)
                _walk_scope(mod_name, pkg_name, stmt.body, aliases, bare_imports)
                return
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    _visit_stmt(child)
                elif isinstance(child, ast.excepthandler):
                    if child.type is not None:
                        _visit_expr(child.type)
                    for inner in child.body:
                        _visit_stmt(inner)
                elif isinstance(child, ast.match_case):
                    if child.guard is not None:
                        _visit_expr(child.guard)
                    for inner in child.body:
                        _visit_stmt(inner)
                else:
                    _visit_expr(child)

        for stmt in stmts:
            _visit_stmt(stmt)

    for mod_name, (pkg_name, tree) in trees.items():
        _walk_scope(mod_name, pkg_name, tree.body, {}, set())

    return failures


def test_guardrail_8_mirroropd_ast_imports_and_curated_commands() -> None:
    from examples.mirroropd.research.__main__ import CURATED_COMMANDS, commands

    assert len(CURATED_COMMANDS) >= 14
    assert len(CURATED_COMMANDS) == len(set(CURATED_COMMANDS))
    assert set(CURATED_COMMANDS) <= set(commands().keys())

    # Self-check: AST resolver catches dangling absolute, relative, and attribute references.
    probe_exports = {
        "examples.mirroropd": {"__path__"},
        "examples.mirroropd.alpha": {"ok_fn"},
        "examples.mirroropd.beta": {"__file__"},
    }
    probe_tree = ast.parse(
        "import examples.mirroropd.missing_mod\n"
        "from examples.mirroropd.alpha import ok_fn, missing_fn\n"
        "from . import alpha, nonexistent_sibling\n"
        "alpha.ok_fn()\n"
        "alpha.missing_attr()\n"
    )
    probe_failures = _find_unresolved_intra_package_imports(
        {"examples.mirroropd.beta": ("examples.mirroropd", probe_tree)},
        probe_exports,
    )
    assert len(probe_failures) == 4, f"Expected 4 synthetic import failures, got: {probe_failures}"

    trees: dict[str, tuple[str, ast.Module]] = {}
    exports: dict[str, set[str]] = {}
    for path in _iter_active_py_files():
        rel_parts = path.relative_to(REPO_ROOT).with_suffix("").parts
        is_init = rel_parts[-1] == "__init__"
        mod_name = ".".join(rel_parts[:-1] if is_init else rel_parts)
        pkg_name = mod_name if is_init else ".".join(rel_parts[:-1])
        tree = ast.parse(path.read_text(encoding="utf-8"))
        trees[mod_name] = (pkg_name, tree)
        exports[mod_name] = {"__file__", "__name__", "__doc__", "__path__", "__package__"} | _collect_top_level_exports(
            tree.body
        )

    # Register active namespace package directories (directories without __init__.py).
    for dirpath, dirnames, _ in os.walk(MIRROROPD_ROOT):
        rel_dir = Path(dirpath).relative_to(MIRROROPD_ROOT)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if name not in _SKIP_ANY_DIRS and not (rel_dir == Path(".") and name in _SKIP_TOP_DIRS)
        ]
        pkg_name = ".".join(Path(dirpath).relative_to(REPO_ROOT).parts)
        exports.setdefault(pkg_name, {"__path__", "__name__", "__package__"})

    failures = _find_unresolved_intra_package_imports(trees, exports)
    assert not failures, f"Unresolved intra-mirroropd imports/attributes: {failures}"


@pytest.mark.parametrize("command", [None, *_CURATED_COMMANDS])
def test_guardrail_8_stdlib_only_research_discovery_and_cli_help(command: str | None) -> None:
    args = [sys.executable, "-S", "-m", "examples.mirroropd.research"]
    if command is not None:
        args += [command, "--help"]
    result = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    if command is None:
        listed = set(result.stdout.splitlines())
        assert listed == set(_CURATED_COMMANDS)
    else:
        assert "usage:" in result.stdout.lower()


# ---------------------------------------------------------------------------
# Guardrail 9: SPDX license headers, zero legacy/ dirs, zero misplaced tests
# ---------------------------------------------------------------------------


def test_guardrail_9_spdx_headers_no_legacy_dirs_no_misplaced_tests() -> None:
    missing_license: list[str] = []
    misplaced_tests: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        header = "\n".join(path.read_text(encoding="utf-8").splitlines()[:15])
        if rel in _MIT_MAINTENANCE_FILES:
            if "SPDX-License-Identifier: MIT" not in header or "Copyright (c) 2026 DeepSeek" not in header:
                missing_license.append(rel)
        elif "SPDX-License-Identifier: Apache-2.0" not in header:
            missing_license.append(rel)
        if path.name.startswith("test_"):
            misplaced_tests.append(rel)

    legacy_dirs: list[str] = []
    for dirpath, dirnames, _ in os.walk(MIRROROPD_ROOT):
        rel_dir = Path(dirpath).relative_to(MIRROROPD_ROOT)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if name not in _SKIP_ANY_DIRS and not (rel_dir == Path(".") and name in _SKIP_TOP_DIRS)
        ]
        for name in dirnames:
            if name == "legacy":
                legacy_dirs.append((rel_dir / name).as_posix())

    assert not missing_license, "Missing SPDX license header:\n" + "\n".join(missing_license)
    assert not legacy_dirs, "Retired legacy/ directories found:\n" + "\n".join(legacy_dirs)
    assert not misplaced_tests, "Misplaced test_*.py files under examples/mirroropd/:\n" + "\n".join(misplaced_tests)
