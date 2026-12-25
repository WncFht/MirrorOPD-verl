# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Global architectural guardrails for the active examples/mirroropd package tree."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from examples.mirroropd.paths import MIRROROPD_ROOT, REPO_ROOT
from examples.mirroropd.research.__main__ import CURATED_COMMANDS as _CURATED_COMMANDS
from tests.examples._helpers import formal_cfg

_STDLIB_ONLY_MODULES: tuple[str, ...] = (
    "examples.mirroropd.paths",
    "examples.mirroropd.assets.registry",
    "examples.mirroropd.launchers.runtime",
    "examples.mirroropd.launchers.policy",
    "examples.mirroropd.launchers.offline_data",
    "examples.mirroropd.launchers.offline_pool",
    "examples.mirroropd.launchers.offline_train",
    "examples.mirroropd.launchers.study_runner",
    "examples.mirroropd.research.core.io",
    "examples.mirroropd.research.core.artifacts",
    "examples.mirroropd.research.core.cache",
    "examples.mirroropd.research.core.statistics",
    "examples.mirroropd.research.core.plotting",
    "examples.mirroropd.research.runtime.source",
    "examples.mirroropd.research.runtime.worker_pool",
    "examples.mirroropd.research.backends.hf",
    "examples.mirroropd.research.backends.params",
    "examples.mirroropd.research.backends.vocab",
    "examples.mirroropd.research.backends.qwen3_jvp",
    "examples.mirroropd.research.backends.vllm_rollout",
    "examples.mirroropd.research.backends._vllm_worker",
    "examples.mirroropd.research.studies.coherence_plateau.coherence",
    "examples.mirroropd.research.studies.coherence_plateau.token_analysis",
    "examples.mirroropd.research.studies.coherence_plateau.optimizer_replay",
    "examples.mirroropd.research.studies.diagnostics.pipeline_analysis",
    "examples.mirroropd.research.studies.diagnostics.policy",
    "examples.mirroropd.research.studies.diagnostics.tables",
    "examples.mirroropd.research.studies.diagnostics.inventory",
    "examples.mirroropd.research.studies.diagnostics.logs",
    "examples.mirroropd.research.studies.diagnostics.raw_rollouts",
    "examples.mirroropd.research.studies.offline_fkl.p0_base_study",
    "examples.mirroropd.research.studies.offline_fkl.thinking_30b_study",
    "examples.mirroropd.research.studies.offline_fkl.plotting.__main__",
    "examples.mirroropd.research.studies.native_operators._constants",
    "examples.mirroropd.research.studies.native_operators._orchestration",
    "examples.mirroropd.research.studies.native_operators.stats",
    "examples.mirroropd.research.studies.native_operators.chord_analysis",
    "examples.mirroropd.research.studies.native_operators.operators",
    "examples.mirroropd.research.studies.native_operators.jvp_scoring",
    "examples.mirroropd.research.studies.native_operators.response_engine",
    "examples.mirroropd.research.studies.native_operators.pair_registry",
    "examples.mirroropd.research.studies.native_operators.stage_calibrate",
    "examples.mirroropd.research.studies.native_operators.stage_operators",
    "examples.mirroropd.research.studies.native_operators.stage_cross_eval",
    "examples.mirroropd.research.studies.native_operators.stage_response",
    "examples.mirroropd.research.studies.native_operators.stage_chord",
    "examples.mirroropd.research.studies.native_operators.run_study",
)
_HEAVY_TOP_LEVEL_MODULES = (
    "torch",
    "numpy",
    "triton",
    "transformers",
    "safetensors",
    "vllm",
    "matplotlib",
    "pandas",
    "wandb",
    "swanlab",
    "verl",
    "gpu_guard",
)
_PURE_NUMPY_NATIVE_OPERATOR_FILES = ("operators.py", "stats.py", "chord_analysis.py")
_BACKEND_NO_STUDY_CONSTANTS_FILES = (
    "research/backends/vocab.py",
    "research/backends/_vocab_triton.py",
    "research/backends/qwen3_jvp.py",
    "research/backends/_jvp_triton.py",
)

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

_RETIRED_FQNS = (
    "examples.mirroropd.assets.paths",
    "examples/mirroropd/rewards/reward.py",
    "TrainingSurprisalReadout",
    "NativeRKLProbe",
    "ScientificReadout",
)

_RETIRED_CONFIG_PATTERNS = (
    *_RETIRED_FQNS,
    "run_math_opd_ablation_fsdp2.sh",
    "run_math5_n32_eval.py",
    "run_task.py",
    "local_venv.py",
    "config_builder.py",
    "presets.py",
)

# Guardrail/doc-lint modules that intentionally enumerate retired script names to ban them.
_RETIRED_PATTERN_GUARD_FILES = frozenset(
    {
        "tools/maintenance/check_docs.py",
        "research/runtime/source.py",
    }
)

_HARDCODED_HOST_PATH_RE = re.compile(r"(?:^|[^A-Za-z0-9_./])(?:/mnt/|/root/|/home/)")

_SECRET_PREFIX_RE = re.compile(
    r"\b(?:"
    r"sk-proj-[A-Za-z0-9_\-]{20,}"
    r"|sk-ant-[A-Za-z0-9_\-]{20,}"
    r"|sk-[A-Za-z0-9]{20,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|wandb_v1_[A-Za-z0-9]{20,}"
    r")\b"
)
_SECRET_LINE_RE = re.compile(
    r"(?:SWANLAB_API_KEY|WANDB_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|HF_TOKEN)"
    r"\s*(?:=|:)\s*(['\"])([A-Za-z0-9_\-]{16,})\1"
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


def _discover_studies() -> tuple[str, ...]:
    studies_root = MIRROROPD_ROOT / "research" / "studies"
    return tuple(
        sorted(
            p.name
            for p in studies_root.iterdir()
            if p.is_dir() and p.name not in _SKIP_ANY_DIRS and not p.name.startswith((".", "_"))
        )
    )


def _iter_active_files(suffixes: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(MIRROROPD_ROOT):
        rel_dir = Path(dirpath).relative_to(MIRROROPD_ROOT)
        dirnames[:] = [
            name
            for name in sorted(dirnames)
            if name not in _SKIP_ANY_DIRS and not (rel_dir == Path(".") and name in _SKIP_TOP_DIRS)
        ]
        for filename in sorted(filenames):
            if filename.endswith(suffixes):
                files.append(Path(dirpath) / filename)
    return files


def _iter_active_py_files() -> list[Path]:
    return _iter_active_files((".py",))


def _iter_active_config_files() -> list[Path]:
    return _iter_active_files((".yaml", ".yml", ".sh", ".toml"))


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


def _forbidden_prefixes(rel: str, studies: tuple[str, ...]) -> tuple[str, ...]:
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
    if rel.startswith("tools/"):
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
        if len(parts) >= 3 and parts[2] in studies:
            study = parts[2]
            other_studies = tuple(f"examples.mirroropd.research.studies.{s}" for s in studies if s != study)
            return (*other_studies, "examples.mirroropd.benchmarks", "examples.mirroropd.tools")
        return ("examples.mirroropd.benchmarks", "examples.mirroropd.tools")
    if rel.startswith("research/"):
        return ("examples.mirroropd.benchmarks", "examples.mirroropd.tools")
    if rel.startswith("benchmarks/"):
        return ("examples.mirroropd.tools",)
    return ()


def _find_sys_path_mutations(source: str) -> list[int]:
    """Return 1-based line numbers performing any sys.path mutation."""
    tree = ast.parse(source)
    sys_aliases: set[str] = {"sys"}
    path_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sys":
                    sys_aliases.add(alias.asname or "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                if alias.name == "path":
                    path_aliases.add(alias.asname or "path")

    def _is_sys_path(expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == "path"
            and isinstance(expr.value, ast.Name)
            and expr.value.id in sys_aliases
        ) or (isinstance(expr, ast.Name) and expr.id in path_aliases)

    hits: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if _is_sys_path(node.func.value) and node.func.attr in {
                "insert",
                "append",
                "extend",
                "__iadd__",
                "__setitem__",
            }:
                hits.add(node.lineno)
        elif isinstance(node, ast.AugAssign) and _is_sys_path(node.target):
            hits.add(node.lineno)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if _is_sys_path(target) or (isinstance(target, ast.Subscript) and _is_sys_path(target.value)):
                    hits.add(node.lineno)
    return sorted(hits)


def _is_literal_secret_value(raw: str) -> bool:
    val = raw.strip()
    return len(val) >= 16 and val.upper() not in _SECRET_PLACEHOLDERS and " " not in val


def _find_literal_secrets(source: str) -> list[int]:
    """Return 1-based line numbers containing literal API keys or secrets (never env-var lookups)."""
    hits: set[int] = set()
    for lineno, line in enumerate(source.splitlines(), 1):
        for match in _SECRET_LINE_RE.finditer(line):
            if _is_literal_secret_value(match.group(2)):
                hits.add(lineno)

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SECRET_PREFIX_RE.search(node.value):
                hits.add(node.lineno)
        elif (
            isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ):
            if _is_literal_secret_value(node.value.value):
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
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and _is_literal_secret_value(node.value.value)
        ):
            target = node.target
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
                    and _is_literal_secret_value(v.value)
                ):
                    hits.add(v.lineno)
        elif (
            isinstance(node, ast.keyword)
            and node.arg
            and node.arg.upper() in _SECRET_KEY_NAMES
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and _is_literal_secret_value(node.value.value)
        ):
            hits.add(node.value.lineno)
    return sorted(hits)


def _find_retired_config_refs(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for pattern in _RETIRED_CONFIG_PATTERNS:
            if pattern in line:
                hits.append((lineno, pattern))
    return hits


# ---------------------------------------------------------------------------
# Guardrail 1: Strict 4-layer one-way dependency DAG
# ---------------------------------------------------------------------------


def test_guardrail_1_strict_four_layer_one_way_dag() -> None:
    studies = _discover_studies()
    assert len(studies) >= 3, f"Expected >=3 active studies, discovered: {studies}"
    violations: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        forbidden = _forbidden_prefixes(rel, studies)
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
# Guardrail 3: Zero hardcoded /mnt/, /root/, or /home/ paths
# ---------------------------------------------------------------------------


def test_guardrail_3_no_hardcoded_mnt_paths() -> None:
    assert _HARDCODED_HOST_PATH_RE.search('p = "/mnt/data/run"')
    assert _HARDCODED_HOST_PATH_RE.search('p = "/root/.cache"')
    assert _HARDCODED_HOST_PATH_RE.search('p = "/home/user/repo"')
    assert not _HARDCODED_HOST_PATH_RE.search("Refuses system/home/workspace roots")

    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _HARDCODED_HOST_PATH_RE.search(line):
                offenders.append(f"{rel}:{lineno}")
    assert not offenders, "Hardcoded /mnt/, /root/, or /home/ path found:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 4: Zero sys.path mutation
# ---------------------------------------------------------------------------


def test_guardrail_4_no_sys_path_mutation() -> None:
    probe = (
        "import sys\n"
        "sys.path.insert(0, 'a')\n"
        "sys.path.append('b')\n"
        "sys.path.extend(['c'])\n"
        "sys.path += ['d']\n"
        "sys.path[0:0] = ['e']\n"
        "_ = len(sys.path)\n"
    )
    assert _find_sys_path_mutations(probe) == [2, 3, 4, 5, 6]

    offenders: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno in _find_sys_path_mutations(path.read_text(encoding="utf-8")):
            offenders.append(f"{rel}:{lineno}")
    assert not offenders, "sys.path mutation found:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# Guardrail 5: Zero literal secrets / API keys
# ---------------------------------------------------------------------------


def test_guardrail_5_no_literal_secrets_or_api_keys() -> None:
    # Self-check: detector catches literal keys, prefixes, kwargs, and comment-bypass attempts.
    assert _find_literal_secrets('SWANLAB_API_KEY = "abcd1234efgh5678ijkl"\n') == [1]
    assert _find_literal_secrets('SWANLAB_API_KEY: str = "abcd1234efgh5678ijkl"\n') == [1]
    assert _find_literal_secrets('SWANLAB_API_KEY = "abcd1234efgh5678ijkl"  # REDACTED\n') == [1]
    assert _find_literal_secrets('env = {"SWANLAB_API_KEY": "abcd1234efgh5678ijkl"}\n') == [1]
    assert _find_literal_secrets('login(WANDB_API_KEY="abcd1234efgh5678ijkl")\n') == [1]
    assert _find_literal_secrets('k = "sk-proj-abcdefghijklmnopqrstuvwx"\n') == [1]
    assert _find_literal_secrets('k = "sk-ant-abcdefghijklmnopqrstuvwx"\n') == [1]
    assert _find_literal_secrets('k = "github_pat_1234567890abcdefghij"\n') == [1]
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

    def _cfg(target: str, extra_eval: dict | None = None) -> dict:
        return formal_cfg(store, target=target, extra_eval=extra_eval, exp_subdir=True)

    # Accepted formal evaluation targets.
    validate_run_policy(_cfg(COORDINATOR_TARGET), mode="formal", env={"SWANLAB_MODE": "cloud"})
    validate_run_policy(_cfg(PER_INNER_TARGET), mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Retired PerInnerReadout options rejected.
    with pytest.raises(ValueError, match="compact_panel"):
        validate_run_policy(
            _cfg(PER_INNER_TARGET, {"compact_panel": True}),
            mode="formal",
            env={"SWANLAB_MODE": "cloud"},
        )
    with pytest.raises(ValueError, match="branch_start_update"):
        validate_run_policy(
            _cfg(PER_INNER_TARGET, {"branch_start_update": 10}),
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
            validate_run_policy(_cfg(retired_target), mode="formal", env={"SWANLAB_MODE": "cloud"})

    # Zero AST imports or literal strings referencing retired FQNs / deleted scripts across active source files.
    stale_refs: list[str] = []
    for path in _iter_active_py_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        patterns = _RETIRED_FQNS if rel in _RETIRED_PATTERN_GUARD_FILES else _RETIRED_CONFIG_PATTERNS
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
                for retired in patterns:
                    if retired in text:
                        stale_refs.append(f"{rel}:{getattr(node, 'lineno', 0)} -> {retired}")

    # Active .yaml/.yml/.sh/.toml config/script files must also be free of retired targets/scripts.
    assert _find_retired_config_refs("_target_: examples.mirroropd.assets.paths\npython run_task.py\n") == [
        (1, "examples.mirroropd.assets.paths"),
        (2, "run_task.py"),
    ]
    for path in _iter_active_config_files():
        rel = path.relative_to(MIRROROPD_ROOT).as_posix()
        for lineno, retired in _find_retired_config_refs(path.read_text(encoding="utf-8")):
            stale_refs.append(f"{rel}:{lineno} -> {retired}")
    assert not stale_refs, "Retired FQN/script references remain in active source/configs:\n" + "\n".join(stale_refs)


# ---------------------------------------------------------------------------
# Guardrail 8: AST-resolved intra-mirroropd imports, CURATED_COMMANDS, stdlib CLI
# ---------------------------------------------------------------------------


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        _dotted_attr_name(test) == "typing.TYPE_CHECKING"
    )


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
            if not _is_type_checking_guard(node.test):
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

    assert len(CURATED_COMMANDS) >= 13
    assert len(CURATED_COMMANDS) == len(set(CURATED_COMMANDS))
    assert set(CURATED_COMMANDS) <= set(commands().keys())

    # Self-check: AST resolver catches dangling refs and ignores TYPE_CHECKING-only imports as runtime exports.
    tc_tree = ast.parse(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from examples.mirroropd.alpha import TypeOnly\n"
        "def ok_fn(): ...\n"
    )
    assert "TypeOnly" not in _collect_top_level_exports(tc_tree.body)
    assert "ok_fn" in _collect_top_level_exports(tc_tree.body)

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


def test_guardrail_8_batch_stdlib_only_imports_and_module_hygiene() -> None:
    """Single-subprocess python3 -S batch check for all stdlib-only modules + zero-torch AST guard."""
    script = (
        "import importlib, json, sys\n"
        "mods = json.loads(sys.argv[1])\n"
        "heavy_set = set(json.loads(sys.argv[2]))\n"
        "for mod in mods:\n"
        "    importlib.import_module(mod)\n"
        "leaked = sorted(heavy_set & set(sys.modules))\n"
        "assert not leaked, f'Heavy top-level imports leaked: {leaked}'\n"
        "print(f'STDLIB_OK:{len(mods)}')\n"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": ""}
    for exe in (sys.executable, "python3"):
        res = subprocess.run(
            [exe, "-S", "-c", script, json.dumps(_STDLIB_ONLY_MODULES), json.dumps(_HEAVY_TOP_LEVEL_MODULES)],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"{exe} -S batch import failed:\n{res.stderr}"
        assert res.stdout.strip() == f"STDLIB_OK:{len(_STDLIB_ONLY_MODULES)}"

    # Verify native_operators pure-numpy analysis modules contain ZERO torch/cuda imports anywhere in AST.
    native_ops_dir = MIRROROPD_ROOT / "research" / "studies" / "native_operators"
    torch_violations: list[str] = []
    for filename in _PURE_NUMPY_NATIVE_OPERATOR_FILES:
        tree = ast.parse((native_ops_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("torch", "cuda")):
                        torch_violations.append(f"{filename}:{node.lineno} -> {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("torch", "cuda")):
                torch_violations.append(f"{filename}:{node.lineno} -> {node.module}")
    assert not torch_violations, "Forbidden torch/cuda import in pure-numpy module:\n" + "\n".join(torch_violations)

    # Verify vocab/JVP backends carry no gpu_guard or hardcoded study token IDs, and coherence_plateau
    # never imports launchers.eval directly.
    for rel in _BACKEND_NO_STUDY_CONSTANTS_FILES:
        src = (MIRROROPD_ROOT / rel).read_text(encoding="utf-8")
        for token in ("gpu_guard", "151643", "151645"):
            assert token not in src, f"Forbidden token {token!r} found in {rel}"
    for cp_file in sorted((MIRROROPD_ROOT / "research" / "studies" / "coherence_plateau").glob("*.py")):
        for mod in _imported_and_referenced_modules(cp_file):
            assert "launchers.eval" not in mod, f"Direct launchers.eval import in {cp_file.name}: {mod}"


def test_guardrail_8_stdlib_only_research_discovery_and_cli_help() -> None:
    """Batch-verify research CLI discovery, curated commands, and offline_fkl subcommands under python3 -S."""
    from examples.mirroropd.research.__main__ import commands

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": ""}
    res_default = subprocess.run(
        ["python3", "-S", "-m", "examples.mirroropd.research"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_default.returncode == 0, res_default.stderr
    listed = [line for line in res_default.stdout.splitlines() if line.strip() and not line.startswith("#")]
    assert set(listed) == set(_CURATED_COMMANDS)
    assert "--all" in res_default.stdout

    res_all = subprocess.run(
        ["python3", "-S", "-m", "examples.mirroropd.research", "--all"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_all.returncode == 0, res_all.stderr
    assert set(res_all.stdout.splitlines()) == set(commands().keys())

    # Batch all --help checks inside a single python3 -S subprocess to avoid 20+ process startups.
    cli_checks: list[list[str]] = [[cmd, "--help"] for cmd in _CURATED_COMMANDS]
    for sub in ("calibrate", "operators", "cross-eval", "response", "scan-chord"):
        cli_checks.append(["native_operators.run_study", sub, "--help"])
    batch_help_script = (
        "import contextlib, io, json, runpy, sys\n"
        "for argv in json.loads(sys.argv[1]):\n"
        "    buf = io.StringIO()\n"
        "    sys.argv = ['examples.mirroropd.research', *argv]\n"
        "    with contextlib.redirect_stdout(buf):\n"
        "        try:\n"
        "            runpy.run_module('examples.mirroropd.research', run_name='__main__')\n"
        "        except SystemExit as exc:\n"
        "            assert exc.code in (0, None), f'{argv} exited {exc.code}'\n"
        "    out = buf.getvalue()\n"
        "    assert 'usage:' in out.lower(), f'Missing usage in {argv}: {out[:120]!r}'\n"
        "    if argv == ['offline_fkl.p0_base_study', '--help']:\n"
        "        assert 'prepare-runs' in out and 'list' in out\n"
        "    if argv == ['offline_fkl.thinking_30b_study', '--help']:\n"
        "        assert 'submit-offline' in out and 'submit-online' in out\n"
        "    if argv == ['diagnostics.raw_rollouts', '--help']:\n"
        "        assert '--runs' in out and '--out-json' in out\n"
        "print('HELP_OK')\n"
    )
    res_help = subprocess.run(
        ["python3", "-S", "-c", batch_help_script, json.dumps(cli_checks)],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_help.returncode == 0, f"Batch CLI --help failed:\n{res_help.stderr}"
    assert res_help.stdout.strip() == "HELP_OK"


def test_guardrail_8_all_discovered_research_commands_import_cleanly() -> None:
    from examples.mirroropd.research.__main__ import commands

    all_cmds = commands()
    extra_mods = sorted(mod for name, mod in all_cmds.items() if name not in _CURATED_COMMANDS)
    assert len(extra_mods) == 6, f"Expected 6 canonical figure commands, found {len(extra_mods)}: {extra_mods}"
    script = "import importlib, json, sys\nfor mod in json.loads(sys.argv[1]):\n    importlib.import_module(mod)\n"
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(extra_mods)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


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

    tests_root = REPO_ROOT / "tests" / "examples"
    for path in sorted(tests_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        header = "\n".join(path.read_text(encoding="utf-8").splitlines()[:15])
        if "SPDX-License-Identifier: Apache-2.0" not in header:
            missing_license.append(path.relative_to(REPO_ROOT).as_posix())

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
