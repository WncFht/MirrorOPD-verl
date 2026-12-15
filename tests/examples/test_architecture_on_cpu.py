# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Architectural guardrail tests enforcing one-way dependencies, no literal secrets, and unified paths."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import re
from pathlib import Path

from examples.mirroropd.paths import MIRROROPD_ROOT

LIVE_HQ_ALLOWLIST = {
    "tools/run_vanish_vs_tv_u240.py",
    "tools/run_remaining_queue_u160.py",
    "tools/run_math5_n32_eval.py",
    "tools/run_ood3_eval.py",
}


# Frozen live scripts may retain existing credentials; any byte change invalidates the exemption.
LIVE_SOURCE_DIGESTS = {
    "tools/run_math5_n32_eval.py": "300785d03e35a7104d0f2f43b6c77f02c6473c344624213232162ce510a2631d",
    "tools/run_ood3_eval.py": "2fb9e134eeaa987b5290f1d8e725b97b7fec4ab4d6b569d6a78b928710159ee3",
    "tools/run_remaining_queue_u160.py": "3138362da78b3de03580a00bcadc41c027efbcbf7c70ef255ad4f2b785a31bde",
    "tools/run_vanish_vs_tv_u240.py": "4e34c6d5b27bf8a1d8d4b496512cb654e4c9bdc387561bab43e5c2631b5a724f",
}


def _iter_py_files(subdir: str) -> list[Path]:
    root = MIRROROPD_ROOT / subdir
    return [p for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts and "node_modules" not in p.parts]


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = "examples.mirroropd." + ".".join(path.relative_to(MIRROROPD_ROOT).parts[:-1])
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


def test_one_way_dependency_dag() -> None:
    violations: list[str] = []

    for p in _iter_py_files("launchers"):
        rel = p.relative_to(MIRROROPD_ROOT).as_posix()
        for mod in _imported_modules(p):
            if mod.startswith(("examples.mirroropd.research", "examples.mirroropd.tools")):
                violations.append(f"{rel} imports {mod}")

    for p in _iter_py_files("tools"):
        rel = p.relative_to(MIRROROPD_ROOT).as_posix()
        if rel in LIVE_HQ_ALLOWLIST:
            continue
        for mod in _imported_modules(p):
            if mod.startswith("examples.mirroropd.research.studies"):
                violations.append(f"{rel} imports {mod}")

    for p in _iter_py_files("research/studies"):
        rel = p.relative_to(MIRROROPD_ROOT).as_posix()
        for mod in _imported_modules(p):
            if mod.startswith("examples.mirroropd.tools") and not mod.startswith(
                "examples.mirroropd.tools.maintenance"
            ):
                violations.append(f"{rel} imports {mod}")

    assert not violations, "One-way dependency violations:\n" + "\n".join(violations)


def test_no_literal_swanlab_keys_in_source() -> None:
    pattern = re.compile(r"SWANLAB_API_KEY[^\n]{0,40}[A-Za-z0-9]{16,}")
    offenders: list[str] = []
    for sub in ("launchers", "tools", "research"):
        for p in _iter_py_files(sub):
            rel = p.relative_to(MIRROROPD_ROOT).as_posix()
            text = p.read_text(encoding="utf-8", errors="ignore")
            for idx, line in enumerate(text.splitlines(), 1):
                if pattern.search(line) and "load_swanlab_key" not in line and "REDACTED" not in line:
                    if (
                        rel not in LIVE_SOURCE_DIGESTS
                        or hashlib.sha256(p.read_bytes()).hexdigest() != LIVE_SOURCE_DIGESTS[rel]
                    ):
                        offenders.append(f"{rel}:{idx}")
    assert not offenders, "Literal SWANLAB_API_KEY found:\n" + "\n".join(offenders)


def test_no_parents_index_in_canonical_packages() -> None:
    offenders: list[str] = []
    for pkg in ("launchers", "research/studies/coherence_plateau", "research/studies/rollout_sources/prefix_fusion"):
        for p in _iter_py_files(pkg):
            rel = p.relative_to(MIRROROPD_ROOT).as_posix()
            text = p.read_text(encoding="utf-8", errors="ignore")
            if ".parents[" in text:
                offenders.append(rel)
    assert not offenders, "Hardcoded .parents[N] found in canonical packages:\n" + "\n".join(offenders)


def test_live_callback_exports_and_retained_consumers():
    from examples.mirroropd.research.studies.rkl_optimizers import reuse_compare

    assert callable(reuse_compare.KeepModelSnapshots) and callable(reuse_compare.PerInnerReadout)
    required = {
        "launchers.checkpoint_accuracy": ("pin",),
        "research.studies.rollout_sources.prefix_fusion.callback": ("ScientificReadout",),
        "research.studies.reuse_budget.teacher_student_sources": ("stopping",),
        "research.studies.reuse_budget.teacher_behavior_length": ("first_crossing",),
        "research.studies.rkl_optimizers.topk_matched_sweep": ("bind_runtime_source",),
        "research.studies.rkl_optimizers.training_surprisal": (),
        "benchmarks.profile.native_evaluation": ("NativeRKLProbe",),
        "benchmarks.profile.audit_fixed_rkl": ("audit", "mean_rkl"),
    }
    for module, members in required.items():
        loaded = importlib.import_module("examples.mirroropd." + module)
        for member in members:
            assert hasattr(loaded, member), (module, member)


def test_curated_commands_are_executable():
    from examples.mirroropd.research.__main__ import CURATED_COMMANDS, commands

    assert set(CURATED_COMMANDS) <= commands().keys()


def test_nested_fusion_code_identity():
    from examples.mirroropd.research.studies.rollout_sources.prefix_fusion.fresh import code_identity

    assert all(len(digest) == 64 for digest in code_identity().values())


def test_monograph_uses_migrated_store(monkeypatch, tmp_path):
    from examples.mirroropd.research.studies.coherence_plateau import plot_coherence_monograph_figures as plot

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    analysis = tmp_path / "analyses/grand_coherence_suite/results.json"
    analysis.parent.mkdir(parents=True)
    analysis.write_text("{}")
    assert plot._resolve_analysis("grand-coherence-suite-20261209/results.json") == analysis
    evaluation = tmp_path / "models/p0b-warmup/evals/u240/ood3/scores.jsonl"
    evaluation.parent.mkdir(parents=True)
    evaluation.write_text("")
    assert plot._resolve_model_eval("eval-math5-n32-20261210/p0b-warmup-u240-ood3/results/scores.jsonl") == evaluation
    native = tmp_path / "models/arm1a/evals/u160/math5_n32/metrics.json"
    native.parent.mkdir(parents=True)
    native.write_text("{}")
    assert plot._resolve_model_eval("eval-math5-n32-20261210/arm1a-u160/results/metrics.json") == native
