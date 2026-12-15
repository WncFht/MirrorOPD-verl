# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""List or run research commands without importing model backends for discovery."""

import argparse
import ast
import runpy
import sys
from pathlib import Path

CURATED_COMMANDS = (
    "coherence_plateau.coherence_probe",
    "coherence_plateau.token_coherence_probe",
    "coherence_plateau.single_outer_coherence_probe",
    "coherence_plateau.batch_weighting_probe",
    "coherence_plateau.plateau_token_anatomy",
    "coherence_plateau.pregen_rollout_cache",
    "coherence_plateau.plot_coherence_monograph_figures",
    "coherence_plateau.loss_dynamics.pipeline",
    "learning_signal.prefix_is_report",
    "learning_signal.off_policy.branch_probe",
    "learning_signal.weighted_targets.analyze_e84",
    "reuse_budget.reuse_compare",
    "reuse_budget.reuse_report",
    "reuse_budget.reuse_monitor",
    "reuse_budget.reuse_panel",
    "reuse_budget.prefix_signal_report",
    "rollout_sources.capability_filter.analyze_filter_study",
    "teacher_transfer.fixed_transfer",
    "teacher_transfer.cross_batch.long_batch_transfer",
    "teacher_transfer.cross_batch.analyze_long_batch_transfer",
    "teacher_transfer.optimizer_geometry",
    "teacher_transfer.optimizer_geometry_report",
    "diagnostics.execution_consistency",
    "diagnostics.production.plot_policy_run",
    "diagnostics.production.refresh_tables",
    "state_analysis.oneshot_state_coverage",
    "checks.objectives.verify_fixed_prefix",
)


def _discover_folder(root: Path, folder: str) -> dict[str, str]:
    result = {}
    base = root / folder
    if not base.exists():
        return result
    for path in sorted(base.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not any(
            isinstance(node, ast.If) and ast.unparse(node.test) in {"__name__ == '__main__'", "'__main__' == __name__"}
            for node in tree.body
        ):
            continue
        parts = path.relative_to(root).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__main__" else parts)
        name = module.removeprefix("studies.")
        result[name] = f"examples.mirroropd.research.{module}"
    return result


def commands() -> dict[str, str]:
    """Discover executable modules from source; no registry or backend imports."""
    root = Path(__file__).parent
    result: dict[str, str] = {}
    for folder in ("studies", "state_analysis", "checks"):
        result.update(_discover_folder(root, folder))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", help="Dotted command name; omit to list commands")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    all_cmds = commands()
    if args.command is None:
        active = [name for name in CURATED_COMMANDS if name in all_cmds]
        print("\n".join(active))
        return
    if args.command not in all_cmds:
        parser.error(f"Unknown command {args.command!r}; omit command to list available commands")
    previous = sys.argv
    try:
        sys.argv = [all_cmds[args.command], *args.arguments]
        runpy.run_module(all_cmds[args.command], run_name="__main__")
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
