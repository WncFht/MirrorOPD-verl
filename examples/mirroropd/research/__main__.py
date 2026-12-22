# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""List or run research commands without importing model backends for discovery."""

import argparse
import ast
import runpy
import sys
from pathlib import Path

CURATED_COMMANDS = (
    "offline_fkl.run_study",
    "offline_fkl.p0_runs",
    "offline_fkl.generate_teacher",
    "offline_fkl.train_fkl",
    "offline_fkl.tree_coverage_probe",
    "offline_fkl.opd_scaling_predictor",
    "coherence_plateau.coherence",
    "coherence_plateau.token_analysis",
    "coherence_plateau.optimizer_replay",
    "diagnostics.pipeline_analysis",
    "diagnostics.policy",
    "diagnostics.tables",
    "diagnostics.inventory",
    "diagnostics.logs",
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
    for folder in ("studies",):
        result.update(_discover_folder(root, folder))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="List all discoverable commands, including offline_fkl.plotting.* scripts",
    )
    parser.add_argument("command", nargs="?", help="Dotted command name; omit to list commands")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    all_cmds = commands()
    if args.command is None:
        curated = [name for name in CURATED_COMMANDS if name in all_cmds]
        extras = sorted(name for name in all_cmds if name not in CURATED_COMMANDS)
        if args.all:
            print("\n".join([*curated, *extras]))
        else:
            print("\n".join(curated))
            if extras:
                print(
                    f"\n# +{len(extras)} additional commands (offline_fkl.plotting.*); "
                    f"pass --all to list all {len(all_cmds)}"
                )
        return
    if args.command not in all_cmds:
        parser.error(f"Unknown command {args.command!r}; omit command or pass --all to list available commands")
    previous = sys.argv
    try:
        sys.argv = [all_cmds[args.command], *args.arguments]
        runpy.run_module(all_cmds[args.command], run_name="__main__")
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
