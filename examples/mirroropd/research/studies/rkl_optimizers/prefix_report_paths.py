# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep published structured evidence separate from prose and figures."""

from pathlib import Path

DOC = Path(__file__).resolve().parents[5] / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"


def evidence_directory(output):
    """Map this report's figure directories to data; retain arbitrary CLI outputs."""
    output = Path(output).resolve()
    if output == DOC:
        target = DOC / "data"
    elif output.is_relative_to(DOC / "figures"):
        target = DOC / "data" / output.relative_to(DOC / "figures")
    else:
        target = output
    target.mkdir(parents=True, exist_ok=True)
    return target
