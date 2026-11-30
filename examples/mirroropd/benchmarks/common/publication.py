# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Format authored result blocks without depending on campaign execution."""

import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=16)
def canonical_block(block, document):
    formatter = Path(__file__).resolve().parents[2] / "tools/maintenance/format.cjs"
    script = (
        "let s='';process.stdin.on('data',x=>s+=x);"
        "process.stdin.on('end',async()=>process.stdout.write("
        "await require(process.argv[1]).format(s,process.argv[2])));"
    )
    return subprocess.run(
        ["node", "-e", script, str(formatter), str(document)],
        input=block,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
