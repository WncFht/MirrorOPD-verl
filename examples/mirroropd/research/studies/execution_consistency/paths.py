# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Input and output locations supplied by the diagnostic command."""

import os
from pathlib import Path

RUN = Path(os.environ["TIM_RUN"])
OUTPUT = Path(os.environ["TIM_OUTPUT"])
KERNEL = OUTPUT / "kernel-investigation"
CHECKPOINT = int(os.environ.get("TIM_CHECKPOINT", "30"))
ROLLOUT = int(os.environ.get("TIM_ROLLOUT", str(CHECKPOINT + 1)))
WORLD_SIZE = int(os.environ.get("TIM_WORLD_SIZE", "8"))
MODEL = Path(os.environ.get("TIM_MODEL", str(KERNEL / f"checkpoint{CHECKPOINT}-bf16")))
