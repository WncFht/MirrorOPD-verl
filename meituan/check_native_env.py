# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the current native environment without reserving or initializing a GPU."""

import importlib
import json
import sys
from importlib.metadata import version


def main():
    packages = (
        "vllm",
        "torch",
        "transformers",
        "flash-attn",
        "ray",
        "TransferQueue",
        "liger-kernel",
        "math-verify",
        "latex2sympy2-extended",
    )
    versions = {name: version(name) for name in packages}
    if versions["vllm"] != "0.28.0":
        raise RuntimeError(f"Requires vLLM 0.28.0; installed {versions['vllm']}")
    for module in (
        "vllm._C_stable_libtorch",
        "flash_attn",
        "verl.utils.fsdp_utils",
        "verl.utils.reward_score.one_shot_opd.math",
    ):
        importlib.import_module(module)
    import verl

    print(json.dumps(dict(python=sys.executable, source=verl.__file__, packages=versions), indent=2))


if __name__ == "__main__":
    main()
