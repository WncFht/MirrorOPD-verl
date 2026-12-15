# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize one audited BF16 inference snapshot; no GPU allocation."""

import shutil

import torch
from safetensors.torch import save_file

from .native import merge
from .paths import RUN


def main():
    torch.set_num_threads(2)
    from .paths import CHECKPOINT, MODEL

    output = MODEL
    output.mkdir(exist_ok=True)
    source = RUN / f"checkpoints/global_step_{CHECKPOINT}/actor/huggingface"
    for path in source.iterdir():
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt"):
            shutil.copy2(path, output / path.name)
    state = merge(CHECKPOINT)
    if not torch.equal(state["lm_head.weight"], state["model.embed_tokens.weight"]):
        raise ValueError("Tied embedding and head differ in checkpoint")
    state.pop("lm_head.weight")
    for name, value in state.items():
        value = value.bfloat16().contiguous()
        state[name] = value
    save_file(state, output / "model.safetensors", metadata={"format": "pt"})
    print("CPU_EXPORT_COMPLETE", len(state), sum(v.numel() for v in state.values()), flush=True)
