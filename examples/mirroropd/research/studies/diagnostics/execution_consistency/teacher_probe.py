# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cache the frozen teacher in a separate process without student BI overrides."""

import os

os.environ["VLLM_BATCH_INVARIANT"] = "0"

import torch
import yaml
from transformers import AutoModelForCausalLM

from .inputs import short_training_input
from .paths import KERNEL, RUN


def main():
    torch.set_num_threads(2)
    data = short_training_input()
    torch.save(data, KERNEL / "training-input.pt")
    config = yaml.safe_load((RUN / "config.yaml").read_text())
    path = config["distillation"]["teacher_models"]["teacher_model"]["model_path"]
    teacher = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
        )
        .cuda()
        .eval()
    )
    states = []
    with torch.no_grad():
        for row in data["rows"]:
            ids = torch.tensor(row["prompt_ids"] + row["response_ids"], device="cuda")[None]
            h = teacher.model(ids, use_cache=False).last_hidden_state[0]
            states.append(h[len(row["prompt_ids"]) - 1 : -1].cpu())
    hidden = torch.cat(states)
    weight = teacher.lm_head.weight.detach().cpu()
    if not torch.isfinite(hidden).all() or not torch.isfinite(weight).all():
        raise ValueError("Native isolated teacher is nonfinite")
    torch.save(dict(hidden=hidden, weight=weight, model=path), KERNEL / "frozen-teacher.pt")
    print("ISOLATED_TEACHER_COMPLETE", list(hidden.shape), flush=True)


if __name__ == "__main__":
    main()
