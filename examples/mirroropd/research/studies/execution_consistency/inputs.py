# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Load saved action histories and check the generating policy version."""

import torch

from .paths import RUN


def load_rows(outer):
    payload = torch.load(RUN / f"rollouts/outer-{outer:03d}.pt", map_location="cpu", weights_only=False)
    fields = payload["fields"]
    rows = []
    for i, tag in enumerate(payload["tags"]):
        if tag.get("is_padding"):
            continue
        if tag["min_global_steps"] != outer - 1 or tag["max_global_steps"] != outer - 1:
            raise ValueError("Mixed or unexpected behavior weight version")
        prompt = fields["prompts"][i].tolist()
        response = fields["responses"][i].tolist()
        mask = fields["response_mask"][i].tolist()
        rows.append(
            dict(
                id=f"{outer}:{i}",
                source_id=f"{outer}:{i}",
                prompt_ids=prompt,
                response_ids=response,
                response_mask=mask,
                behavior=fields["rollout_log_probs"][i][fields["response_mask"][i].bool()].clone(),
            )
        )
    if len(rows) != 64:
        raise ValueError("Original rollout batch is incomplete")
    return rows
