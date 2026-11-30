# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact-only alignment experiment: one bulk gather instead of token views.

Each owner stays on one decoder replica within a wave. CPU export storage is
owned by the payload and remains live through the resulting score RPC. This
changes transport indexing only; positions and sampled actions still fail closed.
"""

import torch


def index_wave(payloads):
    lookup, owners = {}, {}
    for payload in payloads:
        buffers = payload["buffers"]
        if buffers is None:
            if payload["records"] or payload.get("tokens", 0):
                raise ValueError("Compact hidden records have no backing storage")
            continue
        hidden = buffers["hidden"]
        positions = buffers["positions"].reshape(-1).tolist()
        actions = buffers["actions"].reshape(-1).tolist()
        if len(hidden) != len(positions) or len(hidden) != len(actions):
            raise ValueError("Compact hidden buffers have unequal token counts")
        if hidden.ndim != 2 or hidden.device.type != "cpu":
            raise ValueError("Bulk alignment requires owned CPU export storage")
        cursor = 0
        for row in payload["records"]:
            start, stop = row["span"]
            if not cursor == start <= stop <= len(hidden) or stop - start != len(row["request_ids"]):
                raise ValueError("Compact hidden record has an invalid span")
            cursor = stop
            for index, owner in enumerate(row["request_ids"], start):
                if owner in owners and owners[owner] is not hidden:
                    raise ValueError("An owner moved decoder replicas within the same wave")
                owners[owner] = hidden
                key = owner, positions[index]
                if key in lookup:
                    raise ValueError(f"Duplicate decoder hidden at {key}")
                lookup[key] = (actions[index], hidden, index)
        if cursor != len(hidden):
            raise ValueError("Compact hidden records do not cover the export")
    return lookup


def align_chunk(payloads, *, owner, prompt_length, offset, actions):
    if not actions:
        raise ValueError("Decoder hidden chunk cannot be empty")
    buffer, indices = None, []
    for position, action in enumerate(actions, prompt_length + offset):
        key = owner, position
        if key not in payloads:
            raise ValueError(f"Missing decoder hidden at {key}")
        actual, hidden, index = payloads.pop(key)
        if action != actual:
            raise ValueError(f"Decoder hidden/action mismatch at {key}")
        if buffer is not None and buffer is not hidden:
            raise ValueError("A chunk spans multiple decoder storage owners")
        buffer = hidden
        indices.append(index)
    return buffer.index_select(0, torch.tensor(indices, dtype=torch.int64))
