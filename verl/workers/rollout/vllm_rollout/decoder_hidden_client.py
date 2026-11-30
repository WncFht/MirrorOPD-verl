# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit local probe transport for bounded decoder-hidden chunks.

The worker owns GPU buffers; this client owns detached CPU exports. Request
aliases are registered by the actual input processor, never inferred from ID
suffixes. This adapter does not claim to be a production GPU transport.
"""

import io

import torch


class DecoderHiddenClient:
    def __init__(self, engine):
        self.engine = engine
        self.aliases = {}
        assign = engine.input_processor.assign_request_id

        def register(request):
            assign(request)
            self.aliases[request.request_id] = request.external_req_id

        engine.input_processor.assign_request_id = register

    async def configure(self, capacity):
        return await self.engine.collective_rpc(
            "configure_hidden_capture", kwargs=dict(max_tokens=capacity, probe_rows=0)
        )

    async def enable(self, enabled):
        await self.engine.collective_rpc("set_hidden_capture", kwargs=dict(enabled=enabled))

    async def drain(self):
        blobs = await self.engine.collective_rpc("drain_hidden_capture_bytes", kwargs=dict(compact=True))
        if len(blobs) != 1:
            raise ValueError("Decoder hidden client requires exactly one TP1/PP1 worker")
        payload = torch.load(io.BytesIO(blobs[0]), weights_only=True)
        for row in payload["records"]:
            row["internal_request_ids"] = row["request_ids"]
            row["request_ids"] = [self.aliases[key] for key in row["internal_request_ids"]]
        return payload


def align_chunk(payloads, *, owner, prompt_length, offset, actions):
    """Consume exactly one chunk from a wave's owned CPU exports.

    Mutating the lookup releases consumed hidden views after the caller's score
    RPC finishes. Unknown, duplicate, stale and mismatched actions fail closed.
    """
    rows = []
    for index, action in enumerate(actions, prompt_length + offset):
        key = owner, index
        if key not in payloads:
            raise ValueError(f"Missing decoder hidden at {key}")
        actual, hidden = payloads.pop(key)
        if actual != action:
            raise ValueError(f"Decoder hidden/action mismatch at {key}")
        rows.append(hidden)
    if not rows:
        raise ValueError("Decoder hidden chunk cannot be empty")
    return torch.stack(rows)


def index_wave(payloads):
    lookup = {}
    for payload in payloads:
        for row in payload["records"]:
            if "buffers" in payload:
                start, stop = row["span"]
                buffers = payload["buffers"]
                positions = buffers["positions"][start:stop].tolist()
                actions, hidden_rows = buffers["actions"][start:stop], buffers["hidden"][start:stop]
            else:
                positions, actions, hidden_rows = row["action_positions"], row["actions"], row["hidden"]
            for owner, position, action, hidden in zip(
                row["request_ids"], positions, actions, hidden_rows, strict=True
            ):
                key = owner, position
                if key in lookup:
                    raise ValueError(f"Duplicate decoder hidden at {key}")
                lookup[key] = (int(action[0]), hidden)
    return lookup
