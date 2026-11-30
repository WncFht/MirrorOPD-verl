# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Ownership, chunk offsets and artifact boundaries without loading a model."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client

import pytest
import torch

from examples.mirroropd.benchmarks.common.transport import authkey, initialize_transport
from examples.mirroropd.benchmarks.gpu_scheduling.harness.trial import trial
from verl.workers.rollout.vllm_rollout.decoder_hidden_client import align_chunk, index_wave


def test_tensor_storage_rpc_between_independent_interpreters(tmp_path):
    initialize_transport(create=True)
    socket = str(tmp_path / "rpc.sock")
    ready = tmp_path / "ready"
    script = """
import sys
from pathlib import Path
import torch
from multiprocessing.connection import Listener
from examples.mirroropd.benchmarks.common.transport import authkey, initialize_transport
initialize_transport()
with Listener(sys.argv[1], authkey=authkey()) as listener:
    Path(sys.argv[2]).touch()
    with listener.accept() as connection:
        value = connection.recv()
        connection.send(value + 1)
        assert connection.recv() == 'released'
"""
    child = subprocess.Popen([sys.executable, "-c", script, socket, str(ready)], env=dict(os.environ))
    try:
        deadline = time.monotonic() + 90
        while not ready.exists():
            assert child.poll() is None, "Independent Tensor RPC worker exited before accepting"
            assert time.monotonic() < deadline, "Independent Tensor RPC worker did not become ready"
            time.sleep(0.05)
        with Client(socket, authkey=authkey()) as connection:
            connection.send(torch.arange(8, dtype=torch.bfloat16).reshape(2, 4))
            assert connection.poll(30), "Independent Tensor RPC worker did not return shared storage"
            actual = connection.recv()
            assert actual.dtype == torch.bfloat16
            assert torch.equal(actual, torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 4))
            connection.send("released")
        assert child.wait(timeout=30) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def payload(owner, position):
    return dict(
        records=[
            dict(
                request_ids=[owner, owner],
                action_positions=[position, position + 1],
                actions=torch.tensor([[3], [4]]),
                hidden=torch.ones(2, 3),
            )
        ]
    )


def test_position_and_owner_checks_reject_duplicates_stale_and_wrong_actions():
    p = payload("owner", 5)
    with pytest.raises(ValueError, match="Duplicate"):
        index_wave([p, p])
    with pytest.raises(ValueError, match="Missing"):
        align_chunk(index_wave([p]), owner="other", prompt_length=5, offset=0, actions=[3, 4])
    with pytest.raises(ValueError, match="mismatch"):
        align_chunk(index_wave([p]), owner="owner", prompt_length=5, offset=0, actions=[9, 4])
    lookup = index_wave([p])
    hidden = align_chunk(lookup, owner="owner", prompt_length=3, offset=2, actions=[3, 4])
    assert not lookup and hidden.shape == (2, 3)


def test_round_transport_handles_chunks_without_serializing_hidden_in_json(tmp_path):
    class Clients:
        def __init__(self):
            self.pending = {}
            self.pool = ThreadPoolExecutor(max_workers=16)

        def all(self, ranks, command):
            return list(self.pool.map(lambda rank: self.call(rank, command), ranks))

        def call(self, rank, command):
            op = command["op"]
            if op == "configure":
                return dict(activation_seconds=0)
            if op == "generate":
                self.pending[rank] = payload(command["session_id"], len(command["prefix"]))
                return dict(tokens=[3, 4], sampled_logprobs=[0, 0], finish_reason="length")
            if op == "drain_decoder_hidden":
                return self.pending.pop(rank, dict(records=[]))
            if op == "score_batch":
                now = time.time()
                for row in command["rows"]:
                    assert row["decoder_hidden"].shape == (2, 3)
                return [
                    dict(
                        id=r["id"],
                        offset=r["offset"],
                        values=[[0.0] * 8] * 2,
                        decision=dict(cumulative=0, stopped=False),
                        forwarded_tokens=2,
                        started=now,
                        ended=now,
                        gpu=rank,
                    )
                    for r in command["rows"]
                ]
            return {}

    clients = Clients()
    config = dict(
        name="capture",
        placement="resident_round",
        teacher_count=8,
        teacher_ranks=list(range(8)),
        rollout_ranks=list(range(8)),
        score_cache=True,
        stats_mode="paired",
        cap=4,
        chunk=2,
        budget=None,
        temperature=1.0,
        reuse_decoder_hidden=True,
        native_session=True,
        score_batch_size=2,
    )
    try:
        trial(clients, config, [[1, 2], [1, 2]], tmp_path / "capture")
    finally:
        clients.pool.shutdown(wait=True)
    summary = json.loads((tmp_path / "capture/summary.json").read_text())
    assert summary["generated_tokens"] == summary["retained_tokens"] == 8
    assert len(json.loads((tmp_path / "capture/scores.json").read_text())) == 4
    assert not clients.pending
    assert summary["student_statistics_source"] == "decoder_hidden_fp32_head"
    trajectories = json.loads((tmp_path / "capture/trajectories.json").read_text())
    assert all("decoder_hidden" not in row for row in trajectories)
