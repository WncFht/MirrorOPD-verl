# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture ownership and bounded buffers using a fake runner, no model replay."""

import io
from types import SimpleNamespace

import pytest
import torch

from verl.workers.rollout.vllm_rollout.hidden_capture import HiddenCaptureExtension


def worker():
    class Model:
        def compute_logits(self, hidden):
            return hidden @ torch.eye(3)

    model = Model()

    def sample(hidden, batch, grammar):
        logits = model.compute_logits(hidden[batch.logits_indices])
        return (SimpleNamespace(sampled_token_ids=logits.argmax(-1)[:, None]), None, None)

    runner = SimpleNamespace(model=model, scheduler_config=SimpleNamespace(async_scheduling=False), sample=sample)
    w = HiddenCaptureExtension()
    w.model_runner = runner
    w.parallel_config = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    w.vllm_config = SimpleNamespace(speculative_config=None)
    return w


def step(w):
    hidden = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    batch = SimpleNamespace(
        req_ids=["a", "b"],
        num_reqs=2,
        num_draft_tokens=0,
        num_computed_prefill_tokens_np=[0, 0],
        num_scheduled_tokens=[9, 12],
        prefill_len_np=[10 if getattr(w, "discard_first", False) else 9, 12],
        positions=torch.tensor([8, 11]),
        logits_indices=torch.tensor([0, 1]),
    )
    return w.model_runner.sample(hidden, batch, None)[0]


def test_alignment_discard_and_lossless_drain():
    w = worker()
    w.configure_hidden_capture(max_tokens=4)
    step(w)
    assert w.drain_hidden_capture()["tokens"] == 0
    w.set_hidden_capture(True)
    result = step(w)
    w.discard_first = True
    step(w)
    payload = w.drain_hidden_capture()
    assert result.sampled_token_ids.tolist() == [[2], [0]]
    assert payload["tokens"] == 3 and payload["probe_rows"] == 3
    assert payload["reconstructed_logits_max_abs_error"] == 0
    assert payload["records"][0]["action_positions"] == [9, 12]
    assert payload["records"][1]["request_ids"] == ["b"]
    assert w.drain_hidden_capture()["tokens"] == 0


def test_capacity_and_unsupported_contract_fail_closed():
    w = worker()
    w.configure_hidden_capture(max_tokens=1)
    w.set_hidden_capture(True)
    with pytest.raises(BufferError, match="drain"):
        step(w)
    assert w.drain_hidden_capture()["tokens"] == 0
    with pytest.raises(ValueError, match="already installed"):
        w.configure_hidden_capture()
    w = worker()
    w.model_runner.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="synchronous"):
        w.configure_hidden_capture()


def test_rpc_envelope_preserves_tensor_dtype_and_alignment():
    w = worker()
    w.configure_hidden_capture(max_tokens=4)
    w.set_hidden_capture(True)
    step(w)
    result = torch.load(io.BytesIO(w.drain_hidden_capture_bytes()), weights_only=True)
    assert result["records"][0]["actions"].dtype == torch.int64
    assert result["records"][0]["actions"].tolist() == [[2], [0]]
    assert result["records"][0]["hidden"].shape == (2, 3)
    assert w.drain_hidden_capture()["tokens"] == 0


def test_bulk_export_owns_storage_across_buffer_reuse():
    w = worker()
    w.configure_hidden_capture(max_tokens=4)
    w.set_hidden_capture(True)
    step(w)
    exported = w.drain_hidden_capture()
    original = exported["records"][0]["hidden"].clone()
    w._hidden_capture["buffers"]["hidden"].fill_(99)
    assert torch.equal(exported["records"][0]["hidden"], original)
    step(w)
    assert w.drain_hidden_capture()["tokens"] == 2


def test_compact_envelope_keeps_three_owned_storages_for_multiple_decode_steps():
    from verl.workers.rollout.vllm_rollout.decoder_hidden_client import align_chunk, index_wave

    w = worker()
    w.configure_hidden_capture(max_tokens=4, probe_rows=0)
    w.set_hidden_capture(True)
    step(w)
    payload = torch.load(io.BytesIO(w.drain_hidden_capture_bytes(compact=True)), weights_only=True)
    assert set(payload["buffers"]) == {"hidden", "actions", "positions"}
    assert set(payload["records"][0]) == {"request_ids", "span"}
    lookup = index_wave([payload])
    aligned = align_chunk(lookup, owner="a", prompt_length=9, offset=0, actions=[2])
    w._hidden_capture["buffers"]["hidden"].fill_(99)
    assert torch.equal(aligned, torch.tensor([[1.0, 2.0, 3.0]]))
    assert set(lookup) == {("b", 12)}
