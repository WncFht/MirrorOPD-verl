# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate signed stopping, diagnostic gradient neutrality and immutable traces."""

import numpy as np
import pytest
import torch

from examples.mirroropd.research.studies.rkl_optimizers.teacher_student_sources import stopping
from examples.mirroropd.research.studies.rkl_optimizers.teacher_student_trace import TraceHead, save_trace


def test_positive_teacher_source_path_only_triggers_absolute_boundary():
    sums = np.array([1.0, 2.0, 3.0, -3.0])
    assert stopping(sums, 2) == (4, True)
    assert stopping(sums, 2, True) == (3, True)
    assert stopping(sums, 4, True) == (4, False)


def test_absolute_token_increments_accumulate_without_cancellation():
    sums = np.array([2.0, 0.0, 2.0, 0.0])
    assert stopping(sums, 3, True) == (4, False)
    assert stopping(sums, 3, cumulative_absolute=True) == (2, True)


def test_trace_head_uses_real_current_weights_without_changing_training_gradient():
    hidden = torch.tensor([[1.0, 2.0]], requires_grad=True)
    weight = torch.tensor([[2.0, 1.0], [-1.0, 1.0]], requires_grad=True)
    observed = []

    def head(h, *, full_vocab_callback):
        return full_vocab_callback(h, weight)

    @torch.no_grad()
    def capture(h, w):
        observed.append((h @ w.T).log_softmax(-1).clone())

    loss = lambda h, w: (h @ w.T).square().sum()  # noqa: E731
    baseline = head(hidden, full_vocab_callback=loss)
    expected = torch.autograd.grad(baseline, (hidden, weight))
    actual = TraceHead(head, capture)(hidden, full_vocab_callback=loss)
    for a, b in zip(torch.autograd.grad(actual, (hidden, weight)), expected, strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(observed[0], (hidden @ weight.T).log_softmax(-1))
    assert not observed[0].requires_grad


def test_trace_keeps_current_separate_from_behavior_and_rejects_conflicts(tmp_path):
    arrays = dict(
        response_token_ids=np.array([1, 2]),
        teacher_logprob=np.array([-1.0, -1.0]),
        teacher_legal_logprob=np.array([-1.0, -1.0]),
        current_logprob=np.array([-2.0, -3.0]),
        current_legal_logprob=np.array([-2.0, -3.0]),
        behavior_logprob=np.array([-4.0, -4.0]),
    )
    path = tmp_path / "trace.npz"
    save_trace(path, arrays)
    save_trace(path, arrays)
    with np.load(path) as d:
        np.testing.assert_array_equal(np.cumsum(d["teacher_logprob"] - d["current_logprob"]), [1, 3])
    with pytest.raises(ValueError, match="Conflicting"):
        save_trace(path, arrays | dict(current_logprob=np.array([-3.0, -3.0])))


def test_finite_stop_requires_both_banks_and_records_guardian_reclaim(monkeypatch, tmp_path):
    from examples.mirroropd.research.studies.rkl_optimizers import stop_after_readout as module

    cancelled, writes, manifest_reads = [], {}, []

    def read(path):
        if path.name == "manifest.json":
            manifest_reads.append(path)
            if len(manifest_reads) == 1:
                return None
            return dict(
                status="complete",
                metadata=dict(
                    metrics={
                        "eval/rkl_256_64/public_initial/all/valid_rows": 256,
                        "eval/rkl_256_64/public_teacher/all/valid_rows": 64,
                    }
                ),
            )
        return dict(state="running")

    monkeypatch.setattr(module, "state_root", lambda: tmp_path)
    monkeypatch.setattr(module, "campaign_receipt", lambda _: dict(job_id="owned"))
    monkeypatch.setattr(module, "read", read)
    monkeypatch.setattr(module, "guardian_status", lambda _: {})
    monkeypatch.setattr(
        module,
        "job_status",
        lambda _: dict(
            state="running", executions=[dict(state="running")], occupancy_restored=True, reclaim_seconds=18.0
        ),
    )
    monkeypatch.setattr(module, "hq", lambda *args: cancelled.append(args[-1]))
    monkeypatch.setattr(module, "wait_job", lambda *_: None)
    monkeypatch.setattr(module, "write", lambda path, value: writes.update({path.name: value}))
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    module.run(tmp_path, "current", "owned", 160)
    assert cancelled == ["owned"]
    assert writes["stop-at-update.json"]["occupancy_restored"]
    assert writes["stop-at-update.json"]["target"] == 160
