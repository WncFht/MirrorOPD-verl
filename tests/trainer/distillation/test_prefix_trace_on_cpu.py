# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from verl.trainer.distillation.prefix_trace import optimizer_progress, record_prefix_trace


def test_native_step_exclusive_scan_and_recompute(tmp_path):
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter])
    optimizer.state[parameter] = {"step": torch.tensor(160.0)}
    batch = {"input_ids": torch.tensor([[7, 8, 1, 2, 3]]), "responses": torch.tensor([[1, 2, 3]])}
    current = torch.tensor([-1.0, -2.0, -1000.0])
    behavior = torch.tensor([-1.5, -1.0, -1.0])
    weights = torch.exp(torch.tensor([0.0, 0.5, -0.5], dtype=torch.float64) * 0.25).float()
    kwargs = dict(
        optimizer=optimizer,
        micro_batch=batch,
        current=current,
        behavior=behavior,
        counts=[3],
        weights=weights,
        alpha=0.25,
    )
    record_prefix_trace(tmp_path, **kwargs)
    record_prefix_trace(tmp_path, **kwargs)
    paths = list((tmp_path / "before-update-000160").glob("*.npz"))
    assert len(paths) == 1
    with np.load(paths[0]) as data:
        np.testing.assert_array_equal(data["log_omega"], [0.0, 0.5, -0.5])
        assert data["terminal_log_omega"] == -999.5
        assert data["optimizer_step_before"] == 160
        assert data["log_omega"].dtype == np.float64
        assert data["current_logprob"].dtype == np.float32
    static = list((tmp_path / "rollout").glob("*.npz"))
    assert len(static) == 1
    with np.load(static[0]) as data:
        np.testing.assert_array_equal(data["prompt_token_ids"], [7, 8])
        assert data["response_token_ids"].dtype == np.int32
    kwargs["current"] = current + 0.1
    kwargs["weights"] = torch.exp(torch.tensor([0.0, 0.6, -0.3], dtype=torch.float64) * 0.25).float()
    with pytest.raises(ValueError, match="Conflicting"):
        record_prefix_trace(tmp_path, **kwargs)


def test_inconsistent_optimizer_step_is_rejected():
    p, q = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([p, q])
    assert optimizer_progress(optimizer) == 0
    optimizer.state[p] = {"step": torch.tensor(1)}
    optimizer.state[q] = {"step": torch.tensor(2)}
    with pytest.raises(ValueError, match="consistent"):
        optimizer_progress(optimizer)
