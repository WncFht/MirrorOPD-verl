# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""NVTX profiling range cleanup for full-vocabulary distillation."""

import pytest
import torch

from verl.trainer.distillation.profiling import full_kl_range


def test_range_unwinds_nvtx_on_failure(monkeypatch):
    calls = []
    monkeypatch.setenv("VERL_FULL_KL_NVTX", "1")
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: calls.append(name))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: calls.append("pop"))
    with pytest.raises(RuntimeError):
        with full_kl_range("probe"):
            raise RuntimeError("expected")
    assert calls == ["full_vocab/probe", "pop"]
