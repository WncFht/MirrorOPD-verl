# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""The diagnostic reads V2 sampling output without changing the sampled result."""

from types import SimpleNamespace

import torch

from examples.mirroropd.benchmarks.fusion.math_probe_worker import MathProbeWorker
from verl.workers.rollout.vllm_fusion.worker_extension import FusionWorkerExtension


def test_capture_wraps_current_sampler_and_resets_each_prepare(monkeypatch):
    logits = torch.tensor([[1.0, -torch.inf, 2.0]])
    result = (torch.tensor([2]), logits)
    worker = MathProbeWorker()
    worker.model_runner = SimpleNamespace(sampler=SimpleNamespace())

    def prepare(self, alpha, version):
        self.model_runner.sampler.sample = lambda *args, **kwargs: result
        return {"alpha": alpha}

    monkeypatch.setattr(FusionWorkerExtension, "fusion_prepare", prepare)
    for alpha in (0.0, 0.5):
        assert worker.fusion_prepare(alpha) == {"alpha": alpha}
        assert worker._probe_processed_log_probs is None
        assert worker.model_runner.sampler.sample() is result
        torch.testing.assert_close(worker._probe_processed_log_probs, logits.log_softmax(-1))
        torch.testing.assert_close(logits, result[1])
