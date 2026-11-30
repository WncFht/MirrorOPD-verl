# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only capture of the distribution actually passed to native sampling."""

import torch

from verl.workers.rollout.vllm_fusion.worker_extension import FusionWorkerExtension


class MathProbeWorker(FusionWorkerExtension):
    def fusion_prepare(self, alpha, version=None):
        audit = super().fusion_prepare(alpha, version)
        self._probe_processed_log_probs = None
        sampler = self.model_runner.sampler
        original = sampler.sample

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            self._probe_processed_log_probs = result[1].detach().log_softmax(-1)
            return result

        sampler.sample = capture
        return audit

    def fusion_save_logits(self, path):
        if self.local_rank != 0:
            return
        if self._probe_processed_log_probs is None:
            raise RuntimeError("No V2 sampling distribution was captured")
        values = dict(self._fusion_model().component_logits)
        values["processed_log_probs"] = self._probe_processed_log_probs
        torch.save({name: value.cpu() for name, value in values.items()}, path)
