# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Force a non-stop draw after (not before) forming the math evaluation nucleus."""

import torch
from vllm.v1.sample.logits_processor.interface import LogitsProcessor
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

EOS = [151643, 151645]


def nucleus(logits):
    return apply_top_k_top_p(logits, None, logits.new_full((len(logits),), 0.95))


class ContinueOnly(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        pass

    def apply(self, logits):
        retained = nucleus(logits.clone())
        retained[:, EOS] = -torch.inf
        logits[:, EOS] = -torch.inf
        # A stopping-only nucleus defines no continuation. Use the original
        # non-EOS softmax there and separately track exposure to this convention.
        return torch.where(retained.amax(1, keepdim=True).isfinite(), retained, logits)

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        pass
