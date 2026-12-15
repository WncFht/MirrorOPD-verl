# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Force saved tokens AFTER recording unmodified raw-model logprobs."""

import torch
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import LogitsProcessor


class FixedTokenReplay(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.requests = {}

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        def state(params, prompt, output):
            tokens = (params.extra_args or {}).get("tim_forced_tokens")
            return (tokens, output) if tokens else None

        process_dict_updates(self.requests, batch_update, state)

    def apply(self, logits):
        # vLLM Sampler.forward computes raw_logprobs BEFORE apply_logits_processors.
        for index, (tokens, output) in self.requests.items():
            position = len(output)
            if position >= len(tokens):
                raise ValueError("Fixed-token replay advanced beyond saved actions")
            logits[index].fill_(-torch.inf)
            logits[index, tokens[position]] = 0
        return logits
