# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from verl.workers.rollout.vllm_rollout.utils import monkey_patch_compute_logits


def test_tokenizer_support_masks_holes_padding_and_banned_tokens():
    logits = torch.arange(20, dtype=torch.float32).reshape(2, 10)
    model = SimpleNamespace(compute_logits=lambda: logits)
    monkey_patch_compute_logits(model, [0, 2, 4, 6], banned_token_ids=[6])
    monkey_patch_compute_logits(model, [0, 2, 4, 6], banned_token_ids=[6])
    actual = model.compute_logits()
    assert actual.data_ptr() == logits.data_ptr()
    assert actual.argmax(-1).tolist() == [4, 4]
    assert torch.isneginf(actual[:, [1, 3, 5, 6, 7, 8, 9]]).all()
    assert torch.isfinite(actual[:, [0, 2, 4]]).all()
