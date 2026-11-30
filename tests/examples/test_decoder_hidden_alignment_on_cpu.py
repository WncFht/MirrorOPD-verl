# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bulk alignment must preserve action/position ownership through cohort churn."""

import pytest
import torch

from examples.mirroropd.benchmarks.gpu_scheduling.harness.hidden_alignment import align_chunk, index_wave
from verl.workers.rollout.vllm_rollout.decoder_hidden_client import (
    align_chunk as reference_align,
)
from verl.workers.rollout.vllm_rollout.decoder_hidden_client import (
    index_wave as reference_index,
)


def payload():
    return dict(
        buffers=dict(
            hidden=torch.arange(35, dtype=torch.float32).reshape(5, 7),
            positions=torch.tensor([9, 12, 10, 11, 13]),
            actions=torch.tensor([[2], [0], [3], [4], [1]]),
        ),
        records=[
            dict(request_ids=["a", "b"], span=[0, 2]),
            dict(request_ids=["a"], span=[2, 3]),
            dict(request_ids=["a", "b"], span=[3, 5]),
        ],
    )


def test_gather_matches_token_views_and_owns_output_after_export_release():
    value = payload()
    expected, actual = reference_index([value]), index_wave([value])
    for owner, prompt_length, actions in [("b", 12, [0, 1]), ("a", 9, [2, 3, 4])]:
        args = dict(owner=owner, prompt_length=prompt_length, offset=0, actions=actions)
        result = align_chunk(actual, **args)
        assert torch.equal(result, reference_align(expected, **args))
        assert result.data_ptr() != value["buffers"]["hidden"].data_ptr()
    assert not actual and not expected


def test_unused_replica_exports_no_storage():
    assert not index_wave([dict(buffers=None, records=[], tokens=0)])
    with pytest.raises(ValueError, match="backing storage"):
        index_wave([dict(buffers=None, records=[], tokens=1)])


@pytest.mark.parametrize("error", ["position", "action", "duplicate", "span", "replica"])
def test_invalid_ownership_fails_closed(error):
    value = payload()
    if error == "duplicate":
        value["buffers"]["positions"][2] = 9
    if error == "span":
        value["records"][1]["span"] = [2, 4]
    with pytest.raises(ValueError):
        lookup = index_wave([value, payload()] if error == "replica" else [value])
        align_chunk(
            lookup,
            owner="a",
            prompt_length=10 if error == "position" else 9,
            offset=0,
            actions=[7, 3, 4] if error == "action" else [2, 3, 4],
        )
