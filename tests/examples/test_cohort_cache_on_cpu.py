# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Retiring a member must preserve surviving KV rows, positions and ownership."""

import pytest
import torch
from transformers import DynamicCache

from examples.mirroropd.benchmarks.gpu_scheduling.harness.cohort_cache import release_owner


def entry():
    teacher, student = DynamicCache(), DynamicCache()
    keys = torch.arange(36, dtype=torch.float32).reshape(3, 1, 6, 2)
    for cache, bias in ((teacher, 0), (student, 100)):
        cache.update(keys + bias, keys + bias + 50, 0)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    return (7, 7, 7), teacher, student, mask


def test_retirement_selects_both_caches_without_cropping_padding_positions():
    original = entry()
    keys = original[1].layers[0].keys.clone()
    student_keys = original[2].layers[0].keys.clone()
    caches = {("batch", ("a", "b", "c")): original}
    release_owner(caches, "b", prune=True)
    offsets, teacher, student, mask = caches[("batch", ("a", "c"))]
    assert offsets == (7, 7)
    assert torch.equal(teacher.layers[0].keys, keys[[0, 2]])
    assert torch.equal(student.layers[0].keys, student_keys[[0, 2]])
    assert torch.equal(mask, original[3][[0, 2]]) and mask.shape == (2, 6)
    release_owner(caches, "a", prune=True)
    assert torch.equal(caches[("batch", ("c",))][1].layers[0].keys, keys[[2]])
    release_owner(caches, "c", prune=True)
    assert not caches


def test_baseline_invalidates_and_unknown_owner_preserves_cache():
    original = entry()
    caches = {("batch", ("a", "b", "c")): original}
    release_owner(caches, "unknown", prune=True)
    assert len(caches) == 1
    release_owner(caches, "b")
    assert not caches
    assert len(original[1].layers[0].keys) == 3


def test_bad_ownership_does_not_create_a_surviving_cache():
    original = entry()
    caches = {("batch", ("a", "b")): original}
    with pytest.raises(ValueError, match="disagree"):
        release_owner(caches, "a", prune=True)
    assert not caches
