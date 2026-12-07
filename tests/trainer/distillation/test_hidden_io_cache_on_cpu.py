# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen sample reuse through real HiddenBatchIO readers and prefetch threads."""

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from tensordict import NonTensorStack, TensorDict

from verl.trainer.distillation.hidden_io import HiddenBatchIO, hidden_cache_scope
from verl.utils import tensordict_utils as tu


def frozen(key):
    n = int(key) + 1
    positions = torch.arange(n)
    hidden = torch.arange(3 * n, dtype=torch.bfloat16).reshape(n, 3) + n
    return dict(
        teacher_positions=positions,
        anchor_positions=positions,
        teacher_hidden=hidden,
        anchor_hidden=-hidden,
        anchor_version=torch.tensor([17, 2]),
    )


def nested(values):
    return torch.nested.as_nested_tensor(values, layout=torch.jagged)


def queue(calls):
    def get(*, keys, partition_id, select_fields):
        calls.extend((partition_id, key, tuple(select_fields)) for key in keys)
        rows = [frozen(key) for key in keys]
        fields = {}
        for field in select_fields:
            values = [r[field] for r in rows]
            fields[field] = torch.stack(values) if field == "anchor_version" else nested(values)
        return TensorDict(fields, batch_size=[len(keys)])

    return get


def batch(keys, epoch, partition="outer", sources=("teacher", "anchor")):
    lengths = [int(key) + 1 for key in keys]
    if epoch % 2 == 0:
        lengths = [epoch % (n + 1) for n in lengths]
    data = TensorDict(
        dict(
            sample_keys=NonTensorStack(*keys),
            input_ids=nested([torch.arange(n + 1) for n in lengths]),
            loss_mask=nested([torch.ones(n) for n in lengths]),
        ),
        batch_size=[len(keys)],
    )
    if epoch % 2 == 0:
        data["training_prefix_length"] = torch.tensor(lengths)
    tu.assign_non_tensor(
        data, full_vocab_train=True, full_vocab_sources=sources, sample_partition=partition, full_vocab_prefetch=True
    )
    return data


def reader(batches, get):
    return HiddenBatchIO(batches[0], batches, get=get, put=lambda **kwargs: None)


def test_sixteen_shuffled_epochs_fetch_each_key_once_and_preserve_full_rows():
    calls = []
    get = queue(calls)
    keys = list("0123456")
    with hidden_cache_scope():
        for epoch in range(16):
            random.Random(epoch).shuffle(keys)
            batches = [batch(keys[i : i + 2], epoch) for i in range(0, len(keys), 2)]
            with reader(batches, get) as io:
                for micro in io:
                    for i, key in enumerate(micro["sample_keys"]):
                        length = len(micro["loss_mask"].unbind()[i])
                        for field, original in frozen(key).items():
                            actual = micro[field].unbind()[i]
                            if field != "anchor_version":
                                assert micro[field].layout == torch.jagged
                                original = original[:length]
                            assert original.dtype == actual.dtype and torch.equal(original, actual)
                            actual.fill_(99)
            assert all("teacher_hidden" not in b for b in batches)
    assert Counter(key for _, key, _ in calls) == Counter(keys)
    with hidden_cache_scope(), reader([batch(keys, 1)], get) as io:
        list(io)
    assert Counter(key for _, key, _ in calls) == Counter(keys * 2)


def test_byte_limit_keeps_only_rows_that_fit_and_zero_disables(monkeypatch):
    row_bytes = sum(t.nbytes for t in frozen("0").values())
    for budget, expected in [(row_bytes, ["0", "1", "1"]), (row_bytes - 1, ["0", "1"] * 2), (0, ["0", "1"] * 2)]:
        monkeypatch.setenv("MIRROROPD_HIDDEN_CACHE_MAX_BYTES", str(budget))
        calls = []
        with hidden_cache_scope():
            for _ in range(2):
                with reader([batch(["0", "1"], 1)], queue(calls)) as io:
                    list(io)
        assert [key for _, key, _ in calls] == expected


def test_concurrent_prefetch_readers_partition_fields_and_exception_cleanup():
    calls = []
    get = queue(calls)

    def consume(io):
        with io:
            return [micro["teacher_hidden"].values().clone() for micro in io]

    with pytest.raises(RuntimeError, match="outer failed"), hidden_cache_scope():
        old = reader([batch(["0"], 1)], get)
        second = reader([batch(["0"], 1)], get)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(consume, [old, second])
        assert torch.equal(a[0], b[0])
        consume(reader([batch(["0"], 1, partition="second")], get))
        consume(reader([batch(["0"], 1, sources=("teacher",))], get))
        assert len(calls) == 3
        raise RuntimeError("outer failed")
    # Even a reader retained beyond the failed call cannot reach the retired tensors.
    consume(old)
    consume(reader([batch(["0"], 1)], get))
    assert len(calls) == 5
