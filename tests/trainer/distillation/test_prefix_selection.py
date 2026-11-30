# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent prefix decisions, immutable training views and frozen-row alignment."""

import pytest
import torch
from tensordict import NonTensorStack, TensorDict

from verl.trainer.distillation.hidden_io import HiddenBatchIO
from verl.trainer.distillation.prefix_selection import sample_scalars, select_training_prefix, training_prefix_view
from verl.utils import tensordict_utils as tu
from verl.workers.config.distillation import FullVocabConfig
from verl.workers.utils.padding import prediction_positions


def nested(rows):
    return torch.nested.as_nested_tensor([torch.as_tensor(row) for row in rows], layout=torch.jagged)


def test_selection_matches_independent_binary_cost_and_crossing():
    # Projection produces log p=(log .9,log .1), log q=(log .99,log .01).
    p = torch.tensor([[0.9, 0.1]], dtype=torch.float64).log()
    q = torch.tensor([[0.99, 0.01]], dtype=torch.float64).log()
    entropy = -(q.exp() * q).sum()
    cost = 0.09 * (-q[0, 1] - entropy)
    expected = [2, 1]
    h = torch.ones(6, 1, dtype=torch.float64)
    for chunk in (1, 2, 6):
        got = select_training_prefix(
            h, p.T, h, q.T, torch.ones(6, dtype=torch.long), [5, 1], budget=float(cost * 2 + 1e-7), chunk=chunk
        )
        assert sample_scalars(got["training_prefix_length"]).tolist() == expected
        torch.testing.assert_close(sample_scalars(got["training_prefix_cost"]), cost * torch.tensor(expected))
        assert not got["training_prefix_cost"].requires_grad
    identical = select_training_prefix(h, q.T, h, q.T, torch.ones(6, dtype=torch.long), [5, 1], budget=0, chunk=2)
    assert sample_scalars(identical["training_prefix_length"]).tolist() == [5, 1]


def batch():
    return TensorDict(
        dict(
            input_ids=nested([[8, 9, 1, 2, 3], [9, 3, 4]]),
            responses=nested([[1, 2, 3], [3, 4]]),
            prompts=nested([[8, 9], [9]]),
            position_ids=nested([[0, 1, 2, 3, 4], [0, 1, 2]]),
            loss_mask=nested([[1, 1, 1], [1, 1]]),
            response_mask=nested([[1, 1, 1], [1, 1]]),
            training_prefix_length=nested([[2], [0]]),
            sample_keys=NonTensorStack("a", "b"),
        ),
        batch_size=[2],
    )


def test_training_view_and_hidden_rows_preserve_source_and_zero_prefix():
    original = batch()
    view = training_prefix_view(original)
    assert [r.tolist() for r in view["input_ids"].unbind()] == [[8, 9, 1, 2], [9]]
    assert [r.tolist() for r in original["responses"].unbind()] == [[1, 2, 3], [3, 4]]
    assert [r.tolist() for r in view["responses"].unbind()] == [[1, 2], []]
    payload = TensorDict(
        dict(
            teacher_hidden=nested([torch.arange(6).reshape(3, 2), torch.arange(4).reshape(2, 2)]),
            teacher_positions=nested([[1, 2, 3], [0, 1]]),
        ),
        batch_size=[2],
    )
    tu.assign_non_tensor(view, full_vocab_train=True, sample_partition="train")
    with HiddenBatchIO(view, [view], get=lambda **kw: payload, put=lambda **kw: None) as io:
        for micro in io:
            expected, _ = prediction_positions(micro["input_ids"], micro["loss_mask"])
            for p, t in zip(expected, micro["teacher_positions"].unbind(), strict=True):
                torch.testing.assert_close(p, t)
            assert [len(r) for r in micro["teacher_hidden"].unbind()] == [2, 0]
    assert [len(r) for r in payload["teacher_hidden"].unbind()] == [3, 2]
    assert "teacher_hidden" not in view
    # Reuse regenerates the same training view rather than cropping it again.
    assert [r.tolist() for r in training_prefix_view(original)["responses"].unbind()] == [[1, 2], []]


def test_config_and_noncontiguous_masks_fail_explicitly():
    for invalid in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            FullVocabConfig(backend="precompute", training_prefix_budget=invalid)
    with pytest.raises(ValueError):
        FullVocabConfig(training_prefix_budget=1)
    data = batch()
    data["loss_mask"] = nested([[1, 0, 1], [1, 1]])
    with pytest.raises(ValueError, match="contiguous"):
        training_prefix_view(data)


def test_native_jagged_readout_roundtrip_before_training():
    from verl.workers.engine.utils import postprocess_batch_func

    h = torch.ones(3, 1, dtype=torch.float64)
    w = torch.tensor([[0.99, 0.01]], dtype=torch.float64).log().T
    selected = select_training_prefix(h, w, h, w, torch.zeros(3, dtype=torch.long), [2, 1], budget=0, chunk=2)
    data = batch()
    tu.assign_non_tensor(data, use_dynamic_bsz=False)
    output = postprocess_batch_func([dict(model_output=selected, loss=0.0, metrics={})], None, data)
    assert sample_scalars(output["model_output"]["training_prefix_length"]).tolist() == [2, 1]
    data["training_prefix_length"] = output["model_output"]["training_prefix_length"]
    assert [len(row) for row in training_prefix_view(data)["responses"].unbind()] == [2, 1]
