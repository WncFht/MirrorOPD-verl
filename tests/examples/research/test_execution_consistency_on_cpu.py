# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""The inference-forward bridge keeps original parameters and routes its native VJP."""

import torch

from examples.mirroropd.research.studies.diagnostics.execution_consistency.trainable import visible_forward


def test_visible_value_and_original_parameter_gradients():
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    left = torch.nn.Parameter(torch.randn(2, 4, dtype=torch.float64))
    right = torch.nn.Parameter(torch.randn(2, 4, dtype=torch.float64))
    weight = torch.cat((left, right))
    output = visible_forward(lambda a, b: a @ b.T + 0.125, lambda a, b: a @ b.T, x, weight)
    assert torch.equal(output, x @ weight.T + 0.125)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    torch.testing.assert_close(x.grad, upstream @ weight)
    torch.testing.assert_close(left.grad, upstream[:, :2].T @ x)
    torch.testing.assert_close(right.grad, upstream[:, 2:].T @ x)


def test_multiple_outputs_and_frozen_argument():
    x = torch.randn(5, dtype=torch.float64, requires_grad=True)
    frozen = torch.randn(5, dtype=torch.float64)
    a, b = visible_forward(lambda x, w: (x * w, x.square()), lambda x, w: (x * w, x.square()), x, frozen)
    (a.sum() + 3 * b.sum()).backward()
    torch.testing.assert_close(x.grad, frozen + 6 * x)
    assert frozen.grad is None
