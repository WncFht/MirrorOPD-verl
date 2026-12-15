# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from verl.workers.config.rollout import RolloutConfig
from verl.workers.rollout.ema import ema_weight_stream


def _sync(actor_weight, ema_weights, *, tau, step):
    return dict(ema_weight_stream([("weight", actor_weight)], ema_weights, ema_tau=tau, global_step=step))["weight"]


def test_ema_tau_zero_is_noop():
    actor_weight = torch.tensor([1.0, 2.0])
    ema_weights = {}

    output = _sync(actor_weight, ema_weights, tau=0.0, step=0)

    assert output is actor_weight
    assert ema_weights == {}


def test_ema_updates_three_steps_without_mutating_actor():
    tau = 0.25
    ema_weights = {}
    initial_actor = torch.tensor([2.0, -4.0])
    assert torch.equal(_sync(initial_actor, ema_weights, tau=tau, step=0), initial_actor)
    expected = initial_actor.clone()

    for step, values in enumerate(([6.0, 0.0], [10.0, 8.0], [-2.0, 4.0]), start=1):
        actor_weight = torch.tensor(values)
        actor_before = actor_weight.clone()
        expected = (1.0 - tau) * expected + tau * actor_weight

        output = _sync(actor_weight, ema_weights, tau=tau, step=step)

        assert torch.equal(output, expected)
        assert torch.equal(ema_weights["weight"], expected)
        assert torch.equal(actor_weight, actor_before)


@pytest.mark.parametrize("tau", [-0.01, 1.01, True, False])
def test_ema_tau_validation_rejects_out_of_range(tau):
    with pytest.raises(ValueError, match="ema_tau"):
        RolloutConfig(name="vllm", ema_tau=tau)


def test_ema_bf16_small_tau_no_underflow():
    ema_weights = {}
    u0 = torch.ones(4, dtype=torch.bfloat16)
    _sync(u0, ema_weights, tau=0.05, step=0)
    assert ema_weights["weight"].dtype == torch.float32

    u1 = torch.full((4,), 1.0 + 2**-7, dtype=torch.bfloat16)
    _sync(u1, ema_weights, tau=0.05, step=1)
    assert float(ema_weights["weight"][0]) == pytest.approx(1.0 + 0.05 * (2**-7), rel=1e-6)


def test_ema_same_step_is_idempotent():
    ema_weights = {}
    u0 = torch.tensor([2.0, 4.0])
    _sync(u0, ema_weights, tau=0.25, step=0)
    u1 = torch.tensor([6.0, 8.0])
    out1 = _sync(u1, ema_weights, tau=0.25, step=1)
    out2 = dict(ema_weight_stream([("weight", u1)], ema_weights, ema_tau=0.25, global_step=1, skip_update=True))[
        "weight"
    ]
    assert torch.equal(out1, out2)
    assert torch.equal(ema_weights["weight"], out1)
