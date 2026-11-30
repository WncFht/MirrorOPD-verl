# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prefix change of measure, packed gradient transport and spatial ESS merging."""

import itertools

import pytest
import torch

from verl.trainer.distillation.prefix_weighting import prefix_weights
from verl.trainer.distillation.reduction import PackedReduction
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result


def test_exact_change_of_measure_excludes_current_action_and_resets_sequences():
    paths = torch.tensor(list(itertools.product((0, 1), repeat=3)))
    p, b = torch.tensor([0.2, 0.8]).double(), torch.tensor([0.6, 0.4]).double()
    current, behavior = p[paths].log(), b[paths].log()
    weights, _ = prefix_weights(current.flatten(), behavior.flatten(), (3,) * len(paths), mode="exact")
    weights = weights.reshape_as(paths).double()
    expected = torch.cat((torch.ones(len(paths), 1), (p[paths] / b[paths]).cumprod(1)[:, :-1]), 1)
    torch.testing.assert_close(weights, expected, rtol=1e-6, atol=1e-7)
    mass_b = b[paths].prod(1)
    # An arbitrary prefix-local function has the same expectation under IS.
    g = paths[:, :2].sum(1).double().square()
    actual = (mass_b * weights[:, 2] * g).sum()
    expected = (p[paths[:, :2]].prod(1) * b[paths[:, 2]] * g).sum()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_ess_merges_responses_and_keeps_absorbing_mass():
    current = torch.tensor([0.2, -0.3, 0.7, 0.4, -0.2], dtype=torch.float64)
    behavior = torch.zeros_like(current)
    _, whole = prefix_weights(current, behavior, (2, 3), mode="exact")
    _, left = prefix_weights(current[:2], behavior[:2], (2,), mode="exact")
    _, right = prefix_weights(current[2:], behavior[2:], (3,), mode="exact")
    for name in whole:
        merged = left[name].init_list()
        merged.append(left[name])
        merged.append(right[name])
        assert merged.aggregate() == pytest.approx(whole[name].aggregate())
    a = torch.tensor([current[:2].sum(), current[2:].sum()]).exp()
    assert whole["distillation/prefix/h128/ess_fraction"].aggregate() == pytest.approx(
        float(a.sum().square() / (2 * a.square().sum()))
    )


@pytest.mark.parametrize("backend", ["dense", "precompute", "recompute"])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean"])
def test_row_weights_match_literal_detached_weighted_kl_gradient(backend, mode):
    torch.manual_seed(17)
    h, w = (torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in ((5, 3), (7, 3)))
    ht, wt = torch.randn_like(h), torch.randn_like(w)
    current = torch.randn(5, dtype=torch.float64, requires_grad=True)
    a, _ = prefix_weights(current, torch.randn(5).double(), (2, 3), mode="exact")
    layout = PackedReduction((2, 3), torch.tensor([0, 1, 0, 1, 2]), torch.zeros(5).long(), mode, state_weights=a)
    row_weights = layout.row_weights(torch.float64)
    actual = full_reverse_kl_result(h, w, ht, wt, backend=backend, token_chunk=2, row_weights=row_weights)
    lp, lq = (h @ w.T).log_softmax(-1), (ht @ wt.T).log_softmax(-1)
    rows = (lp.exp() * (lp - lq)).sum(-1)
    expected = (rows * row_weights).sum()
    torch.testing.assert_close(actual.loss_sum, expected)
    torch.testing.assert_close(actual.token_kl, rows.detach())
    got = torch.autograd.grad(actual.loss_sum, (h, w, current), allow_unused=True, retain_graph=True)
    reference = torch.autograd.grad(expected, (h, w))
    for value, target in zip(got[:2], reference, strict=True):
        torch.testing.assert_close(value, target)
    assert got[2] is None


def test_nonfinite_or_overflow_is_not_silently_clipped():
    with pytest.raises(RuntimeError):
        prefix_weights(torch.tensor([1000.0, 0.0]), torch.zeros(2), (2,), mode="exact")
    with pytest.raises(RuntimeError):
        prefix_weights(torch.tensor([float("nan")]), torch.zeros(1), (1,), mode="exact")


def test_prefix_config_rejects_unsupported_loss_paths():
    from verl.workers.config.distillation import FullVocabConfig

    assert FullVocabConfig().prefix_weighting == "none"
    assert FullVocabConfig(prefix_weighting="exact", backend="precompute").prefix_weighting == "exact"
    for kwargs in ({"backend": "liger"}, {"future": {"mode": "sum"}}, {"prefix_weighting": "typo"}):
        with pytest.raises(ValueError):
            FullVocabConfig(**({"prefix_weighting": "exact"} | kwargs))


def test_production_objective_keeps_raw_rkl_separate_from_weighted_surrogate():
    from verl.trainer.distillation.full_vocab import full_vocab_objective_result
    from verl.workers.config.distillation_spec import resolve_distillation_spec

    torch.manual_seed(5)
    h, w = torch.randn(3, 2, dtype=torch.float64), torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    ht, wt = torch.randn_like(h), torch.randn_like(w)
    layout = PackedReduction((3,), torch.arange(3), torch.zeros(3).long(), state_weights=torch.tensor([1.0, 0.3, 2.0]))
    spec = resolve_distillation_spec({"loss_mode": "mirror", "mirror": {"objective": "mdpo", "eta": 1, "kappa": 0}})
    plain = full_vocab_objective_result(h, w, ht, wt, spec=spec, backend="precompute")
    weighted = full_vocab_objective_result(h, w, ht, wt, spec=spec, backend="precompute", reduction=layout)
    torch.testing.assert_close(weighted.token_objective, plain.token_objective)
    torch.testing.assert_close(weighted.local_objective_sum, plain.local_objective_sum)
    torch.testing.assert_close(weighted.loss_sum, (plain.token_objective * layout.state_weights).sum())


def test_geometric_prefix_uses_only_history_and_keeps_raw_ess():
    from verl.trainer.distillation.prefix_weighting import prefix_weights

    current = torch.tensor([0.0, -2.0, -4.0, 2.0, 4.0], requires_grad=True)
    weights, observations = prefix_weights(current, torch.zeros_like(current), (3, 2), mode="geometric_prefix")
    torch.testing.assert_close(weights, torch.tensor([0.0, 0.0, -1.0, 0.0, 2.0]).exp())
    # First prefix is empty, hence weight one; changing current action cannot affect it.
    assert not weights.requires_grad
    for suffix in ("", "raw/"):
        assert f"distillation/prefix/{suffix}h128/ess_fraction" in observations
    expected_terminal = torch.tensor([-2.0, 3.0]).exp()
    expected_ess = float(expected_terminal.sum().square() / (2 * expected_terminal.square().sum()))
    assert observations["distillation/prefix/h128/ess_fraction"].aggregate() == pytest.approx(expected_ess)
    from verl.workers.config.distillation import FullVocabConfig

    assert FullVocabConfig(prefix_weighting="geometric_prefix").prefix_weighting == "geometric_prefix"


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_power_prefix_endpoints_and_exclusive_history(alpha):
    from verl.trainer.distillation.prefix_weighting import prefix_weights

    delta = torch.tensor([-0.2, 0.3, -0.7, 0.4], requires_grad=True)
    weights, _ = prefix_weights(delta, torch.zeros_like(delta), (3, 1), mode="power_prefix", alpha=alpha)
    expected = (alpha * torch.tensor([0.0, -0.2, 0.1, 0.0])).exp()
    torch.testing.assert_close(weights, expected)
    assert not weights.requires_grad


@pytest.mark.parametrize("scope", ["prefix", "sequence"])
@pytest.mark.parametrize("shape,rate", [(2.0, 3.0), (3.0, 2.0), (2.0, 1.0)])
def test_gamma_weights_match_raw_formula_without_normalization(scope, shape, rate):
    from verl.trainer.distillation.prefix_weighting import prefix_weights

    delta = torch.tensor([-0.2, 0.3, -0.7, 0.4]).double()
    weights, _ = prefix_weights(
        delta, torch.zeros_like(delta), (3, 1), mode=f"vespo_{scope}", gamma_shape=shape, gamma_rate=rate
    )
    u = torch.tensor([0.0, -0.2, 0.1, 0.0]) if scope == "prefix" else torch.tensor([-0.6, -0.6, -0.6, 0.4])
    torch.testing.assert_close(weights, (shape * u + rate * (1 - u.exp())).exp())


def test_sequence_geometric_broadcast_and_gamma_extreme_tail():
    from verl.trainer.distillation.prefix_weighting import prefix_weights

    delta = torch.tensor([1.0, -3.0, 0.2])
    weights, _ = prefix_weights(delta, torch.zeros_like(delta), (2, 1), mode="geometric_sequence")
    torch.testing.assert_close(weights, torch.tensor([-1.0, -1.0, 0.2]).exp())
    weights, _ = prefix_weights(torch.tensor([1000.0, 0.0]), torch.zeros(2), (2,), mode="vespo_prefix")
    torch.testing.assert_close(weights, torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("strength", [0.0, 1 / 3, 1.0, 3.0])
def test_rational_prefix_matches_calibrated_formula_and_excludes_current(strength):
    from verl.trainer.distillation.prefix_weighting import prefix_weights
    from verl.workers.config.distillation import FullVocabConfig

    delta = torch.tensor([-0.2, 0.3, -0.7, 0.4], requires_grad=True)
    weights, obs = prefix_weights(
        delta, torch.zeros_like(delta), (3, 1), mode="rational_prefix", rational_lambda=strength
    )
    w = torch.tensor([0.0, -0.2, 0.1, 0.0]).exp()
    torch.testing.assert_close(weights, (1 + strength) * w / (1 + strength * w))
    assert not weights.requires_grad
    assert "distillation/prefix/raw/h128/ess_fraction" in obs
    assert FullVocabConfig(prefix_weighting="rational_prefix", prefix_rational_lambda=strength)


def test_rational_kernel_tail_bound_local_slope_and_no_mass_normalization():
    from verl.trainer.distillation.prefix_weighting import rational_log_kernel

    for strength in (1 / 3, 1.0, 3.0):
        u = torch.tensor([-10000.0, 0.0, 10000.0, 1e100]).double()
        weights = rational_log_kernel(u, strength).exp()
        assert torch.isfinite(weights).all()
        assert weights[0] == 0
        assert weights[1] == pytest.approx(1)
        assert weights[2] == pytest.approx(1 + 1 / strength)
        assert weights[3] == pytest.approx(1 + 1 / strength)
        w = torch.tensor([1 - 1e-5, 1 + 1e-5]).double()
        slope = rational_log_kernel(w.log(), strength).exp().diff()[0] / w.diff()[0]
        assert float(slope) == pytest.approx(1 / (1 + strength), rel=1e-7)
        w = torch.tensor([0.2, 1.8]).double()  # exact mean=1, rational mean<1
        assert rational_log_kernel(w.log(), strength).exp().mean() < 1


def test_disabled_diagnostics_keep_weights_without_collecting(monkeypatch):
    from verl.trainer.distillation import prefix_weighting as module

    delta = torch.tensor([0.2, -0.8, 0.4])
    expected, _ = module.prefix_weights(delta, torch.zeros_like(delta), (3,), mode="power_prefix")
    monkeypatch.setattr(module, "prefix_observations", lambda *args: pytest.fail("diagnostics should be skipped"))
    actual, observations = module.prefix_weights(
        delta, torch.zeros_like(delta), (3,), mode="power_prefix", collect_metrics=False
    )
    torch.testing.assert_close(actual, expected)
    assert observations == {}


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean"])
def test_loss_position_matches_reduction_and_merges_unequal_partitions(mode):
    from verl.trainer.distillation.prefix_weighting import prefix_loss_observations
    from verl.utils.metric.observations import Observation

    costs = torch.tensor([1.0, 2.0, 3.0, 4.0, 2.0, 6.0], requires_grad=True)
    weights = torch.tensor([1.0, 1.0, 0.25, 0.25, 1.0, 0.1])

    def observe(start, stop, counts, times):
        reduction = PackedReduction(
            counts,
            torch.tensor(times),
            torch.zeros(stop - start, dtype=torch.long),
            mode=mode,
            state_weights=weights[start:stop],
        )
        return prefix_loss_observations(costs[start:stop], reduction)

    whole = observe(0, 6, (4, 2), [0, 1, 2, 3, 0, 1])
    left, right = observe(0, 4, (4,), [0, 1, 2, 3]), observe(4, 6, (2,), [0, 1])
    for name in whole:
        assert Observation.merge_partitions([left[name], right[name]]) == pytest.approx(whole[name].aggregate())
        assert not whole[name].state.requires_grad
    stem = "distillation/prefix/loss_position/"
    assert whole[stem + "early_attenuation"].aggregate() == pytest.approx(1)
    assert whole[stem + "late_attenuation"].aggregate() < 0.25
    assert whole[stem + "weighted_late_fraction"].aggregate() < whole[stem + "unweighted_late_fraction"].aggregate()
    scale = torch.ones(6) if mode == "token-mean" else torch.tensor([0.25] * 4 + [0.5] * 2)
    expected = (costs.detach() * weights * scale)[[2, 3, 5]].sum() / (costs.detach() * weights * scale).sum()
    assert whole[stem + "weighted_late_fraction"].aggregate() == pytest.approx(float(expected))


def test_loss_position_zero_mass_is_undefined_and_unit_weights_preserve_shares():
    import math

    from verl.trainer.distillation.prefix_weighting import prefix_loss_observations

    reduction = PackedReduction((3,), torch.arange(3), torch.zeros(3, dtype=torch.long), state_weights=torch.ones(3))
    stem = "distillation/prefix/loss_position/"
    values = prefix_loss_observations(torch.ones(3), reduction)
    assert values[stem + "weighted_late_fraction"].aggregate() == pytest.approx(2 / 3)
    assert values[stem + "unweighted_late_fraction"].aggregate() == pytest.approx(2 / 3)
    assert all(math.isnan(v.aggregate()) for v in prefix_loss_observations(torch.zeros(3), reduction).values())
