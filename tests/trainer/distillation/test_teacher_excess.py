# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent formula, gradients, response alignment and frozen-reuse checks."""

import math

import pytest
import torch

from verl.trainer.distillation.teacher_excess import capture_weights, excess_cost, exclusive_weights, packed_weights
from verl.workers.config.distillation import FullVocabConfig


@pytest.mark.parametrize("chunk", [1, 4, 30])
def test_expected_weights_match_background_subtracted_dense_formula(chunk):
    from verl.trainer.distillation.teacher_excess import capture_expected_weights

    g = torch.Generator().manual_seed(91)
    h, ht = torch.randn(9, 4, generator=g), torch.randn(9, 4, generator=g)
    w, wt = torch.randn(17, 4, generator=g), torch.randn(17, 4, generator=g)
    actions = torch.arange(9)
    actual, cost, logp = capture_expected_weights(
        h,
        w,
        ht,
        wt,
        actions,
        [4, 0, 5],
        budget=2,
        token_chunk=chunk,
    )
    lp, lq = (h.double() @ w.double().T).log_softmax(-1), (ht.double() @ wt.double().T).log_softmax(-1)
    u = (-lq + (lq.exp() * lq).sum(-1, keepdim=True)).clamp_min(0)
    expected_cost = ((lp.exp() - lq.exp()) * u).sum(-1).clamp_min(0)
    torch.testing.assert_close(cost.double(), expected_cost, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(logp.double(), lp.gather(-1, actions[:, None]).squeeze(-1), atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual, exclusive_weights(expected_cost, [4, 0, 5], 2), atol=2e-6, rtol=2e-5)
    same, zero, _ = capture_expected_weights(h, w, h, w, actions, [9], budget=2, token_chunk=chunk)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-7, rtol=0)
    torch.testing.assert_close(same, torch.ones_like(same), atol=1e-7, rtol=0)


def test_expected_excess_reduces_signed_difference_before_positive_part():
    from verl.trainer.distillation.teacher_excess import capture_expected_weights

    # Rollout concentrates on the teacher's common action: R=0 despite p != q.
    h = torch.eye(2)
    wt = torch.tensor([[3.0, 3.0], [0.0, 0.0], [-1.0, -1.0]])
    w = torch.tensor([[9.0, 9.0], [0.0, 0.0], [-9.0, -9.0]])
    weights, cost, _ = capture_expected_weights(h, w, h, wt, torch.tensor([0, 1]), [2], budget=1, token_chunk=2)
    torch.testing.assert_close(cost, torch.zeros_like(cost))
    torch.testing.assert_close(weights, torch.ones_like(weights))


def dense_cost(z, actions):
    logq = z.double().log_softmax(-1)
    entropy = -(logq.exp() * torch.where(torch.isfinite(logq), logq, 0)).sum(-1)
    return (-logq.gather(-1, actions[:, None]).squeeze(-1) - entropy).clamp_min(0)


@pytest.mark.parametrize("vocab", [7, 4103])
def test_cost_matches_logprob_entropy_and_is_shift_invariant(vocab):
    g = torch.Generator().manual_seed(19)
    z = torch.randn(9, vocab, generator=g, dtype=torch.float64)
    z[:, 0] = -torch.inf
    actions = torch.arange(1, 10) % (vocab - 1) + 1
    expected = dense_cost(z, actions)
    torch.testing.assert_close(excess_cost(z, actions), expected)
    torch.testing.assert_close(excess_cost(z + 10000, actions), expected, atol=1e-10, rtol=1e-10)


def test_exclusive_scan_resets_across_empty_and_single_token_responses_and_inf():
    c = torch.tensor([512.0, 0.0, 512.0, torch.inf, 0.0, 9999.0], requires_grad=True)
    w = exclusive_weights(c, [3, 0, 2, 1], 512)
    torch.testing.assert_close(w, torch.tensor([1.0, math.exp(-1), math.exp(-1), 1.0, 0.0, 1.0]))
    assert not w.requires_grad
    assert exclusive_weights(c[:0], [0], 512).numel() == 0


def test_no_current_token_leakage():
    cost = torch.tensor([0.0, 2.0, 0.0, 1.0])
    before = exclusive_weights(cost, [4], 2)
    cost[2] = 20
    after = exclusive_weights(cost, [4], 2)
    torch.testing.assert_close(before[:3], after[:3])
    assert after[3] < before[3]


@pytest.mark.parametrize("chunk", [1, 4, 20])
def test_capture_matches_independent_formula(chunk):
    g = torch.Generator().manual_seed(31)
    h, w = torch.randn(11, 5, generator=g), torch.randn(23, 5, generator=g)
    actions = torch.arange(11)
    expected = exclusive_weights(dense_cost(h @ w.T, actions), [4, 0, 7], 2)
    actual = capture_weights(h, w, actions, [4, 0, 7], budget=2, token_chunk=chunk)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)


def test_weights_preserve_context_alignment_under_masked_gaps():
    nested = lambda rows: torch.nested.as_nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)
    batch = {
        "input_ids": nested([[5, 6, 7, 8, 9], [2, 3, 4]]),
        "responses": nested([[7, 8, 9], [3, 4]]),
        "teacher_excess_weights": nested([[1.0, 0.5, 0.2], [1.0, 0.1]]),
    }
    actual = packed_weights(batch, [torch.tensor([1, 3]), torch.tensor([], dtype=torch.long)])
    torch.testing.assert_close(actual, torch.tensor([1.0, 0.2]))
    assert batch["input_ids"].unbind()[0].tolist() == [5, 6, 7, 8, 9]


def test_frozen_weights_apply_once_to_rkl_gradients_and_keep_original_denominator():
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

    g = torch.Generator().manual_seed(7)
    h = torch.randn(7, 4, generator=g, dtype=torch.float64, requires_grad=True)
    w = torch.randn(13, 4, generator=g, dtype=torch.float64, requires_grad=True)
    ht, wt = torch.randn(7, 4, generator=g, dtype=torch.float64), torch.randn(13, 4, generator=g, dtype=torch.float64)
    weights = capture_weights(ht, wt, torch.arange(7), [3, 4], budget=2, token_chunk=3)
    saved = weights.clone()
    # Simulate two reuse updates: only student weights change, teacher labels stay fixed.
    for _ in range(2):
        result = full_reverse_kl_result(h, w, ht, wt, backend="precompute", token_chunk=2, row_weights=weights)
        loss = result.loss_sum / len(h)
        lp, lq = (h @ w.T).log_softmax(-1), (ht @ wt.T).log_softmax(-1)
        reference = ((lp.exp() * (lp - lq)).sum(-1) * weights).sum() / len(h)
        actual_grad = torch.autograd.grad(loss, (h, w), retain_graph=True)
        expected_grad = torch.autograd.grad(reference, (h, w))
        torch.testing.assert_close(loss, reference)
        for a, b in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(weights, saved)
        with torch.no_grad():
            w.add_(-0.01 * actual_grad[1])


def test_teacher_capture_transports_weights_with_hidden_without_touching_context():
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    def nested(rows):
        return torch.nested.as_nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)

    batch = TensorDict(
        dict(
            input_ids=nested([[0, 1, 2, 3], [0, 2, 1]]),
            responses=nested([[2, 3], [1]]),
            loss_mask=nested([[1, 1], [1]]),
        ),
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, teacher_excess_weighting=dict(budget=2, token_chunk=1))
    h = torch.tensor([[1.0, 0.5], [0.0, -1.0], [2.0, 1.0]])
    w = torch.tensor([[1.0, -1.0], [2.0, 1.0], [0.5, 0.0], [-1.0, 0.0]])
    calls = []

    def head(hidden, *, full_vocab_callback):
        calls.append(len(hidden))
        return full_vocab_callback(hidden, w)

    result = FSDPEngineWithLMHead._capture_full_vocab(
        SimpleNamespace(), h, head, batch, [torch.tensor([1, 2]), torch.tensor([1])], "teacher"
    )
    expected = capture_weights(h, w, torch.tensor([2, 3, 1]), [2, 1], budget=2, token_chunk=1)
    torch.testing.assert_close(result["teacher_excess_weights"].values(), expected)
    assert calls == [3]
    assert [r.tolist() for r in batch["input_ids"].unbind()] == [[0, 1, 2, 3], [0, 2, 1]]
    tu.assign_non_tensor(batch, teacher_excess_weighting=None)
    plain = FSDPEngineWithLMHead._capture_full_vocab(
        SimpleNamespace(), h, head, batch, [torch.tensor([1, 2]), torch.tensor([1])], "teacher"
    )
    assert "teacher_excess_weights" not in plain
    assert calls == [3]  # Fixed-bank capture does not acquire an extra head forward.

    from verl.trainer.distillation.distribution import DistributionSpec

    batch["teacher_excess_weights"] = result["teacher_excess_weights"]
    tu.assign_non_tensor(batch, collect_metrics=True)
    student_h = torch.tensor([[0.1, 0.2], [1.0, -0.5], [0.5, -0.1]], requires_grad=True)
    student_w = w.clone().requires_grad_()
    engine = SimpleNamespace(
        full_vocab_config=FullVocabConfig(backend="precompute", teacher_excess_budget=2),
        full_vocab_spec=SimpleNamespace(anchor_payload=False, teacher_only_kl=True, teacher_only_forward_kl=False),
        full_vocab_space=DistributionSpec.parse({}).compile(4, 4, ()),
        full_vocab_agg_mode="token-mean",
    )

    def student_head(hidden, *, full_vocab_callback):
        return full_vocab_callback(hidden, student_w)

    out = FSDPEngineWithLMHead._train_full_vocab(
        engine,
        student_h,
        student_head,
        batch,
        [torch.tensor([1, 2]), torch.tensor([1])],
        torch.tensor([1, 2, 5]),
        h,
        w,
    )["full_vocab"]
    lp, lq = (student_h @ student_w.T).log_softmax(-1), (h @ w.T).log_softmax(-1)
    reference = ((lp.exp() * (lp - lq)).sum(-1) * expected).sum()
    torch.testing.assert_close(out.objective_sum, reference, atol=1e-6, rtol=1e-5)
    assert "distillation/teacher_excess/terminal_p50" in out.observations
    actual_grad = torch.autograd.grad(out.objective_sum, (student_h, student_w), retain_graph=True)
    expected_grad = torch.autograd.grad(reference, (student_h, student_w))
    for actual, expected in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    # The R branch writes one payload during the read-only pre-update pass.
    from verl.trainer.distillation.teacher_excess import capture_expected_weights

    engine.full_vocab_config = FullVocabConfig(backend="precompute", teacher_excess_budget=2, teacher_excess_signal="r")
    engine.ulysses_sequence_parallel_size = 1
    tu.assign_non_tensor(batch, freeze_expected_excess_budget=2)
    batch["rollout_log_probs"] = torch.nested.as_nested_tensor(
        list(lp.detach().gather(-1, torch.tensor([[2], [3], [1]])).squeeze(-1).split([2, 1])),
        layout=torch.jagged,
    )
    payload = FSDPEngineWithLMHead._readout_full_vocab(
        engine,
        student_h,
        student_head,
        batch,
        [torch.tensor([1, 2]), torch.tensor([1])],
        h,
        w,
    )
    expected_r, cost_r, _ = capture_expected_weights(
        student_h,
        student_w,
        h,
        w,
        torch.tensor([2, 3, 1]),
        [2, 1],
        budget=2,
        token_chunk=512,
    )
    torch.testing.assert_close(payload["teacher_excess_weights"].values(), expected_r)
    torch.testing.assert_close(payload["teacher_excess_logprob_error"].values(), torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        payload["teacher_excess_full_cost"].flatten(), torch.stack([row.double().sum() for row in cost_r.split([2, 1])])
    )
    batch["teacher_excess_weights"] = payload["teacher_excess_weights"]
    out_r = FSDPEngineWithLMHead._train_full_vocab(
        engine,
        student_h,
        student_head,
        batch,
        [torch.tensor([1, 2]), torch.tensor([1])],
        torch.tensor([1, 2, 5]),
        h,
        w,
    )["full_vocab"]
    reference_r = ((lp.exp() * (lp - lq)).sum(-1) * expected_r).sum()
    torch.testing.assert_close(out_r.objective_sum, reference_r, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan"), True])
def test_invalid_budget_is_rejected(budget):
    with pytest.raises(ValueError, match="positive"):
        FullVocabConfig(backend="precompute", teacher_excess_budget=budget)


@pytest.mark.parametrize(
    "settings",
    [
        {"training_prefix_budget": 512},
        {"prefix_weighting": "power_prefix"},
        {"future": {"mode": "sum"}},
        {"backend": "liger"},
    ],
)
def test_incompatible_modes_are_rejected(settings):
    with pytest.raises(ValueError):
        FullVocabConfig(**({"backend": "precompute", "teacher_excess_budget": 512} | settings))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Guarded CUDA required")
@pytest.mark.parametrize("vocab", [7, 4103, 151936])
def test_fused_cost_matches_dense_on_cuda(vocab):
    g = torch.Generator(device="cuda").manual_seed(8)
    z = torch.randn(17, vocab, generator=g, device="cuda") * 4
    z[:, 0] = -torch.inf
    z[0] = 0
    actions = torch.arange(1, 18, device="cuda") % vocab
    z[-1, actions[-1]] = -torch.inf
    actual = excess_cost(z, actions)
    torch.testing.assert_close(actual.double(), dense_cost(z, actions), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        excess_cost(z + 1000, actions).double(), dense_cost(z + 1000, actions), atol=1e-5, rtol=1e-5
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Guarded CUDA required")
@pytest.mark.parametrize("vocab", [7, 4103, 151936])
def test_expected_excess_fused_matches_independent_dense_cuda(vocab):
    from verl.trainer.distillation.prefix_statistics import paired_statistics

    g = torch.Generator(device="cuda").manual_seed(81)
    p = torch.randn(11, vocab, device="cuda", generator=g) * 3
    q = torch.randn(11, vocab, device="cuda", generator=g) * 3
    p[0] = q[0]
    actions = torch.arange(11, device="cuda") % vocab
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    u = (-lq + (lq.exp() * lq).sum(-1, keepdim=True)).clamp_min(0)
    expected = ((lp.exp() - lq.exp()) * u).sum(-1)
    actual = paired_statistics(p, q, actions)[:, 6]
    torch.testing.assert_close(actual.double(), expected, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(actual[0], actual.new_zeros(()), atol=1e-6, rtol=0)


def test_excess_global_normalization_accumulates_real_masked_rows(monkeypatch):
    """Exercise the full-head path with gaps, unequal microbatches and frozen reuse."""
    from types import SimpleNamespace

    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl

    def nested(rows):
        return torch.nested.as_nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)

    config = FullVocabConfig(backend="precompute", teacher_excess_budget=512, prefix_normalization="batch_mean")
    engine = object.__new__(transformer_impl.FSDPEngineWithLMHead)
    engine.full_vocab_config = config
    engine.full_vocab_spec = SimpleNamespace(teacher_only_kl=True, teacher_only_forward_kl=False, anchor_payload=False)
    engine.full_vocab_agg_mode = "token-mean"
    from verl.trainer.distillation.distribution import DistributionSpec

    engine.full_vocab_space = DistributionSpec.parse({}).compile(5, 5, ())
    engine.module = torch.nn.Linear(3, 5, bias=False, dtype=torch.float64)
    engine.get_data_parallel_group = lambda: None
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    h = torch.tensor([[0.1, 0.2, -0.3], [0.7, -0.1, 0.2], [0.0, 0.3, 0.4]], dtype=torch.float64)
    ht = h.flip(0)
    wt = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 10
    # The middle action in the first response is masked; its large raw weight
    # must not enter either the objective numerator or the global denominator.
    batches = [
        (
            TensorDict(
                dict(
                    input_ids=nested([[0, 1, 2, 3, 4]]),
                    responses=nested([[2, 3, 4]]),
                    teacher_excess_weights=nested([[1.0, 0.9, 0.05]]),
                ),
                batch_size=[1],
            ),
            [torch.tensor([1, 3])],
            torch.tensor([1, 3]),
            slice(0, 2),
        ),
        (
            TensorDict(
                dict(input_ids=nested([[0, 1]]), responses=nested([[1]]), teacher_excess_weights=nested([[0.2]])),
                batch_size=[1],
            ),
            [torch.tensor([0])],
            torch.tensor([0]),
            slice(2, 3),
        ),
    ]
    weights = torch.tensor([1.0, 0.05, 0.2], dtype=torch.float64)
    saved = [b[0]["teacher_excess_weights"].values().clone() for b in batches]

    def accumulated(self, data, loss_function, forward_only):
        loss_sum = 0.0
        for batch, positions, packed, indices in batches:
            tu.assign_non_tensor(batch, collect_metrics=False)

            def head(hidden, *, full_vocab_callback):
                return full_vocab_callback(hidden, self.module.weight)

            result = self._train_full_vocab(h[indices], head, batch, positions, packed, ht[indices], wt)["full_vocab"]
            (result.objective_sum / 3).backward()
            loss_sum += float(result.objective_sum.detach()) / 3
        return {"loss": [loss_sum], "metrics": {}}

    monkeypatch.setattr(transformer_impl.FSDPEngine, "forward_backward_batch", accumulated)
    for _ in range(2):
        engine.module.zero_grad()
        out = engine.forward_backward_batch(None, None)
        lp, lq = (h @ engine.module.weight.T).log_softmax(-1), (ht @ wt.T).log_softmax(-1)
        expected = ((lp.exp() * (lp - lq)).sum(-1) * weights).sum() / weights.sum()
        gradient = torch.autograd.grad(expected, engine.module.weight)[0]
        torch.testing.assert_close(engine.module.weight.grad, gradient, atol=1e-7, rtol=1e-6)
        assert out["loss"][0] == pytest.approx(float(expected), rel=1e-6)
        assert engine._prefix_normalization is None
        for original, (batch, *_rest) in zip(saved, batches, strict=True):
            torch.testing.assert_close(batch["teacher_excess_weights"].values(), original)
        with torch.no_grad():
            engine.module.weight.add_(-0.01 * gradient)
