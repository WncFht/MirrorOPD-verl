# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent expectations, loss isolation, chunk continuity and immutable IO."""

import pytest
import torch

from verl.trainer.distillation.prefix_budget import PrefixBudgetState
from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector, paired_statistics
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result


def test_two_token_example_and_identical_distribution():
    q = torch.tensor([[0.99, 0.01]], dtype=torch.float64).log()
    p = torch.tensor([[0.9, 0.1]], dtype=torch.float64).log()
    got = paired_statistics(p, q, torch.tensor([1]))[0]
    h = -(
        0.99 * torch.log(torch.tensor(0.99, dtype=torch.float64))
        + 0.01 * torch.log(torch.tensor(0.01, dtype=torch.float64))
    )
    u = -q[0, 1] - h
    torch.testing.assert_close(got[4], 0.1 * u)
    torch.testing.assert_close(got[5], 0.01 * u)
    torch.testing.assert_close(got[6], 0.09 * u)
    assert paired_statistics(q, q, torch.tensor([1]))[0, 6] == 0


def test_support_errors_and_masked_zero_mass():
    q = torch.tensor([[0.0, -torch.inf, 0.0]])
    p = torch.tensor([[0.0, -torch.inf, -1.0]])
    assert torch.isfinite(paired_statistics(p, q, torch.tensor([0]))).all()
    with pytest.raises(ValueError, match="outside teacher"):
        paired_statistics(torch.zeros_like(q), q, torch.tensor([0]))
    for invalid in [torch.nan, torch.inf, -torch.inf]:
        with pytest.raises(ValueError):
            paired_statistics(p, torch.full_like(q, invalid), torch.tensor([0]))


@pytest.mark.parametrize("chunk", [1, 2, 7, 19])
def test_chunk_equivalence_and_pre_action_crossing(chunk):
    s = torch.zeros(19, 8, dtype=torch.float64)
    s[:, 0] = -3
    s[:, 2] = 1
    s[:, 4] = 1
    s[:, 6] = 0.25
    whole = PrefixBudgetState(measure="trajectory:model:sampling", budget=1, device="cpu")
    full = whole.advance(s, offset=0, measure=whole.measure)
    split = PrefixBudgetState(measure=whole.measure, budget=1, device="cpu")
    pieces = [split.advance(s[i : i + chunk], offset=i, measure=split.measure) for i in range(0, len(s), chunk)]
    torch.testing.assert_close(torch.cat([x.retain for x in pieces]), full.retain)
    torch.testing.assert_close(torch.cat([x.expected_cumulative for x in pieces]), full.expected_cumulative)
    assert full.retain.tolist() == [True] * 4 + [False] * 15
    assert split.retained_cost == 1
    with pytest.raises(ValueError, match="measure/offset"):
        split.advance(s[:1], offset=0, measure=split.measure)
    with pytest.raises(ValueError, match="measure/offset"):
        split.advance(s[:1], offset=19, measure="changed-version")


def test_projection_reuse_does_not_change_loss_or_gradients():
    torch.manual_seed(12)
    hs = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    ws = torch.randn(13, 4, dtype=torch.float64, requires_grad=True)
    ht, wt = torch.randn_like(hs), torch.randn_like(ws)
    base = full_reverse_kl_result(hs, ws, ht, wt, backend="precompute", token_chunk=3)
    expected = torch.autograd.grad(base.loss_sum, (hs, ws))
    sink = PrefixStatisticsCollector(torch.arange(7))
    got = full_reverse_kl_result(hs, ws, ht, wt, backend="precompute", token_chunk=3, statistics=sink)
    actual = torch.autograd.grad(got.loss_sum, (hs, ws))
    torch.testing.assert_close(got.loss_sum, base.loss_sum, atol=0, rtol=0)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not sink.finish().requires_grad
    with pytest.raises(ValueError, match="precompute"):
        full_reverse_kl_result(hs, ws, ht, wt, backend="recompute", statistics=sink)


def test_artifact_roundtrip_and_global_metric_weights(tmp_path):
    from verl.trainer.distillation.prefix_statistics import prefix_observations
    from verl.trainer.evaluation.artifacts import ArtifactStore
    from verl.trainer.evaluation.prefix_statistics import PrefixStatisticsWriter

    values = paired_statistics(torch.zeros(3, 4), torch.zeros(3, 4), torch.tensor([1, 2, 3])).float()
    observations = prefix_observations(values, [2, 1], values[:, 1])
    assert observations["distill/prefix_budget/entropy"].state[1] == 3
    empty = prefix_observations(values[:0], [], values[:0, 1])
    for name, observation in observations.items():
        observation.append(empty[name])
    assert observations["distill/prefix_budget/entropy"].state[1] == 3
    assert observations["distill/prefix_budget/R_p50"].aggregate() == 0
    writer = PrefixStatisticsWriter()
    inputs = [torch.tensor([0, 1, 2]), torch.tensor([0, 3])]
    writer.submit(
        context=dict(directory=str(tmp_path), outer=1),
        values=values,
        input_ids=inputs,
        response_ids=[x[1:] for x in inputs],
        behavior=[values[:2, 1], values[2:, 1]],
        rank=0,
        keys=["a", "b"],
    )
    writer.close()
    manifest = next(tmp_path.rglob("manifest.json"))
    store = ArtifactStore(manifest.parent)
    assert store.manifest(complete=True)["metadata"]["tokens"] == 3
    rows = list(store.iter_rows("statistics.parquet"))
    assert rows[0]["response_ids"] == [1, 2]
    assert rows[0]["expected_delta"] == [0, 0]


def test_engine_captures_inside_materialized_head_and_flushes(tmp_path):
    from types import SimpleNamespace

    from tensordict import NonTensorStack, TensorDict

    from verl.trainer.distillation.distribution import DistributionSpec
    from verl.utils import tensordict_utils as tu
    from verl.workers.config.distillation import FullVocabConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    def nested(rows):
        return torch.nested.nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)

    h = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)

    class Head:
        def __call__(self, hidden, *, full_vocab_callback):
            return full_vocab_callback(hidden, w)

    micro = TensorDict(
        dict(
            input_ids=nested([[0, 1, 2], [1, 3]]),
            responses=nested([[1, 2], [3]]),
            rollout_log_probs=nested([[-1.0, -1.0], [-1.0]]),
            sample_keys=NonTensorStack("a", "b"),
        ),
        batch_size=[2],
    )
    tu.assign_non_tensor(
        micro, capture_prefix_statistics=True, prefix_statistics_context=dict(directory=str(tmp_path), outer=1)
    )
    engine = SimpleNamespace(
        full_vocab_config=FullVocabConfig(backend="precompute", prefix_statistics=True),
        full_vocab_spec=SimpleNamespace(anchor_payload=False, teacher_only_kl=True, teacher_only_forward_kl=False),
        full_vocab_space=DistributionSpec.parse({}).compile(5, 5, ()),
        full_vocab_agg_mode="token-mean",
    )
    from verl.workers.prefix_observation import prefix_observation_scope

    with prefix_observation_scope(True):
        out = FSDPEngineWithLMHead._train_full_vocab(
            engine,
            h,
            Head(),
            micro,
            [torch.tensor([0, 1]), torch.tensor([0])],
            torch.tensor([0, 1, 3]),
            torch.randn_like(h),
            torch.randn_like(w),
        )
    assert "distill/prefix_budget/R_p50" in out["full_vocab"].observations
    out["full_vocab"].objective_sum.backward()
    assert h.grad is not None and w.grad is not None
    assert len(list(tmp_path.rglob("manifest.json"))) == 1


def test_budget_empty_first_crossing_and_stopped_suffix():
    rows = torch.zeros(4, 8, dtype=torch.float64)
    rows[:, 6] = torch.tensor([0, 1, -1, 0])
    state = PrefixBudgetState(measure="a", budget=0, device="cpu")
    assert state.advance(rows[:0], offset=0, measure="a").retain.numel() == 0
    assert state.advance(rows[:2], offset=0, measure="a").retain.tolist() == [True, False]
    assert state.advance(rows[2:], offset=2, measure="a").retain.tolist() == [False, False]
    assert state.retained_cost == 0 and state.retained_tokens == 1
    with pytest.raises(ValueError, match="finite"):
        state.advance(torch.full((1, 8), float("nan")), offset=4, measure="a")
    assert state.offset == 4


def test_worker_observation_scope_surfaces_io_failure_and_releases_owner(monkeypatch):
    from verl.trainer.evaluation.prefix_statistics import PrefixStatisticsWriter
    from verl.workers.prefix_observation import prefix_observation_scope

    def fail(*args, **kwargs):
        raise RuntimeError("artifact write failed")

    monkeypatch.setattr(PrefixStatisticsWriter, "_write", fail)
    with pytest.raises(RuntimeError, match="artifact write failed"):
        with prefix_observation_scope(True):
            from verl.workers.prefix_observation import _current

            writer = _current.get()
            writer.pending = writer.executor.submit(fail)
    with prefix_observation_scope(True):
        pass
