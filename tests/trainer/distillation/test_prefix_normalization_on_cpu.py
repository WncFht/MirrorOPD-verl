# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Global ratio gradients must be invariant to DP and micro-batch partitions."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.trainer.distillation.prefix_weighting import normalize_prefix_gradients
from verl.workers.config.distillation import FullVocabConfig


def _distributed_ratio(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        weights = torch.tensor([1.0, 0.1, 0.01, 0.3, 0.9, 0.02, 0.04], dtype=torch.float64)
        features = torch.arange(14, dtype=torch.float64).reshape(7, 2) / 10
        reference = torch.nn.Parameter(torch.tensor([0.2, -0.4], dtype=torch.float64))
        parameter = torch.nn.Parameter(reference.detach().clone())
        expected_loss = (weights * (features @ reference - 1).square()).sum() / weights.sum()
        expected_loss.backward()
        totals = torch.zeros(3, dtype=torch.float64)
        # Unequal token counts and unequal micro-batch masses on both ranks.
        partitions = ([slice(0, 1), slice(1, 3)], [slice(3, 6), slice(6, 7)])[rank]
        for indices in partitions:
            w = weights[indices]
            numerator = (w * (features[indices] @ parameter - 1).square()).sum()
            (numerator * 2 / len(weights)).backward()
            totals += torch.tensor([w.sum(), len(w), numerator.detach()], dtype=torch.float64)
        dist.all_reduce(parameter.grad)
        parameter.grad /= 2  # FSDP/DDP gradient averaging precedes normalization.
        factor = normalize_prefix_gradients([parameter], totals, group=dist.group.WORLD)
        assert factor == pytest.approx(len(weights) / weights.sum().item())
        torch.testing.assert_close(parameter.grad, reference.grad)
        assert totals[2] / totals[0] == pytest.approx(expected_loss.item())
        # Compare clipping and AdamW after a shared nonzero optimizer history.
        optimizers = [torch.optim.AdamW([p], lr=0.01) for p in (parameter, reference)]
        for p, opt in zip((parameter, reference), optimizers, strict=True):
            opt.state[p] = {
                "step": torch.tensor(160.0),
                "exp_avg": torch.tensor([0.1, -0.2], dtype=torch.float64),
                "exp_avg_sq": torch.tensor([0.3, 0.4], dtype=torch.float64),
            }
            torch.nn.utils.clip_grad_norm_([p], 0.5)
            opt.step()
        torch.testing.assert_close(parameter, reference)
    finally:
        dist.destroy_process_group()


def test_ratio_matches_literal_global_loss_across_partitions(tmp_path):
    mp.spawn(_distributed_ratio, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


@pytest.mark.parametrize("mass", [0.0, float("inf"), float("nan")])
def test_invalid_mass_fails_before_mutating_gradients(monkeypatch, mass):
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    parameter = torch.nn.Parameter(torch.ones(1))
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(ValueError, match="positive global weight mass"):
        normalize_prefix_gradients([parameter], torch.tensor([mass, 3, 1]), group=None)
    torch.testing.assert_close(parameter.grad, torch.ones(1))


def test_config_rejects_undefined_normalization():
    with pytest.raises(ValueError, match="requires prefix weighting"):
        FullVocabConfig(prefix_normalization="batch_mean")
    with pytest.raises(ValueError, match="must be none or batch_mean"):
        FullVocabConfig(prefix_weighting="power_prefix", prefix_normalization="microbatch")


def test_engine_normalizes_before_optimizer_and_resets_batch_state(monkeypatch):
    from verl.utils.metric.utils import Metric
    from verl.workers.engine.fsdp import transformer_impl

    engine = object.__new__(transformer_impl.FSDPEngineWithLMHead)
    engine.full_vocab_config = SimpleNamespace(prefix_normalization="batch_mean")
    engine.full_vocab_spec = SimpleNamespace(teacher_only_kl=True)
    engine.full_vocab_agg_mode = "token-mean"
    engine.module = torch.nn.Linear(2, 1, bias=False)
    engine.get_data_parallel_group = lambda: None
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)

    def accumulated(self, data, loss_function, forward_only):
        assert self._prefix_normalization.totals.sum() == 0
        self._prefix_normalization.accumulate(torch.tensor(0.5), 4, torch.tensor(0.75))
        self.module.weight.grad = torch.tensor([[0.25, -0.5]])
        return {"loss": [0.1875], "metrics": {"distillation/loss": Metric("sum", 0.1875)}}

    monkeypatch.setattr(transformer_impl.FSDPEngine, "forward_backward_batch", accumulated)
    for _ in range(2):
        output = engine.forward_backward_batch(None, None)
        torch.testing.assert_close(engine.module.weight.grad, torch.tensor([[2.0, -4.0]]))
        assert output["loss"] == [1.5]
        assert output["metrics"]["distillation/loss"].aggregate() == 1.5
        assert output["metrics"]["distillation/prefix/normalization_mean"].aggregate() == 0.125
        assert output["metrics"]["distillation/prefix/normalized_surrogate"].aggregate() == 1.5
        assert engine._prefix_normalization is None
