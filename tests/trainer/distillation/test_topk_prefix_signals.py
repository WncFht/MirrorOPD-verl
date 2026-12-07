# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for ranking diagnostics and lossless artifact alignment."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector, topk_intersections
from verl.trainer.evaluation.prefix_statistics import PrefixStatisticsWriter


def test_overlap_ranks_and_boundary_ties_do_not_mutate_logits():
    p = torch.tensor([[4.0, 3, 2, 1], [4, 3, 2, 1], [4, 2, 2, 1]])
    q = torch.tensor([[4.0, 3, 2, 1], [1, 2, 3, 4], [4, 3, 2, 1]])
    before = p.clone()
    out = topk_intersections(p, q, (1, 2))
    assert out["topk_intersection_k1"].tolist() == [1, 0, 1]
    assert out["topk_intersection_k2"].tolist()[:2] == [2, 0]
    assert out["topk_boundary_tie_student_k2"].tolist() == [False, False, True]
    shifted = topk_intersections(p + 100, q - 10, (1, 2))
    for key in out:
        assert torch.equal(out[key], shifted[key])
    assert torch.equal(p, before)
    # Equality is not a low-overlap event: the user's inequality is strict.
    assert not bool((out["topk_intersection_k2"][0] / 2 < 1).item())


def test_collector_extra_fields_survive_sharded_writer(tmp_path):
    p = torch.tensor([[4.0, 3, 2, 1], [3, 2, 1, 4], [2, 1, 4, 3]])
    q = p.flip(-1)
    collector = PrefixStatisticsCollector(torch.tensor([0, 1, 2]), compute_rkl=True, topk_sizes=(1, 2))
    collector.observe(p[:1], q[:1])
    collector.observe(p[1:], q[1:])
    values = collector.finish()
    expected = topk_intersections(p, q, (1, 2))
    extras = dict(collector.extra_values, rkl=collector.rkl)
    for key, value in expected.items():
        torch.testing.assert_close(extras[key], value.float())
    writer = PrefixStatisticsWriter()
    try:
        writer.submit(
            context=dict(directory=str(tmp_path), outer=1, optimizer_step_before=0),
            values=values,
            input_ids=[torch.tensor([9, 0, 1]), torch.tensor([8, 2])],
            response_ids=[torch.tensor([0, 1]), torch.tensor([2])],
            behavior=[torch.zeros(2), torch.zeros(1)],
            rank=0,
            keys=["a", "b"],
            extras=extras,
        )
    finally:
        writer.close()
    path = next(tmp_path.rglob("statistics.parquet"))
    rows = pq.read_table(path).to_pylist()
    assert [r["id"] for r in rows] == ["a", "b"]
    for key, value in extras.items():
        np.testing.assert_array_equal(np.concatenate([r[key] for r in rows]), value.numpy())
    assert json.loads((path.parent / "manifest.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("sizes", [(0,), (True,), (4,)])
def test_invalid_topk_rejected(sizes):
    with pytest.raises(ValueError):
        topk_intersections(torch.ones(1, 4), torch.ones(1, 4), sizes)


def test_cuda_collector_matches_independent_cpu_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA reference check runs inside the owned GPU reservation")
    generator = torch.Generator().manual_seed(17)
    p = torch.randn(11, 257, generator=generator)
    q = torch.randn(11, 257, generator=generator)
    actions = torch.arange(11)
    cpu = PrefixStatisticsCollector(actions, compute_rkl=True, topk_sizes=(8, 16, 32, 128))
    gpu = PrefixStatisticsCollector(actions.cuda(), compute_rkl=True, topk_sizes=(8, 16, 32, 128))
    cpu.observe(p, q)
    gpu.observe(p[:4].cuda(), q[:4].cuda())
    gpu.observe(p[4:].cuda(), q[4:].cuda())
    torch.testing.assert_close(gpu.finish().cpu(), cpu.finish(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gpu.rkl.cpu(), cpu.rkl, atol=2e-6, rtol=2e-5)
    for key, value in cpu.extra_values.items():
        torch.testing.assert_close(gpu.extra_values[key].cpu(), value, atol=0, rtol=0)


def test_top16_strict_eta_and_budget_lengths():
    import numpy as np

    from examples.mirroropd.research.studies.rkl_optimizers.prefix_signal_report import cuts
    from examples.mirroropd.research.studies.rkl_optimizers.topk_signal_report import length_summary

    # With k=16, o<.7 means intersection <=11, while intersection=12 passes.
    count = np.array([12, 11, 16, 0, 12, 11])
    cumulative = np.cumsum(count / 16 < 0.7)
    assert cumulative.tolist() == [0, 1, 1, 2, 2, 3]
    assert cuts([cumulative], 1).tolist() == [3]
    summary = length_summary(np.array([3, 6]), np.array([6, 6]))
    assert summary["retained_tokens"] == 9
    assert summary["retained_fraction"] == 0.75
    assert summary["full_rows"] == 1
    assert summary["length_quantiles"]["p50"] == 4.5
