# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Both KL directions retain their space, fixed identities and aggregation."""

import math

import pytest
import torch

from verl.trainer.distillation.evaluation import score_distribution_rows
from verl.trainer.evaluation.artifacts import EVAL_RKL, ArtifactStore
from verl.trainer.evaluation.reporting import evaluation_metrics


@pytest.mark.parametrize("chunk", [1, 3, 20])
def test_dual_readout_matches_independent_logsoftmax_oracle(chunk):
    g = torch.Generator().manual_seed(121)
    hs = torch.randn(7, 3, generator=g, dtype=torch.float64, requires_grad=True)
    ht = torch.randn(7, 4, generator=g, dtype=torch.float64)
    ws = torch.randn(11, 3, generator=g, dtype=torch.float64, requires_grad=True)
    wt = torch.randn(11, 4, generator=g, dtype=torch.float64)
    lp, lq = (hs @ ws.T).log_softmax(-1), (ht @ wt.T).log_softmax(-1)
    out = score_distribution_rows(hs, ws, ht, wt, token_chunk=chunk)
    torch.testing.assert_close(out["rkl"], (lp.exp() * (lp - lq)).sum(-1))
    torch.testing.assert_close(out["fkl"], (lq.exp() * (lq - lp)).sum(-1))
    assert not out["fkl"].requires_grad and hs.grad is None and ws.grad is None


def test_forward_support_and_coarsening_are_explicit():
    h = torch.ones(1, 1, dtype=torch.float64)
    p = torch.tensor([[0.1], [0.9]], dtype=torch.float64).log()
    q = torch.tensor([[0.3], [0.3], [0.4]], dtype=torch.float64).log()
    native = score_distribution_rows(h, p, h, q, token_chunk=1)
    assert torch.isinf(native["fkl"]).all() and torch.isfinite(native["rkl"]).all()
    conditioned = score_distribution_rows(
        h,
        p,
        h,
        q,
        token_chunk=1,
        distribution={"mode": "common_conditioned", "common_vocab_size": 2},
    )
    torch.testing.assert_close(conditioned["fkl"], torch.tensor([math.log(5 / 3)], dtype=torch.float64))
    coarse = score_distribution_rows(h, p, h, q[:2], token_chunk=1, termination_ids=(0, 1))
    torch.testing.assert_close(coarse["fkl"], torch.zeros(1, dtype=torch.float64), atol=1e-14, rtol=0)


def test_forward_parquet_question_mean_baselines_and_legacy(tmp_path):
    rows = [
        dict(
            id=str(i),
            bank="public_initial",
            domain="math",
            tokens=n,
            rkl_sum=2.0 * n,
            fkl_sum=f * n,
            rkl_position_count=[n] + [0] * 9,
            rkl_position_sum=[2.0 * n] + [0.0] * 9,
            fkl_position_sum=[f * n] + [0.0] * 9,
        )
        for i, (n, f) in enumerate([(1, 1.0), (9, 3.0)])
    ]
    store = ArtifactStore.create(tmp_path / "scores", kind="fixture", metadata={})
    store.write_rows("rkl.parquet", rows, schema=EVAL_RKL)
    rows = store.read_rows("rkl.parquet")
    before = [dict(r, fkl_sum=r["fkl_sum"] * 2, fkl_position_sum=[v * 2 for v in r["fkl_position_sum"]]) for r in rows]
    m = evaluation_metrics(rows, baselines={"public_initial": before}, aliases={"heldout": "public_initial"})
    assert m["eval/fkl/public_initial/all/question_mean"] == 2.0  # not token weighted 2.8
    assert m["eval/fkl/public_initial/all/absolute_reduction"] == 2.0
    assert m["eval/fkl/public_initial/all/reduction_percent"] == 50.0
    assert m["eval/fkl/heldout/all/question_mean"] == 2.0
    assert m["eval/fkl/public_initial/position/p00_10/mean"] == 2.8
    legacy = [dict(r, fkl_sum=None, fkl_position_sum=None) for r in rows]
    assert not any(k.startswith("eval/fkl/") for k in evaluation_metrics(legacy, baselines={}))
    partial = evaluation_metrics([rows[0], legacy[1]], baselines={"public_initial": legacy})
    assert partial["eval/fkl/public_initial/all/invalid_rows"] == 1
    assert "eval/fkl/public_initial/all/question_mean" not in partial
    unsupported = evaluation_metrics([dict(rows[0], fkl_sum=float("inf"), fkl_position_sum=None)], baselines={})
    assert "eval/fkl/public_initial/all/question_mean" not in unsupported


def test_compact_fkl_population_weights_and_legacy_baseline():
    from examples.mirroropd.research.studies.rkl_optimizers.reuse_panel import COUNTS, weighted_forward_metrics
    from verl.utils.tracking import swanlab_metric_name

    metrics, baseline = {}, {}
    for bank in ("public_initial", "public_teacher"):
        panel = []
        for i, source in enumerate(COUNTS):
            metrics[f"eval/fkl/{bank}/dataset/{source}/question_mean"] = float(i + 1)
            panel.append(dict(dataset=source, tokens=i + 1, fkl_sum=2.0 * (i + 1) ** 2))
        metrics[f"eval/fkl/{bank}/all/question_mean"] = 3.5
        metrics[f"eval/fkl/{bank}/math/question_mean"] = 3.5
        baseline[bank] = panel
    expected = sum(n * (i + 1) for i, n in enumerate(COUNTS.values())) / sum(COUNTS.values())
    output = weighted_forward_metrics(dict(metrics), baseline)
    assert output["eval/fkl/public_initial/all/question_mean"] == pytest.approx(expected)
    assert output["eval/fkl/public_initial/all/absolute_reduction"] == pytest.approx(expected)
    assert output["eval/fkl/public_initial/all/reduction_percent"] == pytest.approx(50.0)
    legacy = {bank: [dict(r, fkl_sum=None) for r in panel] for bank, panel in baseline.items()}
    metrics["eval/fkl/public_initial/all/absolute_reduction"] = 123.0
    output = weighted_forward_metrics(metrics, legacy)
    assert "eval/fkl/public_initial/all/absolute_reduction" not in output
    assert swanlab_metric_name("eval/fkl_256_64/public_initial/all/question_mean") == (
        "heldout_fkl/public_initial/all/question_mean"
    )
