# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused diagnostic reduction must preserve the online decision distribution."""

import pytest
import torch

from verl.trainer.distillation.prefix_budget import PrefixBudgetState
from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("vocab", [257, 4099, 151936])
def test_fused_rkl_preserves_statistics_and_stopping(vocab):
    from verl.trainer.distillation.prefix_statistics_triton import paired_rows

    torch.manual_seed(42)
    p = torch.randn(17, vocab, device="cuda")
    q = p + torch.randn_like(p) * 0.3
    # Exercise zero probability and a native teacher-only vocabulary tail.
    p[:, -3:] = -torch.inf
    p[:, 1] = q[:, 1] = -torch.inf
    actions = torch.zeros(17, device="cuda", dtype=torch.int64)
    base, health = paired_rows(p, q, actions)
    fused, fused_health, rkl = paired_rows(p, q, actions, return_rkl=True)
    assert not health.any() and not fused_health.any()
    torch.testing.assert_close(fused, base, rtol=0, atol=0)
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    reference = torch.where(lp.isfinite(), lp.exp() * (lp - lq), 0).sum(-1)
    torch.testing.assert_close(rkl.double(), reference, rtol=2e-5, atol=2e-7)
    for values in (base, fused):
        state = PrefixBudgetState(measure="frozen", budget=0.01, device="cuda")
        decision = state.advance(values, offset=0, measure="frozen")
        if values is base:
            expected = decision.retain
        else:
            torch.testing.assert_close(decision.retain, expected)
    collector = PrefixStatisticsCollector(actions, compute_rkl=True)
    for at in range(0, len(actions), 5):
        collector.observe(p[at : at + 5], q[at : at + 5])
    torch.testing.assert_close(collector.finish(), base, rtol=0, atol=0)
    torch.testing.assert_close(collector.rkl, rkl, rtol=0, atol=0)


def test_empty_and_identical_fused_rows():
    from verl.trainer.distillation.prefix_statistics_triton import paired_rows

    p = torch.randn(5, 4099, device="cuda")
    actions = torch.zeros(5, device="cuda", dtype=torch.int64)
    _, bad, rkl = paired_rows(p, p, actions, return_rkl=True)
    assert not bad.any()
    torch.testing.assert_close(rkl, torch.zeros_like(rkl), rtol=0, atol=0)
    out, bad, rkl = paired_rows(p[:0], p[:0], actions[:0], return_rkl=True)
    assert out.shape == (0, 8) and bad.shape == rkl.shape == (0,)


@pytest.mark.parametrize("kind", ["near", "sharp", "shifted"])
def test_fused_rkl_numerical_extremes(kind):
    from verl.trainer.distillation.prefix_statistics_triton import paired_rows

    torch.manual_seed(3)
    p = torch.randn(7, 4099, device="cuda")
    q = torch.randn_like(p)
    if kind == "near":
        q = p + torch.randn_like(p) * 1e-5
    elif kind == "sharp":
        p, q = p * 20, q * 20
    else:
        p, q = p + 10000, q - 10000
    actions = torch.zeros(len(p), device="cuda", dtype=torch.int64)
    base, _ = paired_rows(p, q, actions)
    fused, bad, rkl = paired_rows(p, q, actions, return_rkl=True)
    assert not bad.any()
    torch.testing.assert_close(fused, base, rtol=0, atol=0)
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    torch.testing.assert_close(rkl.double(), (lp.exp() * (lp - lq)).sum(-1), rtol=2e-5, atol=2e-7)


@torch.no_grad()
def _score_statistics(hs, ht, student_weight, teacher_weight, actions, *, mode):
    from verl.trainer.distillation.full_vocab_triton import difference, fused_rows, weighted_rows
    from verl.trainer.distillation.prefix_statistics import paired_statistics
    from verl.utils.linear import project

    direct = mode == "direct"
    compute_rkl = mode != "decision"
    rkl_impl = "separate" if mode == "separate" else "fused"
    fused_rkl = compute_rkl and not direct and rkl_impl == "fused"
    collector = PrefixStatisticsCollector(actions, compute_rkl=fused_rkl)
    outputs = []
    rkl = torch.zeros((), device="cuda", dtype=torch.float64)
    for at in range(0, len(actions), 256):
        p = project(hs[at : at + 256], student_weight)
        q = project(ht[at : at + 256], teacher_weight)
        if p.shape[1] < q.shape[1]:
            padded = torch.nn.functional.pad(p, (0, q.shape[1] - p.shape[1]), value=-torch.inf)
            if direct:
                outputs.append(paired_statistics(padded, q, actions[at : at + 256]))
            else:
                collector.observe(padded, q)
            if compute_rkl and not fused_rkl:
                lp = p.log_softmax(-1)
                lq = q.log_softmax(-1)[:, : p.shape[1]]
                rkl += (lp.exp() * (lp - lq)).sum(dtype=torch.float64)
            continue
        if p.shape[1] > q.shape[1]:
            raise ValueError("Native statistics require teacher support to cover student")
        if direct:
            outputs.append(paired_statistics(p, q, actions[at : at + 256]))
            if compute_rkl:
                loss, _ = fused_rows(p, q, torch.float32)
        else:
            collector.observe(p, q)
            if compute_rkl and not fused_rkl:
                loss, _, _ = weighted_rows(p, difference(p, q), torch.float32, gradient=False)
        if compute_rkl and not fused_rkl:
            rkl += loss.sum(dtype=torch.float64)
    values = torch.cat(outputs) if direct and outputs else collector.finish()
    if fused_rkl:
        rkl = collector.rkl.sum(dtype=torch.float64)
    return values, rkl


@pytest.mark.parametrize("wider_teacher", [False, True])
def test_actual_laboratory_statistics_modes(wider_teacher):
    torch.manual_seed(4)
    hs, ht = (torch.randn(19, 16, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    actions = torch.zeros(19, device="cuda", dtype=torch.int64)
    student_weight = torch.randn(257, 16, device="cuda", dtype=torch.bfloat16) * 0.02
    teacher_weight = torch.randn(271 if wider_teacher else 257, 16, device="cuda", dtype=torch.bfloat16) * 0.02
    values, diagnostics = {}, {}
    for mode in ("separate", "fused", "decision", "direct"):
        values[mode], diagnostics[mode] = _score_statistics(hs, ht, student_weight, teacher_weight, actions, mode=mode)
    for mode in values:
        torch.testing.assert_close(values[mode], values["separate"], atol=0, rtol=0)
    torch.testing.assert_close(diagnostics["fused"], diagnostics["separate"], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(diagnostics["direct"], diagnostics["separate"], atol=2e-5, rtol=2e-5)
    assert diagnostics["decision"] == 0


@pytest.mark.parametrize("chunk", [1, 7, 32])
def test_training_prefix_projection_matches_fp64_decisions(chunk):
    from verl.trainer.distillation.prefix_selection import sample_scalars, select_training_prefix
    from verl.trainer.distillation.prefix_statistics import paired_statistics

    torch.manual_seed(19)
    student = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16) * 0.2
    teacher = torch.randn_like(student) * 0.3
    student_head = torch.randn(4099, 16, device="cuda", dtype=torch.bfloat16)
    teacher_head = torch.randn_like(student_head)
    actions = torch.zeros(32, device="cuda", dtype=torch.long)
    values = paired_statistics(
        student.double() @ student_head.double().T, teacher.double() @ teacher_head.double().T, actions
    )
    budget = 0.25
    expected = []
    for rows in values.split([19, 13]):
        costs = rows[:, 6].clamp_min(0).cumsum(0)
        expected.append(int((costs <= budget).sum()))
    got = select_training_prefix(
        student, student_head, teacher, teacher_head, actions, [19, 13], budget=budget, chunk=chunk
    )
    assert sample_scalars(got["training_prefix_length"]).tolist() == expected
    assert (got["training_prefix_cost"] <= budget).all()
