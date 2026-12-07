# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute the actual fused kernels in the CPU interpreter, including masked tails."""

import os
import subprocess
import sys

import pytest
import torch


def test_interpreter():
    pytest.importorskip("triton")
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        timeout=600,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"},
    )


def check(mode, lam, power, decoupled, biased, weighted, precision, dtype, vocab, maxima):
    from test_robust_prox_on_cpu import reference, spec_for

    from verl.trainer.distillation.robust_prox_triton import fused_block

    spec = spec_for(
        mode,
        rprox_alpha=0.25,
        rprox_lambda=lam,
        rprox_power=power,
        rprox_decoupled=decoupled,
        eopd_fkl_weight=0.7,
        eopd_entropy_threshold=0.5,
    )
    generator = torch.Generator().manual_seed(17 + vocab)
    z, t, a = torch.randn(3, 9, vocab, dtype=precision, generator=generator).unbind()
    # Exact equality, tiny perturbations, disjoint peaks, and independent head offsets.
    t[0] = a[0] = z[0]
    t[1] = z[1] + 1e-5 * t[1]
    a[1] = z[1] + 1e-5 * a[1]
    z[2, 0], t[2, -1] = 1500.0, 1500.0
    z[3] += 1e4
    t[3] -= 1e4
    a[3] += 500
    z[4] -= 1e4
    t[4] += 1e4
    z[5, 0] = -1000
    # Put substantial mass in the last (possibly four-element) tile.
    z[6, -2:] += 12
    t[6, -3:] += 12
    a[6, -4:] += 12

    weights = torch.linspace(0.25, 2.0, len(z), dtype=precision) if weighted else None
    if weighted:
        weights[-1] = 0
    db = torch.zeros_like(z[0]) if biased else None
    bad = torch.tensor(False)
    rows, dz, rkl = fused_block(z, t, a if spec.anchor_payload else None, spec, weights, db, bad, dtype)
    assert not bad
    z64 = z.double().requires_grad_()
    expected = reference(z64, t.double(), a.double(), spec)
    lp, lq = z64.log_softmax(-1), t.double().log_softmax(-1)
    expected_rkl = (lp.exp() * (lp - lq)).sum(-1)
    (grad,) = torch.autograd.grad(expected.sum() if weights is None else (expected * weights).sum(), z64)
    oracle = precision == torch.float64
    atol, rtol = (1e-11, 1e-11) if oracle else (2e-7, 2e-6)
    assert dz.dtype == (torch.float32 if dtype == torch.float16 else dtype)

    def compare(name, actual, dense, atol, rtol):
        actual = actual.double()
        dense = dense.detach()
        key = (precision, name)
        maxima[key] = max(maxima.get(key, 0.0), (actual - dense).abs().max().item())
        torch.testing.assert_close(
            actual, dense, atol=atol, rtol=rtol, msg=lambda msg: f"{mode=} {vocab=} {dtype=} {name}: {msg}"
        )

    compare("loss", rows, expected, atol, rtol)
    compare("teacher_rkl", rkl, expected_rkl, atol, rtol)
    # Enforce a separate absolute tolerance on the tiny positive row.
    torch.testing.assert_close(rows[1], expected[1], atol=6e-14, rtol=1e-5)
    torch.testing.assert_close(rkl[1], expected_rkl[1], atol=6e-14, rtol=1e-5)
    assert rows[0] == rkl[0] == 0 and rows[1] > 0
    if dtype == torch.bfloat16:
        # Triton's CPU interpreter truncates FP32 -> BF16. Verify the stored
        # operand within one BF16 ulp and check the unrounded bias VJP below.
        compare("bf16_dz", dz, grad, atol, torch.finfo(dtype).eps + rtol)
    else:
        compare("dz", dz, grad, atol, rtol)
        torch.testing.assert_close(dz[1].double(), grad[1], atol=1e-10, rtol=1e-5)
    if biased:
        compare("db", db, grad.sum(0), atol, rtol)


def check_projected_fp32(mode, dtype):
    from test_robust_prox_on_cpu import reference, spec_for

    from verl.trainer.distillation.robust_prox_triton import fused_block

    spec = spec_for(mode, rprox_lambda=0, rprox_power=1.5, rprox_alpha=0.3, rprox_eps=0.02)
    # CUDA BF16 projection produces FP32 logits. Keep the bias VJP in FP32
    # even when the outgoing GEMM operand is BF16.
    generator = torch.Generator().manual_seed(170)
    z = torch.randn(3, 67, generator=generator)
    t = z + 1e-5 * torch.randn(z.shape, generator=generator)
    z64 = z.double().requires_grad_()
    reference_rows = reference(z64, t.double(), None, spec)
    weights = torch.tensor([0.0, 0.5, 2.0])
    (grad,) = torch.autograd.grad((reference_rows * weights).sum(), z64)
    db = z.new_zeros(z.shape[1])
    bad = torch.tensor(False)
    values, dz, _ = fused_block(z, t, None, spec, weights, db, bad, dtype)
    assert not bad and (values > 0).all()
    torch.testing.assert_close(values, reference_rows, atol=6e-14, rtol=1e-5)
    torch.testing.assert_close(db, grad.float().sum(0), atol=1e-10, rtol=1e-5)
    torch.testing.assert_close(dz.double(), grad, atol=1e-10, rtol=torch.finfo(dtype).eps + 1e-5)


if __name__ == "__main__":
    maxima = {}
    for mode in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd"):
        for dtype in (torch.float32, torch.bfloat16):
            check_projected_fp32(mode, dtype)
        for precision in (torch.float32, torch.float64):
            for lam, power, decoupled, biased, weighted, vocab, operand in (
                (0, 1.0, False, False, False, 7, torch.float32),
                (1, 2.0, True, False, True, 4100, torch.float16),
                (1, 1.5, False, True, True, 513, torch.bfloat16),
                (1, 1.0, True, True, False, 4100, torch.float32),
            ):
                dtype = operand if precision == torch.float32 else precision
                check(mode, lam, power, decoupled, biased, weighted, precision, dtype, vocab, maxima)
    for (precision, name), error in maxima.items():
        print(f"{precision} {name} max absolute error {error!r}")
