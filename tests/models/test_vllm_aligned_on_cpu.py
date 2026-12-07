# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the aligned VJPs independently of vLLM's Hopper-only forward kernels."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers import vllm_aligned as aligned


def accum(x):
    return x if x.dtype == torch.float64 else x.float()


def rms(x, w, eps):
    value = accum(x)
    return (value * torch.rsqrt(value.square().sum(-1, keepdim=True) / value.shape[-1] + eps) * accum(w)).to(x.dtype)


def silu(x):
    gate, up = accum(x).chunk(2, -1)
    return (F.silu(gate) * up).to(x.dtype)


def rotate(x, cache):
    cos, sin = cache.unsqueeze(1).chunk(2, -1)
    left, right = accum(x).chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(x.dtype)


@pytest.fixture
def visible(monkeypatch):
    mod = ModuleType("vllm.model_executor.layers.batch_invariant")
    # A constant makes accidentally returning the native linear forward visible.
    mod.linear_batch_invariant = lambda x, w: F.linear(x, w) + 0.125
    mod.rms_norm_batch_invariant = rms
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    ops = ModuleType("vllm")

    def fused(x, r, w, eps):
        r.copy_((accum(x) + accum(r)).to(x.dtype))
        x.copy_(rms(r, w, eps))

    def rope(positions, q, k, d, cache, neox):
        assert neox
        for operand in (q, k):
            heads = operand.view(len(q), -1, d)
            heads.copy_(rotate(heads, accum(cache[positions])))

    ops._custom_ops = SimpleNamespace(fused_add_rms_norm=fused, rotary_embedding=rope)
    monkeypatch.setitem(sys.modules, "vllm", ops)
    monkeypatch.setattr(torch.ops._C, "silu_and_mul", lambda out, x: out.copy_(silu(x)), raising=False)
    return mod


@pytest.mark.parametrize("op", ["linear", "norm", "residual", "silu", "rotary"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_analytical_backward(visible, op, dtype):
    gen = torch.Generator().manual_seed(341)

    def tensor(*shape):
        return torch.randn(shape, generator=gen, dtype=dtype).requires_grad_()

    x = tensor(3, 2, 4).transpose(0, 1)
    inputs = (x,)
    if op == "linear":
        inputs = (x, tensor(5, 4))
        fn, ref = aligned._linear, F.linear
        kernel = visible.linear_batch_invariant
    elif op == "silu":
        fn, ref = aligned._silu, silu
        kernel = ref
    elif op == "rotary":
        inputs = (x, tensor(2, 1, 4))
        pos, cache = torch.tensor([1, 0]), tensor(2, 4).detach()
        fn = lambda q, k: aligned._rotary(q, k, pos, cache)
        ref = lambda q, k: (rotate(q, accum(cache[pos])), rotate(k, accum(cache[pos])))
        kernel = ref
    else:
        inputs = (x, tensor(4))
        fn = lambda x, w, r=None: aligned._norm(SimpleNamespace(weight=w, variance_epsilon=1e-5), x, r)
        if op == "residual":
            inputs += (tensor(*x.shape),)

            def ref(x, w, r):
                # The old bridge forked both outputs from the FP32 value after rounding the sum.
                value = accum((accum(x) + accum(r)).to(dtype))
                return rms(value, w, 1e-5).to(dtype), value.to(dtype)
        else:
            ref = lambda x, w: rms(x, w, 1e-5)
        kernel = ref

    actual = fn(*inputs)
    expected = aligned._forward(kernel, ref, *inputs)
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = expected if isinstance(expected, tuple) else (expected,)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    upstream = tuple(torch.randn(v.shape, generator=gen, dtype=dtype) for v in actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, inputs, upstream),
        atol=1e-6,
        rtol=1e-6,
    )
    if dtype == torch.float64:
        assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("frozen", [0, 1])
def test_linear_selective_vjp(visible, frozen):
    x, w = torch.randn(7, 4, requires_grad=True), torch.randn(3, 4, requires_grad=True)
    args = [x, w]
    args[frozen] = args[frozen].detach()
    g = torch.randn(3, 7).T
    target = args[1 - frozen]
    (actual,) = torch.autograd.grad(aligned._linear(*args), target, g)
    (expected,) = torch.autograd.grad(F.linear(*args), target, g)
    torch.testing.assert_close(actual, expected)


def test_compact_pages_with_wide_final_tile():
    offsets = torch.tensor([0, 16385, 17409, 17410, 17427])
    meta = aligned.packed_attention(offsets, offsets, "cpu")
    x = torch.arange(int(offsets[-1]) * 2).reshape(-1, 2, 1)
    cache = aligned._page_cache(x, meta)
    assert len(cache) == 1025 + 64 + 1 + 2
    assert meta.block_table.shape[1] % 8 == 0
    for i, (start, end) in enumerate(meta.spans):
        n = (end - start + 15) // 16
        physical = cache[meta.block_table[i, :n].long()].flatten(0, 1)
        assert torch.equal(physical[: end - start], x[start:end])
        assert not physical[end - start :].any()
        assert not meta.block_table[i, n:].any()
