# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from verl.trainer.distillation.reverse_vocab import sampled_reverse_kl_result
from verl.utils.stable_logprobs import selected_logprobs, selected_logprobs_and_vjp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("vocab", [3, 8193, 151936])
@pytest.mark.parametrize("inplace", [False, True])
def test_tiled_ce_preserves_confident_target_and_amp(dtype, vocab, inplace):
    leaf = torch.full((2, vocab), -40.0, dtype=dtype, device="cuda", requires_grad=True)
    with torch.no_grad():
        leaf[:, 0] = 18
        leaf[:, 1:3] = 0
    z = leaf + 32  # Non-leaf also exercises actual in-place backward.
    label = torch.tensor([0, 1], device="cuda")
    reference = z.detach().double().requires_grad_()
    ref_value = reference.log_softmax(-1).gather(-1, label[:, None]).squeeze(-1)
    # Reconstruct the target component independently, avoiding the oracle CE's subtraction.
    probability = reference.detach().softmax(-1)
    reference_grad = -probability.scatter(-1, label[:, None], 0.0)
    reference_grad.scatter_(-1, label[:, None], -reference_grad.sum(-1, keepdim=True))
    value = selected_logprobs(z, label, inplace_backward=inplace)
    scale = 1024.0 if dtype == torch.float16 else 1.0
    gradient = torch.autograd.grad(value.sum() * scale, leaf)[0].double() / scale
    assert gradient[0, 0] != 0
    torch.testing.assert_close(value.double(), ref_value, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(gradient, reference_grad, atol=1e-10, rtol=0.009 if dtype != torch.float32 else 4e-6)


def test_cuda_ignored_label_and_singleton():
    z = torch.tensor([[0.0, -torch.inf], [2.0, 1.0]], device="cuda", requires_grad=True)
    value = selected_logprobs(z, torch.tensor([0, -100], device="cuda"))
    assert torch.count_nonzero(value) == torch.count_nonzero(torch.autograd.grad(value.sum(), z)[0]) == 0
    x = torch.ones(3, 1, device="cuda", requires_grad=True)
    v = selected_logprobs(x, torch.zeros(3, dtype=torch.long, device="cuda"))
    assert torch.count_nonzero(v) == torch.count_nonzero(torch.autograd.grad(v.sum(), x)[0]) == 0


def test_cuda_undefined_distribution_remains_nonfinite():
    z = torch.tensor([[-torch.inf, -torch.inf], [torch.inf, 0.0]], device="cuda", requires_grad=True)
    value = selected_logprobs(z, torch.zeros(2, dtype=torch.long, device="cuda"))
    assert not torch.isfinite(value).any()


@pytest.mark.parametrize("vocab", [4095, 4096, 4097, 151936])
@pytest.mark.parametrize("inplace", [False, True])
def test_cuda_selected_logprobs_and_vjp_parity(vocab, inplace):
    torch.manual_seed(42)
    z0 = torch.randn((4, vocab), dtype=torch.float32, device="cuda")
    z0[0, :] = -40.0
    z0[0, 0] = 18.0
    z0[0, 1:3] = 0.0
    labels = torch.tensor([0, vocab - 1, vocab // 2, -100], dtype=torch.long, device="cuda")
    # Strided non-contiguous upstream + nonfinite on ignored row (-100) to verify zero-masking
    raw_up = torch.tensor([-1.5, 0.0, 2.25, 0.0, -0.75, 0.0, float("nan"), 0.0], dtype=torch.float32, device="cuda")
    upstream = raw_up[::2]

    lp, grad = selected_logprobs_and_vjp(z0.clone(), labels, lambda v: upstream, fused=True, inplace=inplace)
    lp_ref, grad_ref = selected_logprobs_and_vjp(z0.clone(), labels, lambda v: upstream, fused=False, inplace=False)
    torch.testing.assert_close(lp, lp_ref, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-4)
    assert grad[0, 0].item() < 0.0 and torch.isfinite(grad).all() and torch.count_nonzero(grad[3]) == 0


def test_cuda_sampled_reverse_kl_fused_matches_precompute_bf16():
    torch.manual_seed(99)
    n, h_s, h_t, v = 13, 32, 48, 4097
    hs = torch.randn((n, h_s), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ws = torch.randn((v, h_s), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ht = torch.randn((n, h_t), dtype=torch.bfloat16, device="cuda")
    wt = torch.randn((v, h_t), dtype=torch.bfloat16, device="cuda")
    y = torch.randint(0, v, (n,), dtype=torch.long, device="cuda")

    hs_ref = hs.detach().clone().requires_grad_(True)
    ws_ref = ws.detach().clone().requires_grad_(True)
    res_fused = sampled_reverse_kl_result(hs, ws, ht, wt, y, backend="precompute_fused", token_chunk=5)
    res_ref = sampled_reverse_kl_result(hs_ref, ws_ref, ht, wt, y, backend="precompute", token_chunk=5)
    (res_fused.loss_sum * 0.25).backward()
    (res_ref.loss_sum * 0.25).backward()

    torch.testing.assert_close(res_fused.loss_sum, res_ref.loss_sum, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(
        res_fused.token_diagnostics["k1_rkl"], res_ref.token_diagnostics["k1_rkl"], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(hs.grad, hs_ref.grad, atol=5e-3, rtol=2e-2)
    torch.testing.assert_close(ws.grad, ws_ref.grad, atol=5e-3, rtol=2e-2)
