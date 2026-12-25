# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected log probabilities with no softmax-minus-one cancellation."""

import torch
import torch.nn.functional as F


class _SelectedLogProb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        x = logits if logits.dtype == torch.float64 else logits.float()
        index = labels.clamp_min(0).unsqueeze(-1)
        target = x.gather(-1, index)
        others = x.scatter(-1, index, -torch.inf)
        maximum = others.amax(-1, keepdim=True)
        maximum = torch.where(torch.isfinite(maximum), maximum, 0.0)
        total = (others - maximum).exp().sum(-1, keepdim=True)
        log_total = total.clamp_min(torch.finfo(x.dtype).tiny).log()
        margin = (maximum - target) + log_total
        bad_target = torch.isposinf(target) | ((target == -torch.inf) & (total == 0))
        margin = torch.where(total == 0, -torch.inf, margin)
        margin = torch.where(bad_target, torch.nan, margin)
        log_mass = -F.softplus(-margin)
        loss = F.softplus(margin).squeeze(-1)
        ctx.save_for_backward(logits, labels, maximum, log_total, log_mass)
        return torch.where(labels == -100, 0.0, -loss)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        logits, labels, maximum, log_total, log_mass = ctx.saved_tensors
        index = labels.clamp_min(0).unsqueeze(-1)
        x = logits.to(maximum.dtype)
        other = ((x - maximum) - log_total + log_mass).exp().scatter(-1, index, 0.0)
        grad = -other * upstream.to(maximum.dtype).unsqueeze(-1)
        grad = grad.scatter(-1, index, -grad.sum(-1, keepdim=True))
        grad = torch.where((labels != -100).unsqueeze(-1), grad, 0.0)
        return grad.to(logits.dtype), None


def _validate_selected_inputs(logits, labels):
    shape = logits.shape[:-1]
    if tuple(labels.shape) != tuple(shape) or logits.shape[-1] < 1:
        raise ValueError("Labels must match logits leading dimensions and vocabulary must be nonempty")
    if labels.dtype != torch.long:
        raise ValueError("Labels must be int64")
    return shape


def selected_logprobs(logits, labels, *, fused=True, inplace_backward=False):
    shape = _validate_selected_inputs(logits, labels)
    out_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    if labels.numel() == 0:
        return logits.sum(-1).to(out_dtype)
    valid = ((labels >= 0) & (labels < logits.shape[-1])) | (labels == -100)
    torch._assert_async(valid.all(), "Label index outside vocabulary")
    x, y = logits.reshape(-1, logits.shape[-1]), labels.reshape(-1).contiguous()
    if fused and x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        from verl.utils.stable_logprobs_triton import selected_logprobs_cuda

        result = selected_logprobs_cuda(x.contiguous(), y, inplace_backward=inplace_backward)
    else:
        result = _SelectedLogProb.apply(x, y)
    return result.reshape(shape)


def selected_logprobs_and_vjp(logits, labels, upstream_fn, *, fused=True, inplace=False):
    """Compute detached selected log-probabilities and exact logit VJP d(log p(y))/dz * upstream_fn(log p(y)).

    Reuses the cancellation-free Triton kernels on CUDA (writing VJP in-place into `logits` when `inplace=True`)
    and `_SelectedLogProb` on CPU/FP64. Intended for chunked `PrecomputedVJP` loops.
    """
    shape = _validate_selected_inputs(logits, labels)
    out_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    if labels.numel() == 0:
        return logits.sum(-1).detach().to(out_dtype), torch.zeros_like(logits)
    valid = ((labels >= 0) & (labels < logits.shape[-1])) | (labels == -100)
    torch._assert_async(valid.all(), "Label index outside vocabulary")
    x, y = logits.reshape(-1, logits.shape[-1]), labels.reshape(-1).contiguous()
    if fused and x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        from verl.utils.stable_logprobs_triton import selected_logprobs_vjp_cuda

        value, grad = selected_logprobs_vjp_cuda(x.contiguous(), y, upstream_fn, inplace=inplace)
    else:
        with torch.inference_mode(False), torch.enable_grad():
            z = x.detach().clone().requires_grad_(True)
            value = _SelectedLogProb.apply(z, y)
            upstream = upstream_fn(value.detach())
            if tuple(upstream.shape) != tuple(value.shape):
                raise ValueError(
                    f"upstream shape {tuple(upstream.shape)} must match log_probs shape {tuple(value.shape)}"
                )
            if upstream.device != x.device or not upstream.is_floating_point():
                raise ValueError("upstream must be a floating-point tensor on the same device as logits")
            (grad,) = torch.autograd.grad(value, z, grad_outputs=upstream)
        value, grad = value.detach(), grad.detach()
    return value.reshape(shape), grad.reshape(logits.shape)
