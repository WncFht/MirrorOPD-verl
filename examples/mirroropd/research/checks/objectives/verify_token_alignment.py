# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU float64 checks for fixed-history RKL token alignment; no model is loaded."""

import json

import torch


def check_seed(seed):
    rng = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    n, vocab, hidden, width = 7, 11, 5, 4
    inputs = torch.randn(n, width, generator=rng, dtype=dtype)
    trunk = torch.randn(hidden, width, generator=rng, dtype=dtype) / 3
    head = torch.randn(vocab, hidden, generator=rng, dtype=dtype) / 3
    teacher = torch.randn(n, vocab, generator=rng, dtype=dtype).log_softmax(-1)

    def losses(u, w):
        lp = (inputs @ u.T @ w.T).log_softmax(-1)
        return (lp.exp() * (lp - teacher)).sum(-1)

    activations = inputs @ trunk.T
    logits = (activations @ head.T).requires_grad_()
    lp = logits.log_softmax(-1)
    values = (lp.exp() * (lp - teacher)).sum(-1)
    residual = lp.exp() * (lp - teacher - values[:, None])
    logit_grad = torch.autograd.grad(values.sum(), logits)[0]
    jac_u, jac_w = torch.autograd.functional.jacobian(losses, (trunk, head))
    analytic_w = residual.detach()[:, :, None] * activations[:, None, :]
    exact_w_gram = jac_w.flatten(1) @ jac_w.flatten(1).T
    factored_gram = (residual.detach() @ residual.detach().T) * (activations @ activations.T)

    # Fixed reference weights specify one common target J.
    ref = torch.arange(1, n + 1, dtype=dtype)
    ref /= ref.sum()
    direction_u = (ref[:, None, None] * jac_u).sum(0)
    direction_w = (ref[:, None, None] * jac_w).sum(0)
    exact = (jac_u * direction_u).flatten(1).sum(-1) + (jac_w * direction_w).flatten(1).sum(-1)
    _, jvp = torch.autograd.functional.jvp(losses, (trunk, head), (direction_u, direction_w))
    step = 1e-5
    finite_difference = (
        losses(trunk + step * direction_u, head + step * direction_w)
        - losses(trunk - step * direction_u, head - step * direction_w)
    ) / (2 * step)

    # The streaming projection identity must hold for arbitrary projection matrices.
    projection = torch.randn(vocab, 3, generator=rng, dtype=dtype) / 3**0.5
    p = lp.detach().exp()
    r = lp.detach() - teacher
    moment_a = torch.zeros(n, 3, dtype=dtype)
    moment_b = torch.zeros_like(moment_a)
    for start in range(0, vocab, 4):
        chunk = slice(start, start + 4)
        moment_a += (p[:, chunk] * r[:, chunk]) @ projection[chunk]
        moment_b += p[:, chunk] @ projection[chunk]
    projected = moment_a - values.detach()[:, None] * moment_b

    # A frozen non-contiguous mask recovers exactly the selected Jacobian mean.
    mask = torch.tensor([1, 0, 1, 0, 0, 1, 0], dtype=dtype)
    u = trunk.clone().requires_grad_()
    w = head.clone().requires_grad_()
    mask_grad = torch.autograd.grad((losses(u, w) * mask).sum() / mask.sum(), (u, w))
    expected_grad = tuple((j * mask[:, None, None]).sum(0) / mask.sum() for j in (jac_u, jac_w))
    errors = {
        "rkl_logit_gradient": (logit_grad - residual).abs().max().item(),
        "analytic_head_gradient": (jac_w - analytic_w).abs().max().item(),
        "head_gram_factorization": (exact_w_gram - factored_gram).abs().max().item(),
        "full_parameter_jvp": (jvp - exact).abs().max().item(),
        "full_parameter_central_difference": (finite_difference - exact).abs().max().item(),
        "streaming_projected_residual": (projected - residual.detach() @ projection).abs().max().item(),
        "detached_mask_gradient": max(
            (a - b).abs().max().item() for a, b in zip(mask_grad, expected_grad, strict=True)
        ),
    }
    for name, error in errors.items():
        assert error < 1e-8, (seed, name, error)
    return errors


def main():
    torch.set_num_threads(1)
    checks = [check_seed(seed) for seed in range(10)]
    gradients = torch.tensor([[2.0, 10.0], [2.0, 10.0], [1.0, -10.0]], dtype=torch.float64)
    reference = torch.tensor([1.0, 0.0], dtype=torch.float64)
    top = gradients[(gradients @ reference).topk(2).indices].mean(0)
    balanced = gradients[[0, 2]].mean(0)
    top_cos = torch.dot(top, reference) / top.norm()
    balanced_cos = torch.dot(balanced, reference) / balanced.norm()
    assert torch.dot(top, reference) > torch.dot(balanced, reference)
    assert top_cos < balanced_cos
    print(
        json.dumps(
            {
                "device": "cpu",
                "dtype": "float64",
                "seeds": len(checks),
                "max_abs_errors": {name: max(row[name] for row in checks) for name in checks[0]},
                "counterexample": {"dot_topk_cosine": top_cos.item(), "balanced_cosine": balanced_cos.item()},
                "scope": "Local algebra only; no Qwen, GPU, distributed, or sketch ranking-quality validation.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
