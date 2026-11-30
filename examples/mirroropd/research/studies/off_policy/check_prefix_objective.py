# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the prefix objective VJP with a dense differentiable reference."""

import argparse

import torch

from .prefix_objective import full_prefix_result, suffix_cost


def dense(hidden, weight, teacher_hidden, teacher_weight, behavior, actions, lower=None, illegal=None):
    logits = hidden @ weight.T
    lp = logits.log_softmax(-1)
    lt = (teacher_hidden @ teacher_weight.T).log_softmax(-1)
    costs = (lp.exp() * (lp - lt)).sum(-1)
    score_lp = lp if illegal is None else logits.index_fill(-1, illegal, -torch.inf).log_softmax(-1)
    delta = score_lp.gather(1, actions[:, None]).squeeze(1) - behavior
    prefix = torch.cat((delta.new_zeros(1), delta.cumsum(0)[:-1])).exp()
    applied = prefix if lower is None else prefix.maximum(lower)
    return (applied * costs).sum(), prefix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    torch.manual_seed(42)
    device = "cuda" if args.cuda else "cpu"
    h = (torch.randn(7, 8, device=device, dtype=torch.float64) * 0.15).requires_grad_()
    w = (torch.randn(64, 8, device=device, dtype=torch.float64) * 0.15).requires_grad_()
    ht = torch.randn_like(h) * 0.2
    wt = torch.randn_like(w) * 0.2
    actions = torch.arange(7, device=device)
    b = torch.tensor([-3.7, -4.7, -4.7, -3.7, -3.7, -4.7, -4.16], device=device, dtype=torch.float64)
    lower_bound = (-0.025 * torch.arange(7, device=device, dtype=torch.float64).sqrt()).exp()
    illegal = torch.tensor([61, 62, 63], device=device)
    for lower in (None, lower_bound):
        label = "prefix" if lower is None else "CTPO cost"
        value, prefix = dense(h, w, ht, wt, b, actions, lower, illegal)
        exact = torch.autograd.grad(value, (h, w))
        local = prefix.detach() if lower is None else prefix.detach().maximum(lower)
        score_weights = prefix.detach() if lower is None else prefix.detach() * (prefix.detach() >= lower)
        if lower is not None:
            assert (prefix[1:] < lower[1:]).any() and (prefix[1:] > lower[1:]).any()
        lp = (h @ w.T).log_softmax(-1)
        lt = (ht @ wt.T).log_softmax(-1)
        costs = (lp.exp() * (lp - lt)).sum(-1)
        score_lp = (h @ w.T).index_fill(-1, illegal, -torch.inf).log_softmax(-1)
        future = suffix_cost(score_weights * costs.detach())
        surrogate = (local * costs).sum() + (future * score_lp.gather(1, actions[:, None]).squeeze(1)).sum()
        manual = torch.autograd.grad(surrogate, (h, w))
        for actual, expected in zip(manual, exact, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        print(f"FP64 {label} full derivative and exclusive future identity PASS", flush=True)
        if not args.cuda:
            continue
        hb = h.detach().bfloat16().requires_grad_()
        wb = w.detach().bfloat16().requires_grad_()
        htb, wtb = ht.bfloat16(), wt.bfloat16()
        with torch.no_grad():
            _, pfx = dense(hb.float(), wb.float(), htb.float(), wtb.float(), b.float(), actions, lower, illegal)
            local = pfx if lower is None else pfx.maximum(lower.float())
            score_weights = None if lower is None else pfx * (pfx >= lower)
        value, _ = full_prefix_result(
            hb,
            wb,
            htb,
            wtb,
            row_weights=local,
            score_weights=score_weights,
            actions=actions,
            illegal=illegal,
            chunk=3,
        )
        value.backward()
        hf = hb.detach().float().requires_grad_()
        wf = wb.detach().float().requires_grad_()
        expected, _ = dense(hf, wf, htb.float(), wtb.float(), b.float(), actions, lower, illegal)
        grads = torch.autograd.grad(expected, (hf, wf))
        for actual, reference in zip((hb.grad, wb.grad), grads, strict=True):
            relative = float((actual.float() - reference).norm() / reference.norm())
            if relative > 0.025:
                raise ValueError(f"CUDA VJP relative error {relative}")
            print("CUDA prefix VJP relative L2", relative, flush=True)
        torch.testing.assert_close(value.float(), expected.float(), rtol=0.01, atol=1e-5)
        print(f"CUDA bounded-workspace {label} VJP PASS", flush=True)


if __name__ == "__main__":
    main()
