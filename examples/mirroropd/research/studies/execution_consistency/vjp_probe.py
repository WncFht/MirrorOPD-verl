# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare aligned primitive VJPs with independent float64 mathematical references."""

import json
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.batch_invariant import init_batch_invariance, rms_norm_batch_invariant
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .paths import KERNEL
from .trainable import attention_value, norm_reference, rotary, silu_product, visible_forward


def errors(actual, expected):
    delta = actual.double() - expected.double()
    return dict(
        relative_l2=float(delta.norm() / expected.double().norm().clamp_min(1e-30)),
        max_absolute=float(delta.abs().max()),
    )


def check(name, inputs, candidate, oracle):
    xs = [x.detach().requires_grad_() for x in inputs]
    ys = [x.double().detach().requires_grad_() for x in inputs]
    out, ref = candidate(*xs), oracle(*ys)
    outs = out if isinstance(out, tuple) else (out,)
    refs = ref if isinstance(ref, tuple) else (ref,)
    dys = [torch.randn_like(y) for y in outs]
    grads = torch.autograd.grad(outs, xs, dys)
    gold = torch.autograd.grad(refs, ys, [d.double() for d in dys])
    record = dict(name=name, gradients=[errors(a, b) for a, b in zip(grads, gold, strict=True)])
    if not all(torch.isfinite(g).all() for g in grads):
        raise ValueError(f"Nonfinite {name} VJP")
    print("VJP", json.dumps(record), flush=True)
    return record


def main():
    torch.set_num_threads(2)
    init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    torch.manual_seed(42)
    device = dict(device="cuda", dtype=torch.bfloat16)
    results = []
    eps = 1e-6
    x, w = torch.randn(257, 128, **device), torch.randn(128, **device)

    def oracle_norm(x, w):
        return x / ((x * x).sum(-1, keepdim=True) / x.shape[-1] + eps).sqrt() * w

    results.append(
        check(
            "norm",
            [x, w],
            lambda a, b: visible_forward(
                lambda x, w: rms_norm_batch_invariant(x, w, eps), lambda x, w: norm_reference(x, w, eps), a, b
            ),
            oracle_norm,
        )
    )
    results.append(
        check(
            "silu",
            [torch.randn(257, 256, **device)],
            silu_product,
            lambda x: (x[..., :128] / (1 + (-x[..., :128]).exp())) * x[..., 128:],
        )
    )
    angles = torch.randn(257, 64, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
    pos = torch.arange(257, device="cuda")[None, :]
    q, k = torch.randn(1, 257, 4, 128, **device), torch.randn(1, 257, 2, 128, **device)

    def rope_oracle(q, k):
        c, s = cache[pos].double().chunk(2, -1)

        def rotate(x):
            a, b = x.chunk(2, -1)
            return torch.cat((a * c.unsqueeze(-2) - b * s.unsqueeze(-2), b * c.unsqueeze(-2) + a * s.unsqueeze(-2)), -1)

        return rotate(q), rotate(k)

    results.append(check("rope", [q, k], lambda q, k: rotary(q, k, pos, cache), rope_oracle))
    for length in (17, 129, 257):
        q = torch.randn(1, length, 4, 128, **device)
        k, v = [torch.randn(1, length, 2, 128, **device) for _ in range(2)]
        module = SimpleNamespace(scaling=128**-0.5)

        def oracle(q, k, v, length=length, module=module):
            q = q.transpose(1, 2)
            k, v = [x.repeat_interleave(2, dim=2).transpose(1, 2) for x in (k, v)]
            z = torch.stack([q[0, h] @ k[0, h].T for h in range(q.shape[1])])[None] * module.scaling
            mask = torch.ones(length, length, device="cuda", dtype=torch.bool).tril()
            z = z.masked_fill(~mask, -torch.inf)
            p = (z - z.amax(-1, keepdim=True)).exp()
            p = p / p.sum(-1, keepdim=True)
            output = torch.stack([p[0, h] @ v[0, h] for h in range(q.shape[1])])[None]
            return output.transpose(1, 2)

        results.append(
            check(
                f"attention-{length}",
                [q, k, v],
                lambda q, k, v, module=module: attention_value(module, q, k, v),
                oracle,
            )
        )
    report = dict(
        operators=results,
        contract="BF16 rounding identity; float64 oracle",
        passed=all(g["relative_l2"] < 0.02 for item in results for g in item["gradients"]),
    )
    (KERNEL / "trainable-vjp.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise ValueError("VJP exceeds 2% exploratory relative-L2 threshold")


if __name__ == "__main__":
    main()
