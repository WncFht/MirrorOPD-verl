# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolate vocabulary-layout costs in the frozen-reference KL research branch.

Synthetic BF16 inputs, production FP32 GEMM accumulation, no model updates.
A zero-padded dz preserves the compact hidden-gradient product mathematically.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from verl.models.transformers.vllm_aligned import configure_math
from verl.trainer.distillation.conditional import ConditionalSupport, conditional_reverse_kl_result
from verl.trainer.distillation.full_vocab_triton import difference, fused_kl_rows, weighted_rows
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result
from verl.trainer.distillation.vjp import add_product, precompute_rows
from verl.utils.linear import project


def measure(cases, repeats):
    samples = {name: [] for name in cases}
    for fn in cases.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    generator = random.Random(83)
    for _ in range(repeats):
        names = list(cases)
        generator.shuffle(names)
        for name in names:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            cases[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
    return {name: dict(median_ms=statistics.median(values), samples_ms=values) for name, values in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    configure_math()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(37)
    torch.set_num_threads(2)
    device, dtype = "cuda", torch.bfloat16
    native, legal, hidden, chunk = 151936, 151669, 2048, 128
    w = (torch.randn(native, hidden, device=device, dtype=dtype) * 0.02).contiguous()
    hs = torch.randn(chunk, hidden, device=device, dtype=dtype)
    ht = (hs + 0.1 * torch.randn_like(hs)).contiguous()
    indices = torch.arange(legal, device=device)
    whole = torch.arange(native, device=device)
    compact = w.index_select(0, indices)
    padded = compact.new_zeros((native, hidden))
    padded[:legal] = compact
    dz = (torch.randn(chunk, legal, device=device, dtype=dtype) / legal).contiguous()
    dz_pad = dz.new_zeros((chunk, native))
    dz_pad[:, :legal] = dz
    dh = torch.zeros_like(hs, dtype=torch.float32)
    dw_compact = torch.zeros_like(compact, dtype=torch.float32)
    dw_native = torch.zeros_like(w, dtype=torch.float32)

    def product(left, right, out):
        torch.mm(left, right, out_dtype=torch.float32, out=out)

    with torch.no_grad():
        cases = {
            "projection_compact": lambda: project(hs, compact),
            "projection_padded": lambda: project(hs, padded),
            "grad_hidden_compact": lambda: product(dz, compact, dh),
            "grad_hidden_padded": lambda: product(dz_pad, padded, dh),
            "grad_head_compact": lambda: product(dz.T, hs, dw_compact),
            "grad_head_padded": lambda: product(dz_pad.T, hs, dw_native),
            "add_hidden_compact": lambda: add_product(dh, dz, compact),
            "add_hidden_padded": lambda: add_product(dh, dz_pad, padded),
            "add_head_compact": lambda: add_product(dw_compact, dz.T, hs),
            "add_head_padded": lambda: add_product(dw_native, dz_pad.T, hs),
            "fused_rows_compact": lambda: fused_kl_rows(hs, compact, ht, compact),
            "fused_rows_native": lambda: fused_kl_rows(hs, w, ht, w),
            "gather_compact": lambda: w.index_select(0, indices),
            "gather_native": lambda: w.index_select(0, whole),
        }
        alignment_buffers = {}
        for width in (151672, 151680, 151808):
            aw = compact.new_zeros((width, hidden))
            ag = dz.new_zeros((chunk, width))
            aw[:legal], ag[:, :legal] = compact, dz
            alignment_buffers[width] = aw, ag
            cases[f"projection_width{width}"] = lambda aw=aw: project(hs, aw)
            cases[f"add_hidden_width{width}"] = lambda aw=aw, ag=ag: add_product(dh, ag, aw)
        isolated = measure(cases, args.repeats)
        a, b = hs.new_empty(hs.shape, dtype=torch.float32), hs.new_empty(hs.shape, dtype=torch.float32)
        product(dz, compact, a)
        product(dz_pad, padded, b)
        product_difference = (a.double() - b.double()).norm() / a.double().norm()

    # The branch casts an FP32 master head then gathers it even for native KL.
    master = w.float().requires_grad_()
    h = hs.detach().requires_grad_()
    references = {"compact": compact.detach(), "native": w.detach()}

    def masked_prepare(sh, sw, th, tw, hq, wq):
        # Keep the legal-support objective; extra coordinates have exactly zero mass.
        zp, zt = project(sh, sw), project(th, tw)
        residual = difference(zp, zt)
        zp[:, legal:] = -torch.inf
        values, grad, _ = weighted_rows(zp, residual, sh.dtype)
        return values, grad, values, sh.new_empty((len(sh), 0)), None

    support_ids = ConditionalSupport.compile(range(legal), width=native, device=w.device)

    def objective(name, rows):
        if name == "aligned_production":
            return conditional_reverse_kl_result(
                rows, master.to(dtype), ht, w, support_ids=support_ids, token_chunk=128
            ).loss_sum
        selected = indices if name == "compact" else whole
        weight = master.to(dtype).index_select(0, selected)
        if name == "masked_native":
            return precompute_rows(rows, weight, ht, references["native"], 128, masked_prepare)[0]
        return full_reverse_kl_result(
            rows, weight, ht, references[name], backend="precompute_fused", token_chunk=128
        ).loss_sum

    def regularizer(name):
        torch.autograd.grad(objective(name, h), (h, master))

    methods = ("compact", "native", "masked_native", "aligned_production")
    complete = measure({name: lambda name=name: regularizer(name) for name in methods}, args.repeats)
    compact_value = objective("compact", h)
    compact_grads = torch.autograd.grad(compact_value, (h, master))
    masked_value = objective("masked_native", h)
    masked_grads = torch.autograd.grad(masked_value, (h, master))
    equivalence = dict(
        compact_loss=float(compact_value.detach()),
        masked_loss=float(masked_value.detach()),
        gradient_relative_l2=[
            float((a.double() - b.double()).norm() / a.double().norm())
            for a, b in zip(compact_grads, masked_grads, strict=True)
        ],
        masked_illegal_head_gradient_max=float(masked_grads[1][legal:].abs().max()),
    )
    torch.testing.assert_close(compact_value, masked_value, rtol=2e-4, atol=1e-6)
    if max(equivalence["gradient_relative_l2"]) > 0.005 or equivalence["masked_illegal_head_gradient_max"] != 0:
        raise ValueError(f"Masked-layout equivalence failed: {equivalence}")
    production_value = objective("aligned_production", h)
    production_grads = torch.autograd.grad(production_value, (h, master))
    production_equivalence = dict(
        compact_loss=float(compact_value.detach()),
        aligned_loss=float(production_value.detach()),
        gradient_relative_l2=[
            float((a.double() - b.double()).norm() / a.double().norm())
            for a, b in zip(compact_grads, production_grads, strict=True)
        ],
        illegal_head_gradient_max=float(production_grads[1][legal:].abs().max()),
    )
    torch.testing.assert_close(compact_value, production_value, rtol=2e-4, atol=1e-6)
    if (
        max(production_equivalence["gradient_relative_l2"]) > 0.005
        or production_equivalence["illegal_head_gradient_max"]
    ):
        raise ValueError(f"Production-layout equivalence failed: {production_equivalence}")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for name in ("compact", "native", "masked_native"):
            with torch.profiler.record_function(name):
                regularizer(name)
    kernels = [
        dict(name=event.name, device_time_us=event.device_time_total)
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    from verl.trainer.distillation.evaluation import score_rkl_rows

    @torch.no_grad()
    def eval_precompute():
        return full_reverse_kl_result(hs, w, ht, w, backend="precompute_fused", token_chunk=128).loss_sum

    def eval_values():
        return score_rkl_rows(hs, w, ht, w, token_chunk=128).sum()

    evaluation = measure({"precompute_no_grad": eval_precompute, "value_only": eval_values}, args.repeats)
    torch.testing.assert_close(eval_precompute(), eval_values(), rtol=2e-5, atol=1e-6)
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        shape=dict(chunk=chunk, hidden=hidden, legal=legal, native=native),
        isolated=isolated,
        complete_regularizer=complete,
        production_equivalence=production_equivalence,
        legal_support_layout_equivalence=equivalence,
        evaluation=evaluation,
        padded_hidden_product_relative_l2=float(product_difference),
        kernels=kernels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "kernels"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
