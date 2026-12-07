# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded CUDA correctness and projection/reduction cost probe for prefix budgets."""

import argparse
import json
from pathlib import Path

import torch

from verl.trainer.distillation.full_vocab_triton import fused_rows
from verl.trainer.distillation.prefix_budget import PrefixBudgetState
from verl.trainer.distillation.prefix_statistics import FIELDS, paired_statistics
from verl.utils.linear import project


def reference(p, q, actions):
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    pp, qq = lp.exp(), lq.exp()
    lqs = torch.where(torch.isfinite(lq), lq, 0)
    h = -(qq * lqs).sum(-1)
    e = -lqs - h[:, None]
    u = e.clamp_min(0)
    a, b = (pp * u).sum(-1), (qq * u).sum(-1)
    return torch.stack(
        (
            lq.gather(1, actions[:, None])[:, 0],
            lp.gather(1, actions[:, None])[:, 0],
            h,
            (qq * e.square()).sum(-1),
            a,
            b,
            ((pp - qq) * u).sum(-1),
            (pp * (u - a[:, None]).square()).sum(-1),
        ),
        -1,
    )


def time_cuda(fn, repeat=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return dict(
        milliseconds=start.elapsed_time(end) / repeat,
        additional_peak_mib=(torch.cuda.max_memory_allocated() - baseline) / 2**20,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--student")
    parser.add_argument("--teacher")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    results = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cases=[])
    for kind in ("random", "identical", "near_identical", "sharp", "masked", "shifted"):
        p = torch.randn(17, 257, device="cuda")
        q = torch.randn_like(p)
        if kind == "identical":
            q = p.clone()
        if kind == "near_identical":
            q = p + torch.randn_like(p) * 1e-5
        if kind == "sharp":
            p *= 20
            q *= 20
        if kind == "masked":
            p[:, 100:] = -torch.inf
            q[:, 200:] = -torch.inf
        if kind == "shifted":
            p += 10000
            q -= 10000
        actions = torch.arange(len(p), device=p.device)
        got, expected = paired_statistics(p, q, actions), reference(p, q, actions)
        torch.testing.assert_close(got.double(), expected, atol=3e-5, rtol=2e-5)
        results["cases"].append(dict(name=kind, max_absolute_error=(got.double() - expected).abs().max().item()))
    p = torch.randn(args.rows, args.vocab, device="cuda")
    q = torch.randn_like(p)
    actions = torch.arange(args.rows, device=p.device) % args.vocab
    values = paired_statistics(p, q, actions)
    whole = PrefixBudgetState(measure="probe", budget=5, device=p.device)
    got = whole.advance(values, offset=0, measure="probe")
    chunked = PrefixBudgetState(measure="probe", budget=5, device=p.device)
    pieces = [chunked.advance(values[i : i + 13], offset=i, measure="probe") for i in range(0, len(values), 13)]
    torch.testing.assert_close(got.retain, torch.cat([x.retain for x in pieces]))
    torch.testing.assert_close(got.expected_cumulative, torch.cat([x.expected_cumulative for x in pieces]))
    assert whole.retained_cost.item() <= 5
    results["chunk_equivalence"] = True
    results["timing"] = {
        "paired_tiled": time_cuda(lambda: paired_statistics(p, q, actions)),
        "torch_dense_fp64": time_cuda(lambda: reference(p, q, actions), repeat=3),
        "kl_only": time_cuda(lambda: fused_rows(p, q, torch.float32)),
        "kl_and_paired": time_cuda(lambda: (fused_rows(p, q, torch.float32), paired_statistics(p, q, actions))),
    }
    from verl.trainer.distillation.prefix_statistics_triton import paired_rows

    _, health, rkl = paired_rows(p, q, actions, return_rkl=True)
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    torch.testing.assert_close(rkl.double(), (lp.exp() * (lp - lq)).sum(-1), rtol=2e-5, atol=2e-7)
    assert not health.any()
    results["timing"]["paired_with_fused_rkl"] = time_cuda(lambda: paired_rows(p, q, actions, return_rkl=True))
    from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector

    def collected(sizes):
        collector = PrefixStatisticsCollector(actions, topk_sizes=sizes)
        collector.observe(p, q)
        collector.finish()

    results["timing"]["collector_r"] = time_cuda(lambda: collected(()))
    results["timing"]["collector_r_top16"] = time_cuda(lambda: collected((16,)))
    results["timing"]["collector_r_top8_16_32_128"] = time_cuda(lambda: collected((8, 16, 32, 128)))
    results["fused_rkl_reference_checked"] = True
    # Representative Qwen3-1.7B / 4B head dimensions. No transformer replay.
    hs = torch.randn(args.rows, 2048, device="cuda", dtype=torch.bfloat16)
    ht = torch.randn(args.rows, 2560, device="cuda", dtype=torch.bfloat16)
    ws = torch.randn(args.vocab, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    wt = torch.randn(args.vocab, 2560, device="cuda", dtype=torch.bfloat16) * 0.02

    def head(stats):
        zp, zq = project(hs, ws), project(ht, wt)
        loss = fused_rows(zp, zq, torch.bfloat16)
        return (loss, paired_statistics(zp, zq, actions)) if stats else loss

    results["timing"].update(
        head_kl=time_cuda(lambda: head(False), repeat=5), head_kl_and_paired=time_cuda(lambda: head(True), repeat=5)
    )
    # Exercise the *actual* precomputed autograd path with diagnostics enabled.
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

    sh = hs[:7].detach().clone().requires_grad_()
    sw = ws[:1024].detach().clone().requires_grad_()
    th, tw = ht[:7], wt[:1024]
    baseline_loss = full_reverse_kl_result(sh, sw, th, tw, backend="precompute_fused", token_chunk=3).loss_sum
    gradients = torch.autograd.grad(baseline_loss, (sh, sw))
    collector = PrefixStatisticsCollector(torch.arange(7, device="cuda"))
    observed_loss = full_reverse_kl_result(
        sh, sw, th, tw, backend="precompute_fused", token_chunk=3, statistics=collector
    ).loss_sum
    for actual, expected in zip(torch.autograd.grad(observed_loss, (sh, sw)), gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(baseline_loss, observed_loss, rtol=0, atol=0)
    assert len(collector.finish()) == 7
    results["loss_and_gradients_bitwise_equal"] = True
    if args.student and args.teacher and args.trace:
        import numpy as np
        from transformers import AutoModelForCausalLM

        with np.load(args.trace) as trace:
            tokens = torch.tensor(
                np.concatenate([trace["prompt_token_ids"], trace["response_token_ids"]])[:257],
                device="cuda",
                dtype=torch.int64,
            )
        model_logits = []
        for path in (args.student, args.teacher):
            model = (
                AutoModelForCausalLM.from_pretrained(
                    path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                )
                .cuda()
                .eval()
            )
            with torch.no_grad():
                hidden = model.model(input_ids=tokens[:-1][None], use_cache=False).last_hidden_state[0]
                model_logits.append(project(hidden, model.get_output_embeddings().weight).detach())
            del model, hidden
            torch.cuda.empty_cache()
        zp, zq = model_logits
        actual = paired_statistics(zp, zq, tokens[1:])
        expected = reference(zp, zq, tokens[1:])
        torch.testing.assert_close(actual.double(), expected, atol=5e-5, rtol=5e-5)
        results["real_models"] = dict(
            student=args.student,
            teacher=args.teacher,
            tokens=len(actual),
            max_error=(actual.double() - expected).abs().max().item(),
            mean=dict(zip(FIELDS, actual.mean(0).tolist(), strict=True)),
        )
    results["fields"] = FIELDS
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
