# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired CUDA oracle & throughput benchmark for robust_prox Triton fusion and vllm_aligned."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from verl.trainer.distillation.full_vocab import full_vocab_objective_result
from verl.trainer.distillation.robust_prox import robust_prox_result
from verl.workers.config.distillation_spec import DistillationLossSettings


def _sync_time(fn, *, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    median_ms = times[len(times) // 2]
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    return median_ms, peak_mib


def _make_spec(objective: str, anchored: bool) -> DistillationLossSettings:
    if objective == "rprox_renyi":
        return DistillationLossSettings(
            names=("rprox_renyi",),
            payload_kind="hidden",
            objective="rprox_renyi",
            rprox_alpha=0.5,
            rprox_lambda=1.0 if anchored else 0.0,
            rprox_power=1.0,
            rprox_eps=0.1,
        )
    if objective == "rprox_fkl":
        return DistillationLossSettings(
            names=("rprox_fkl",),
            payload_kind="hidden",
            objective="rprox_fkl",
            rprox_lambda=1.0 if anchored else 0.0,
            rprox_power=1.0,
            rprox_eps=0.1,
        )
    if objective == "full_tv":
        return DistillationLossSettings(names=("full_tv",), payload_kind="hidden", objective="full_tv")
    if objective == "full_eopd":
        return DistillationLossSettings(
            names=("full_eopd",),
            payload_kind="hidden",
            objective="full_eopd",
            rprox_lambda=1.0 if anchored else 0.0,
        )
    if objective == "reverse_kl":
        return DistillationLossSettings(
            names=("mdpo",),
            payload_kind="hidden",
            objective="mdpo",
            kappa=0.0,
            eta=1.0,
        )
    raise ValueError(f"Unsupported objective: {objective}")


def benchmark_heads(n_tokens: int, vocab: int, d_s: int, d_t: int, warmup: int, repeats: int) -> list[dict]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    hs0 = torch.randn((n_tokens, d_s), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    ws0 = torch.randn((vocab, d_s), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    ht = torch.randn((n_tokens, d_t), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    wt = torch.randn((vocab, d_t), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    hq = (hs0 + 0.05 * torch.randn_like(hs0)).detach()
    wq = ws0.detach().clone()

    cases = [
        ("rprox_renyi", True),
        ("rprox_renyi", False),
        ("rprox_fkl", True),
        ("full_tv", False),
        ("full_eopd", True),
    ]
    rows = []

    # Reference Full-RKL precompute_fused
    rkl_spec = _make_spec("reverse_kl", False)

    def run_rkl():
        hs = hs0.detach().clone().requires_grad_(True)
        ws = ws0.detach().clone().requires_grad_(True)
        res = full_vocab_objective_result(
            hs, ws, ht, wt, spec=rkl_spec, backend="precompute_fused", token_chunk=256, vocab_chunk=8192
        )
        res.loss_sum.backward()
        return res.objective_rows.detach(), hs.grad.detach(), ws.grad.detach()

    rkl_ms, rkl_mib = _sync_time(run_rkl, warmup=warmup, repeats=repeats)
    rows.append(
        dict(
            objective="reverse_kl",
            anchored=False,
            baseline_backend="precompute_fused",
            baseline_ms=round(rkl_ms, 2),
            baseline_peak_mib=round(rkl_mib, 1),
        )
    )

    for obj, anchored in cases:
        spec = _make_spec(obj, anchored)

        def run_case(backend: str, token_chunk: int, _spec=spec, _anchored=anchored):
            hs = hs0.detach().clone().requires_grad_(True)
            ws = ws0.detach().clone().requires_grad_(True)
            res = robust_prox_result(
                hs,
                ws,
                ht,
                wt,
                spec=_spec,
                hq=hq if _anchored else None,
                wq=wq if _anchored else None,
                backend=backend,
                token_chunk=token_chunk,
                vocab_chunk=8192,
            )
            res.loss_sum.backward()
            return (
                res.objective_rows.detach(),
                res.token_diagnostics["teacher_rkl"].detach(),
                hs.grad.detach(),
                ws.grad.detach(),
            )

        ref_loss, ref_rkl, ref_dh, ref_dw = run_case("streaming", 256)
        fused_loss, fused_rkl, fused_dh, fused_dw = run_case("precompute", 256)
        fused512_loss, _, fused512_dh, fused512_dw = run_case("precompute", 512)

        loss_err = (fused_loss - ref_loss).abs().max().item()
        rkl_err = (fused_rkl - ref_rkl).abs().max().item()
        dh_rel = (fused_dh - ref_dh).float().norm().item() / max(ref_dh.float().norm().item(), 1e-12)
        dw_rel = (fused_dw - ref_dw).float().norm().item() / max(ref_dw.float().norm().item(), 1e-12)
        dh512_rel = (fused512_dh - ref_dh).float().norm().item() / max(ref_dh.float().norm().item(), 1e-12)
        dw512_rel = (fused512_dw - ref_dw).float().norm().item() / max(ref_dw.float().norm().item(), 1e-12)

        stream_ms, stream_mib = _sync_time(lambda: run_case("streaming", 256), warmup=warmup, repeats=repeats)
        fused_ms, fused_mib = _sync_time(lambda: run_case("precompute", 256), warmup=warmup, repeats=repeats)
        fused512_ms, fused512_mib = _sync_time(lambda: run_case("precompute", 512), warmup=warmup, repeats=repeats)

        rows.append(
            dict(
                objective=obj,
                anchored=anchored,
                streaming_ms=round(stream_ms, 2),
                streaming_peak_mib=round(stream_mib, 1),
                fused256_ms=round(fused_ms, 2),
                fused256_peak_mib=round(fused_mib, 1),
                speedup_256=round(stream_ms / fused_ms, 3),
                fused512_ms=round(fused512_ms, 2),
                fused512_peak_mib=round(fused512_mib, 1),
                speedup_512=round(stream_ms / fused512_ms, 3),
                max_loss_abs_err=loss_err,
                max_rkl_abs_err=rkl_err,
                dh_rel_l2_256=dh_rel,
                dw_rel_l2_256=dw_rel,
                dh_rel_l2_512=dh512_rel,
                dw_rel_l2_512=dw512_rel,
                loss512_abs_err=(fused512_loss - ref_loss).abs().max().item(),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--d-student", type=int, default=2048)
    parser.add_argument("--d-teacher", type=int, default=2560)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    results = benchmark_heads(args.tokens, args.vocab, args.d_student, args.d_teacher, args.warmup, args.repeats)
    payload = dict(
        gpu=torch.cuda.get_device_name(0),
        tokens=args.tokens,
        vocab=args.vocab,
        d_student=args.d_student,
        d_teacher=args.d_teacher,
        elapsed_s=round(time.monotonic() - t0, 2),
        results=results,
    )
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
