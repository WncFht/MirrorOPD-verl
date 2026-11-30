# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded decode-hidden capture: alignment, head reconstruction and chunk handoff."""

import argparse
import asyncio
import hashlib
import io
import json
import os
import time
from pathlib import Path

import torch
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


def validate_capture(payload, prompts, outputs):
    """Validate ownership and absolute pre-action positions against actual outputs."""
    captured = {}
    for row in payload["records"]:
        for key, position, action in zip(row["request_ids"], row["action_positions"], row["actions"], strict=True):
            captured.setdefault(key, []).append((position, int(action[0])))
    if set(captured) != set(outputs):
        raise ValueError(f"Captured request owners differ: {set(captured)} vs {set(outputs)}")
    for key, tokens in outputs.items():
        actual = sorted(captured[key])
        expected = [(len(prompts[key]) + i, token) for i, token in enumerate(tokens)]
        if actual != expected:
            raise ValueError(f"Captured action/position alignment differs for {key}: {actual[:3]} vs {expected[:3]}")
    return dict(
        tokens=payload["tokens"],
        bytes=payload["bytes"],
        probe_rows=payload["probe_rows"],
        reconstructed_logits_max_abs_error=payload["reconstructed_logits_max_abs_error"],
        fp32_projection_max_abs_error=payload["fp32_projection_max_abs_error"],
        owners=len(captured),
        action_alignment=True,
    )


async def run(args):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Decode hidden probe requires guardian ownership")
    args.output.mkdir(parents=True, exist_ok=True)
    from verl.workers.rollout.vllm_rollout import hidden_capture

    sources = [Path(__file__), Path(hidden_capture.__file__)]
    (args.output / "source-sha256.json").write_text(
        json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2) + "\n"
    )
    for source in sources:
        (args.output / source.name).write_bytes(source.read_bytes())
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            dtype="bfloat16",
            enforce_eager=not args.graph,
            async_scheduling=False,
            gpu_memory_utilization=0.45,
            max_model_len=max(4096, args.length + 1024, args.session_tokens + 1024),
            max_num_seqs=8,
            max_num_batched_tokens=512,
            enable_prefix_caching=True,
            disable_log_stats=True,
            worker_extension_cls="verl.workers.rollout.vllm_rollout.hidden_capture.HiddenCaptureExtension",
            hf_overrides={"head_dtype": "float32"} if args.head_dtype == "float32" else {},
        )
    )
    aliases = {}
    assign_request_id = engine.input_processor.assign_request_id

    def register_request(request):
        assign_request_id(request)
        aliases[request.request_id] = request.external_req_id

    engine.input_processor.assign_request_id = register_request
    results = dict(
        model=args.model,
        graph=args.graph,
        head_dtype=args.head_dtype,
        probe_rows=args.probe_rows,
        temperature=args.temperature,
        behavior_verified=False,
        cases=[],
    )
    prompt = engine.renderer.tokenizer.encode("Explain carefully why the sum of two odd integers is even. " * 32)

    def params(length):
        return SamplingParams(
            max_tokens=length,
            ignore_eos=True,
            temperature=args.temperature,
            top_p=1.0,
            top_k=-1,
            seed=42,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )

    async def plain(key, length, prefix):
        tokens = []
        async for output in engine.generate({"prompt_token_ids": prefix}, params(length), key):
            if output.outputs:
                tokens.extend(output.outputs[0].token_ids)
        return tokens

    async def rpc(name, **kwargs):
        if name == "drain_hidden_capture":
            blob = (await engine.collective_rpc("drain_hidden_capture_bytes", kwargs=kwargs))[0]
            payload = torch.load(io.BytesIO(blob), weights_only=True)
            for row in payload["records"]:
                row["internal_request_ids"] = row["request_ids"]
                row["request_ids"] = [aliases[key] for key in row["internal_request_ids"]]
            return payload
        return (await engine.collective_rpc(name, kwargs=kwargs))[0]

    try:
        await plain("warmup", 32, prompt)
        await rpc(
            "configure_hidden_capture", max_tokens=max(8 * args.length, args.session_chunk), probe_rows=args.probe_rows
        )
        for repeat in range(2):
            for enabled in (False, True) if repeat == 0 else (True, False):
                await rpc("set_hidden_capture", enabled=enabled)
                keys = [f"r{repeat}-capture{enabled}-{i}" for i in range(8)]
                prompts = {key: prompt[: len(prompt) - i * 11] for i, key in enumerate(keys)}
                started = time.perf_counter()
                values = await asyncio.gather(*(plain(k, args.length, prompts[k]) for k in keys))
                elapsed = time.perf_counter() - started
                outputs = dict(zip(keys, values, strict=True))
                row = dict(
                    repeat=repeat, capture=enabled, generation_seconds=elapsed, generated_tokens=sum(map(len, values))
                )
                row["token_sha256_by_slot"] = [hashlib.sha256(json.dumps(v).encode()).hexdigest() for v in values]
                if enabled:
                    start = time.perf_counter()
                    payload = await rpc("drain_hidden_capture")
                    drain_seconds = time.perf_counter() - start
                    payload.update(
                        prompts=prompts,
                        outputs=outputs,
                        model=args.model,
                        head_dtype=args.head_dtype,
                        temperature=args.temperature,
                        sampling=dict(
                            temperature=args.temperature, top_p=1.0, top_k=-1, min_tokens=0, ignore_eos=True, seed=42
                        ),
                    )
                    torch.save(payload, args.output / f"capture-r{repeat}.pt")
                    start = time.perf_counter()
                    row.update(validate_capture(payload, prompts, outputs))
                    row["drain_validation_seconds"] = drain_seconds + time.perf_counter() - start
                results["cases"].append(row)
                (args.output / "progress.json").write_text(json.dumps(results, indent=2) + "\n")
        for repeat in range(2):
            pair = [r for r in results["cases"] if r["repeat"] == repeat]
            identical = sum(
                a == b for a, b in zip(pair[0]["token_sha256_by_slot"], pair[1]["token_sha256_by_slot"], strict=True)
            )
            for row in pair:
                row["identical_output_owners_with_capture_toggle"] = identical
        # Native session: the final sample is reinserted as the next turn's input.
        # vLLM extends the submitted prompt list on streaming updates. Keep an
        # immutable baseline for absolute action positions and saved evidence.
        initial_prompt = tuple(prompt)
        await rpc("set_hidden_capture", enabled=True)
        updates = asyncio.Queue()
        await updates.put(
            StreamingInput(
                prompt={"prompt_token_ids": list(initial_prompt)}, sampling_params=params(args.session_chunk)
            )
        )

        async def inputs():
            while (item := await updates.get()) is not None:
                yield item

        tokens, drains = [], []
        session_started = time.perf_counter()
        drain_seconds = 0.0
        async for output in engine.generate(inputs(), params(args.session_chunk), "session"):
            if not output.outputs:
                continue
            part = output.outputs[0]
            tokens.extend(part.token_ids)
            if part.finish_reason == "length":
                started = time.perf_counter()
                drains.append(await rpc("drain_hidden_capture"))
                drain_seconds += time.perf_counter() - started
                if len(tokens) < args.session_tokens:
                    await updates.put(
                        StreamingInput(
                            prompt={"prompt_token_ids": tokens[-1:]},
                            sampling_params=params(min(args.session_chunk, args.session_tokens - len(tokens))),
                        )
                    )
                else:
                    await updates.put(None)
        joined = dict(
            records=[r for p in drains for r in p["records"]],
            tokens=sum(p["tokens"] for p in drains),
            bytes=sum(p["bytes"] for p in drains),
            probe_rows=sum(p["probe_rows"] for p in drains),
            reconstructed_logits_max_abs_error=max(
                (
                    p["reconstructed_logits_max_abs_error"]
                    for p in drains
                    if p["reconstructed_logits_max_abs_error"] is not None
                ),
                default=None,
            ),
            fp32_projection_max_abs_error=max(
                (p["fp32_projection_max_abs_error"] for p in drains if p["fp32_projection_max_abs_error"] is not None),
                default=None,
            ),
        )
        # Session engine IDs may change per turn; record them explicitly and use
        # absolute positions to validate continuity rather than guessing aliases.
        flat = sorted(
            (position, int(action[0]))
            for r in joined["records"]
            for position, action in zip(r["action_positions"], r["actions"], strict=True)
        )
        joined.update(initial_prompt=list(initial_prompt), output_tokens=list(tokens))
        torch.save(joined, args.output / "session.pt")
        assert flat == [(len(initial_prompt) + i, token) for i, token in enumerate(tokens)]
        assert len(tokens) == args.session_tokens
        results["session"] = dict(
            tokens=len(tokens),
            chunks=len(drains),
            action_alignment=True,
            seconds=time.perf_counter() - session_started,
            drain_validation_seconds=drain_seconds,
            reconstructed_logits_max_abs_error=joined["reconstructed_logits_max_abs_error"],
            fp32_projection_max_abs_error=joined["fp32_projection_max_abs_error"],
            owners=sorted({key for r in joined["records"] for key in r["request_ids"]}),
        )
        current = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        if current != json.loads((args.output / "source-sha256.json").read_text()):
            raise RuntimeError("Probe source changed during execution; results are not a frozen-source measurement")
        results["complete"] = True
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--head-dtype", choices=("model", "float32"), default="model")
    parser.add_argument("--probe-rows", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--session-tokens", type=int, default=64)
    parser.add_argument("--session-chunk", type=int, default=32)
    args = parser.parse_args()
    if not 0 < args.session_chunk <= args.session_tokens <= 16384 or not 0 < args.length <= 16384:
        parser.error("Require 0 < session-chunk <= session-tokens <= 16384 and 0 < length <= 16384")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
