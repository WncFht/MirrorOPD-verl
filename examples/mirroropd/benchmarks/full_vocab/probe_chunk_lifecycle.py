# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One-GPU installed-vLLM probe: keep pause versus sleep, seeded continuation."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM


async def run(args):
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enable_sleep_mode=True,
            enforce_eager=True,
            gpu_memory_utilization=0.45,
            max_model_len=2048,
            max_num_seqs=4,
            disable_log_stats=True,
        )
    )
    results = {}
    try:
        for mode in ("baseline", "baseline_repeat", "keep", "sleep"):
            sampled, checkpoint = [], []
            paused = False
            start = time.monotonic()
            events = {}
            params = SamplingParams(max_tokens=128, min_tokens=128, temperature=1.0, top_p=1.0, seed=42)
            async for output in engine.generate(
                {"prompt": "Explain carefully why the sum of two odd integers is even. " * 16},
                params,
                request_id="probe",
            ):
                sampled = list(output.outputs[0].token_ids)
                if mode in ("keep", "sleep") and not paused and len(sampled) >= 32:
                    checkpoint = sampled[:]
                    tick = time.monotonic()
                    await engine.pause_generation(mode="keep", clear_cache=False)
                    events["pause_seconds"] = time.monotonic() - tick
                    tick = time.monotonic()
                    if mode == "sleep":
                        await engine.sleep(level=1, mode="keep")
                        events["sleep_seconds"] = time.monotonic() - tick
                        tick = time.monotonic()
                        await engine.wake_up()
                        events["wake_seconds"] = time.monotonic() - tick
                    await engine.resume_generation()
                    paused = True
            assert sampled[: len(checkpoint)] == checkpoint
            assert len(sampled) == 128
            results[mode] = dict(
                tokens=sampled, checkpoint_length=len(checkpoint), seconds=time.monotonic() - start, **events
            )
        for mode in ("baseline_repeat", "keep", "sleep"):
            results[mode]["same_seed_matches_baseline"] = results[mode]["tokens"] == results["baseline"]["tokens"]
            results[mode]["first_difference"] = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(results[mode]["tokens"], results["baseline"]["tokens"], strict=True))
                    if a != b
                ),
                None,
            )
        for item in results.values():
            item.pop("tokens")
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
