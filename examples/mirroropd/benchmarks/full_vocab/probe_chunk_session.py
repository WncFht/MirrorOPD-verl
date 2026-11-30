# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Probe installed vLLM resumable input: checkpoint, tail handoff, peer progress."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


async def run(args):
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            enforce_eager=True,
            gpu_memory_utilization=0.45,
            max_model_len=2048,
            max_num_seqs=4,
            disable_log_stats=True,
        )
    )
    tokenizer = engine.renderer.tokenizer
    prompt = tokenizer.encode("Explain carefully why the sum of two odd integers is even. " * 8)

    def params(length):
        return SamplingParams(
            max_tokens=length,
            min_tokens=length,
            ignore_eos=True,
            temperature=0,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )

    async def plain(request_id, length):
        tokens = []
        async for output in engine.generate({"prompt_token_ids": list(prompt)}, params(length), request_id):
            tokens.extend(output.outputs[0].token_ids)
        return tokens

    try:
        baseline = await plain("baseline", 64)
        updates = asyncio.Queue()
        checkpoint, resume = asyncio.Event(), asyncio.Event()
        results = {}
        await updates.put(StreamingInput(prompt={"prompt_token_ids": list(prompt)}, sampling_params=params(32)))

        async def inputs():
            while (item := await updates.get()) is not None:
                yield item

        async def session():
            tokens, lengths, contexts = [], [], []
            async for output in engine.generate(inputs(), params(32), "session"):
                if not output.outputs:
                    continue
                part = output.outputs[0]
                tokens.extend(part.token_ids)
                if part.finish_reason == "length" and (not lengths or len(tokens) != lengths[-1]):
                    lengths.append(len(tokens))
                    contexts.append(list(output.prompt_token_ids))
                    if len(lengths) == 1:
                        checkpoint.set()
                        start = time.monotonic()
                        await resume.wait()
                        results["checkpoint_wait_seconds"] = time.monotonic() - start
                        # vLLM discards the last uncomputed sample at turn handoff.
                        # Reinsert it as input; it remains an action in our trajectory.
                        await updates.put(
                            StreamingInput(prompt={"prompt_token_ids": tokens[-1:]}, sampling_params=params(32))
                        )
                    else:
                        await updates.put(None)
            results.update(
                checkpoint_lengths=lengths,
                generated_tokens=len(tokens),
                greedy_matches_baseline=tokens == baseline,
                resumed_context_matches=contexts[-1] == prompt + tokens[:32],
                frontend_prompt_records_only_inputs=contexts[-1] == prompt + tokens[31:32],
                first_difference=next(
                    (i for i, (a, b) in enumerate(zip(tokens, baseline, strict=False)) if a != b), None
                ),
            )
            print(json.dumps(results), flush=True)
            assert lengths == [32, 64]
            assert len(tokens) == 64
            # The frontend currently omits generated history from prompt metadata.
            # Own the trajectory separately; greedy continuation checks real context.
            assert results["greedy_matches_baseline"]
            assert results["frontend_prompt_records_only_inputs"]

        task = asyncio.create_task(session())
        await asyncio.wait_for(checkpoint.wait(), 60)
        # Run a new request while the first session is parked, without global pause.
        start = time.monotonic()
        peer = await plain("peer", 96)
        results.update(peer_generated_tokens=len(peer), peer_seconds=time.monotonic() - start)
        assert len(peer) == 96
        resume.set()
        await asyncio.wait_for(task, 60)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
