# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""vLLM engine and bounded continuation sessions owned by one laboratory rank."""

import asyncio
import threading
import time


class Decoder:
    def __init__(self, args, rank):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.rank = rank
        self.sessions = {}
        self.asleep = False
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

        async def create():
            capture = (
                dict(
                    async_scheduling=False,
                    hf_overrides={"head_dtype": "float32"},
                    worker_extension_cls="verl.workers.rollout.vllm_rollout.hidden_capture.HiddenCaptureExtension",
                )
                if args.decoder_hidden
                else {}
            )
            graph = (
                dict(
                    compilation_config=dict(
                        mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]
                    )
                )
                if args.cuda_graph
                else {}
            )
            return AsyncLLM.from_engine_args(
                AsyncEngineArgs(
                    model=args.student,
                    dtype="bfloat16",
                    enforce_eager=not args.cuda_graph,
                    enable_sleep_mode=True,
                    gpu_memory_utilization=args.memory_fraction,
                    max_model_len=17408,
                    max_num_seqs=64,
                    max_num_batched_tokens=8192,
                    enable_prefix_caching=True,
                    disable_log_stats=True,
                    seed=42,
                    **graph,
                    **capture,
                )
            )

        self.engine = asyncio.run_coroutine_threadsafe(create(), self.loop).result()
        self.decoder_hidden = None
        if args.decoder_hidden:
            from verl.workers.rollout.vllm_rollout.decoder_hidden_client import DecoderHiddenClient

            self.decoder_hidden = DecoderHiddenClient(self.engine)
            asyncio.run_coroutine_threadsafe(self.decoder_hidden.configure(8192), self.loop).result()

    def sleep(self):
        if not self.asleep:
            asyncio.run_coroutine_threadsafe(self.engine.sleep(level=1), self.loop).result()
            self.asleep = True

    def wake(self):
        if self.asleep:
            asyncio.run_coroutine_threadsafe(self.engine.wake_up(), self.loop).result()
            self.asleep = False

    async def generate(self, command):
        from vllm import SamplingParams

        start = time.time()
        params = SamplingParams(
            max_tokens=command["length"],
            temperature=command.get("temperature", 1.0),
            top_p=1.0,
            top_k=-1,
            logprobs=1,
            seed=command["seed"],
            detokenize=False,
            ignore_eos=command.get("ignore_eos", False),
        )
        last = None
        async for output in self.engine.generate(
            {"prompt_token_ids": command["prefix"]}, params, command["request_id"]
        ):
            last = output
        if last is None or not last.outputs:
            raise RuntimeError("Empty generation result")
        item = last.outputs[0]
        tokens = list(item.token_ids)
        return dict(
            tokens=tokens,
            sampled_logprobs=[float(p[t].logprob) for t, p in zip(tokens, item.logprobs, strict=True)],
            finish_reason=item.finish_reason,
            cached_tokens=getattr(last, "num_cached_tokens", None),
            prefix_tokens=len(command["prefix"]),
            seconds=time.time() - start,
            started=start,
            ended=time.time(),
            gpu=self.rank,
        )

    async def generate_session(self, command):
        from vllm import SamplingParams
        from vllm.engine.protocol import StreamingInput
        from vllm.sampling_params import RequestOutputKind

        start = time.time()
        key = command["session_id"]
        params = SamplingParams(
            max_tokens=command["length"],
            temperature=command.get("temperature", 1.0),
            top_p=1.0,
            top_k=-1,
            seed=command["seed"],
            detokenize=False,
            logprobs=1,
            ignore_eos=command.get("ignore_eos", False),
            output_kind=RequestOutputKind.DELTA,
        )
        state = self.sessions.get(key)
        if state is None:
            state = dict(inputs=asyncio.Queue(), outputs=asyncio.Queue(), tokens=[], logprobs=[])
            self.sessions[key] = state

            async def inputs():
                while (item := await state["inputs"].get()) is not None:
                    yield item

            async def drive():
                tokens, logprobs = [], []
                cached = None
                try:
                    async for output in self.engine.generate(inputs(), params, key):
                        if not output.outputs:
                            continue
                        part = output.outputs[0]
                        tokens.extend(part.token_ids)
                        logprobs.extend(float(p[t].logprob) for t, p in zip(part.token_ids, part.logprobs, strict=True))
                        cached = getattr(output, "num_cached_tokens", cached)
                        if part.finish_reason is not None:
                            await state["outputs"].put(
                                dict(
                                    tokens=tokens,
                                    sampled_logprobs=logprobs,
                                    finish_reason=part.finish_reason,
                                    cached_tokens=cached,
                                )
                            )
                            tokens, logprobs = [], []
                            if part.finish_reason == "stop":
                                await state["inputs"].put(None)
                except BaseException as error:
                    await state["outputs"].put(error)

            state["task"] = asyncio.create_task(drive())
            prompt = command["prefix"]
        else:
            prompt = command["prefix"]
            if (
                len(prompt) != state["prompt_length"] + len(state["tokens"])
                or prompt[-len(state["tokens"]) :] != state["tokens"]
            ):
                raise ValueError("Resumable rollout trajectory owner/offset mismatch")
            prompt = state["tokens"][-1:]
        state.setdefault("prompt_length", len(command["prefix"]))
        await state["inputs"].put(StreamingInput(prompt={"prompt_token_ids": prompt}, sampling_params=params))
        result = await state["outputs"].get()
        if isinstance(result, BaseException):
            raise result
        state["tokens"].extend(result["tokens"])
        return result | dict(
            seconds=time.time() - start,
            started=start,
            ended=time.time(),
            prefix_tokens=len(command["prefix"]),
            gpu=self.rank,
            native_session=True,
        )

    async def release_session(self, key):
        state = self.sessions.pop(key, None)
        if state:
            await state["inputs"].put(None)
            await asyncio.wait_for(state["task"], timeout=30)

    def submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def shutdown(self):
        async def close():
            self.engine.shutdown()

        self.submit(close())
