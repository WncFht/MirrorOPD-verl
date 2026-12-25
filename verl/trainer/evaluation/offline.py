# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded standalone checkpoint transport, sharing native vLLM worker semantics.

NativeGenerator owns trainer/Ray servers and Parquet publication. This adapter
owns a standalone TP1 engine for already-tokenized frozen checkpoint requests;
callers retain their artifact format and GenerationProtocol sample identities.
"""

import time
from dataclasses import asdict, dataclass


def configure_tokenizer_support(engine, tokenizer):
    """Install the native vocabulary mask before admitting requests."""
    engine.collective_rpc("monkey_patch_model", kwargs={"legal_token_ids": sorted(set(tokenizer.get_vocab().values()))})


@dataclass(frozen=True)
class OfflineGenerationConfig:
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 8192
    request_window: int = 256
    gpu_memory_utilization: float = 0.88
    enforce_eager: bool = False
    max_model_len: int = 32768
    attention_backend: str | None = None
    compilation_mode: int = 0
    kv_cache_dtype: str = "auto"
    scheduling_order: str = "shuffled"
    safetensors_load_strategy: str | None = None
    tensor_parallel_size: int = 1

    def __post_init__(self):
        if min(self.max_num_seqs, self.max_num_batched_tokens, self.request_window, self.max_model_len) < 1:
            raise ValueError("Evaluation transport budgets must be positive")
        if type(self.tensor_parallel_size) is not int or self.tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be a positive integer")
        if self.request_window < self.max_num_seqs or not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("Invalid request window or GPU memory fraction")
        if self.compilation_mode not in {0, 3}:
            raise ValueError("Offline compilation mode must be 0 or 3")
        if self.enforce_eager and self.compilation_mode:
            raise ValueError("Eager execution cannot enable compilation")
        if self.kv_cache_dtype not in {"auto", "fp8", "fp8_e4m3", "fp8_e5m2"}:
            raise ValueError("Invalid kv_cache_dtype")
        if self.scheduling_order not in {"shuffled", "grouped_lpt"}:
            raise ValueError("Invalid scheduling_order")
        if self.safetensors_load_strategy not in {None, "prefetch", "eager", "lazy"}:
            raise ValueError("Invalid safetensors_load_strategy")

    def metadata(self):
        return asdict(self)


class OfflineCheckpointEngine:
    """One bounded engine; CPU grading and artifact publication stay outside it."""

    def __init__(self, model, tokenizer, config, *, profiler_config=None, logits_processors=None):
        started = tick = time.monotonic()
        from vllm import LLM

        self.startup_timing = {"vllm_import_seconds": time.monotonic() - tick}
        self._closed = False
        self.config = config
        loader = {}
        if logits_processors is not None:
            loader["logits_processors"] = logits_processors
        if config.safetensors_load_strategy is not None:
            loader["safetensors_load_strategy"] = config.safetensors_load_strategy
        tick = time.monotonic()
        self.llm = LLM(
            model=str(model),
            dtype="bfloat16",
            tensor_parallel_size=config.tensor_parallel_size,
            kv_cache_dtype=config.kv_cache_dtype,
            max_model_len=config.max_model_len,
            max_num_seqs=config.max_num_seqs,
            max_num_batched_tokens=config.max_num_batched_tokens,
            gpu_memory_utilization=config.gpu_memory_utilization,
            enforce_eager=config.enforce_eager,
            compilation_config={
                "mode": config.compilation_mode,
                "cudagraph_mode": "NONE" if config.enforce_eager else "FULL",
            },
            attention_config={"backend": config.attention_backend},
            enable_prefix_caching=True,
            seed=42,
            generation_config="vllm",
            disable_log_stats=False,
            profiler_config=profiler_config,
            worker_extension_cls="verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension",
            **loader,
        )
        self.startup_timing["engine_init_seconds"] = time.monotonic() - tick
        self.engine = self.llm.llm_engine
        tick = time.monotonic()
        try:
            configure_tokenizer_support(self.engine, tokenizer)
        except BaseException:
            self.close()
            raise
        self.startup_timing["vocabulary_setup_seconds"] = time.monotonic() - tick
        self.startup_timing["total_seconds"] = time.monotonic() - started
        self.timing = dict(engine_step_seconds=0.0, consumer_seconds=0.0, decode_steps=0, completed=0, inflight=0)

    def close(self):
        """Shut down this engine core; worker process exit releases CUDA state."""
        if not self._closed:
            self.engine.engine_core.shutdown()
            self._closed = True

    def generate(self, requests):
        """Yield (request context, final prediction) from (id, context, ids, params).

        Admission is lazy and bounded. The caller must close the iterator on
        cancellation; all unfinished requests are then aborted before reuse.
        """
        from vllm import SamplingParams
        from vllm.sampling_params import RepetitionDetectionParams, RequestOutputKind

        if getattr(self, "_closed", False):
            raise RuntimeError("Offline engine is closed")
        source = iter(requests)
        inflight = {}
        self.timing.setdefault("admission_seconds", 0.0)
        self.timing.setdefault("admitted", 0)
        try:
            exhausted = False
            while inflight or not exhausted:
                tick = time.monotonic()
                while not exhausted and len(inflight) < self.config.request_window:
                    request = next(source, None)
                    if request is None:
                        exhausted = True
                        break
                    rid, context, prompt, sampling = request
                    if rid in inflight:
                        raise ValueError("Duplicate in-flight request identity")
                    params = dict(sampling)
                    if not prompt or len(prompt) + params["max_tokens"] > self.config.max_model_len:
                        raise ValueError("Evaluation request exceeds declared context; no silent truncation")
                    if params.get("repetition_detection") is not None:
                        params["repetition_detection"] = RepetitionDetectionParams(**params["repetition_detection"])
                    params.update(output_kind=RequestOutputKind.FINAL_ONLY, detokenize=False)
                    self.engine.add_request(rid, {"prompt_token_ids": prompt}, SamplingParams(**params))
                    inflight[rid] = context
                    self.timing["admitted"] += 1
                self.timing["admission_seconds"] += time.monotonic() - tick
                self.timing["inflight"] = len(inflight)
                if not inflight:
                    break
                tick = time.monotonic()
                outputs = self.engine.step()
                self.timing["engine_step_seconds"] += time.monotonic() - tick
                self.timing["decode_steps"] += 1
                for output in outputs:
                    if not output.finished:
                        continue
                    context = inflight.pop(output.request_id)
                    self.timing["completed"] += 1
                    self.timing["inflight"] = len(inflight)
                    tick = time.monotonic()
                    yield context, output.outputs[0]
                    self.timing["consumer_seconds"] += time.monotonic() - tick
        finally:
            if inflight:
                self.engine.abort_request(list(inflight))
                self.timing["inflight"] = 0
