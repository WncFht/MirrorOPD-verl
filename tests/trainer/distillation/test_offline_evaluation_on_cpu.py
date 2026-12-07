# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise bounded offline admission and cancellation without CUDA."""

import sys
from types import SimpleNamespace

import pytest

from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig


def test_compilation_is_explicit_and_incompatible_with_eager():
    config = OfflineGenerationConfig(compilation_mode=3, attention_backend="FLASHINFER")
    assert config.metadata()["compilation_mode"] == 3
    with pytest.raises(ValueError, match="mode"):
        OfflineGenerationConfig(compilation_mode=1)
    with pytest.raises(ValueError, match="Eager"):
        OfflineGenerationConfig(compilation_mode=3, enforce_eager=True)


@pytest.mark.parametrize(
    "dtype, strategy", [("auto", None), ("fp8", "prefetch"), ("fp8_e4m3", "eager"), ("fp8_e5m2", "lazy")]
)
def test_engine_passes_profiled_knobs_to_native_vllm(monkeypatch, dtype, strategy):
    calls = []
    engine = SimpleNamespace(collective_rpc=lambda *args, **kwargs: None)

    def llm(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(llm_engine=engine)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm))
    config = OfflineGenerationConfig(
        attention_backend="FLASHINFER",
        compilation_mode=3,
        kv_cache_dtype=dtype,
        safetensors_load_strategy=strategy,
        gpu_memory_utilization=0.91,
    )
    value = OfflineCheckpointEngine("model", SimpleNamespace(get_vocab=lambda: {"a": 42}), config)
    assert calls[0]["attention_config"] == {"backend": "FLASHINFER"}
    assert calls[0]["compilation_config"] == {"mode": 3, "cudagraph_mode": "FULL"}
    assert calls[0]["gpu_memory_utilization"] == 0.91
    assert calls[0]["kv_cache_dtype"] == dtype
    if strategy is None:
        assert "safetensors_load_strategy" not in calls[0]
    else:
        assert calls[0]["safetensors_load_strategy"] == strategy
    assert set(value.startup_timing) == {
        "engine_init_seconds",
        "vocabulary_setup_seconds",
        "vllm_import_seconds",
        "total_seconds",
    }
    assert all(value >= 0 for value in value.startup_timing.values())


@pytest.mark.parametrize("field", ["scheduling_order", "kv_cache_dtype", "safetensors_load_strategy"])
def test_invalid_generation_config(field):
    with pytest.raises(ValueError, match=field):
        OfflineGenerationConfig(**{field: "unknown"})


def transport(monkeypatch):
    class Params:
        def __init__(self, **kwargs):
            self.values = kwargs

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=Params))
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(
            RepetitionDetectionParams=lambda **kwargs: kwargs, RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")
        ),
    )
    active, admitted, aborted = {}, [], []

    def add(rid, prompt, params):
        active[rid] = params
        admitted.append(rid)
        assert len(active) <= 2

    def step():
        rid = next(iter(active))
        active.pop(rid)
        return [SimpleNamespace(finished=True, request_id=rid, outputs=[SimpleNamespace(token_ids=[42])])]

    value = OfflineCheckpointEngine.__new__(OfflineCheckpointEngine)
    value.config = OfflineGenerationConfig(max_num_seqs=2, request_window=2)
    value.engine = SimpleNamespace(add_request=add, step=step, abort_request=lambda ids: aborted.extend(ids))
    value.timing = dict(engine_step_seconds=0.0, consumer_seconds=0.0, decode_steps=0, completed=0, inflight=0)
    return value, admitted, aborted


def requests():
    for i in range(5):
        yield str(i), i, [1, 2], dict(max_tokens=10, seed=i, repetition_detection=dict(max_pattern_size=8))


def test_rolling_admission_is_bounded_and_cancellation_aborts_remaining(monkeypatch):
    value, admitted, aborted = transport(monkeypatch)
    stream = value.generate(requests())
    assert next(stream)[0] == 0
    assert admitted == ["0", "1"]
    stream.close()
    assert aborted == ["1"]


def test_all_requests_finish_once_and_context_overflow_aborts(monkeypatch):
    value, admitted, aborted = transport(monkeypatch)
    assert [context for context, _ in value.generate(requests())] == list(range(5))
    assert len(admitted) == 5 and not aborted
    invalid = [("a", 0, [1], dict(max_tokens=1)), ("b", 1, [1], dict(max_tokens=40000))]
    with pytest.raises(ValueError, match="context"):
        list(value.generate(invalid))
    assert aborted == ["a"]


def test_close_shuts_down_core_once_and_prevents_reuse():
    value = OfflineCheckpointEngine.__new__(OfflineCheckpointEngine)
    calls = []
    value._closed = False
    value.engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: calls.append("shutdown")))
    value.close()
    value.close()
    assert calls == ["shutdown"]
    with pytest.raises(RuntimeError, match="closed"):
        next(value.generate([]))


def test_failed_vocabulary_setup_closes_owned_engine(monkeypatch):
    calls = []

    def rpc(*args, **kwargs):
        raise ValueError("invalid vocabulary")

    engine = SimpleNamespace(collective_rpc=rpc, engine_core=SimpleNamespace(shutdown=lambda: calls.append("shutdown")))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: SimpleNamespace(llm_engine=engine)))
    with pytest.raises(ValueError, match="invalid vocabulary"):
        OfflineCheckpointEngine("model", SimpleNamespace(get_vocab=lambda: {"a": 1}), OfflineGenerationConfig())
    assert calls == ["shutdown"]
