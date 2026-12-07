# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check explicit workload identity, bounded resume and one-time import."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.mirroropd.launchers import offline_evaluation as launcher
from examples.mirroropd.launchers.accuracy_protocols import extra_metrics, protocol
from verl.trainer.evaluation import standalone
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.offline import OfflineGenerationConfig, configure_tokenizer_support
from verl.trainer.evaluation.sample_grading import answer_text


def sample(index=0):
    p = protocol("math")
    return dict(
        id=f"sample-{index}",
        dataset="MATH-500",
        source_id="question",
        domain="math",
        sample_index=index,
        seed=p.sample_seed("MATH-500", "question", index),
        protocol_id=p.protocol_id,
        response_ids=[42],
        response_tokens=1,
        finish_reason="stop",
        status="ok",
        score=float(index == 0),
        canonical_score=float(index == 0),
    )


def specs(n=4, p=None):
    return {
        "MATH-500": DatasetSpec(name="MATH-500", domain="math", path="prepared", verifier="math", n=n, protocol="math")
    }, {"math": p or protocol("math")}


QUESTIONS = [dict(dataset="MATH-500", id="question", domain="math", prompt_ids=[1])]


def test_vocab_mask_and_answer_channel_preserve_native_semantics():
    calls = []
    configure_tokenizer_support(
        SimpleNamespace(collective_rpc=lambda *a, **k: calls.append((a, k))),
        SimpleNamespace(get_vocab=lambda: {"a": 4, "alias": 4, "b": 0}),
    )
    assert calls == [(("monkey_patch_model",), {"kwargs": {"legal_token_ids": [0, 4]}})]
    assert answer_text(dict(text="<think>unfinished")) == ""
    assert answer_text(dict(text="<think>work</think>42<eos>", terminal_tokens=["<eos>"])) == "42"


def test_resume_rejects_foreign_slot_seed_protocol_and_token_count():
    datasets, protocols = specs()
    seen, expected = standalone.validate_rows([sample()], QUESTIONS, datasets, protocols)
    assert len(seen) == 1 and len(expected) == 4
    for change in [
        dict(sample_index=4),
        dict(source_id="foreign"),
        dict(seed=1),
        dict(protocol_id="other"),
        dict(response_tokens=2),
    ]:
        with pytest.raises(ValueError):
            standalone.validate_rows([sample() | change], QUESTIONS, datasets, protocols)
    with pytest.raises(ValueError, match="Duplicate"):
        standalone.validate_rows([sample(), sample()], QUESTIONS, datasets, protocols)


def test_metrics_and_score_identity(tmp_path):
    from functools import partial

    datasets, protocols = specs()
    rows = [sample(i) for i in range(4)]
    for name in ["responses", "scores"]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    extra = partial(extra_metrics, primary_sample0=("MATH-500",))
    assert standalone.summarize(tmp_path, QUESTIONS, datasets, protocols, extra)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["eval/accuracy/MATH-500/avg_at_n"] == 0.25
    assert metrics["four_domain_primary/MATH-500/avg_at_1"] == 1
    rows[0]["id"] = "different"
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="different saved responses"):
        standalone.summarize(tmp_path, QUESTIONS, datasets, protocols, extra)


def explicit_config(tmp_path, n=4, p=None):
    datasets, protocols = specs(n, p)
    (tmp_path / "questions.json").write_text(json.dumps(QUESTIONS))
    config = dict(
        schema=1,
        model=dict(path=str(tmp_path), identity="model", files={}),
        questions=dict(path=str(tmp_path / "questions.json"), sha256="questions"),
        datasets={k: asdict(v) for k, v in datasets.items()},
        protocols={k: v.metadata() for k, v in protocols.items()},
        output=str(tmp_path / "results"),
        generation=OfflineGenerationConfig().metadata(),
        grading=asdict(standalone.GradingConfig()),
        canonical=True,
        primary_sample0=["MATH-500"],
    )
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps(config))
    return path


def test_score_phase_rejects_incomplete_generation_before_loading_engine(tmp_path, monkeypatch):
    path = explicit_config(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(launcher, "file_sha256", lambda _: "questions")
    monkeypatch.setattr(launcher, "model_inventory", lambda _: {})
    with pytest.raises(ValueError, match="complete saved generation"):
        launcher.worker(path, "score")


def test_saved_config_controls_samples_and_protocol(tmp_path, monkeypatch):
    p = GenerationProtocol(max_new_tokens=17, seed=123, stop_token_ids=(42,))
    path = explicit_config(tmp_path, 2, p)
    monkeypatch.setattr(launcher, "file_sha256", lambda _: "questions")
    monkeypatch.setattr(launcher, "model_inventory", lambda _: {})
    dest = tmp_path / "results"
    dest.mkdir()
    rows = [
        sample(i) | dict(seed=p.sample_seed("MATH-500", "question", i), protocol_id=p.protocol_id) for i in range(2)
    ]
    (dest / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from verl.trainer.evaluation.standalone import input_binding

    _, _, datasets, protocols, inputs = launcher.workload(path)
    (dest / "inputs.json").write_text(json.dumps(input_binding(inputs, datasets, protocols)))
    launcher.worker(path, "generate")
    assert json.loads((dest / "generation-complete.json").read_text())["expected"] == 2
    assert not (dest / "execution-inputs.json").exists()


def test_unknown_configuration_fields_are_rejected(tmp_path):
    path = explicit_config(tmp_path)
    value = json.loads(path.read_text())
    value["jobs"] = []
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="schema"):
        launcher.read_config(path)


def test_nested_math_pool_requires_cpu_visibility_and_preserves_default(monkeypatch):
    from types import SimpleNamespace

    from verl.trainer.evaluation import math_grading
    from verl.utils.reward_score import math_verify

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CUDA hidden"):
        math_grading.init_grader("forkserver")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(math_verify, "_pool", None)
    pools = []

    def create(**kwargs):
        pool = SimpleNamespace(settings=kwargs, shutdown=lambda **kwargs: None)
        pools.append(pool)
        return pool

    monkeypatch.setattr(math_verify, "ProcessPoolExecutor", create)
    math_grading.init_grader("forkserver")
    assert math_verify._get_pool() is pools[0]
    assert pools[0].settings["max_workers"] == 1
    assert pools[0].settings["mp_context"].get_start_method() == "forkserver"
    with pytest.raises(RuntimeError, match="already initialized"):
        math_verify.configure_pool()
    math_grading.close_grader()
    assert math_verify._pool is None
    assert math_verify._get_pool().settings["max_workers"] == 4
    assert math_verify._get_pool().settings["mp_context"].get_start_method() == "spawn"
    math_grading.close_grader()


def test_one_time_import_preserves_answers_and_rejects_changed_identity(tmp_path, monkeypatch):
    from examples.mirroropd.tools import import_checkpoint_evaluation as importer
    from verl.trainer.evaluation.artifacts import file_sha256

    source = tmp_path / "old"
    source.mkdir()
    questions = source / "questions.json"
    questions.write_text(json.dumps(QUESTIONS))
    qhash = file_sha256(questions)
    p = protocol("math")
    declared = dict(
        model="model", questions=qhash, datasets=["MATH-500"], protocols={"math": p.metadata()}, samples={"MATH-500": 4}
    )
    plan = dict(
        jobs=[dict(label="test", phase="math", datasets=["MATH-500"])],
        questions_sha256=qhash,
        models=dict(test=dict(path="model", identity="model", files={})),
        protocols=declared["protocols"],
        samples=declared["samples"],
    )
    (source / "plan.json").write_text(json.dumps(plan))
    output = source / "results/test/math"
    output.mkdir(parents=True)
    (output / "inputs.json").write_text(json.dumps(declared))
    raw = json.dumps(sample()) + "\n"
    (output / "responses.jsonl").write_text(raw)
    monkeypatch.setattr(importer, "model_inventory", lambda _: {})
    config_path = importer.convert(source, 0, tmp_path / "new")
    config, _, _ = launcher.read_config(config_path)
    assert (Path(config["output"]) / "responses.jsonl").read_text() == raw
    assert (output / "responses.jsonl").read_text() == raw
    assert json.loads((Path(config["output"]) / "inputs.json").read_text())["schema"] == 1
    (output / "responses.jsonl").write_text(json.dumps(sample() | dict(seed=1)) + "\n")
    with pytest.raises(ValueError, match="sampling identity"):
        importer.convert(source, 0, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_shard_cli_and_legacy_generation_config(tmp_path, monkeypatch):
    import sys

    path = explicit_config(tmp_path)
    config = json.loads(path.read_text())
    for name in ["kv_cache_dtype", "scheduling_order", "safetensors_load_strategy"]:
        del config["generation"][name]
    path.write_text(json.dumps(config))
    monkeypatch.setattr(launcher, "file_sha256", lambda _: "questions")
    monkeypatch.setattr(launcher, "model_inventory", lambda _: {})
    calls = []
    monkeypatch.setattr(launcher, "evaluate_checkpoint", lambda **kwargs: calls.append(kwargs))

    def cli(*flags):
        monkeypatch.setattr(sys, "argv", ["offline_evaluation", "--config", str(path), *flags])
        launcher.main()

    cli("--phase", "generate", "--shard-index", "1", "--num-shards", "2", "--shard-output", str(tmp_path / "second"))
    assert calls[0]["shard"] == (1, 2) and calls[0]["shard_output"] == tmp_path / "second"
    assert calls[0]["generation"] == OfflineGenerationConfig()
    merged = []
    monkeypatch.setattr(launcher, "merge_generation_shards", lambda dirs, *args: merged.append(dirs))
    cli("--phase", "merge-shards", "--num-shards", "2")
    assert merged[0] == [tmp_path / "results/shards" / f"shard-{i}-of-2" for i in range(2)]
    cli("--phase", "merge-shards", "--shard-dirs", "a", "b")
    assert merged[1] == [Path("a"), Path("b")]
    with pytest.raises(ValueError, match="both"):
        cli("--phase", "generate", "--shard-index", "0")
