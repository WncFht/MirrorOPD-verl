# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise arbitrary workloads and process ownership without models or CUDA."""

import json

import pytest

from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.standalone import evaluate_checkpoint, input_binding


def fixed_grade(row, question):
    return row | dict(score=1.0, status="ok", answer="42")


def fixture_workload(output):
    protocol = GenerationProtocol(max_new_tokens=17, answer_channel="whole_response", seed=123)
    dataset = DatasetSpec(name="custom", domain="math", path="prepared", verifier="math", n=2, protocol="custom")
    questions = [dict(dataset="custom", id="q", domain="math", prompt_ids=[1])]
    rows = [
        dict(
            id=f"answer-{i}",
            dataset="custom",
            source_id="q",
            domain="math",
            sample_index=i,
            seed=protocol.sample_seed("custom", "q", i),
            protocol_id=protocol.protocol_id,
            response_ids=[42],
            response_tokens=1,
            finish_reason="stop",
            text="42",
        )
        for i in range(2)
    ]
    output.mkdir()
    (output / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = dict(
        model="unused",
        questions=questions,
        datasets={"custom": dataset},
        protocols={"custom": protocol},
        output=output,
        inputs=dict(model="bound-model", questions="bound-questions"),
        grade_one=fixed_grade,
    )
    (output / "inputs.json").write_text(json.dumps(input_binding(args["inputs"], args["datasets"], args["protocols"])))
    return args


def test_unbound_saved_results_are_not_silently_adopted(tmp_path):
    args = fixture_workload(tmp_path / "result")
    binding = args["output"] / "inputs.json"
    binding.unlink()
    with pytest.raises(ValueError, match="lack an input binding"):
        evaluate_checkpoint(**args, phase="generate")
    assert not binding.exists()


def test_explicit_workload_scores_without_plan_and_rejects_changed_binding(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    args = fixture_workload(tmp_path / "result")
    evaluate_checkpoint(**args, phase="score")
    assert json.loads((args["output"] / "complete.json").read_text())["scores"] == 2
    assert not (args["output"] / "plan.json").exists()
    # Transport budgets may change on resume, scientific protocols may not.
    evaluate_checkpoint(**args, phase="score", generation=OfflineGenerationConfig(max_num_seqs=64))
    with pytest.raises(ValueError, match="different inputs"):
        evaluate_checkpoint(**(args | dict(protocols={"custom": GenerationProtocol(max_new_tokens=18)})), phase="score")


def test_saved_generation_does_not_create_cpu_pool(tmp_path, monkeypatch):
    from verl.trainer.evaluation import standalone

    args = fixture_workload(tmp_path / "result")

    def unexpected_pool(**kwargs):
        pytest.fail("Generation-only execution must not create a grading pool")

    monkeypatch.setattr(standalone.futures, "ProcessPoolExecutor", unexpected_pool)
    evaluate_checkpoint(**args, phase="generate")
    assert (args["output"] / "generation-complete.json").exists()
    assert not (args["output"] / "complete.json").exists()


def test_lcb_resume_batches_only_missing_slots(tmp_path):
    from dataclasses import replace
    from functools import partial

    from verl.trainer.evaluation.sample_grading import grade_sample
    from verl.trainer.evaluation.standalone import GradingConfig

    args = fixture_workload(tmp_path / "result")
    dest = args["output"]
    spec = replace(args["datasets"]["custom"], verifier="lcb", n=4)
    args["datasets"]["custom"] = spec
    args["questions"][0]["ground_truth"] = {"tests": [{"input": "0", "output": "5"}]}
    rows = [json.loads(line) for line in (dest / "responses.jsonl").read_text().splitlines()]
    protocol = args["protocols"]["custom"]
    for i, answer in enumerate(["", "no code", "```python\nprint(0)\n```", "```python\nprint(5)\n```"]):
        row = rows[0] | dict(sample_index=i, id=f"answer-{i}", seed=protocol.sample_seed("custom", "q", i), text=answer)
        if i < len(rows):
            rows[i] = row
        else:
            rows.append(row)
    (dest / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (dest / "inputs.json").write_text(json.dumps(input_binding(args["inputs"], args["datasets"], args["protocols"])))
    previous = rows[0] | dict(score=0.0, answer="", status="missing_final_answer", seconds=42)
    (dest / "scores.jsonl").write_text(json.dumps(previous) + '\n{"interrupted"')
    args["grade_one"] = partial(grade_sample, datasets=args["datasets"], protocols=args["protocols"])
    evaluate_checkpoint(**args, phase="score", grading=GradingConfig(workers=1, lcb_slot_dir=str(tmp_path / "slots")))
    scored = [json.loads(line) for line in (dest / "scores.jsonl").read_text().splitlines()]
    assert scored[0] == previous
    assert [r["score"] for r in scored] == [0, 0, 0, 1]
    assert all(r["status"] == "ok" and r["seconds"] >= 0 for r in scored[1:])
    events = [json.loads(line) for line in (tmp_path / "slots/events.jsonl").read_text().splitlines()]
    assert len(events) == 4 and len({e["supervisor_pid"] for e in events}) == 1


@pytest.fixture
def shard_workload(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace
    from types import SimpleNamespace

    from verl.trainer.evaluation import standalone

    args = fixture_workload(tmp_path / "saved")
    args["output"] = tmp_path / "merged"
    args["questions"] = [
        dict(dataset=name, id=f"q{i}", domain="math", prompt_ids=[1] * length)
        for i, (name, length) in enumerate([("custom", 8), ("long", 2), ("custom", 5), ("long", 3)])
    ]
    args["datasets"]["long"] = replace(args["datasets"]["custom"], name="long", protocol="long", n=3)
    args["protocols"]["long"] = replace(args["protocols"]["custom"], max_new_tokens=100)

    class Engine:
        def __init__(self, *args):
            self.timing = {}
            self.startup_timing = {}

        def generate(self, requests):
            for _, key, _, params in requests:
                assert params["seed"] == args["protocols"][key[0]].sample_seed(*key)
                yield key, SimpleNamespace(token_ids=[42], finish_reason="stop", stop_reason=None)

        def close(self):
            pass

    tokenizer = SimpleNamespace(decode=lambda *_args, **kw: "42", eos_token="eos", pad_token="pad")
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)),
    )
    monkeypatch.setattr(standalone, "OfflineCheckpointEngine", Engine)
    return args


def test_grouped_scheduling_and_legacy_shuffle(shard_workload):
    import random

    from verl.trainer.evaluation import standalone

    args = shard_workload
    questions, datasets, protocols = (args[name] for name in ["questions", "datasets", "protocols"])
    expected = standalone.slots(questions, datasets)
    shuffled = sorted(expected)
    random.Random(42).shuffle(shuffled)
    evaluate_checkpoint(**args, phase="generate")
    assert list(map(standalone.slot, standalone.records(args["output"] / "responses.jsonl"))) == shuffled

    dest = args["output"].with_name("grouped")
    evaluate_checkpoint(
        **(args | dict(output=dest)),
        phase="generate",
        generation=OfflineGenerationConfig(scheduling_order="grouped_lpt"),
    )
    assert list(map(standalone.slot, standalone.records(dest / "responses.jsonl"))) == [
        (q["dataset"], q["id"], i)
        for j in [3, 1, 0, 2]
        for q in [questions[j]]
        for i in range(datasets[q["dataset"]].n)
    ]
    shards = [standalone.shard_questions(questions, datasets, protocols, i, 2) for i in range(2)]
    assert [[q["id"] for q in shard] for shard in shards] == [["q3", "q2"], ["q1", "q0"]]
    assert standalone.shard_questions(reversed(questions), datasets, protocols, 0, 2) == shards[0]


def generate_shards(args, count):
    dirs = []
    for i in range(count):
        evaluate_checkpoint(**args, phase="generate", shard=(i, count))
        dirs.append(args["output"] / "shards" / f"shard-{i}-of-{count}")
    return dirs


def merge(args, dirs):
    from verl.trainer.evaluation.standalone import merge_generation_shards

    return merge_generation_shards(
        dirs, **{k: args[k] for k in ["output", "questions", "datasets", "protocols", "inputs"]}
    )


def test_merge_retry_empty_shard_integrity_and_score(shard_workload):
    args = shard_workload
    dirs = generate_shards(args, 5)
    # Retry generation and merge in reverse arrival order, including a worker with no questions.
    generate_shards(args, 5)
    merge(args, reversed(dirs))
    dest = args["output"]
    raw = (dest / "responses.jsonl").read_bytes()
    merge(args, dirs)
    assert (dest / "responses.jsonl").read_bytes() == raw
    assert json.loads((dest / "generation-complete.json").read_text())["expected"] == 10
    timing = json.loads((dest / "generation-timing.json").read_text())
    assert len(timing["shards"]) == 5
    assert timing["makespan_seconds"] == max(s["finished_at"] for s in timing["shards"]) - min(
        s["started_at"] for s in timing["shards"]
    )
    evaluate_checkpoint(**args, phase="score")
    assert json.loads((dest / "complete.json").read_text())["scores"] == 10


@pytest.mark.parametrize("damage", ["binding", "duplicate", "missing", "runtime", "completion", "repeated-shard"])
def test_invalid_shard_cannot_publish_partial_merge(shard_workload, damage):
    args = shard_workload
    dirs = generate_shards(args, 2)
    target = dirs[-1]
    if damage == "binding":
        path = target / "inputs.json"
        value = json.loads(path.read_text())
        value["inputs"]["model"] = "different"
        path.write_text(json.dumps(value))
    elif damage == "completion":
        (target / "generation-complete.json").unlink()
    elif damage == "repeated-shard":
        dirs[-1] = dirs[0]
    else:
        path = target / "responses.jsonl"
        rows = path.read_text().splitlines()
        if damage == "runtime":
            rows[0] = json.dumps(json.loads(rows[0]) | dict(runtime_id="foreign"))
        elif damage == "duplicate":
            rows.append(rows[0])
        else:
            rows.pop()
        path.write_text("\n".join(rows) + "\n")
    with pytest.raises((ValueError, FileNotFoundError)):
        merge(args, dirs)
    assert not (args["output"] / "responses.jsonl").exists()
    assert not (args["output"] / "generation-complete.json").exists()


def test_lcb_parquet_fixture_materialization_and_batch_chunking(tmp_path):
    from dataclasses import replace
    from functools import partial

    import pyarrow as pa
    import pyarrow.parquet as pq

    from verl.trainer.evaluation.sample_grading import grade_sample
    from verl.trainer.evaluation.standalone import GradingConfig

    pq_path = tmp_path / "lcb_tests.parquet"
    pq.write_table(
        pa.table(
            {
                "tests": [json.dumps([{"input": "2 3", "output": "5", "testtype": "stdin"}])],
                "metadata": [{"func_name": None}],
            }
        ),
        pq_path,
    )
    args = fixture_workload(tmp_path / "result")
    dest = args["output"]
    spec = replace(args["datasets"]["custom"], verifier="lcb", n=4)
    args["datasets"]["custom"] = spec
    args["questions"][0]["ground_truth"] = {"tests_ref": {"path": str(pq_path), "row": 0, "column": "tests"}}
    rows = [json.loads(line) for line in (dest / "responses.jsonl").read_text().splitlines()]
    protocol = args["protocols"]["custom"]
    programs = [
        "```python\na,b=map(int,input().split());print(a+b)\n```",
        "```python\nprint(0)\n```",
        "```python\na,b=map(int,input().split());print(a+b)\n```",
        "```python\nprint(1)\n```",
    ]
    for i, answer in enumerate(programs):
        row = rows[0] | dict(sample_index=i, id=f"answer-{i}", seed=protocol.sample_seed("custom", "q", i), text=answer)
        if i < len(rows):
            rows[i] = row
        else:
            rows.append(row)
    (dest / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (dest / "inputs.json").write_text(json.dumps(input_binding(args["inputs"], args["datasets"], args["protocols"])))
    args["grade_one"] = partial(grade_sample, datasets=args["datasets"], protocols=args["protocols"])
    slot_dir = tmp_path / "slots"
    evaluate_checkpoint(
        **args,
        phase="score",
        grading=GradingConfig(workers=2, lcb_max_batch_size=2, lcb_slot_dir=str(slot_dir), lcb_work_dir=str(tmp_path)),
    )
    scored = sorted(
        [json.loads(line) for line in (dest / "scores.jsonl").read_text().splitlines()],
        key=lambda r: r["sample_index"],
    )
    assert [r["score"] for r in scored] == [1.0, 0.0, 1.0, 0.0]
    events = [json.loads(line) for line in (slot_dir / "events.jsonl").read_text().splitlines()]
    assert len({e["supervisor_pid"] for e in events}) == 2


def test_configure_tokenizer_support_sorts_and_deduplicates_legal_token_ids():
    from unittest.mock import MagicMock

    from verl.trainer.evaluation.offline import configure_tokenizer_support

    engine = MagicMock()
    tokenizer = MagicMock()
    tokenizer.get_vocab.return_value = {"b": 5, "a": 2, "dup": 5, "z": 0}

    configure_tokenizer_support(engine, tokenizer)

    engine.collective_rpc.assert_called_once_with(
        "monkey_patch_model",
        kwargs={"legal_token_ids": [0, 2, 5]},
    )


def test_init_and_close_grader_lifecycle_and_cuda_guard(monkeypatch):
    import multiprocessing.util
    import os
    from unittest.mock import MagicMock

    from verl.trainer.evaluation import math_grading
    from verl.utils.reward_score import math_verify

    configure_pool = MagicMock()
    close_pool = MagicMock()
    finalize = MagicMock()
    monkeypatch.setattr(math_verify, "configure_pool", configure_pool)
    monkeypatch.setattr(math_verify, "close_pool", close_pool)
    monkeypatch.setattr(multiprocessing.util, "Finalize", finalize)

    for method in ("fork", "forkserver"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(ValueError, match="CUDA hidden"):
            math_grading.init_grader(math_start_method=method)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    math_grading.init_grader(math_start_method="forkserver")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["OMP_NUM_THREADS"] == "1"
    finalize.assert_called_once_with(None, math_grading.close_grader, exitpriority=20)
    configure_pool.assert_called_once_with(start_method="forkserver", max_workers=1)

    math_grading.close_grader()
    close_pool.assert_called_once_with()

    configure_pool.reset_mock()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    math_grading.init_grader(math_start_method=None)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    configure_pool.assert_not_called()
