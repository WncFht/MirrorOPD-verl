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
