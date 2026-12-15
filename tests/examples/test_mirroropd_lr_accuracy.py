# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for paired OPD learning-rate accuracy analysis."""

import json

import pytest

from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_accuracy import read_scores, summarize
from verl.trainer.evaluation.config import GenerationProtocol


def write_eval(root, *, offset, n=2, question_ids=("q0", "q1")):
    root.mkdir()
    inputs = {
        "schema": 1,
        "inputs": {"model": f"model-{offset}", "questions": "same", "canonical": True, "primary_sample0": []},
        "protocols": {"math": {"temperature": 1.0, "seed": 42}},
        "datasets": {"MATH-500": {"domain": "math", "verifier": "math", "n": n, "protocol": "math"}},
    }
    (root / "inputs.json").write_text(json.dumps(inputs))
    count = len(question_ids) * n
    (root / "complete.json").write_text(json.dumps({"responses": count, "scores": count, "expected": count}))
    rows = []
    for qid in question_ids:
        for sample in range(n):
            rows.append(
                {
                    "dataset": "MATH-500",
                    "source_id": qid,
                    "sample_index": sample,
                    "seed": 42 + sample,
                    "score": float(sample >= offset),
                    "status": "ok",
                    "finish_reason": "stop" if sample >= offset else "repetition",
                    "response_tokens": 10 + sample,
                }
            )
    (root / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_paired_effect_uses_shared_sample_slots_and_question_bootstrap(tmp_path):
    candidate, baseline = tmp_path / "candidate", tmp_path / "baseline"
    write_eval(candidate, offset=0)
    write_eval(baseline, offset=1)

    result = summarize(candidate, baseline, tmp_path / "paired.json", seed=1, bootstrap_samples=200)

    effect = result["paired_equal_task_macro"]["score"]
    assert effect["delta"] == 0.5
    assert effect["task_count"] == 1
    assert result["per_task"][0]["shared_questions"] == 2
    assert (tmp_path / "paired.csv").is_file()


def test_protocol_mismatch_is_rejected(tmp_path):
    candidate, baseline = tmp_path / "candidate", tmp_path / "baseline"
    write_eval(candidate, offset=0)
    write_eval(baseline, offset=1)
    path = baseline / "inputs.json"
    payload = json.loads(path.read_text())
    payload["protocols"]["math"]["temperature"] = 0.7
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Generation protocols differ"):
        summarize(candidate, baseline, tmp_path / "paired.json", bootstrap_samples=20)


def test_pairing_requires_real_sampling_identity(tmp_path):
    directory = tmp_path / "test"
    write_eval(directory, offset=1)
    protocol = GenerationProtocol()
    scores = [json.loads(line) for line in (directory / "scores.jsonl").read_text().splitlines()]
    responses = []
    for number, score in enumerate(scores):
        score.pop("seed")
        score["id"] = str(number)
        responses.append(
            {
                **score,
                "seed": protocol.sample_seed(score["dataset"], score["source_id"], score["sample_index"]),
                "protocol_id": protocol.protocol_id,
                "runtime_id": "test",
                "response_ids": [1] * score["response_tokens"],
            }
        )
    (directory / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    with pytest.raises(ValueError, match="Missing sampling seed"):
        read_scores(directory)
    path = directory / "responses.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(responses)))
    meta, rows = read_scores(directory)
    assert meta["seed_source"] == "responses"
    assert rows[("MATH-500", "q0")][0]["seed"] == responses[0]["seed"]
    for key, bad_value, error in [("id", "bad", "Score and response differ"), ("seed", 1, "Invalid sampling seed")]:
        broken = [{**responses[0], key: bad_value}, *responses[1:]]
        path.write_text("".join(json.dumps(row) + "\n" for row in broken))
        with pytest.raises(ValueError, match=error):
            read_scores(directory)
