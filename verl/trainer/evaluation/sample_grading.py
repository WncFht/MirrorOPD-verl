# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Grade saved samples with explicitly supplied dataset and protocol specifications."""

import time


def answer_text(row, channel="after_thinking"):
    from verl.trainer.evaluation.accuracy import final_answer

    answer = final_answer(row["text"], thinking_open=False, channel=channel)
    for token in row.get("terminal_tokens", ()):
        if token:
            answer = answer.removesuffix(token).rstrip()
    return answer


def grade_sample(row, question, *, datasets, protocols, canonical=True):
    spec = datasets[row["dataset"]]
    return grade_response(row, question, spec.verifier, protocols[spec.protocol].answer_channel, canonical)


def grade_response(row, question, verifier, channel, canonical):
    from verl.trainer.evaluation.accuracy import verify_sample

    from .math_grading import grade

    value = verify_sample(row, question, verifier, answer_text(row, channel))
    if canonical and verifier == "math":
        canonical_tick = time.monotonic()
        extra = grade(
            dict(
                data_source=row["dataset"],
                output=row["text"],
                gts=question["ground_truth"],
                response_ids=row["response_ids"],
            )
        )
        value["canonical_score"] = float(extra["acc"])
        value["canonical_seconds"] = time.monotonic() - canonical_tick
    return value


def grade_lcb_batch(rows, question, *, channel, limits, fixture_path=None):
    from .accuracy import verify_lcb_batch

    answers = [answer_text(row, channel) for row in rows]
    return verify_lcb_batch(rows, question, answers, limits, fixture_path=fixture_path)
