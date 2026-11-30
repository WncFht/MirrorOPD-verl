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
    from verl.trainer.evaluation.accuracy import verify_sample

    from .math_grading import grade

    spec = datasets[row["dataset"]]
    answer = answer_text(row, protocols[spec.protocol].answer_channel)
    value = verify_sample(row, question, spec.verifier, answer)
    if canonical and spec.verifier == "math":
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
