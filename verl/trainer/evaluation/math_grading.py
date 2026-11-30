# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only canonical math grading and verifier worker lifecycle."""

import os


def init_grader(math_start_method=None):
    if math_start_method in {"forkserver", "fork"} and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Preloaded math grading requires CUDA hidden before worker startup")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    from multiprocessing.util import Finalize

    # Finalize before multiprocessing joins nested verifier children.
    Finalize(None, close_grader, exitpriority=20)
    if math_start_method is not None:
        from verl.utils.reward_score import math_verify

        # Each outer grader issues one synchronous fallback at a time.
        math_verify.configure_pool(start_method=math_start_method, max_workers=1)


def close_grader():
    from verl.utils.reward_score import math_verify

    math_verify.close_pool()


def grade(record):
    from verl.utils.reward_score.one_shot_opd.math import reward_func

    result = reward_func(record["data_source"], record["output"], record["gts"])
    result = {key: value.item() if hasattr(value, "item") else value for key, value in result.items()}
    ids = record["response_ids"]
    windows = max(0, len(ids) - 7)
    repeat8 = 1 - len(set(zip(*(ids[i:] for i in range(8)), strict=False))) / windows if windows else 0.0
    return record | result | {"repeat8": repeat8, "status": "ok"}
