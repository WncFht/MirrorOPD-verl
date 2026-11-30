# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

try:
    from math_verify.errors import TimeoutException
except ImportError:

    class TimeoutException(Exception):
        pass

    print("To use Math-Verify, please install it first by running `pip install math-verify`.")

_pool = None
_pool_lock = threading.Lock()


def _pool_ready():
    return None


def configure_pool(*, start_method="spawn", max_workers=4):
    """Configure the verifier pool before first use in a dedicated CPU worker.

    A fork child is permitted only from a single-threaded, CUDA-hidden worker
    created by forkserver. It is started immediately before grading begins.
    The default compute_score path retains spawn and four workers.
    """
    global _pool
    if start_method not in {"spawn", "forkserver", "fork"} or max_workers < 1:
        raise ValueError("Math verifier requires a supported start method and positive worker count")
    if start_method == "fork":
        torch = sys.modules.get("torch")
        if (
            os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or multiprocessing.get_start_method() != "forkserver"
            or threading.active_count() != 1
            or (torch is not None and torch.cuda.is_initialized())
        ):
            raise ValueError("Math verifier fork requires a single-threaded CPU-only forkserver worker")
    with _pool_lock:
        if _pool is not None:
            raise RuntimeError("Math verifier pool already initialized")
        _pool = ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context(start_method))
        if start_method == "fork":
            try:
                _pool.submit(_pool_ready).result(timeout=30)
            except BaseException:
                pool, _pool = _pool, None
                pool.shutdown(wait=False, cancel_futures=True)
                raise


def close_pool():
    """Close a dedicated verifier pool; subsequent use retains the spawn default."""
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _get_pool():
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
    return _pool


def _verify_in_subprocess(ground_truth_boxed: str, model_output: str) -> float:
    """Run math_verify in a subprocess where signal.alarm() works."""
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())

    extracted_gold = parse(ground_truth_boxed, gold_targets)
    extracted_pred = parse(model_output, pred_targets)
    if extracted_gold and extracted_pred:
        return max(1.0 if any(verify(g, p) for g in extracted_gold) else 0.0 for p in extracted_pred)
    return 0.0


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0, timeout: float = 30.0) -> float:
    ret_score = 0.0
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        future = _get_pool().submit(_verify_in_subprocess, ground_truth_boxed, model_output)
        ret_score = future.result(timeout=timeout)
    except (FuturesTimeoutError, TimeoutException):
        ret_score = timeout_score
    except Exception as e:
        print(f"Error in math_verify compute_score: {e}")
    return ret_score
