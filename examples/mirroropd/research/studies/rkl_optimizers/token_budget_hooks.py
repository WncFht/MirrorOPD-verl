# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in worker instrumentation for the production token-budget benchmark."""

import json
import os
import time
from pathlib import Path


def install():
    if not os.environ.get("MIRROR_TOKEN_BENCH_DIR"):
        return
    import torch

    from verl.workers.engine.base import BaseEngine
    from verl.workers.engine.fsdp import transformer_impl

    if getattr(BaseEngine.train_batch, "token_budget_instrumented", False):
        return
    original_train = BaseEngine.train_batch
    original_prepare = transformer_impl.prepare_micro_batches
    observed = {}

    def prepare(*args, **kwargs):
        result = original_prepare(*args, **kwargs)
        observed["microbatches"] = len(result[0])
        return result

    def train(self, data, loss_function):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        observed.clear()
        start = time.perf_counter()
        status = "failed"
        try:
            result = original_train(self, data, loss_function)
            status = "complete"
            return result
        finally:
            torch.cuda.synchronize()
            index = getattr(self, "_token_bench_update", 0) + 1
            self._token_bench_update = index
            row = dict(
                rank=torch.distributed.get_rank(),
                update=index,
                outer=(index - 1) // 16 + 1,
                inner=(index - 1) % 16 + 1,
                seconds=time.perf_counter() - start,
                microbatches=observed.get("microbatches"),
                sequences=int(data.shape[0]),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                status=status,
            )
            directory = Path(os.environ["MIRROR_TOKEN_BENCH_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"rank-{row['rank']}.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if status == "complete" and int(os.environ["MIRROR_TOKEN_BENCH_BUDGET"]) == 98304:
                if row["microbatches"] != 1 or row["sequences"] != 8:
                    raise RuntimeError(f"96K benchmark requires one microbatch of eight sequences: {row}")

    train.token_budget_instrumented = True
    BaseEngine.train_batch = train
    transformer_impl.prepare_micro_batches = prepare


install()
