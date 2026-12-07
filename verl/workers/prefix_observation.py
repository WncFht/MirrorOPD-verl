# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker-owned, call-scoped paired-statistics IO with bounded backpressure."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from verl.utils import tensordict_utils as tu

_current = ContextVar("prefix_observation", default=None)


def emit_prefix_statistics(values, batch, *, extras=None):
    """Emit detached primitives once outside the materialized head callback."""
    writer = _current.get()
    if writer is None:
        raise RuntimeError("Prefix statistics require an active worker observation scope")
    context = tu.get_non_tensor_data(batch, "prefix_statistics_context", default=None)
    if context is None:
        raise ValueError("Prefix statistics require explicit capture provenance")
    writer.submit(
        context=context,
        values=values,
        input_ids=batch["input_ids"].unbind(),
        response_ids=batch["responses"].unbind(),
        behavior=batch["rollout_log_probs"].unbind(),
        keys=list(batch["sample_keys"]),
        rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
        extras=extras,
    )


@contextmanager
def prefix_observation_scope(enabled):
    """Own completion and cleanup for one worker call, never optimizer state."""
    if not enabled:
        yield
        return
    if _current.get() is not None:
        raise RuntimeError("A prefix observation scope is already active")
    from verl.trainer.evaluation.prefix_statistics import PrefixStatisticsWriter

    writer = PrefixStatisticsWriter()
    token = _current.set(writer)
    try:
        yield
    finally:
        _current.reset(token)
        writer.close()
