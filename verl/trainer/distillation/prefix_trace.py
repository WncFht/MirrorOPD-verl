# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, lossless per-response prefix diagnostics; no changes to the loss."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch


def optimizer_progress(optimizer):
    """Read native AdamW progress before this forward, including restored state."""
    steps = {int(state["step"]) for state in optimizer.state.values() if "step" in state}
    if len(steps) > 1:
        raise ValueError("Prefix trace requires a consistent native optimizer step")
    return next(iter(steps), 0)


@torch.no_grad()
def record_prefix_trace(directory, *, optimizer, micro_batch, current, behavior, counts, weights, alpha):
    """One NPZ per response/update, including complete sampled actions and prefix0.

    The directory is provided only to explicitly instrumented diagnostic jobs.
    Step is the native optimizer step BEFORE the update, not an applied counter
    inferred from forward calls. Identical activation recomputations deduplicate;
    conflicting forwards at the same step fail instead of overwriting evidence.
    """
    before = optimizer_progress(optimizer)
    folder = Path(directory) / f"before-update-{before:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    offset = 0
    for index, count in enumerate(counts):
        ids = micro_batch["input_ids"].unbind()[index].detach().cpu().numpy().astype(np.int64)
        response = micro_batch["responses"].unbind()[index].detach().cpu().numpy().astype(np.int64)
        if len(response) != count or not np.array_equal(ids[-count:], response):
            raise ValueError("Trace requires complete contiguous response tokens")
        identity = hashlib.sha256(ids.tobytes()).hexdigest()
        p = current[offset : offset + count].detach().double().cpu().numpy()
        b = behavior[offset : offset + count].detach().double().cpu().numpy()
        applied = weights[offset : offset + count].detach().cpu().numpy()
        delta = p - b
        logs = np.concatenate([np.zeros(1), np.cumsum(delta)[:-1]])
        if not np.allclose(applied, np.exp(alpha * logs).astype(np.float32), rtol=2e-6, atol=0):
            raise ValueError("Recorded prefix weights disagree with Power kernel")
        target = folder / f"{identity}.npz"
        static_dir = Path(directory) / "rollout"
        static_dir.mkdir(exist_ok=True)
        static_path = static_dir / f"{identity}.npz"
        # Token IDs fit int32 for this tokenizer. Action logprobs were computed
        # in FP32; retain FP64 only if downcasting would lose original values.
        compact_b = b.astype(np.float32)
        if not np.array_equal(b, compact_b.astype(np.float64)):
            compact_b = b
        if static_path.exists():
            with np.load(static_path) as old:
                if not np.array_equal(old["behavior_logprob"], b):
                    raise ValueError("Behavior changed within the same captured rollout")
        else:
            temporary = static_path.with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    response_id=identity,
                    prompt_token_ids=ids[:-count].astype(np.int32),
                    response_token_ids=response.astype(np.int32),
                    behavior_logprob=compact_b,
                )
            temporary.replace(static_path)
        payload = dict(
            response_id=identity,
            optimizer_step_before=before,
            rank=rank,
            timestamp=time.time(),
            current_logprob=p.astype(np.float32),
            log_omega=logs,
            applied_weight_fp32=applied,
            terminal_log_omega=delta.sum(),
            power_alpha=alpha,
        )
        if target.exists():
            with np.load(target) as old:
                if not np.array_equal(old["current_logprob"], p):
                    raise ValueError("Conflicting prefix trace for one response/update")
        else:
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **payload)
            temporary.replace(target)
        offset += count
