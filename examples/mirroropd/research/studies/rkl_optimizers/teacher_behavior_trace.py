# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in teacher/behavior action traces once per fresh reuse16 rollout."""

import hashlib
import os
from pathlib import Path

import numpy as np


def score_actions(hidden, weight, actions, illegal, student_width, chunk):
    """Return native and legal-support teacher action logs without sampling."""
    import torch

    from verl.utils.linear import project

    if len(hidden) != len(actions) or student_width > len(weight):
        raise ValueError("Teacher head must cover complete behavior actions")
    native = hidden.new_empty(len(hidden), dtype=torch.float32)
    legal = native.clone()
    with torch.no_grad(), torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, len(actions), chunk):
            stop = start + chunk
            logits = project(hidden[start:stop], weight.to(hidden.dtype))
            action = logits.gather(-1, actions[start:stop, None]).squeeze(-1)
            native[start:stop] = action - logits.logsumexp(-1)
            logits[:, student_width:] = -torch.inf
            logits.index_fill_(-1, illegal, -torch.inf)
            legal[start:stop] = action - logits.logsumexp(-1)
    return native, legal


def save_response(path, *, prompt, response, teacher, teacher_legal, behavior, before, rank):
    arrays = dict(
        prompt_token_ids=np.asarray(prompt, dtype=np.int32),
        response_token_ids=np.asarray(response, dtype=np.int32),
        teacher_logprob=np.asarray(teacher, dtype=np.float32),
        teacher_legal_logprob=np.asarray(teacher_legal, dtype=np.float32),
        behavior_logprob=np.asarray(behavior, dtype=np.float32),
        optimizer_step_before=np.int64(before),
        outer=np.int64(before // 16 + 1),
        rank=np.int64(rank),
    )
    length = len(arrays["response_token_ids"])
    for key in ("teacher_logprob", "teacher_legal_logprob", "behavior_logprob"):
        if arrays[key].shape != (length,) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite or incomplete sampled-action trace: {key}")
    if path.exists():
        with np.load(path) as existing:
            if any(not np.array_equal(existing[key], value) for key, value in arrays.items()):
                raise ValueError(f"Conflicting capture; refuse to replace {path}")
        return
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def install():
    directory = os.environ.get("MIRROR_TEACHER_BEHAVIOR_TRACE_DIR")
    if not directory:
        return
    import torch

    from verl.trainer.distillation.prefix_trace import optimizer_progress
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.utils.padding import response_target_coordinates

    original = FSDPEngineWithLMHead._train_full_vocab
    if getattr(original, "teacher_behavior_instrumented", False):
        return

    @torch.no_grad()
    def capture(self, head, micro_batch, positions, teacher_hidden, weight, before):
        counts = tuple(len(p) for p in positions)
        responses = micro_batch["responses"].unbind()
        behavior = micro_batch["rollout_log_probs"].unbind()
        inputs = micro_batch["input_ids"].unbind()
        times, _ = response_target_coordinates(micro_batch["input_ids"], micro_batch["responses"], positions)
        for count, indices in zip(counts, times.split(counts), strict=True):
            if not torch.equal(indices, torch.arange(count, device=indices.device)):
                raise ValueError("Diagnostic requires every response token, in order")
        folder = Path(directory) / f"outer-{before // 16 + 1:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        identities = [hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest() for ids in inputs]
        # Do not score again if an activation replay revisits the same fixed batch.
        if all((folder / f"{identity}.npz").exists() for identity in identities):
            return
        actions = torch.cat(responses).long()
        if len(actions) != len(teacher_hidden):
            raise ValueError("Require complete response action histories")
        illegal = head._tim_illegal.to(teacher_hidden.device)
        if illegal.numel() and int(illegal.max()) >= len(weight):
            raise ValueError("Teacher head does not cover rollout token support")
        native, legal = score_actions(
            teacher_hidden,
            weight,
            actions,
            illegal,
            self.full_vocab_space.student_width,
            self.full_vocab_config.token_chunk_size,
        )
        offset = 0
        for identity, ids, response, lp, count in zip(identities, inputs, responses, behavior, counts, strict=True):
            if count != len(response) or not torch.equal(ids[-count:], response):
                raise ValueError("Only full contiguous single-turn responses are supported")
            save_response(
                folder / f"{identity}.npz",
                prompt=ids[:-count].detach().cpu().numpy(),
                response=response.detach().cpu().numpy(),
                teacher=native[offset : offset + count].cpu().numpy(),
                teacher_legal=legal[offset : offset + count].cpu().numpy(),
                behavior=lp[:count].float().cpu().numpy(),
                before=before,
                rank=torch.distributed.get_rank(),
            )
            offset += count

    def traced(self, selected, head, micro_batch, positions, packed, teacher_hidden, weight):
        before = optimizer_progress(self.optimizer)
        if before % 16 == 0:
            if self.full_vocab_config.prefix_weighting != "none":
                raise ValueError("Teacher/behavior diagnostic must leave training unweighted")
            capture(self, head, micro_batch, positions, teacher_hidden, weight, before)
        return original(self, selected, head, micro_batch, positions, packed, teacher_hidden, weight)

    traced.teacher_behavior_instrumented = True
    FSDPEngineWithLMHead._train_full_vocab = traced


install()
