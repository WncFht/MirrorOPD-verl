# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-inner teacher/current-student action logs, with unchanged loss."""

import hashlib
import os
from pathlib import Path

import numpy as np

from .teacher_behavior_trace import score_actions


def save_trace(path, arrays):
    """Reject replay conflicts; publish complete response records atomically."""
    for name in (
        "teacher_logprob",
        "teacher_legal_logprob",
        "current_logprob",
        "current_legal_logprob",
        "behavior_logprob",
    ):
        if arrays[name].shape != arrays["response_token_ids"].shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Incomplete/nonfinite action log probabilities: {name}")
    if path.exists():
        with np.load(path) as old:
            if any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise ValueError(f"Conflicting per-inner trace: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


class TraceHead:
    """Run diagnostics inside the real wrapped head's materialized-weight callback."""

    def __init__(self, head, capture):
        self.head, self.capture = head, capture

    def __call__(self, selected, *, full_vocab_callback):
        def callback(hidden, weight):
            self.capture(hidden, weight)
            return full_vocab_callback(hidden, weight)

        return self.head(selected, full_vocab_callback=callback)

    def __getattr__(self, name):
        return getattr(self.head, name)


def install():
    directory = os.environ.get("MIRROR_TEACHER_STUDENT_TRACE_DIR")
    if not directory:
        return
    import torch

    from verl.trainer.distillation.prefix_trace import optimizer_progress
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    original = FSDPEngineWithLMHead._train_full_vocab
    if getattr(original, "teacher_student_instrumented", False):
        return

    def traced(self, selected, head, micro_batch, positions, packed, teacher_hidden, teacher_weight):
        if self.full_vocab_config.prefix_weighting != "none":
            raise ValueError("Source diagnostic requires unweighted training")
        before = optimizer_progress(self.optimizer)
        counts = [len(p) for p in positions]

        @torch.no_grad()
        def capture(hidden, weight):
            responses = micro_batch["responses"].unbind()
            inputs = micro_batch["input_ids"].unbind()
            behavior = micro_batch["rollout_log_probs"].unbind()
            actions = torch.cat(responses).long()
            if len(actions) != len(hidden) or len(actions) != len(teacher_hidden):
                raise ValueError("Trace requires every response token")
            illegal = getattr(head, "_tim_illegal", None)
            if illegal is None:
                # Native R1 heads do not carry the Qwen3 aligned adapter's mask.
                # Derive the same generation support from the actual tokenizer.
                from transformers import AutoTokenizer

                if not hasattr(self, "_trace_illegal_ids"):
                    tokenizer = AutoTokenizer.from_pretrained(self.model_config.path, local_files_only=True)
                    legal = set(tokenizer.get_vocab().values())
                    self._trace_illegal_ids = [i for i in range(len(weight)) if i not in legal]
                illegal = torch.tensor(self._trace_illegal_ids, device=hidden.device, dtype=torch.long)
            else:
                illegal = illegal.to(hidden.device)
            chunk = self.full_vocab_config.token_chunk_size
            q, q_legal = score_actions(teacher_hidden, teacher_weight, actions, illegal, len(weight), chunk)
            p, p_legal = score_actions(hidden, weight, actions, illegal, len(weight), chunk)
            offset = 0
            for ids, response, b, count in zip(inputs, responses, behavior, counts, strict=True):
                if count != len(response) or not torch.equal(ids[-count:], response):
                    raise ValueError("Trace requires complete contiguous responses")
                ids_np = ids.detach().cpu().numpy().astype(np.int64)
                identity = hashlib.sha256(ids_np.tobytes()).hexdigest()
                segment = slice(offset, offset + count)
                arrays = dict(
                    prompt_token_ids=ids_np[:-count].astype(np.int32),
                    response_token_ids=ids_np[-count:].astype(np.int32),
                    behavior_logprob=b[:count].float().cpu().numpy(),
                    teacher_logprob=q[segment].cpu().numpy(),
                    teacher_legal_logprob=q_legal[segment].cpu().numpy(),
                    current_logprob=p[segment].cpu().numpy(),
                    current_legal_logprob=p_legal[segment].cpu().numpy(),
                    optimizer_step_before=np.int64(before),
                    outer=np.int64(before // 16 + 1),
                    inner=np.int64(before % 16),
                )
                save_trace(Path(directory) / f"before-update-{before:06d}" / f"{identity}.npz", arrays)
                offset += count

        return original(
            self, selected, TraceHead(head, capture), micro_batch, positions, packed, teacher_hidden, teacher_weight
        )

    traced.teacher_student_instrumented = True
    FSDPEngineWithLMHead._train_full_vocab = traced


install()
