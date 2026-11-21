# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind learner execution to its native rollout before allocating processes."""

import os

from omegaconf import OmegaConf, open_dict


def prepare_execution(config):
    if OmegaConf.select(config, "actor_rollout_ref.actor.fsdp_config.forward_implementation") != "vllm_aligned":
        return
    rollout = config.actor_rollout_ref.rollout
    if rollout.name != "vllm" or rollout.tensor_model_parallel_size != 1 or rollout.dtype != "bfloat16":
        raise ValueError("vllm_aligned requires native BF16 vLLM TP1 rollout")
    if (rollout.temperature, rollout.top_p, rollout.top_k) != (1.0, 1.0, -1):
        raise ValueError("vllm_aligned currently requires temperature=1, top_p=1, top_k=-1")
    if rollout.get("repetition_penalty", 1.0) != 1.0:
        raise ValueError("vllm_aligned action readout does not implement repetition penalties")
    if rollout.get("quantization") or OmegaConf.select(config, "actor_rollout_ref.model.mtp.enable", default=False):
        raise ValueError("vllm_aligned does not support quantized or MTP generation")
    with open_dict(rollout):
        rollout.full_determinism = True
        if rollout.engine_kwargs.get("vllm") is None:
            rollout.engine_kwargs.vllm = {}
        options = rollout.engine_kwargs.vllm
        if options.get("logits_processors"):
            raise ValueError("vllm_aligned uses V2 model-wide support masking, without custom logits processors")
        rollout.logprobs_mode = "processed_logprobs"
        options.hf_overrides = {**(options.get("hf_overrides") or {}), "head_dtype": "float32"}
        options.attention_config = {**(options.get("attention_config") or {}), "backend": "TRITON_ATTN"}
        # Keep CUDA graphs, but prevent Inductor from replacing the aligned kernels.
        options.compilation_config = {
            **(options.get("compilation_config") or {}),
            "mode": 0,
            "cudagraph_mode": "FULL",
            "custom_ops": ["all"],
        }
    # Set the CUDA kernel launch contract before CUDA initialization.
    # Only rollout initializes global ATen overrides; the learner uses local adapters.
    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":16:8",
        CUBLASLT_WORKSPACE_SIZE="1",
        VLLM_BATCH_INVARIANT="1",
        VLLM_USE_V2_MODEL_RUNNER="1",
    )
