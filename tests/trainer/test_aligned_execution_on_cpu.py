# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle and execution-contract regressions independent of CUDA kernels."""

import pytest
import torch
from omegaconf import OmegaConf
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.models.transformers.vllm_aligned import install, packed_attention
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.workers.config.execution import prepare_execution


def config():
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"fsdp_config": {"forward_implementation": "vllm_aligned"}},
                "rollout": {
                    "name": "vllm",
                    "dtype": "bfloat16",
                    "tensor_model_parallel_size": 1,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "engine_kwargs": {"vllm": {}},
                    "full_determinism": False,
                },
            }
        }
    )


def test_aligned_rollout_and_learner_share_cuda_launch_contract(monkeypatch):
    for key in (
        "VLLM_BATCH_INVARIANT",
        "CUBLAS_WORKSPACE_CONFIG",
        "CUBLASLT_WORKSPACE_SIZE",
        "VLLM_USE_V2_MODEL_RUNNER",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = config()
    prepare_execution(cfg)
    prepare_execution(cfg)
    assert cfg.actor_rollout_ref.rollout.full_determinism
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype == "float32"
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config == {
        "mode": 0,
        "cudagraph_mode": "FULL",
        "custom_ops": ["all"],
    }
    variables = get_ppo_ray_runtime_env(cfg)["env_vars"]
    assert variables["VLLM_BATCH_INVARIANT"] == "1"
    assert variables["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert variables["CUBLASLT_WORKSPACE_SIZE"] == "1"


@pytest.mark.parametrize("tied", [False, True])
def test_meta_install_preserves_parameters_checkpoint_keys_and_explicit_offsets(tied):
    import inspect

    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=16,
        tie_word_embeddings=tied,
    )
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied
    original = dict(model.named_parameters())
    keys = set(model.state_dict())
    install(model, legal_ids=[0, 2, 4])
    install_full_vocab_adapter(model)
    install(model, legal_ids=[0, 2, 4])
    assert set(model.state_dict()) == keys
    assert all(p is dict(model.named_parameters())[name] for name, p in original.items())
    assert "cu_seqlens" in inspect.signature(model.forward).parameters
    assert model.model.rotary_emb._tim_cache is None


def test_packed_boundaries_are_checked_once():
    offsets = torch.tensor([0, 3, 8])
    meta = packed_attention(offsets, offsets, "cpu")
    assert meta.spans == ((0, 3), (3, 8))
    assert meta.maximum == 5
    assert meta.offsets.dtype == torch.int32
    with pytest.raises(ValueError, match="nonempty"):
        packed_attention(torch.tensor([0, 0, 8]), torch.tensor([0, 0, 8]), "cpu")
