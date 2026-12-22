# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``research.backends`` HF, parameter, vLLM rollout, and worker extension modules."""

from __future__ import annotations

import json
import math
import os
import queue
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from examples.mirroropd.research.backends import _vllm_worker, hf, params, vllm_rollout
from examples.mirroropd.research.core.artifacts import file_hash
from tests.examples._helpers import (
    MockDTensor,
    MockReplicate,
    MockShard,
    save_tiny_qwen3_hf,
    tiny_qwen3_config,
)

# ---------------------------------------------------------------------------
# Shared Fake Packed Qwen3 Model & HF State Builders for vLLM Worker Tests
# ---------------------------------------------------------------------------


class _FakePackedQwen3Model(nn.Module):
    """Minimal Qwen3-like packed-projection model stub for CPU vLLM worker tests."""

    def __init__(
        self,
        *,
        num_layers: int = 1,
        with_bias: bool = False,
        vocab: int = 10,
        hidden: int = 4,
        intermediate: int = 6,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            tie_word_embeddings=True,
            hidden_size=hidden,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=hidden // 2,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # Tied pointer!

        layers: list[nn.Module] = []
        for _ in range(num_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            # Q(4) + K(2) + V(2) = 8 rows
            layer.self_attn.qkv_proj = nn.Linear(hidden, 8, bias=with_bias)
            layer.mlp = nn.Module()
            layer.mlp.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=with_bias)
            layer.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)
        self.model.norm = nn.LayerNorm(hidden, elementwise_affine=True)
        self.model.norm.bias = None  # RMSNorm-like weight-only norm
        self.corrupt_pointer = False
        self.ignored_subprojections: set[str] = set()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states @ self.lm_head.weight.t()

    def load_weights(self, weights):
        loaded = set()
        named_params = dict(self.named_parameters(remove_duplicate=False))
        for name, tensor in weights:
            if name in named_params:
                if self.corrupt_pointer and name == "model.norm.weight":
                    self.model.norm.weight = nn.Parameter(tensor.clone())
                else:
                    with torch.no_grad():
                        named_params[name].copy_(tensor)
                loaded.add(name)
                continue
            parts = name.split(".")
            if len(parts) < 5 or parts[0] != "model" or parts[1] != "layers":
                raise KeyError(f"Unexpected weight {name}")
            li = int(parts[2])
            layer = self.model.layers[li]
            proj, kind = parts[-2], parts[-1]
            if proj in ("q_proj", "k_proj", "v_proj"):
                packed_name = f"model.layers.{li}.self_attn.qkv_proj.{kind}"
                packed_param = getattr(layer.self_attn.qkv_proj, kind)
                loaded.add(packed_name)
                if name in self.ignored_subprojections:
                    continue
                sl = {"q_proj": slice(0, 4), "k_proj": slice(4, 6), "v_proj": slice(6, 8)}[proj]
                with torch.no_grad():
                    packed_param[sl].copy_(tensor)
            elif proj in ("gate_proj", "up_proj"):
                packed_name = f"model.layers.{li}.mlp.gate_up_proj.{kind}"
                packed_param = getattr(layer.mlp.gate_up_proj, kind)
                loaded.add(packed_name)
                if name in self.ignored_subprojections:
                    continue
                sl = {"gate_proj": slice(0, 6), "up_proj": slice(6, 12)}[proj]
                with torch.no_grad():
                    packed_param[sl].copy_(tensor)
            else:
                raise KeyError(f"Unexpected weight {name}")
        return loaded


def _make_fake_qwen3_hf_state(
    base_val: float,
    *,
    num_layers: int = 1,
    with_bias: bool = False,
) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.full((10, 4), base_val, dtype=torch.float32),
        "model.norm.weight": torch.full((4,), base_val + 0.01, dtype=torch.float32),
    }
    for li in range(num_layers):
        off = base_val + 0.1 * li
        state[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.full((4, 4), off + 0.01, dtype=torch.float32)
        state[f"model.layers.{li}.self_attn.k_proj.weight"] = torch.full((2, 4), off + 0.02, dtype=torch.float32)
        state[f"model.layers.{li}.self_attn.v_proj.weight"] = torch.full((2, 4), off + 0.03, dtype=torch.float32)
        if with_bias:
            state[f"model.layers.{li}.self_attn.q_proj.bias"] = torch.full((4,), off + 0.04, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.k_proj.bias"] = torch.full((2,), off + 0.05, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.v_proj.bias"] = torch.full((2,), off + 0.06, dtype=torch.float32)
        state[f"model.layers.{li}.mlp.gate_proj.weight"] = torch.full((6, 4), off + 0.07, dtype=torch.float32)
        state[f"model.layers.{li}.mlp.up_proj.weight"] = torch.full((6, 4), off + 0.08, dtype=torch.float32)
        if with_bias:
            state[f"model.layers.{li}.mlp.gate_proj.bias"] = torch.full((6,), off + 0.09, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.up_proj.bias"] = torch.full((6,), off + 0.10, dtype=torch.float32)
        state[f"model.layers.{li}.mlp.down_proj.weight"] = torch.full((4, 6), off + 0.11, dtype=torch.float32)
    return state


# ---------------------------------------------------------------------------
# 1. hf.py Tests
# ---------------------------------------------------------------------------


def test_dual_registration_and_mask_rejection_on_transformers_v5(tmp_path: Path) -> None:
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.modeling_utils import AttentionInterface

    assert hf.EFFICIENT_FP32_ATTN_NAME == "mirror_efficient_fp32"
    name = hf.register_efficient_fp32_attention()
    assert name == "mirror_efficient_fp32"
    assert name in AttentionInterface._global_mapping
    assert name in AttentionMaskInterface._global_mapping

    model_dir = tmp_path / "tiny_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0)
    model = hf.load(model_dir, dtype="fp32", device="cpu")
    assert model.config._attn_implementation == hf.EFFICIENT_FP32_ATTN_NAME
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert all(not p.requires_grad for p in model.parameters())
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()

    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.inference_mode():
        out = model.get_decoder()(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state
    assert out.shape == (1, 5, 32)
    assert torch.isfinite(out).all()

    # 2D attention_mask MUST raise ValueError (never silently dropped by Transformers 5.x!)
    with pytest.raises(ValueError, match="attention_mask"):
        model.get_decoder()(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)

    # Packed position_ids reset with attention_mask=None MUST also raise ValueError!
    packed_pos = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
    with pytest.raises(ValueError, match="packed"):
        model.get_decoder()(input_ids=ids, attention_mask=None, position_ids=packed_pos, use_cache=False)

    # Explicit 4D attention_mask MUST raise ValueError!
    mask_4d = torch.zeros((1, 1, 5, 5), dtype=torch.float32)
    with pytest.raises(ValueError, match="attention_mask"):
        model.get_decoder()(input_ids=ids, attention_mask=mask_4d, use_cache=False)


def test_rotary_base_variants() -> None:
    assert hf.rotary_base({"rope_theta": 1000000}) == 1000000.0
    assert hf.rotary_base({"rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}}) == 500000.0
    assert hf.rotary_base(tiny_qwen3_config(rope_theta=1000000.0)) == 1000000.0

    with pytest.raises(ValueError, match="single explicit rotary base"):
        hf.rotary_base({})
    with pytest.raises(ValueError, match="single explicit rotary base"):
        hf.rotary_base({"rope_theta": 10000.0, "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}})
    with pytest.raises(ValueError, match="Unscaled default"):
        hf.rotary_base({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0}})
    with pytest.raises(ValueError, match="Scaled rotary"):
        hf.rotary_base({"rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0, "factor": 2.0}})


def test_load_bf16_and_invariant_rejections_and_training_mode(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_qwen3_bf16"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=False, rope_theta=1000000.0)

    m_bf16 = hf.load(model_dir, dtype="bf16", device="cpu", trainable=True)
    assert m_bf16.config._attn_implementation == "sdpa"
    assert all(p.dtype == torch.bfloat16 for p in m_bf16.parameters())
    assert all(p.requires_grad for p in m_bf16.parameters())
    assert m_bf16.model.rotary_emb.inv_freq.dtype == torch.float32

    # Inject a Dropout layer to verify training_mode keeps Dropout in eval while decoder is in train.
    drop = torch.nn.Dropout(p=0.1)
    m_bf16.model.test_dropout = drop
    assert not m_bf16.model.training
    with hf.training_mode(m_bf16, activation_checkpointing=True):
        assert m_bf16.model.training
        assert not m_bf16.model.test_dropout.training
        assert m_bf16.is_gradient_checkpointing
    assert not m_bf16.model.training
    assert not m_bf16.is_gradient_checkpointing

    # Reject non-zero dropout config.
    bad_drop_dir = tmp_path / "bad_dropout"
    save_tiny_qwen3_hf(bad_drop_dir, tie_word_embeddings=True, rope_theta=1000000.0)
    cfg_path = bad_drop_dir / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["attention_dropout"] = 0.1
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="dropout"):
        hf.load(bad_drop_dir, dtype="fp32", device="cpu")

    # Reject active sliding window.
    bad_sw_dir = tmp_path / "bad_sw"
    save_tiny_qwen3_hf(
        bad_sw_dir, tie_word_embeddings=True, rope_theta=1000000.0, use_sliding_window=True, sliding_window=16
    )
    with pytest.raises(ValueError, match="Sliding"):
        hf.load(bad_sw_dir, dtype="fp32", device="cpu")


def test_load_frozen_teacher_head_tied_and_untied(tmp_path: Path) -> None:
    tied_dir = tmp_path / "tied_teacher"
    m_tied = save_tiny_qwen3_hf(tied_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=11)
    w_tied = hf.load_frozen_teacher_head(tied_dir, dtype="fp32", device="cpu")
    assert torch.equal(w_tied, m_tied.get_input_embeddings().weight.detach())

    untied_dir = tmp_path / "untied_teacher"
    m_untied = save_tiny_qwen3_hf(untied_dir, tie_word_embeddings=False, rope_theta=1000000.0, seed=13)
    w_untied = hf.load_frozen_teacher_head(untied_dir, dtype="bf16", device="cpu")
    assert w_untied.dtype == torch.bfloat16
    assert torch.equal(w_untied, m_untied.lm_head.weight.detach().to(torch.bfloat16))


def test_hidden_batched_right_padding_parity_and_pad_invariance(tmp_path: Path) -> None:
    model_dir = tmp_path / "batched_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=17)
    model = hf.load(model_dir, dtype="fp32", device="cpu")
    assert model.config._attn_implementation == hf.EFFICIENT_FP32_ATTN_NAME

    rows = [
        {"prompt_ids": [1, 2, 3], "response_ids": [4, 5]},
        {"prompt_ids": [6, 7], "response_ids": [8, 9, 10, 11, 12, 13]},
        {"prompt_ids": [14, 15, 16, 17], "response_ids": [18]},
    ]
    with torch.inference_mode():
        singles = [hf.hidden_singleton(model, r) for r in rows]
        batched_pad0 = hf.hidden_batched(model, rows, pad_id=0)
        batched_pad63 = hf.hidden_batched(model, rows, pad_id=63)
        batched_exact = hf.hidden_batched(model, rows, pad_id=0, exact_singleton=True)
        batched_concat = hf.hidden_batched(model, rows, pad_id=0, concat=True)
        batched_concat_exact = hf.hidden_batched(model, rows, pad_id=0, exact_singleton=True, concat=True)

    # Attention implementation MUST be restored after B > 1 call!
    assert model.config._attn_implementation == hf.EFFICIENT_FP32_ATTN_NAME

    assert isinstance(batched_pad0, list) and len(batched_pad0) == len(rows)
    for ref, h0, h63, hexact in zip(singles, batched_pad0, batched_pad63, batched_exact, strict=True):
        assert h0.shape == ref.shape
        # Exact bit-for-bit invariance to pad token values and exact_singleton parity
        assert (h0 - h63).abs().max().item() == 0.0
        assert (hexact - ref).abs().max().item() == 0.0
        # FP32 batched GEMM matches B=1 within a few FP32 ULPs
        assert (h0 - ref).abs().max().item() < 1e-5
        assert (h63 - ref).abs().max().item() < 1e-5

    # Under FP64, batched right-padded forward matches B=1 identically (0.0 diff)
    model_f64 = model.double()
    with torch.inference_mode():
        singles_f64 = [hf.hidden_singleton(model_f64, r) for r in rows]
        batched_f64_0 = hf.hidden_batched(model_f64, rows, pad_id=0)
        batched_f64_63 = hf.hidden_batched(model_f64, rows, pad_id=63)
    for ref64, h64_0, h64_63 in zip(singles_f64, batched_f64_0, batched_f64_63, strict=True):
        assert (h64_0 - ref64).abs().max().item() == 0.0
        assert (h64_0 - h64_63).abs().max().item() == 0.0
    model.float()

    assert isinstance(batched_concat, torch.Tensor)
    assert isinstance(batched_concat_exact, torch.Tensor)
    assert torch.equal(batched_concat_exact, torch.cat(singles, dim=0))
    assert (batched_concat - torch.cat(singles, dim=0)).abs().max().item() < 1e-5

    # Reject out-of-range or boolean pad_id.
    with pytest.raises(ValueError, match="pad_id"):
        hf.hidden_batched(model, rows, pad_id=-1)
    with pytest.raises(ValueError, match="pad_id"):
        hf.hidden_batched(model, rows, pad_id=64)
    with pytest.raises(ValueError, match="pad_id"):
        hf.hidden_batched(model, rows, pad_id=True)  # type: ignore[arg-type]


def test_hidden_packed_zero_leakage_and_oversized_passthrough(tmp_path: Path) -> None:
    model_dir = tmp_path / "packed_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=19)
    model = hf.load(model_dir, dtype="fp32", device="cpu", attn_implementation="sdpa")

    doc1 = {"prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6]}  # input seq len = 5
    doc2_a = {"prompt_ids": [10, 11], "response_ids": [12, 13, 14, 15]}  # input seq len = 5
    doc2_b = {"prompt_ids": [50, 51], "response_ids": [52, 53, 54, 55]}  # completely mutated doc2!

    with torch.inference_mode():
        ref1 = hf.hidden_singleton(model, doc1)
        ref2_a = hf.hidden_singleton(model, doc2_a)
        packed_a = hf.hidden_packed(model, [doc1, doc2_a], pack_cap=16)
        packed_b = hf.hidden_packed(model, [doc1, doc2_b], pack_cap=16)

    assert isinstance(packed_a, list) and isinstance(packed_b, list)
    # Exact match against singleton and ZERO cross-document leakage when doc2 is mutated!
    assert (packed_a[0] - ref1).abs().max().item() == 0.0
    assert (packed_a[1] - ref2_a).abs().max().item() == 0.0
    assert (packed_a[0] - packed_b[0]).abs().max().item() == 0.0

    # Oversized singleton pass-through: S > pack_cap MUST NOT be truncated or split!
    oversized = {"prompt_ids": [20, 21, 22, 23], "response_ids": [24, 25, 26, 27, 28, 29, 30, 31, 32]}  # seq len = 12
    short_a = {"prompt_ids": [1, 2], "response_ids": [3, 4]}  # seq len = 3
    short_b = {"prompt_ids": [5, 6], "response_ids": [7, 8, 9]}  # seq len = 4
    chunks = hf.plan_packed_chunks([3, 12, 4], pack_cap=8)
    assert chunks == [[0, 2], [1]]

    with torch.inference_mode():
        ref_over = hf.hidden_singleton(model, oversized)
        out_mixed = hf.hidden_packed(model, [short_a, oversized, short_b], pack_cap=8)
    assert isinstance(out_mixed, list) and len(out_mixed) == 3
    assert out_mixed[1].shape == (len(oversized["response_ids"]), 32)
    assert (out_mixed[1] - ref_over).abs().max().item() == 0.0

    # mirror_efficient_fp32 MUST reject packing > 1 sequences!
    m_strict = hf.load(model_dir, dtype="fp32", device="cpu")
    with pytest.raises(ValueError, match="mirror_efficient_fp32"):
        hf.hidden_packed(m_strict, [doc1, doc2_a], pack_cap=16)


def test_hidden_batched_uses_packed_fp32_zero_4d_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "packed_fp32_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=61)
    model = hf.load(model_dir, dtype="fp32", device="cpu")
    rows = [
        {"prompt_ids": [1, 2, 3], "response_ids": [4, 5]},
        {"prompt_ids": [6, 7], "response_ids": [8, 9, 10, 11]},
    ]
    seen_seqlens: list[tuple[int, ...]] = []
    orig_attn = hf.packed_fp32_attention

    def _spy_packed(*args, **kwargs):
        seqlens = hf._PACKED_FP32_SEQLENS.get()
        assert seqlens is not None
        seen_seqlens.append(seqlens)
        return orig_attn(*args, **kwargs)

    monkeypatch.setattr(hf, "packed_fp32_attention", _spy_packed)
    with torch.inference_mode():
        out = hf.hidden_batched(model, rows, pad_id=0)
        refs = [hf.hidden_singleton(model, r) for r in rows]

    assert len(seen_seqlens) == len(model.model.layers)
    assert all(sl == (4, 5) for sl in seen_seqlens)
    assert model.config._attn_implementation == hf.EFFICIENT_FP32_ATTN_NAME
    for got, ref in zip(out, refs, strict=True):
        assert float((got - ref).abs().max()) < 1e-5

    # Under activation_checkpointing=True + grad enabled, hidden_batched falls back safely to exact_singleton!
    m_train = hf.load(model_dir, dtype="fp32", device="cpu", trainable=True)
    with hf.training_mode(m_train, activation_checkpointing=True):
        m_train.zero_grad(set_to_none=True)
        h_ckpt = hf.hidden_batched(m_train, rows, pad_id=0, concat=True)
        assert isinstance(h_ckpt, torch.Tensor)
        h_ckpt.sum().backward()
        grads_ckpt = [p.grad.detach().clone() for p in m_train.parameters() if p.grad is not None]
        assert len(grads_ckpt) > 0 and all(torch.isfinite(g).all() for g in grads_ckpt)

        m_train.zero_grad(set_to_none=True)
        h_ref = torch.cat([hf.hidden_singleton(m_train, r) for r in rows], dim=0)
        h_ref.sum().backward()
        grads_ref = [p.grad.detach().clone() for p in m_train.parameters() if p.grad is not None]
        for gc, gr in zip(grads_ckpt, grads_ref, strict=True):
            assert float((gc - gr).abs().max()) <= 1e-5

    # Explicit PACKED_FP32_ATTN_NAME registration via hf.load()
    m_packed = hf.load(model_dir, dtype="fp32", device="cpu", attn_implementation=hf.PACKED_FP32_ATTN_NAME)
    assert m_packed.config._attn_implementation == hf.PACKED_FP32_ATTN_NAME


# ---------------------------------------------------------------------------
# 2. params.py Tests
# ---------------------------------------------------------------------------


def test_load_state_dict_tied_dedup_conflict_untied_and_ambiguity(tmp_path: Path) -> None:
    torch.manual_seed(23)
    emb_f32 = torch.randn(16, 8, dtype=torch.float32)
    other_f32 = torch.randn(8, 8, dtype=torch.float32)

    # 1. Tied HF dir with BOTH keys (dedup lm_head.weight)
    tied_dir = tmp_path / "hf_tied"
    tied_dir.mkdir()
    (tied_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    save_file(
        {
            "model.embed_tokens.weight": emb_f32,
            "lm_head.weight": emb_f32.clone(),
            "model.norm.weight": other_f32,
        },
        str(tied_dir / "model.safetensors"),
    )
    loaded_tied = params.load_state_dict_f32_cpu(tied_dir)
    assert set(loaded_tied.keys()) == {"model.embed_tokens.weight", "model.norm.weight"}
    assert torch.equal(loaded_tied["model.embed_tokens.weight"], emb_f32)

    # 2. Conflicting tied-alias BEFORE FP32 cast (1e-10 diff in FP64 that FP32 cast would hide!)
    conflict_dir = tmp_path / "hf_tied_conflict_fp64"
    conflict_dir.mkdir()
    (conflict_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    emb_f64 = torch.ones(4, 4, dtype=torch.float64)
    head_f64 = emb_f64.clone()
    head_f64[0, 0] += 1e-10
    assert torch.equal(emb_f64.float(), head_f64.float())  # Would vanish after FP32 cast!
    save_file(
        {"model.embed_tokens.weight": emb_f64, "lm_head.weight": head_f64},
        str(conflict_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        params.load_state_dict_f32_cpu(conflict_dir)

    # 3. Untied HF dir MUST preserve BOTH keys even when values are identical!
    untied_dir = tmp_path / "hf_untied"
    untied_dir.mkdir()
    (untied_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": False}), encoding="utf-8")
    save_file(
        {
            "model.embed_tokens.weight": emb_f32,
            "lm_head.weight": emb_f32.clone(),
            "model.norm.weight": other_f32,
        },
        str(untied_dir / "model.safetensors"),
    )
    loaded_untied = params.load_state_dict_f32_cpu(untied_dir)
    assert set(loaded_untied.keys()) == {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}

    # 4. Standalone safetensors without config containing BOTH keys MUST reject ambiguity!
    ambig_file = tmp_path / "standalone.safetensors"
    save_file({"model.embed_tokens.weight": emb_f32, "lm_head.weight": emb_f32.clone()}, str(ambig_file))
    with pytest.raises(ValueError, match="Ambiguous"):
        params.load_state_dict_f32_cpu(ambig_file)
    # Explicit tie_word_embeddings resolves it cleanly.
    resolved = params.load_state_dict_f32_cpu(ambig_file, tie_word_embeddings=True)
    assert set(resolved.keys()) == {"model.embed_tokens.weight"}

    # 5. Sharded model.safetensors.index.json loading
    sharded_dir = tmp_path / "hf_sharded"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    save_file({"model.embed_tokens.weight": emb_f32}, str(sharded_dir / "shard1.safetensors"))
    save_file(
        {"lm_head.weight": emb_f32.clone(), "model.norm.weight": other_f32}, str(sharded_dir / "shard2.safetensors")
    )
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "shard1.safetensors",
                    "lm_head.weight": "shard2.safetensors",
                    "model.norm.weight": "shard2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    sharded = params.load_state_dict_f32_cpu(sharded_dir)
    assert set(sharded.keys()) == {"model.embed_tokens.weight", "model.norm.weight"}


def test_fsdp2_load_and_optimizer_moments_and_frozen_adam_diag(tmp_path: Path) -> None:
    actor = tmp_path / "actor"
    actor.mkdir(parents=True)
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")

    emb = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    w_proj = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    m_emb = torch.full((4, 4), 0.25, dtype=torch.float32)
    v_emb = torch.full((4, 4), 4.0, dtype=torch.float32)
    m_proj = torch.full((4, 2), -0.5, dtype=torch.float32)
    v_proj = torch.full((4, 2), 9.0, dtype=torch.float32)

    for rank in range(2):
        sl = slice(rank * 2, (rank + 1) * 2)
        torch.save(
            {
                "_fsdp_wrapped_module.model.embed_tokens.weight": MockDTensor(emb[sl].clone(), (4, 4), MockShard(0)),
                "_fsdp_wrapped_module.lm_head.weight": MockDTensor(emb[sl].clone(), (4, 4), MockShard(0)),
                "_fsdp_wrapped_module.proj.weight": MockDTensor(w_proj[sl].clone(), (4, 2), MockShard(0)),
            },
            actor / f"model_world_size_2_rank_{rank}.pt",
        )
        # Deliberately reversed order in param_groups with numeric IDs + explicit param_names!
        torch.save(
            {
                "param_groups": [
                    {
                        "params": [1, 0],
                        "param_names": [
                            "_fsdp_wrapped_module.proj.weight",
                            "_fsdp_wrapped_module.model.embed_tokens.weight",
                        ],
                        "lr": 1e-4,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "weight_decay": 0.01,
                        "amsgrad": False,
                    }
                ],
                "state": {
                    1: {
                        "step": torch.tensor(10),
                        "exp_avg": MockDTensor(m_proj[sl].clone(), (4, 2), MockShard(0)),
                        "exp_avg_sq": MockDTensor(v_proj[sl].clone(), (4, 2), MockShard(0)),
                    },
                    0: {
                        "step": torch.tensor(10),
                        "exp_avg": MockDTensor(m_emb[sl].clone(), (4, 4), MockShard(0)),
                        "exp_avg_sq": MockDTensor(v_emb[sl].clone(), (4, 4), MockShard(0)),
                    },
                },
            },
            actor / f"optim_world_size_2_rank_{rank}.pt",
        )

    state = params.load_state_dict_f32_cpu(tmp_path)
    assert set(state.keys()) == {"model.embed_tokens.weight", "proj.weight"}
    assert torch.equal(state["model.embed_tokens.weight"], emb)
    assert torch.equal(state["proj.weight"], w_proj)

    moments = params.load_fsdp_optimizer_moments(tmp_path)
    assert moments.meta["mapping_mode"] == "explicit_param_names_field"
    assert moments.meta["adam_step"] == 10
    assert torch.equal(moments.exp_avg["model.embed_tokens.weight"], m_emb)
    assert torch.equal(moments.exp_avg["proj.weight"], m_proj)
    assert torch.equal(moments.exp_avg_sq["model.embed_tokens.weight"], v_emb)
    assert torch.equal(moments.exp_avg_sq["proj.weight"], v_proj)

    d_diag, meta = params.export_frozen_adam_diag_from_fsdp(
        tmp_path,
        reference_param_names=["model.embed_tokens.weight", "proj.weight"],
    )
    assert meta["mapping_mode"] == "explicit_param_names_field"
    exp_emb = 1.0 / (math.sqrt(4.0 / (1.0 - 0.999**10)) + 1e-8)
    exp_proj = 1.0 / (math.sqrt(9.0 / (1.0 - 0.999**10)) + 1e-8)
    assert abs(float(d_diag["model.embed_tokens.weight"][0, 0].item()) - exp_emb) < 1e-6
    assert abs(float(d_diag["proj.weight"][0, 0].item()) - exp_proj) < 1e-6

    # Reject AMSGrad!
    for rank in range(2):
        p_opt = actor / f"optim_world_size_2_rank_{rank}.pt"
        osd = torch.load(p_opt, map_location="cpu", weights_only=False)
        osd["param_groups"][0]["amsgrad"] = True
        torch.save(osd, p_opt)
    with pytest.raises(ValueError, match="AMSGrad"):
        params.export_frozen_adam_diag_from_fsdp(tmp_path)
    with pytest.raises(ValueError, match="AMSGrad"):
        params.load_fsdp_optimizer_moments(tmp_path)


def test_metric_validation_immutability_and_fp64_accuracy() -> None:
    # Reject invalid diagonals at construction
    for bad in (
        {"a": torch.tensor([1.0, 0.0])},
        {"a": torch.tensor([1.0, -0.5])},
        {"a": torch.tensor([1.0, float("nan")])},
        {"a": torch.tensor([1.0, float("inf")])},
        {"a": torch.tensor([1.0, 1e-320], dtype=torch.float64)},
    ):
        with pytest.raises(ValueError):
            params.Metric(bad)

    d_diag = {
        "a": torch.tensor([[2.0, 4.0], [8.0, 16.0]], dtype=torch.float64),
        "b": torch.tensor([0.5, 1.5, 3.0], dtype=torch.float64),
    }
    metric_id = params.Metric()
    metric_d = params.Metric(d_diag)

    # Immutability
    with pytest.raises(AttributeError):
        metric_d.foo = 1  # type: ignore[attr-defined]

    x = {
        "a": torch.tensor([[1.0, -2.0], [3.0, 0.5]], dtype=torch.float64),
        "b": torch.tensor([2.0, -1.0, 4.0], dtype=torch.float64),
    }
    y = {
        "a": torch.tensor([[0.5, 1.5], [-1.0, 2.0]], dtype=torch.float64),
        "b": torch.tensor([-3.0, 2.0, 0.5], dtype=torch.float64),
    }

    # Exact FP64 dot, norm, diff_norm under I, D, D^{-1}
    expected_dot_id = float((x["a"] * y["a"]).sum() + (x["b"] * y["b"]).sum())
    expected_dot_d = float((x["a"] * y["a"] * d_diag["a"]).sum() + (x["b"] * y["b"] * d_diag["b"]).sum())
    expected_dot_inv = float((x["a"] * y["a"] / d_diag["a"]).sum() + (x["b"] * y["b"] / d_diag["b"]).sum())
    assert abs(metric_id.dot(x, y) - expected_dot_id) < 1e-13
    assert abs(metric_d.dot(x, y, inverse=False) - expected_dot_d) < 1e-13
    assert abs(metric_d.dot(x, y, inverse=True) - expected_dot_inv) < 1e-13

    diff_xy = metric_d.axpby(1.0, x, -1.0, y)
    assert abs(metric_d.diff_norm(x, y, inverse=True) - metric_d.norm(diff_xy, inverse=True)) < 1e-13

    # central_diff exactness: f(x + eps*d) - f(x - eps*d) / (2*eps) == d
    eps = 1e-4
    x_plus = metric_id.axpby(1.0, x, eps, y)
    x_minus = metric_id.axpby(1.0, x, -eps, y)
    cd = metric_id.central_diff(x_plus, x_minus, eps)
    assert metric_id.diff_norm(cd, y) < 1e-11

    # unit_dir under D and D^{-1}
    u_d, n_d = metric_d.unit_dir(x, inverse=False)
    assert abs(n_d - metric_d.norm(x, inverse=False)) < 1e-13
    assert abs(metric_d.norm(u_d, inverse=False) - 1.0) < 1e-13
    u_inv, _ = metric_d.unit_dir(x, inverse=True)
    assert abs(metric_d.norm(u_inv, inverse=True) - 1.0) < 1e-13

    # Orthonormalize under D^{-1}: exact identity Gram matrix to < 1e-13
    z = {
        "a": torch.tensor([[3.0, 0.25], [-0.5, -1.5]], dtype=torch.float64),
        "b": torch.tensor([1.0, 2.5, -0.75], dtype=torch.float64),
    }
    ortho = metric_d.orthonormalize({"d0": x, "d1": y, "d2": z}, inverse=True)
    assert isinstance(ortho, dict)
    names = ["d0", "d1", "d2"]
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            expected = 1.0 if i == j else 0.0
            assert abs(metric_d.dot(ortho[ni], ortho[nj], inverse=True) - expected) < 1e-13

    # Reject linearly dependent vectors
    with pytest.raises(ValueError, match="Linearly dependent"):
        metric_d.orthonormalize([x, metric_d.axpby(2.5, x, 0.0, x)])

    # per_param_null under SPD D^{-1}: exact per-block norm match AND exact per-block orthogonality!
    null_dir, null_meta = metric_d.per_param_null(x, seed=42, inverse=True)
    assert null_meta["max_block_norm_rel_err"] < 1e-12
    assert null_meta["max_block_abs_cos_with_reference"] < 1e-12
    assert abs(metric_d.norm(null_dir, inverse=True) - metric_d.norm(x, inverse=True)) < 1e-12
    assert abs(metric_d.dot(null_dir, x, inverse=True)) < 1e-12

    # per_param_null scalar block policy
    scalar_ref = {"s": torch.tensor([3.0], dtype=torch.float64), "v": torch.tensor([1.0, 2.0], dtype=torch.float64)}
    with pytest.raises(ValueError, match="1-element"):
        metric_id.per_param_null(scalar_ref, seed=1, scalar_block_policy="reject")
    relaxed_null, relaxed_meta = metric_id.per_param_null(scalar_ref, seed=1, scalar_block_policy="relax_scalar_orth")
    assert relaxed_meta["relaxed_scalar_blocks"] == ["s"]
    assert abs(abs(float(relaxed_null["s"][0].item())) - 3.0) < 1e-12

    # reduce_projection (state_dict + single tensor + zero direction)
    zero_dir = {"a": torch.zeros_like(x["a"]), "b": torch.zeros_like(x["b"])}
    vec_norm, proj = metric_d.reduce_projection(x, {"u0": ortho["d0"], "zero": zero_dir}, inverse=True)
    assert abs(vec_norm - metric_d.norm(x, inverse=True)) < 1e-13
    assert abs(proj["u0"]["dot"] - metric_d.dot(x, ortho["d0"], inverse=True)) < 1e-13  # type: ignore[operator]
    assert proj["zero"]["unit_derivative"] is None

    g_mat = torch.tensor([3.0, 4.0], dtype=torch.float64)
    g_norm, g_proj = metric_id.reduce_projection(g_mat, {"e0": torch.tensor([1.0, 0.0], dtype=torch.float64)})
    assert abs(g_norm - 5.0) < 1e-13
    assert abs(g_proj["e0"]["unit_derivative"] - 3.0) < 1e-13  # type: ignore[operator]

    # Non-finite input raises FloatingPointError
    bad_x = {"a": torch.tensor([[float("nan"), 0.0], [0.0, 0.0]]), "b": torch.zeros(3)}
    with pytest.raises(FloatingPointError):
        metric_id.dot(bad_x, y)


def test_tensor_checkpoint_and_thin_svd_and_atomic_save(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "spectral_ckpt"
    save_tiny_qwen3_hf(ckpt_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=29)

    tc = params.TensorCheckpoint(ckpt_dir)
    assert tc.tied is True
    assert "lm_head.weight" in tc
    assert torch.equal(tc.get("lm_head.weight"), tc.get("model.embed_tokens.weight"))
    tc.compatible(tc)
    selected = tc.selected(r"model\.layers\.\d+\.(self_attn|mlp)\..*\.weight$")
    assert len(selected) > 0

    # thin_svd exactness on both tall and wide matrices
    torch.manual_seed(31)
    for shape in ((12, 5), (5, 12)):
        mat = torch.randn(*shape, dtype=torch.float64)
        for transpose_wide in (False, True):
            u, s, vh = params.thin_svd(mat, transpose_wide=transpose_wide)
            recon = (u * s) @ vh
            assert (recon - mat).abs().max().item() < 1e-12
            sv = params.singular_values(mat, transpose_wide=transpose_wide)
            assert (sv - s).abs().max().item() < 1e-12

    # save_state_dict_safetensors_atomic + hash_state_dict (including bf16 & 0D!)
    st_path = tmp_path / "saved" / "weights.safetensors"
    payload = {
        "w_f32": torch.randn(4, 4, dtype=torch.float32),
        "w_bf16": torch.randn(4, 4, dtype=torch.bfloat16),
        "scalar": torch.tensor(2.5, dtype=torch.float32),
    }
    sha = params.save_state_dict_safetensors_atomic(payload, st_path)
    assert sha == file_hash(st_path)
    h1 = params.hash_state_dict(payload)
    assert len(h1) == 64 and h1 == params.hash_state_dict(dict(reversed(list(payload.items()))))


def test_apply_linear_weights_inplace_and_snapshot_and_dtensor_local(tmp_path: Path) -> None:
    model_dir = tmp_path / "inplace_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=37)
    model = hf.load(model_dir, dtype="fp32", device="cpu")

    base = params.snapshot_weights_cpu(model)
    ptrs_before = {n: p.data_ptr() for n, p in model.named_parameters()}
    direction = {k: torch.full_like(v, 0.25) for k, v in base.items()}

    params.apply_linear_weights_inplace(model, base, direction, scale=0.4)
    ptrs_after = {n: p.data_ptr() for n, p in model.named_parameters()}
    assert ptrs_before == ptrs_after
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()

    updated = params.snapshot_weights_cpu(model)
    for k in base:
        expected = params.linear_combine_cast(base[k], direction[k], 0.4, dtype=torch.float32)
        assert isinstance(expected, torch.Tensor)
        assert torch.equal(updated[k], expected)

    # Reject missing key
    bad_base = {k: v for k, v in base.items() if k != "model.norm.weight"}
    with pytest.raises(KeyError):
        params.apply_linear_weights_inplace(model, bad_base, None, scale=0.0)

    # dtensor_local helper across Sharded, Replicated, and plain tensors
    raw_t = torch.arange(4)
    assert torch.equal(params.dtensor_local(MockDTensor(raw_t, (8,), MockShard(0))), raw_t)
    assert torch.equal(params.dtensor_local(MockDTensor(raw_t, (4,), MockReplicate())), raw_t)
    assert torch.equal(params.dtensor_local(raw_t), raw_t)


def test_checkpoint_fingerprint_cache_and_drift_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import verl.experimental.rollout_policy.identity as id_mod

    hf_dir = tmp_path / "fp_hf"
    save_tiny_qwen3_hf(hf_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=41)

    calls = 0
    orig_identity = id_mod.checkpoint_identity

    def _counting_identity(path: str | Path) -> str:
        nonlocal calls
        calls += 1
        return orig_identity(path)

    monkeypatch.setattr(id_mod, "checkpoint_identity", _counting_identity)

    fp_cache: dict = {}
    fp1 = params.checkpoint_fingerprint(hf_dir, immutable_cache=fp_cache)
    fp2 = params.checkpoint_fingerprint(hf_dir, immutable_cache=fp_cache)
    assert calls == 1  # Second call served from caller-owned immutable_cache!
    assert fp1["identity"] == fp2["identity"]
    assert fp1["kind"] == "hf_checkpoint"

    # Mutate config.json (atomic replace changes content/size/inode) -> MUST detect drift and rehash!
    cfg_path = hf_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["initializer_range"] = float(cfg.get("initializer_range", 0.02)) + 0.01
    tmp_cfg = hf_dir / "config.json.new"
    tmp_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp_cfg, cfg_path)

    fp3 = params.checkpoint_fingerprint(hf_dir, immutable_cache=fp_cache)
    assert calls == 2
    assert fp3["identity"] != fp1["identity"]

    # Without cache, always recomputes directly.
    fp4 = params.checkpoint_fingerprint(hf_dir)
    assert calls == 3
    assert fp4["identity"] == fp3["identity"]

    # FSDP2 dir drift detection across shards (both uncached same-size overwrite and cached size/inode drift)
    fsdp_dir = tmp_path / "fp_fsdp"
    actor = fsdp_dir / "actor"
    actor.mkdir(parents=True)
    for r in range(2):
        torch.save({"w": torch.full((2,), float(r))}, actor / f"model_world_size_2_rank_{r}.pt")
    fsdp_cache: dict = {}
    f_fp1 = params.checkpoint_fingerprint(fsdp_dir, immutable_cache=fsdp_cache)
    assert f_fp1["kind"] == "fsdp2_checkpoint" and f_fp1["world_size"] == 2
    # Uncached path catches even same-size in-place content mutation
    torch.save({"w": torch.full((2,), 9.0)}, actor / "model_world_size_2_rank_1.pt")
    f_fp_uncached = params.checkpoint_fingerprint(fsdp_dir)
    assert f_fp_uncached["identity"] != f_fp1["identity"]
    # Cached path detects size/inode drift immediately
    tmp_shard = actor / "model_world_size_2_rank_1.pt.new"
    torch.save({"w": torch.full((1024,), 9.0)}, tmp_shard)
    os.replace(tmp_shard, actor / "model_world_size_2_rank_1.pt")
    f_fp2 = params.checkpoint_fingerprint(fsdp_dir, immutable_cache=fsdp_cache)
    assert f_fp2["identity"] != f_fp1["identity"]


def test_params_compute_hash_false_and_row_chunked_linear_combine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_path = tmp_path / "no_hash.safetensors"
    payload = {"w": torch.randn(8, 4, dtype=torch.float32)}
    assert params.save_state_dict_safetensors_atomic(payload, st_path, compute_hash=False) is None
    assert st_path.is_file()

    # Exercise row-chunked path on both linear_combine_cast and apply_linear_weights_inplace
    model_dir = tmp_path / "chunk_qwen3"
    save_tiny_qwen3_hf(model_dir, tie_word_embeddings=True, rope_theta=1000000.0, seed=55)
    model = hf.load(model_dir, dtype="fp32", device="cpu")
    base = params.snapshot_weights_cpu(model)
    delta = {k: torch.randn_like(v) * 0.1 for k, v in base.items()}

    ref_combined = params.linear_combine_cast(base, delta, 0.35, dtype=torch.float32)
    monkeypatch.setattr(params, "_LARGE_TENSOR_NUMEL", 8)
    chunked_combined = params.linear_combine_cast(base, delta, 0.35, dtype=torch.float32, row_chunk_size=3)
    assert isinstance(ref_combined, dict) and isinstance(chunked_combined, dict)
    for k in base:
        assert torch.equal(ref_combined[k], chunked_combined[k])

    params.apply_linear_weights_inplace(model, base, delta, scale=0.35, row_chunk_size=3)
    assert getattr(model, "_mirroropd_weight_dirty", False) is True
    for k, v in params.snapshot_weights_cpu(model).items():
        assert torch.equal(v, ref_combined[k])

    # Single-sync finiteness check rejects NaN cleanly AND still invalidates dirty/version/primal caches!
    from examples.mirroropd.research.backends import qwen3_jvp

    qwen3_jvp.cache_primal_weights(model)
    model._mirroropd_weight_dirty = False  # type: ignore[attr-defined]
    model._mirroropd_weight_digest = "stale" * 12 + "abcd"  # type: ignore[attr-defined]
    ver_before = int(getattr(model, "_mirroropd_weight_version", 0))
    bad_delta = dict(delta)
    bad_delta["model.norm.weight"] = torch.full_like(delta["model.norm.weight"], float("nan"))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        params.apply_linear_weights_inplace(model, base, bad_delta, scale=1.0, row_chunk_size=3)
    assert getattr(model, "_mirroropd_weight_dirty", False) is True
    assert getattr(model, "_mirroropd_weight_digest", "missing") is None
    assert int(getattr(model, "_mirroropd_weight_version", 0)) == ver_before + 1
    assert getattr(model, "_mirroropd_primal_cache", "still_set") is None


# ---------------------------------------------------------------------------
# 3. vllm_rollout Arithmetic Lock, Bootstrap, Stopping & Persistent Pool Tests
# ---------------------------------------------------------------------------


def test_arithmetic_lock_and_vllm_env_contract() -> None:
    assert vllm_rollout.assert_matching_arithmetic("ieee", "ieee") == "ieee"
    assert vllm_rollout.assert_matching_arithmetic("IEEE", "ieee") == "ieee"
    assert vllm_rollout.assert_matching_arithmetic("tf32", "tf32") == "tf32"

    for bank, scorer in (("tf32", "ieee"), ("ieee", "tf32"), (None, "ieee"), ("", "ieee"), ("fp16", "ieee")):
        with pytest.raises(ValueError):
            vllm_rollout.assert_matching_arithmetic(bank, scorer)

    env_ieee = vllm_rollout.build_vllm_env()
    assert env_ieee["TRITON_F32_DEFAULT"] == "ieee"
    assert env_ieee["VLLM_FLOAT32_MATMUL_PRECISION"] == "highest"
    assert env_ieee["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert env_ieee["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert env_ieee["OMP_NUM_THREADS"] == "1"

    env_tf32 = vllm_rollout.build_vllm_env("tf32")
    assert env_tf32["TRITON_F32_DEFAULT"] == "tf32"
    assert env_tf32["VLLM_FLOAT32_MATMUL_PRECISION"] == "high"

    with pytest.raises(ValueError):
        vllm_rollout.build_vllm_env("bf16")

    kwargs = vllm_rollout.build_vllm_engine_kwargs("/nonexistent/model", dtype_str="fp32")
    assert kwargs["enable_prefix_caching"] is False
    assert kwargs["worker_extension_cls"] == vllm_rollout.WORKER_EXTENSION_CLS
    assert kwargs["dtype"] == "float32"
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        vllm_rollout.build_vllm_engine_kwargs("/nonexistent/model", extra_kwargs={"enable_prefix_caching": True})


def test_prepare_fp32_bootstrap_dir_rejects_bf16_and_fsdp_symlinks(tmp_path: Path) -> None:
    # Valid FP32 HF directory returns directly without copying.
    fp32_dir = tmp_path / "fp32_model"
    fp32_dir.mkdir()
    (fp32_dir / "config.json").write_text(json.dumps({"dtype": "float32", "tie_word_embeddings": True}))
    (fp32_dir / "tokenizer_config.json").write_text("{}")
    save_file(
        {"model.embed_tokens.weight": torch.randn(8, 4, dtype=torch.float32)}, str(fp32_dir / "model.safetensors")
    )
    assert vllm_rollout.prepare_fp32_bootstrap_dir(fp32_dir) == fp32_dir.resolve()

    # BF16 HF directory is rejected by default (never symlinked as FP32).
    bf16_dir = tmp_path / "bf16_model"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16", "tie_word_embeddings": True}))
    (bf16_dir / "tokenizer_config.json").write_text("{}")
    bf16_w = torch.randn(8, 4, dtype=torch.bfloat16)
    save_file({"model.embed_tokens.weight": bf16_w}, str(bf16_dir / "model.safetensors"))

    with pytest.raises(ValueError, match="not a valid FP32 HF directory"):
        vllm_rollout.prepare_fp32_bootstrap_dir(bf16_dir)

    # Disguised symlink pointing to BF16 safetensors is also rejected.
    tricky_bf16 = tmp_path / "tricky_bf16"
    tricky_bf16.mkdir()
    (tricky_bf16 / "config.json").write_text(json.dumps({"dtype": "float32"}))
    os.symlink(bf16_dir / "model.safetensors", tricky_bf16 / "model.safetensors")
    with pytest.raises(ValueError, match="not a valid FP32 HF directory"):
        vllm_rollout.prepare_fp32_bootstrap_dir(tricky_bf16)

    # Explicit cast materializes a genuine non-symlink FP32 HF directory.
    cast_out = tmp_path / "casted_fp32"
    materialized = vllm_rollout.prepare_fp32_bootstrap_dir(bf16_dir, cast_out, allow_cast=True)
    assert materialized == cast_out.resolve()
    assert not (materialized / "model.safetensors").is_symlink()
    assert vllm_rollout.inspect_safetensors_dtypes(materialized / "model.safetensors") == {
        "model.embed_tokens.weight": "F32"
    }
    assert json.loads((materialized / "config.json").read_text())["dtype"] == "float32"
    # Second call reuses existing validated directory cleanly.
    assert vllm_rollout.prepare_fp32_bootstrap_dir(bf16_dir, cast_out, allow_cast=True) == materialized

    # FSDP2 .pt checkpoint directory is rejected by default and when symlinked.
    fsdp_dir = tmp_path / "fsdp_ckpt"
    (fsdp_dir / "actor").mkdir(parents=True)
    emb = torch.randn(8, 4, dtype=torch.float32)
    torch.save(
        {"_fsdp_wrapped_module.model.embed_tokens.weight": emb, "_fsdp_wrapped_module.lm_head.weight": emb.clone()},
        fsdp_dir / "actor/model_world_size_1_rank_0.pt",
    )
    with pytest.raises(ValueError, match="not a valid FP32 HF directory"):
        vllm_rollout.prepare_fp32_bootstrap_dir(fsdp_dir)

    tricky_fsdp = tmp_path / "tricky_fsdp"
    tricky_fsdp.mkdir()
    (tricky_fsdp / "config.json").write_text(json.dumps({"dtype": "float32"}))
    os.symlink(fsdp_dir / "actor/model_world_size_1_rank_0.pt", tricky_fsdp / "model.safetensors")
    with pytest.raises(ValueError, match="symlink to FSDP .pt"):
        vllm_rollout.validate_fp32_hf_dir(tricky_fsdp)

    # Explicit FSDP2 materialization produces valid FP32 safetensors with deduplicated tied lm_head.
    fsdp_out = tmp_path / "fsdp_fp32"
    fsdp_mat = vllm_rollout.prepare_fp32_bootstrap_dir(fsdp_dir, fsdp_out, template_dir=bf16_dir, allow_cast=True)
    assert vllm_rollout.inspect_safetensors_dtypes(fsdp_mat / "model.safetensors") == {
        "model.embed_tokens.weight": "F32"
    }


def test_rollout_stopping_normalization_stats_and_gz_roundtrip(tmp_path: Path) -> None:
    seed0 = vllm_rollout.derive_question_seed(42, "q1", rep_idx=0)
    seed1 = vllm_rollout.derive_question_seed(42, "q1", rep_idx=1)
    assert seed0 == vllm_rollout.derive_question_seed(42, "q1", rep_idx=0)
    assert seed0 != seed1
    assert 0 <= seed0 < (1 << 63)

    assert vllm_rollout.build_illegal_token_ids(6, [0, 1, 3, 4]) == [2, 5]

    # Repetition check
    assert vllm_rollout.check_vllm_tail_repetition([1, 2, 3] * 4, min_pattern_size=2, max_pattern_size=4, min_count=4)
    assert not vllm_rollout.check_vllm_tail_repetition(
        [1, 2, 3, 4, 5], min_pattern_size=2, max_pattern_size=4, min_count=3
    )

    # Stopping priority: EOS > length > repetition
    emitted, fr, sr = vllm_rollout.replay_production_stopping(
        [7, 7, 7, 99], stop_token_ids=(99,), max_new_tokens=4, min_pattern_size=1, max_pattern_size=2, min_count=4
    )
    assert (emitted, fr, sr) == ([7, 7, 7, 99], "stop", 99)

    emitted, fr, sr = vllm_rollout.replay_production_stopping(
        [7, 7, 7, 7], stop_token_ids=(99,), max_new_tokens=4, min_pattern_size=1, max_pattern_size=2, min_count=4
    )
    assert (emitted, fr, sr) == ([7, 7, 7, 7], "length", None)

    emitted, fr, sr = vllm_rollout.replay_production_stopping(
        [1, 7, 7, 7, 7, 2], stop_token_ids=(99,), max_new_tokens=10, min_pattern_size=1, max_pattern_size=2, min_count=4
    )
    assert (emitted, fr, sr) == ([1, 7, 7, 7, 7], "repetition", "repetition_detected")

    # Completion normalization
    assert vllm_rollout.normalize_vllm_completion([1, 151645], "stop", 151645, stop_token_ids=(151643, 151645)) == (
        [1, 151645],
        "stop",
        151645,
    )
    assert vllm_rollout.normalize_vllm_completion(
        [1, 2, 3], "stop", "repetition_detected", stop_token_ids=(151645,)
    ) == (
        [1, 2, 3],
        "repetition",
        "repetition_detected",
    )
    assert vllm_rollout.normalize_vllm_completion([1, 2, 3, 4], "length", None, max_new_tokens=4) == (
        [1, 2, 3, 4],
        "length",
        None,
    )
    for bad_args in (
        ([], "stop", 151645, {}),
        ([1], "abort", None, {}),
        ([1, 2], "stop", 999, {"stop_token_ids": (151645,)}),
        ([1, 2], "length", None, {"max_new_tokens": 4}),
    ):
        with pytest.raises(RuntimeError):
            vllm_rollout.normalize_vllm_completion(bad_args[0], bad_args[1], bad_args[2], **bad_args[3])

    # Nested horizon stats: strict L < H precedence for repetition vs cap
    records = [
        {"q": "q0", "prompt_ids": [1, 2], "response_ids": [10, 151645], "finish_reason": "stop", "stop_reason": 151645},
        {
            "q": "q1",
            "prompt_ids": [3, 4],
            "response_ids": [10, 11, 12, 13],
            "finish_reason": "repetition",
            "stop_reason": "repetition_detected",
        },
        {
            "q": "q2",
            "prompt_ids": [5, 6],
            "response_ids": [10, 11, 12, 13, 14, 15],
            "finish_reason": "length",
            "stop_reason": None,
        },
        {
            "q": "q3",
            "prompt_ids": [7, 8],
            "response_ids": [10, 11, 151643],
            "finish_reason": "stop",
            "stop_reason": 151643,
        },
    ]
    nested = vllm_rollout.compute_nested_horizon_rollout_stats(
        records, horizons=(4, 6), stop_token_ids=(151643, 151645)
    )
    assert nested["4"]["stop_rate"] == pytest.approx(0.5)
    assert nested["4"]["stop_151645_rate"] == pytest.approx(0.25)
    assert nested["4"]["stop_151643_rate"] == pytest.approx(0.25)
    # At horizon 4, q1 has L==4 so it counts as cap, not repetition!
    assert nested["4"]["rep_rate"] == pytest.approx(0.0)
    assert nested["4"]["len_cap_rate"] == pytest.approx(0.5)
    # At horizon 6, q1 has L=4 < 6 so it counts as repetition!
    assert nested["6"]["rep_rate"] == pytest.approx(0.25)
    assert nested["6"]["len_cap_rate"] == pytest.approx(0.25)

    # Save / load gzip round-trip with arithmetic mismatch rejection
    prompts = [{"q": r["q"], "prompt": r["prompt_ids"]} for r in records]
    enriched = []
    for r in records:
        row = dict(r)
        row["seed"] = vllm_rollout.derive_question_seed(7, r["q"], rep_idx=0)
        row["rep_idx"] = 0
        row["response_logprobs"] = [-0.5] * len(r["response_ids"])
        enriched.append(row)
    gz_path = tmp_path / "bank.json.gz"
    stats = {"job_id": "base", "rollout_arithmetic": "ieee", "enable_prefix_caching": False}
    vllm_rollout.save_rollouts_gz(gz_path, enriched, "sha-abc", stats)

    loaded = vllm_rollout.load_rollouts_gz(
        gz_path,
        "sha-abc",
        expected_prompts=prompts,
        base_seed=7,
        require_logprobs=True,
        expected_job_id="base",
        expected_arithmetic="ieee",
    )
    assert loaded is not None
    assert len(loaded[0]) == 4
    assert loaded[1]["rollout_arithmetic"] == "ieee"
    assert vllm_rollout.load_rollouts_gz(gz_path, "wrong-sha") is None
    with pytest.raises(ValueError, match="mismatch"):
        vllm_rollout.load_rollouts_gz(gz_path, "sha-abc", expected_arithmetic="tf32")


def test_vllm_rollout_fast_slice_persistent_pool_and_nan_detection(tmp_path: Path) -> None:
    from examples.mirroropd.benchmarks import outer_training_8gpu

    # 1. read_safetensors_head_slice uses get_slice without calling get_tensor on 1D/2D tensors
    st_path = tmp_path / "probe.safetensors"
    w2d = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    w1d = torch.arange(12, dtype=torch.float32)
    save_file({"w2d": w2d, "w1d": w1d}, str(st_path))

    class _NoGetTensorWrapper:
        def __init__(self, inner) -> None:
            self._inner = inner

        def get_slice(self, key: str):
            return self._inner.get_slice(key)

        def get_tensor(self, key: str):
            raise AssertionError(f"Unexpected full get_tensor({key!r})")

    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        wrap = _NoGetTensorWrapper(fh)
        assert torch.equal(_vllm_worker.read_safetensors_head_slice(wrap, "w2d", n=6), w2d.reshape(-1)[:6])
        assert torch.equal(_vllm_worker.read_safetensors_head_slice(wrap, "w1d", n=8), w1d[:8])

    # 2. outer_training_8gpu.parse_trainer_log handles reuse=16 without explicit step/outer keys
    log_text = (
        "step:16 - timing_s/step:10.0 - timing_s/gen:4.0 - timing_s/update_actor:3.0\n"
        "step:32 - timing_s/step:8.0 - timing_s/gen:3.0 - timing_s/update_actor:2.5\n"
    )
    parsed = outer_training_8gpu.parse_trainer_log(log_text)
    assert [r["outer"] for r in parsed["outers"]] == [16, 32]
    assert parsed["outer_1_vs_outer_2"]["timing_s/step"]["outer_1_seconds"] == 10.0
    assert parsed["outer_1_vs_outer_2"]["timing_s/step"]["outer_2_seconds"] == 8.0
    assert parsed["outer_1_vs_outer_2"]["timing_s/step"]["outer_2_over_outer_1"] == pytest.approx(0.8)

    # 3. Cold-start loaded_key skips redundant reload while A != B or stat drift strictly reloads
    class _FakeLLM:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def collective_rpc(self, method: str, kwargs=None):
            self.calls.append((method, dict(kwargs or {})))
            if method == "verify_loaded_weights":
                return [{"ok": True, "checked": 1}]
            if method == "reload_linear_weights":
                return [{"ok": True, "reloaded_tensors": 1}]
            return [{"ok": True}]

    st_a = tmp_path / "stage_a"
    st_b = tmp_path / "stage_b"
    st_a.mkdir()
    st_b.mkdir()
    save_file({"w": torch.ones(4, 4)}, str(st_a / "model.safetensors"))
    save_file({"w": torch.full((4, 4), 2.0)}, str(st_b / "model.safetensors"))

    boot_st = vllm_rollout._resolved_stage_safetensors(str(st_a))
    assert boot_st is not None and boot_st[0] == str((st_a / "model.safetensors").resolve())
    loaded_key: vllm_rollout._WeightKey | None = (boot_st, None, 0.0)
    fake_llm = _FakeLLM()

    spec_a = vllm_rollout.RolloutSpec(
        job_id="same_cold",
        stage_dir=str(st_a),
        safetensors_path=str(st_a / "model.safetensors"),
        out_path=str(tmp_path / "out_a.json.gz"),
        weight_samples={"w": [1.0, 1.0]},
    )
    loaded_key, _ = vllm_rollout._ensure_worker_weights_loaded(
        fake_llm, spec_a, loaded_key=loaded_key, dtype_str="fp32", verify_if_matched=True
    )
    assert [m for m, _ in fake_llm.calls] == ["verify_loaded_weights"]

    # Cold-start match with empty weight_samples MUST fall through to reload_linear_weights!
    fake_llm.calls.clear()
    spec_a_nosamp = vllm_rollout.RolloutSpec(
        job_id="same_cold_nosamp",
        stage_dir=str(st_a),
        safetensors_path=str(st_a / "model.safetensors"),
        out_path=str(tmp_path / "out_a2.json.gz"),
        weight_samples={},
    )
    loaded_key, _ = vllm_rollout._ensure_worker_weights_loaded(
        fake_llm, spec_a_nosamp, loaded_key=(boot_st, None, 0.0), dtype_str="fp32", verify_if_matched=True
    )
    assert [m for m, _ in fake_llm.calls] == ["reload_linear_weights"]

    # Overwriting the SAME file path in-place changes stat key -> MUST reload!
    fake_llm.calls.clear()
    tmp_replace = st_a / "model.safetensors.new"
    save_file({"w": torch.full((8, 4), 3.0)}, str(tmp_replace))
    os.replace(tmp_replace, st_a / "model.safetensors")
    loaded_key, _ = vllm_rollout._ensure_worker_weights_loaded(
        fake_llm, spec_a, loaded_key=loaded_key, dtype_str="fp32", verify_if_matched=False
    )
    assert [m for m, _ in fake_llm.calls] == ["reload_linear_weights"]

    # Distinct resolved safetensors A != B -> MUST call reload_linear_weights!
    fake_llm.calls.clear()
    spec_b = vllm_rollout.RolloutSpec(
        job_id="distinct_b",
        stage_dir=str(st_a),
        safetensors_path=str(st_b / "model.safetensors"),
        out_path=str(tmp_path / "out_b.json.gz"),
        weight_samples={"w": [2.0, 2.0]},
    )
    loaded_key, _ = vllm_rollout._ensure_worker_weights_loaded(
        fake_llm, spec_b, loaded_key=loaded_key, dtype_str="fp32", verify_if_matched=False
    )
    assert [m for m, _ in fake_llm.calls] == ["reload_linear_weights"]
    assert loaded_key is not None and loaded_key[0][0] == str((st_b / "model.safetensors").resolve())

    # 4. PersistentVLLMPool incremental worker scale-up (1 -> 2 workers without restarting rank 0)
    spawned_ranks: list[int] = []

    class _FakeProc:
        def __init__(self, target, args) -> None:
            self.rank = args[0]["rank"]
            self.alive = False

        def start(self) -> None:
            self.alive = True
            spawned_ranks.append(self.rank)

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout=None) -> None:
            self.alive = False

        def terminate(self) -> None:
            self.alive = False

        def kill(self) -> None:
            self.alive = False

    class _FakeQueue:
        def put_nowait(self, _item) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeCtx:
        def Queue(self):
            return _FakeQueue()

        def Process(self, target, args):
            return _FakeProc(target, args)

    pool = vllm_rollout.PersistentVLLMPool(["0", "1", "2"], str(tmp_path))
    orig_get_ctx = vllm_rollout.multiprocessing.get_context
    vllm_rollout.multiprocessing.get_context = lambda _m: _FakeCtx()
    try:
        pool._ensure_started(1)
        assert spawned_ranks == [0] and len(pool._procs) == 1
        pool._ensure_started(2)
        assert spawned_ranks == [0, 1] and len(pool._procs) == 2
        pool._ensure_started(2)
        assert spawned_ranks == [0, 1] and len(pool._procs) == 2
    finally:
        vllm_rollout.multiprocessing.get_context = orig_get_ctx
        pool.close()

    # 5. _vllm_worker.reload_linear_weights detects NaN via batched weights_finite check
    nan_st = tmp_path / "nan_weights.safetensors"
    save_file({"w": torch.tensor([[1.0, float("nan")], [2.0, 3.0]], dtype=torch.float32)}, str(nan_st))

    class _MiniModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))
            self.config = type("Cfg", (), {"tie_word_embeddings": False})()

        def load_weights(self, weights):
            loaded = set()
            with torch.no_grad():
                for k, v in weights:
                    getattr(self, k).copy_(v)
                    loaded.add(k)
            return loaded

    class _FakeWorker(_vllm_worker.ResearchVLLMWorkerExtension):
        def __init__(self, m) -> None:
            self.model_runner = type("MR", (), {"model": m})()

    ver_nan = _FakeWorker(_MiniModel()).reload_linear_weights(
        str(nan_st), expected_hf_keys=["w"], expected_samples={"w": [1.0, 2.0]}, expected_dtype_str="fp32"
    )
    assert ver_nan["weights_finite"] is False
    assert ver_nan["ok"] is False


# ---------------------------------------------------------------------------
# 4. ResearchVLLMWorkerExtension Tests on CPU
# ---------------------------------------------------------------------------


def test_worker_extension_mask_arithmetic_samples_aliases_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _FakePackedQwen3Model()
    worker = _vllm_worker.ResearchVLLMWorkerExtension()
    worker.model_runner = SimpleNamespace(model=model)

    # 1. Legal vocab mask delegates to verl monkey_patch_compute_logits
    mask_res = worker.apply_legal_vocab_mask(6)
    assert mask_res["patched"] is True and mask_res["legal_count"] == 6
    logits = model.compute_logits(torch.ones(2, 4, dtype=torch.float32))
    assert torch.isfinite(logits[:, :6]).all()
    assert torch.isneginf(logits[:, 6:]).all()
    # Idempotent repeat call
    assert worker.apply_legal_vocab_mask(6)["legal_count"] == 6

    # 2. Arithmetic configuration (preserve/restore process flags)
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    monkeypatch.delenv("VLLM_FLOAT32_MATMUL_PRECISION", raising=False)
    try:
        ieee_state = worker.configure_arithmetic("ieee")
        assert ieee_state["verified"] is True
        assert ieee_state["cuda_matmul_allow_tf32"] is False
        assert ieee_state["float32_matmul_precision"] == "highest"
        assert os.environ["TRITON_F32_DEFAULT"] == "ieee"

        tf32_state = worker.configure_arithmetic("tf32")
        assert tf32_state["verified"] is True
        assert tf32_state["cuda_matmul_allow_tf32"] is True
        assert tf32_state["float32_matmul_precision"] == "high"
        assert os.environ["TRITON_F32_DEFAULT"] == "tf32"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_prec)

    # 3. Tied alias inspection + packed weight extraction
    tied_info = worker.inspect_tied_aliases()
    assert tied_info["tie_word_embeddings"] is True
    assert tied_info["tied_ptr_equal"] is True

    samples = worker.extract_weight_sample(
        [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.norm.weight",
        ],
        n=4,
    )
    assert all(len(val) == 4 for val in samples.values() if val is not None)

    # 4. In-place linear weight reload (base + scale * delta) with key/ptr/tied/sample checks
    hf_base = _make_fake_qwen3_hf_state(1.0)
    hf_delta = {k: torch.full_like(v, 0.5) for k, v in hf_base.items()}
    base_st = tmp_path / "base.safetensors"
    delta_st = tmp_path / "delta.safetensors"
    save_file(hf_base, str(base_st))
    save_file(hf_delta, str(delta_st))

    report = worker.reload_linear_weights(
        str(base_st),
        delta_safetensors_path=str(delta_st),
        scale=2.0,
        expected_hf_keys=sorted(hf_base.keys()),
        expected_dtype_str="float32",
    )
    assert report["ok"] is True, report
    assert report["ptr_changed"] == []
    assert report["tied_ok"] is True
    assert report["missing_hf_keys"] == []
    assert report["unexpected_hf_keys"] == []
    assert report["missing_vllm_params"] == []
    # base + 2.0 * 0.5 = base + 1.0
    assert torch.equal(model.model.embed_tokens.weight, torch.full((10, 4), 2.0))
    assert torch.equal(model.lm_head.weight, torch.full((10, 4), 2.0))
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    # Missing expected HF key is caught
    missing_report = worker.reload_linear_weights(
        str(base_st),
        expected_hf_keys=[*sorted(hf_base.keys()), "model.layers.0.self_attn.o_proj.weight"],
    )
    assert missing_report["ok"] is False
    assert missing_report["missing_hf_keys"] == ["model.layers.0.self_attn.o_proj.weight"]

    # Pointer change is caught
    model.corrupt_pointer = True
    ptr_report = worker.reload_linear_weights(str(base_st), expected_hf_keys=sorted(hf_base.keys()))
    assert ptr_report["ok"] is False
    assert "model.norm.weight" in ptr_report["ptr_changed"]


def test_worker_reload_rejects_empty_samples_missing_subprojections_and_reloads_cold_restarted_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers

    # 1. Empty expected_samples MUST fail verify_loaded_weights and reload_linear_weights!
    model = _FakePackedQwen3Model()
    worker = _vllm_worker.ResearchVLLMWorkerExtension()
    worker.model_runner = SimpleNamespace(model=model)

    empty_ver = worker.verify_loaded_weights({}, expected_dtype_str="float32")
    assert empty_ver["ok"] is False
    assert "empty_expected_samples" in empty_ver["mismatches"]

    empty_val_ver = worker.verify_loaded_weights({"model.norm.weight": []}, expected_dtype_str="float32")
    assert empty_val_ver["ok"] is False
    assert "model.norm.weight:empty_sample" in empty_val_ver["mismatches"]

    state_a = _make_fake_qwen3_hf_state(1.0)
    state_b = _make_fake_qwen3_hf_state(5.0)
    ckpt_a_st = tmp_path / "ckpt_a.safetensors"
    ckpt_b_st = tmp_path / "ckpt_b.safetensors"
    save_file(state_a, str(ckpt_a_st))
    save_file(state_b, str(ckpt_b_st))

    reload_empty_samples = worker.reload_linear_weights(str(ckpt_b_st), expected_samples={})
    assert reload_empty_samples["ok"] is False
    assert "empty_expected_samples" in reload_empty_samples["mismatches"]

    # 2. Missing packed subprojection (k_proj or up_proj) MUST be caught even with expected_hf_keys=None!
    missing_k = {k: v for k, v in state_b.items() if not k.endswith(".k_proj.weight")}
    missing_k_st = tmp_path / "missing_k.safetensors"
    save_file(missing_k, str(missing_k_st))
    rep_k = worker.reload_linear_weights(str(missing_k_st), expected_hf_keys=None)
    assert rep_k["ok"] is False
    assert "model.layers.0.self_attn.k_proj.weight" in rep_k["missing_subprojections"]
    assert "model.layers.0.self_attn.k_proj.weight" in rep_k["missing_hf_keys"]

    missing_up = {k: v for k, v in state_b.items() if not k.endswith(".up_proj.weight")}
    missing_up_st = tmp_path / "missing_up.safetensors"
    save_file(missing_up, str(missing_up_st))
    rep_up = worker.reload_linear_weights(str(missing_up_st), expected_hf_keys=None)
    assert rep_up["ok"] is False
    assert "model.layers.0.mlp.up_proj.weight" in rep_up["missing_subprojections"]
    assert "model.layers.0.mlp.up_proj.weight" in rep_up["missing_hf_keys"]

    # Track delivered keys ONLY as load_weights consumes them (early break must fail!)
    orig_load_weights = model.load_weights

    def _early_stop_load_weights(weights):
        loaded = set()
        for idx, (name, tensor) in enumerate(weights):
            if idx >= 2:
                break
            loaded.update(orig_load_weights([(name, tensor)]))
        return loaded

    monkeypatch.setattr(model, "load_weights", _early_stop_load_weights)
    rep_partial = worker.reload_linear_weights(str(ckpt_b_st))
    assert rep_partial["ok"] is False
    assert rep_partial["delivered_hf_keys_count"] <= 2
    assert len(rep_partial["missing_hf_keys"]) > 0
    monkeypatch.setattr(model, "load_weights", orig_load_weights)

    # 3. Cold worker AND restarted worker bootstrapped from A receiving unperturbed first spec B (scale=0.0)
    # MUST reload B and NEVER generate from A!
    stage_a = tmp_path / "stage_a"
    stage_a.mkdir()
    (stage_a / "config.json").write_text(json.dumps({"dtype": "float32", "tie_word_embeddings": True}))
    save_file(state_a, str(stage_a / "model.safetensors"))

    samples_b, exp_keys_b = vllm_rollout.compute_safetensors_weight_samples(
        ckpt_b_st, dtype_str="fp32", tie_word_embeddings=True
    )
    assert len(samples_b) > 0
    assert set(exp_keys_b) == set(state_b.keys())

    reload_events: list[tuple[int, str, float]] = []
    generated_from_val: list[float] = []
    llm_instance_counter = {"n": 0}

    class _FakeLLM:
        def __init__(self, **kwargs) -> None:
            llm_instance_counter["n"] += 1
            self.instance_id = llm_instance_counter["n"]
            self.model = _FakePackedQwen3Model()
            self.ext = _vllm_worker.ResearchVLLMWorkerExtension()
            self.ext.model_runner = SimpleNamespace(model=self.model)
            # Bootstrap initializes weights from stage_dir (checkpoint A = 1.0!)
            boot_st = Path(kwargs["model"]) / "model.safetensors"
            init_ver = self.ext.reload_linear_weights(str(boot_st), expected_dtype_str="float32")
            assert init_ver["ok"] is True
            assert float(self.model.model.embed_tokens.weight[0, 0].item()) == pytest.approx(1.0)
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: None))

        def collective_rpc(self, method: str, kwargs: dict | None = None):
            kw = kwargs or {}
            if method == "configure_arithmetic":
                return [{"arithmetic": kw.get("arithmetic", "ieee"), "verified": True}]
            if method == "apply_legal_vocab_mask":
                return [self.ext.apply_legal_vocab_mask(**kw)]
            if method == "reload_linear_weights":
                reload_events.append((self.instance_id, str(kw["base_safetensors_path"]), float(kw.get("scale", 0.0))))
                return [self.ext.reload_linear_weights(**kw)]
            if method == "verify_loaded_weights":
                return [self.ext.verify_loaded_weights(**kw)]
            raise KeyError(method)

        def generate(self, prompts, params_list, use_tqdm=False):
            live_val = float(self.model.model.embed_tokens.weight[0, 0].item())
            generated_from_val.append(live_val)
            tok = int(round(live_val))
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=[tok, 9], finish_reason="stop", stop_reason=9, logprobs=None)]
                )
                for _ in prompts
            ]

    class _FakeSamplingParams:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

        def clone(self):
            return _FakeSamplingParams(**dict(self.__dict__))

    class _FakeTokensPrompt:
        def __init__(self, prompt_token_ids) -> None:
            self.prompt_token_ids = list(prompt_token_ids)

    class _FakeRepParams:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    class _FakeTok:
        def get_vocab(self):
            return {f"t{i}": i for i in range(10)}

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM
    fake_vllm.SamplingParams = _FakeSamplingParams
    fake_vllm_inputs = types.ModuleType("vllm.inputs")
    fake_vllm_inputs.TokensPrompt = _FakeTokensPrompt
    fake_vllm_sp = types.ModuleType("vllm.sampling_params")
    fake_vllm_sp.RepetitionDetectionParams = _FakeRepParams

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", fake_vllm_inputs)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_vllm_sp)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTok()))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    spec_b = vllm_rollout.RolloutSpec(
        job_id="ckpt_b_unperturbed",
        stage_dir=str(stage_a),
        safetensors_path=str(ckpt_b_st),
        weight_samples=samples_b,
        out_path=str(tmp_path / "b_out.json.gz"),
        rep_idx=0,
        capture_logprobs=False,
        manifest_sha="sha-b-0",
        delta_safetensors_path=None,
        scale=0.0,
        expected_hf_keys=exp_keys_b,
        generator_role="student",
        generator_model_identity="ckpt-b-content-sha",
    )

    def _run_one_worker(shard_dir: Path) -> list[dict]:
        shard_dir.mkdir(parents=True, exist_ok=True)
        tq: queue.Queue = queue.Queue()
        tq.put([(spec_b.job_id, 0)])
        tq.put(None)
        vllm_rollout._persistent_vllm_rollout_worker(
            {
                "rank": 0,
                "gpu_token": "0",
                "task_queue": tq,
                "specs_by_id": {spec_b.job_id: spec_b},
                "prompt_shards": [[{"q": "q0", "prompt": [1, 2]}]],
                "shard_out_dir": str(shard_dir),
                "tokenizer_path": str(stage_a),
                "manifest_sha": "sha-b-0",
                "dtype_str": "fp32",
                "arithmetic": "ieee",
                "stop_token_ids": (9,),
                "max_new_tokens": 8,
                "max_num_seqs": 4,
                "seed": 42,
                "rep_min_pattern": 16,
                "rep_max_pattern": 128,
                "rep_min_count": 8,
            }
        )
        loaded = vllm_rollout.load_rollouts_gz(
            shard_dir / f"{spec_b.job_id}__s00.json.gz",
            "sha-b-0",
            expected_arithmetic="ieee",
        )
        assert loaded is not None
        return loaded[0]

    # Run 1: Cold worker starts from stage_a (1.0), receives unperturbed spec_b (5.0, scale=0.0)
    recs_cold = _run_one_worker(tmp_path / "shards_cold")
    assert recs_cold[0]["response_ids"] == [5, 9]
    # Run 2: Simulated restarted worker after crash starts cold from stage_a (1.0), receives spec_b (5.0, scale=0.0)
    recs_restarted = _run_one_worker(tmp_path / "shards_restarted")
    assert recs_restarted[0]["response_ids"] == [5, 9]

    assert llm_instance_counter["n"] == 2
    assert len(reload_events) == 2
    assert all(path == str(ckpt_b_st) and scale == 0.0 for _, path, scale in reload_events)
    assert generated_from_val == [pytest.approx(5.0), pytest.approx(5.0)]

    # Verify save_rollouts_gz + load_rollouts_gz provenance checks
    prov_path = tmp_path / "prov_bank.json.gz"
    vllm_rollout.save_rollouts_gz(
        prov_path,
        recs_cold,
        "sha-b-0",
        {"rollout_arithmetic": "ieee", "job_id": "ckpt_b_unperturbed"},
        generator_role="student",
        generator_model_identity="ckpt-b-content-sha",
        generation_protocol={"arithmetic": "ieee", "max_new_tokens": 8, "stop_token_ids": [9]},
    )
    loaded_prov = vllm_rollout.load_rollouts_gz(
        prov_path,
        "sha-b-0",
        expected_arithmetic="ieee",
        expected_generator_role="student",
        expected_generator_model_identity="ckpt-b-content-sha",
        expected_generation_protocol={"arithmetic": "ieee", "max_new_tokens": 8},
    )
    assert loaded_prov is not None
    with pytest.raises(ValueError, match="generator_role"):
        vllm_rollout.load_rollouts_gz(prov_path, "sha-b-0", expected_generator_role="teacher")
    with pytest.raises(ValueError, match="generator_model_identity"):
        vllm_rollout.load_rollouts_gz(prov_path, "sha-b-0", expected_generator_model_identity="other-sha")


def test_worker_reload_catches_silently_ignored_packed_subprojections(tmp_path: Path) -> None:
    state_a = _make_fake_qwen3_hf_state(1.0, num_layers=4, with_bias=True)
    state_b = _make_fake_qwen3_hf_state(5.0, num_layers=4, with_bias=True)
    delta = {k: torch.full_like(v, 0.25) for k, v in state_b.items()}
    st_a = tmp_path / "ml_a.safetensors"
    st_b = tmp_path / "ml_b.safetensors"
    st_d = tmp_path / "ml_delta.safetensors"
    save_file(state_a, str(st_a))
    save_file(state_b, str(st_b))
    save_file(delta, str(st_d))

    model = _FakePackedQwen3Model(num_layers=4, with_bias=True)
    worker = _vllm_worker.ResearchVLLMWorkerExtension()
    worker.model_runner = SimpleNamespace(model=model)

    # Confirm clean reload verifies all 4 * 10 = 40 packed subprojections (weights + biases),
    # even when the caller supplies only a minimal expected_samples mapping.
    minimal_samples = {"model.embed_tokens.weight": [1.0] * 8}
    init_rep = worker.reload_linear_weights(str(st_a), expected_samples=minimal_samples)
    assert init_rep["ok"] is True, init_rep
    assert init_rep["packed_subprojection_samples_verified"] == 40
    assert init_rep["failed_samples"] == []
    assert init_rep["max_abs_diff"] == 0.0

    # Verify packed bias extraction directly
    v_bias_sample = _vllm_worker.extract_model_weight_sample(model, "model.layers.1.self_attn.v_proj.bias", n=8)
    assert v_bias_sample is not None
    assert torch.equal(v_bias_sample, state_a["model.layers.1.self_attn.v_proj.bias"])

    # Case 1: Silently ignore layer-0 k_proj.weight while consuming ALL keys & returning ALL vLLM param names
    model.ignored_subprojections = {"model.layers.0.self_attn.k_proj.weight"}
    rep_k = worker.reload_linear_weights(str(st_b), expected_samples={"model.embed_tokens.weight": [5.0] * 8})
    assert rep_k["delivered_hf_keys_count"] == rep_k["expected_hf_keys_count"]
    assert rep_k["missing_subprojections"] == []
    assert rep_k["missing_hf_keys"] == []
    assert rep_k["missing_vllm_params"] == []
    assert rep_k["ok"] is False
    assert "model.layers.0.self_attn.k_proj.weight" in rep_k["failed_samples"]
    assert rep_k["max_abs_diff"] > 0.0
    assert rep_k["packed_subprojection_samples_verified"] == 39

    # Reset cleanly to state_a before testing an unsampled middle layer (layer 1 is NOT in select_weight_sample_keys!)
    model.ignored_subprojections = set()
    assert worker.reload_linear_weights(str(st_a))["ok"] is True
    assert "model.layers.1.mlp.up_proj.weight" not in _vllm_worker.select_weight_sample_keys(sorted(state_b.keys()))

    # Case 2: Silently ignore unsampled layer-1 up_proj.weight under linear combination (base + scale * delta)
    model.ignored_subprojections = {"model.layers.1.mlp.up_proj.weight"}
    rep_up = worker.reload_linear_weights(str(st_b), delta_safetensors_path=str(st_d), scale=2.0)
    assert rep_up["delivered_hf_keys_count"] == rep_up["expected_hf_keys_count"]
    assert rep_up["missing_vllm_params"] == []
    assert rep_up["ok"] is False
    assert "model.layers.1.mlp.up_proj.weight" in rep_up["failed_samples"]
    assert rep_up["max_abs_diff"] > 0.0
    assert rep_up["packed_subprojection_samples_verified"] == 39

    # Case 3: Silently ignore packed bias on unsampled layer-1 v_proj.bias
    model.ignored_subprojections = set()
    assert worker.reload_linear_weights(str(st_a))["ok"] is True
    model.ignored_subprojections = {"model.layers.1.self_attn.v_proj.bias"}
    rep_bias = worker.reload_linear_weights(str(st_b))
    assert rep_bias["ok"] is False
    assert "model.layers.1.self_attn.v_proj.bias" in rep_bias["failed_samples"]
    assert rep_bias["max_abs_diff"] > 0.0
    assert rep_bias["packed_subprojection_samples_verified"] == 39
