# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast CPU unit tests for unified ``research.backends.hf`` and ``research.backends.params``."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.research.backends import hf, params
from examples.mirroropd.research.core.artifacts import file_hash


@dataclass
class _MockShard:
    dim: int


class _MockReplicate:
    pass


class _MockDTensor:
    def __init__(self, local_tensor: torch.Tensor, full_shape: tuple[int, ...], placement: object) -> None:
        self._local_tensor = local_tensor
        self.shape = full_shape
        self.placements = (placement,)

    def to_local(self) -> torch.Tensor:
        return self._local_tensor


def _tiny_qwen3_config(*, tie_word_embeddings: bool = True, rope_theta: float = 1000000.0, **extra) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=tie_word_embeddings,
        rope_theta=rope_theta,
        attention_dropout=0.0,
        **extra,
    )


def _save_tiny_qwen3(
    dst: Path,
    *,
    tie_word_embeddings: bool = True,
    rope_theta: float = 1000000.0,
    seed: int = 7,
    **extra,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = _tiny_qwen3_config(tie_word_embeddings=tie_word_embeddings, rope_theta=rope_theta, **extra)
    model = Qwen3ForCausalLM(cfg).eval()
    model.save_pretrained(dst)
    return model


# ---------------------------------------------------------------------------
# Import Hygiene & Static Contract Checks
# ---------------------------------------------------------------------------


def test_stdlib_only_import_under_python_dash_s() -> None:
    proc = subprocess.run(
        [
            "python3",
            "-S",
            "-c",
            "import examples.mirroropd.research.backends.hf, examples.mirroropd.research.backends.params; "
            "print('stdlib import OK')",
        ],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python3 -S failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "stdlib import OK" in proc.stdout


def test_zero_heavy_imports_on_module_import() -> None:
    code = (
        "import sys; "
        "import examples.mirroropd.research.backends.hf, examples.mirroropd.research.backends.params; "
        "loaded = [m for m in ('torch', 'transformers', 'safetensors', 'gpu_guard') if m in sys.modules]; "
        "assert not loaded, f'Unexpected top-level imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.returncode == 0, f"Heavy imports leaked: stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_backend_source_hygiene() -> None:
    slash = chr(47)
    forbidden = (
        "." + "parents[",
        "sys" + ".path",
        slash + "mnt" + slash,
        slash + "root" + slash,
        slash + "home" + slash,
    )
    for mod in (hf, params):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "Copyright 2026 MirrorOPD-verl contributors" in src
        assert "SPDX-License-Identifier: Apache-2.0" in src
        for needle in forbidden:
            assert needle not in src, f"{mod.__name__} contains forbidden token {needle!r}"


# ---------------------------------------------------------------------------
# hf.py Tests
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
    _save_tiny_qwen3(model_dir, tie_word_embeddings=True)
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
    assert hf.rotary_base(_tiny_qwen3_config(rope_theta=1000000.0)) == 1000000.0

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
    _save_tiny_qwen3(model_dir, tie_word_embeddings=False)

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
    _save_tiny_qwen3(bad_drop_dir, tie_word_embeddings=True)
    cfg_path = bad_drop_dir / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["attention_dropout"] = 0.1
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="dropout"):
        hf.load(bad_drop_dir, dtype="fp32", device="cpu")

    # Reject active sliding window.
    bad_sw_dir = tmp_path / "bad_sw"
    _save_tiny_qwen3(bad_sw_dir, tie_word_embeddings=True, use_sliding_window=True, sliding_window=16)
    with pytest.raises(ValueError, match="Sliding"):
        hf.load(bad_sw_dir, dtype="fp32", device="cpu")


def test_load_frozen_teacher_head_tied_and_untied(tmp_path: Path) -> None:
    tied_dir = tmp_path / "tied_teacher"
    m_tied = _save_tiny_qwen3(tied_dir, tie_word_embeddings=True, seed=11)
    w_tied = hf.load_frozen_teacher_head(tied_dir, dtype="fp32", device="cpu")
    assert torch.equal(w_tied, m_tied.get_input_embeddings().weight.detach())

    untied_dir = tmp_path / "untied_teacher"
    m_untied = _save_tiny_qwen3(untied_dir, tie_word_embeddings=False, seed=13)
    w_untied = hf.load_frozen_teacher_head(untied_dir, dtype="bf16", device="cpu")
    assert w_untied.dtype == torch.bfloat16
    assert torch.equal(w_untied, m_untied.lm_head.weight.detach().to(torch.bfloat16))


def test_hidden_batched_right_padding_parity_and_pad_invariance(tmp_path: Path) -> None:
    model_dir = tmp_path / "batched_qwen3"
    _save_tiny_qwen3(model_dir, tie_word_embeddings=True, seed=17)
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
    _save_tiny_qwen3(model_dir, tie_word_embeddings=True, seed=19)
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


# ---------------------------------------------------------------------------
# params.py Tests
# ---------------------------------------------------------------------------


def test_load_state_dict_tied_dedup_conflict_untied_and_ambiguity(tmp_path: Path) -> None:
    torch.manual_seed(23)
    emb_f32 = torch.randn(16, 8, dtype=torch.float32)
    other_f32 = torch.randn(8, 8, dtype=torch.float32)

    # 1. Tied HF dir with BOTH keys (311 -> 310 dedup)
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
                "_fsdp_wrapped_module.model.embed_tokens.weight": _MockDTensor(emb[sl].clone(), (4, 4), _MockShard(0)),
                "_fsdp_wrapped_module.lm_head.weight": _MockDTensor(emb[sl].clone(), (4, 4), _MockShard(0)),
                "_fsdp_wrapped_module.proj.weight": _MockDTensor(w_proj[sl].clone(), (4, 2), _MockShard(0)),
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
                        "exp_avg": _MockDTensor(m_proj[sl].clone(), (4, 2), _MockShard(0)),
                        "exp_avg_sq": _MockDTensor(v_proj[sl].clone(), (4, 2), _MockShard(0)),
                    },
                    0: {
                        "step": torch.tensor(10),
                        "exp_avg": _MockDTensor(m_emb[sl].clone(), (4, 4), _MockShard(0)),
                        "exp_avg_sq": _MockDTensor(v_emb[sl].clone(), (4, 4), _MockShard(0)),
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
    _save_tiny_qwen3(ckpt_dir, tie_word_embeddings=True, seed=29)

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
    _save_tiny_qwen3(model_dir, tie_word_embeddings=True, seed=37)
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

    # dtensor_local helper
    raw_t = torch.arange(4)
    mock_dt = _MockDTensor(raw_t, (8,), _MockShard(0))
    assert torch.equal(params.dtensor_local(mock_dt), raw_t)
    assert torch.equal(params.dtensor_local(raw_t), raw_t)


def test_checkpoint_fingerprint_cache_and_drift_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import verl.experimental.rollout_policy.identity as id_mod

    hf_dir = tmp_path / "fp_hf"
    _save_tiny_qwen3(hf_dir, tie_word_embeddings=True, seed=41)

    calls = 0
    orig_identity = id_mod.checkpoint_identity

    def _counting_identity(path: str | Path) -> str:
        nonlocal calls
        calls += 1
        return orig_identity(path)

    monkeypatch.setattr(id_mod, "checkpoint_identity", _counting_identity)

    cache: dict = {}
    fp1 = params.checkpoint_fingerprint(hf_dir, immutable_cache=cache)
    fp2 = params.checkpoint_fingerprint(hf_dir, immutable_cache=cache)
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

    fp3 = params.checkpoint_fingerprint(hf_dir, immutable_cache=cache)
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
