# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and contract tests for Wave 2A vLLM rollout backend and native benchmarks."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir

from examples.mirroropd import paths
from examples.mirroropd.benchmarks import (
    _cuda,
    offline_eval_gpu,
    operators_cuda,
    outer_training_8gpu,
    replay_eval_pool,
    replay_packing,
)
from examples.mirroropd.launchers.policy import REWARD_FUNC_NAME, REWARD_PKG_PATH
from examples.mirroropd.research.backends import _vllm_worker, vllm_rollout

EXPECTED_PROFILES = [
    ("rprox_legacy_tii", "rprox_renyi", "streaming", "vllm_aligned", True, "auto", 0, 32768),
    ("rprox_opt_tii", "rprox_renyi", "precompute", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    ("rprox_opt_native", "rprox_renyi", "precompute", "native", False, "least_inflight", 4294967296, 65536),
    ("rkl_opt_tii", "mirror", "precompute_fused", "vllm_aligned", True, "least_inflight", 4294967296, 32768),
    ("rkl_opt_native", "mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("rprox_opt_native_fast", "rprox_renyi", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("rkl_opt_native_fast", "mirror", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("fkl_opt_native", "full_forward_kl", "precompute_fused", "native", False, "least_inflight", 4294967296, 65536),
    ("sampled_opt_native", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    ("sampled_opt_behavior", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
    ("sampled_opt_anchor", "mirror", "streaming", "native", False, "least_inflight", 0, 65536),
]

WAVE2A_FILES = (
    "examples/mirroropd/research/backends/_vllm_worker.py",
    "examples/mirroropd/research/backends/vllm_rollout.py",
    "examples/mirroropd/benchmarks/_cuda.py",
    "examples/mirroropd/benchmarks/outer_training_8gpu.py",
    "examples/mirroropd/benchmarks/offline_eval_gpu.py",
    "examples/mirroropd/benchmarks/replay_eval_pool.py",
    "examples/mirroropd/benchmarks/replay_packing.py",
    "examples/mirroropd/benchmarks/operators_cuda.py",
    "tests/examples/benchmarks/test_benchmarks_v2_on_cpu.py",
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & python3 -S Pure-Stdlib Import Tests
# ---------------------------------------------------------------------------


def test_vllm_backend_imports_cleanly_under_python_S() -> None:
    snippet = (
        "import examples.mirroropd.research.backends._vllm_worker, "
        "examples.mirroropd.research.backends.vllm_rollout; "
        "print('stdlib import OK')"
    )
    for exe in ("python3", sys.executable):
        res = subprocess.run(
            [exe, "-S", "-c", snippet],
            cwd=paths.REPO_ROOT,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": ""},
            text=True,
            capture_output=True,
            check=True,
        )
        assert "stdlib import OK" in res.stdout


def test_wave2a_files_meet_static_hygiene_contracts() -> None:
    forbidden_tokens = (
        "." + "parents[",
        "sys" + ".path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
    )
    for rel in WAVE2A_FILES:
        file_path = paths.REPO_ROOT / rel
        text = file_path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright 2026 MirrorOPD-verl contributors\n# SPDX-License-Identifier: Apache-2.0\n")
        for token in forbidden_tokens:
            assert token not in text, f"Forbidden token {token!r} found in {rel}"


# ---------------------------------------------------------------------------
# 2. vllm_rollout Arithmetic Lock, Bootstrap & Rollout Contract Tests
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
    from safetensors.torch import save_file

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


# ---------------------------------------------------------------------------
# 3. ResearchVLLMWorkerExtension Tests on CPU
# ---------------------------------------------------------------------------


class _FakeQwen3Model(nn.Module):
    def __init__(self, *, vocab: int = 10, hidden: int = 4, intermediate: int = 6) -> None:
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

        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        # Q(4) + K(2) + V(2) = 8 rows
        layer0.self_attn.qkv_proj = nn.Linear(hidden, 8, bias=False)
        layer0.mlp = nn.Module()
        layer0.mlp.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        layer0.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.model.layers = nn.ModuleList([layer0])
        self.model.norm = nn.LayerNorm(hidden, elementwise_affine=True)
        self.model.norm.bias = None  # RMSNorm-like weight-only norm
        self.corrupt_pointer = False

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states @ self.lm_head.weight.t()

    def load_weights(self, weights):
        loaded = set()
        params = dict(self.named_parameters(remove_duplicate=False))
        for name, tensor in weights:
            if name in params:
                if self.corrupt_pointer and name == "model.norm.weight":
                    self.model.norm.weight = nn.Parameter(tensor.clone())
                else:
                    with torch.no_grad():
                        params[name].copy_(tensor)
                loaded.add(name)
            elif name.endswith(".q_proj.weight"):
                with torch.no_grad():
                    self.model.layers[0].self_attn.qkv_proj.weight[:4].copy_(tensor)
                loaded.add("model.layers.0.self_attn.qkv_proj.weight")
            elif name.endswith(".k_proj.weight"):
                with torch.no_grad():
                    self.model.layers[0].self_attn.qkv_proj.weight[4:6].copy_(tensor)
                loaded.add("model.layers.0.self_attn.qkv_proj.weight")
            elif name.endswith(".v_proj.weight"):
                with torch.no_grad():
                    self.model.layers[0].self_attn.qkv_proj.weight[6:8].copy_(tensor)
                loaded.add("model.layers.0.self_attn.qkv_proj.weight")
            elif name.endswith(".gate_proj.weight"):
                with torch.no_grad():
                    self.model.layers[0].mlp.gate_up_proj.weight[:6].copy_(tensor)
                loaded.add("model.layers.0.mlp.gate_up_proj.weight")
            elif name.endswith(".up_proj.weight"):
                with torch.no_grad():
                    self.model.layers[0].mlp.gate_up_proj.weight[6:12].copy_(tensor)
                loaded.add("model.layers.0.mlp.gate_up_proj.weight")
            else:
                raise KeyError(f"Unexpected weight {name}")
        return loaded


def test_worker_extension_mask_arithmetic_samples_aliases_and_reload(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import save_file

    model = _FakeQwen3Model()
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
    hf_base = {
        "model.embed_tokens.weight": torch.full((10, 4), 1.0, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 2.0, dtype=torch.float32),
        "model.layers.0.self_attn.k_proj.weight": torch.full((2, 4), 3.0, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight": torch.full((2, 4), 4.0, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.full((6, 4), 5.0, dtype=torch.float32),
        "model.layers.0.mlp.up_proj.weight": torch.full((6, 4), 6.0, dtype=torch.float32),
        "model.layers.0.mlp.down_proj.weight": torch.full((4, 6), 7.0, dtype=torch.float32),
        "model.norm.weight": torch.full((4,), 8.0, dtype=torch.float32),
    }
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


def test_p0_1_and_p1_5_cold_restarted_worker_reload_empty_samples_and_subprojections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import queue
    import types

    from safetensors.torch import save_file

    def _make_hf_state(fill_value: float) -> dict[str, torch.Tensor]:
        return {
            "model.embed_tokens.weight": torch.full((10, 4), fill_value, dtype=torch.float32),
            "model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), fill_value + 0.1, dtype=torch.float32),
            "model.layers.0.self_attn.k_proj.weight": torch.full((2, 4), fill_value + 0.2, dtype=torch.float32),
            "model.layers.0.self_attn.v_proj.weight": torch.full((2, 4), fill_value + 0.3, dtype=torch.float32),
            "model.layers.0.mlp.gate_proj.weight": torch.full((6, 4), fill_value + 0.4, dtype=torch.float32),
            "model.layers.0.mlp.up_proj.weight": torch.full((6, 4), fill_value + 0.5, dtype=torch.float32),
            "model.layers.0.mlp.down_proj.weight": torch.full((4, 6), fill_value + 0.6, dtype=torch.float32),
            "model.norm.weight": torch.full((4,), fill_value + 0.7, dtype=torch.float32),
        }

    # 1. P0-1: Empty expected_samples MUST fail verify_loaded_weights and reload_linear_weights!
    model = _FakeQwen3Model()
    worker = _vllm_worker.ResearchVLLMWorkerExtension()
    worker.model_runner = SimpleNamespace(model=model)

    empty_ver = worker.verify_loaded_weights({}, expected_dtype_str="float32")
    assert empty_ver["ok"] is False
    assert "empty_expected_samples" in empty_ver["mismatches"]

    empty_val_ver = worker.verify_loaded_weights({"model.norm.weight": []}, expected_dtype_str="float32")
    assert empty_val_ver["ok"] is False
    assert "model.norm.weight:empty_sample" in empty_val_ver["mismatches"]

    state_a = _make_hf_state(1.0)
    state_b = _make_hf_state(5.0)
    ckpt_a_st = tmp_path / "ckpt_a.safetensors"
    ckpt_b_st = tmp_path / "ckpt_b.safetensors"
    save_file(state_a, str(ckpt_a_st))
    save_file(state_b, str(ckpt_b_st))

    reload_empty_samples = worker.reload_linear_weights(str(ckpt_b_st), expected_samples={})
    assert reload_empty_samples["ok"] is False
    assert "empty_expected_samples" in reload_empty_samples["mismatches"]

    # 2. P1-5: Missing packed subprojection (k_proj or up_proj) MUST be caught even with expected_hf_keys=None!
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

    # 3. P0-1: Cold worker AND restarted worker bootstrapped from A receiving unperturbed first spec B (scale=0.0)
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
            self.model = _FakeQwen3Model()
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

    import transformers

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


def test_p1_5_consumed_but_ignored_packed_subprojection_caught(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    class _MultiLayerPackedModel(nn.Module):
        def __init__(self, *, num_layers: int = 4, vocab: int = 10, hidden: int = 4, intermediate: int = 6) -> None:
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
            self.lm_head.weight = self.model.embed_tokens.weight

            layers: list[nn.Module] = []
            for _ in range(num_layers):
                layer = nn.Module()
                layer.self_attn = nn.Module()
                layer.self_attn.qkv_proj = nn.Linear(hidden, 8, bias=True)
                layer.mlp = nn.Module()
                layer.mlp.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=True)
                layer.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)
                layers.append(layer)
            self.model.layers = nn.ModuleList(layers)
            self.model.norm = nn.LayerNorm(hidden, elementwise_affine=True)
            self.model.norm.bias = None
            self.ignored_subprojections: set[str] = set()

        def load_weights(self, weights):
            loaded = set()
            params = dict(self.named_parameters(remove_duplicate=False))
            for name, tensor in weights:
                if name in params:
                    with torch.no_grad():
                        params[name].copy_(tensor)
                    loaded.add(name)
                    continue
                parts = name.split(".")
                if len(parts) < 5 or parts[0] != "model" or parts[1] != "layers":
                    raise KeyError(f"Unexpected weight {name}")
                li = int(parts[2])
                layer = self.model.layers[li]
                kind = parts[-1]
                proj = parts[-2]
                if proj in ("q_proj", "k_proj", "v_proj"):
                    packed_name = f"model.layers.{li}.self_attn.qkv_proj.{kind}"
                    packed_param = getattr(layer.self_attn.qkv_proj, kind)
                    # Consume the key and report the packed vLLM parameter name even when silently ignored!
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

    def _make_state(base_val: float) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.full((10, 4), base_val, dtype=torch.float32),
            "model.norm.weight": torch.full((4,), base_val + 0.01, dtype=torch.float32),
        }
        for li in range(4):
            off = base_val + 0.1 * li
            state[f"model.layers.{li}.self_attn.q_proj.weight"] = torch.full((4, 4), off + 0.01, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.k_proj.weight"] = torch.full((2, 4), off + 0.02, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.v_proj.weight"] = torch.full((2, 4), off + 0.03, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.q_proj.bias"] = torch.full((4,), off + 0.04, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.k_proj.bias"] = torch.full((2,), off + 0.05, dtype=torch.float32)
            state[f"model.layers.{li}.self_attn.v_proj.bias"] = torch.full((2,), off + 0.06, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.gate_proj.weight"] = torch.full((6, 4), off + 0.07, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.up_proj.weight"] = torch.full((6, 4), off + 0.08, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.gate_proj.bias"] = torch.full((6,), off + 0.09, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.up_proj.bias"] = torch.full((6,), off + 0.10, dtype=torch.float32)
            state[f"model.layers.{li}.mlp.down_proj.weight"] = torch.full((4, 6), off + 0.11, dtype=torch.float32)
        return state

    state_a = _make_state(1.0)
    state_b = _make_state(5.0)
    delta = {k: torch.full_like(v, 0.25) for k, v in state_b.items()}
    st_a = tmp_path / "ml_a.safetensors"
    st_b = tmp_path / "ml_b.safetensors"
    st_d = tmp_path / "ml_delta.safetensors"
    save_file(state_a, str(st_a))
    save_file(state_b, str(st_b))
    save_file(delta, str(st_d))

    model = _MultiLayerPackedModel(num_layers=4)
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
    # Caller only supplied embed_tokens in expected_samples!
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


# ---------------------------------------------------------------------------
# 4. outer_training_8gpu Tests
# ---------------------------------------------------------------------------


def test_outer_training_safe_output_injectable_root(tmp_path: Path) -> None:
    candidate = tmp_path / "run_out"
    with pytest.raises(ValueError, match="temporary directory"):
        outer_training_8gpu.safe_output(candidate)
    assert outer_training_8gpu.safe_output(candidate, allowed_root=tmp_path) == candidate.resolve()
    with pytest.raises(ValueError, match="allowed_root"):
        outer_training_8gpu.safe_output(tmp_path.parent / "escape", allowed_root=tmp_path)


@pytest.mark.parametrize("profile,loss,backend,forward,deterministic,routing,cache,budget", EXPECTED_PROFILES)
def test_outer_training_all_11_profiles_and_hydra_compose(
    tmp_path: Path,
    monkeypatch,
    profile: str,
    loss: str,
    backend: str,
    forward: str,
    deterministic: bool,
    routing: str,
    cache: int,
    budget: int,
) -> None:
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    output = tmp_path / profile
    plan = outer_training_8gpu.main(
        ["--profile", profile, "--output", str(output), "--dry-run"],
        allowed_output_root=tmp_path,
    )
    assert not output.exists()
    env, overrides = plan["env"], plan["overrides"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert env["RAY_TMPDIR"] == f"/dev/shm/ray-bench-{profile}"
    assert plan["unset_env"] == ["RAY_ADDRESS"]
    assert env["MIRROROPD_HIDDEN_CACHE_MAX_BYTES"] == str(cache)
    assert env["PYTHONPATH"] == str(paths.REPO_ROOT)

    assert overrides["distillation.distillation_loss.loss_mode"] == loss
    assert overrides["distillation.distillation_loss.full_vocab.backend"] == backend
    assert overrides["actor_rollout_ref.actor.fsdp_config.forward_implementation"] == forward
    assert overrides["actor_rollout_ref.rollout.full_determinism"] is deterministic
    assert overrides["actor_rollout_ref.rollout.routing_policy"] == routing
    assert overrides["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == budget
    assert overrides["reward.custom_reward_function.path"] == REWARD_PKG_PATH
    assert overrides["reward.custom_reward_function.name"] == REWARD_FUNC_NAME
    assert overrides["rollout_model_resolver"] == "examples.mirroropd.assets.registry.rollout_model_path"
    assert "20261122" not in overrides["data.train_files"][0]
    assert overrides["data.train_files"][0] == str(paths.data_root() / "math/DAPO/train.parquet")
    assert overrides["data.val_files"][0] == str(paths.data_root() / "math/MATH-500/test.parquet")
    assert "Qwen3-1.7B" in overrides["actor_rollout_ref.model.path"]
    assert "Qwen3-4B-Instruct-2507" in overrides["distillation.teacher_models.teacher_model.model_path"]

    with initialize_config_dir(config_dir=str(paths.REPO_ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=plan["command"][3:])
    from verl.trainer.ppo.v1.reuse import build_training_control
    from verl.utils.config import validate_sampled_token_distillation

    validate_sampled_token_distillation(config)
    update_budget, controller = build_training_control(config)
    assert update_budget.total == 32
    assert update_budget.epochs(0, controller.current) == 16


def test_outer_training_flags_reward_pkg_load_and_log_parser(tmp_path: Path, monkeypatch) -> None:
    from omegaconf import OmegaConf
    from transformers import Qwen3Config

    from verl.models.transformers import vllm_aligned
    from verl.utils import omega_conf_to_dataclass
    from verl.utils.import_utils import load_module

    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    custom_train = tmp_path / "custom_train.parquet"
    args = outer_training_8gpu.parser().parse_args(
        [
            "--profile",
            "sampled_opt_anchor",
            "--output",
            str(tmp_path / "sampled"),
            "--train-file",
            str(custom_train),
            "--token-budget",
            "98304",
            "--fused-backend",
            "triton",
            "--use-liger",
            "--torch-compile",
            "--timeline",
            "--torch-profile",
        ]
    )
    plan = outer_training_8gpu.build_plan(args, allowed_output_root=tmp_path)
    assert plan["overrides"]["data.train_files"] == [str(custom_train.resolve())]
    assert plan["env"]["VERL_E2E_TIMELINE_DIR"] == str((tmp_path / "sampled/timeline").resolve())

    # Dynamic reward package loading via pkg://
    reward_mod = load_module(plan["overrides"]["reward.custom_reward_function.path"])
    assert callable(getattr(reward_mod, REWARD_FUNC_NAME))

    # Invalid sampled/mirror options rejected
    for profile, extra, match in (
        ("sampled_opt_native", ["--no-behavior-logprob"], "behavior"),
        ("rkl_opt_native_fast", ["--fused-backend", "triton"], "sampled"),
        ("sampled_opt_native", ["--token-budget", "0"], "positive"),
        ("sampled_opt_anchor", ["--mirror-eta", "0"], "eta"),
    ):
        bad = outer_training_8gpu.parser().parse_args(["--profile", profile, "--output", str(tmp_path / "x"), *extra])
        with pytest.raises(ValueError, match=match):
            outer_training_8gpu.build_plan(bad, allowed_output_root=tmp_path)

    # vllm_aligned validation contract
    aligned_args = outer_training_8gpu.parser().parse_args(
        ["--profile", "rprox_opt_tii", "--output", str(tmp_path / "aligned")]
    )
    aligned_plan = outer_training_8gpu.build_plan(aligned_args, allowed_output_root=tmp_path)
    with initialize_config_dir(config_dir=str(paths.REPO_ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=aligned_plan["command"][3:])
    engine = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.fsdp_config)
    model = SimpleNamespace(**OmegaConf.to_container(cfg.actor_rollout_ref.model, resolve=True))
    model.hf_config = Qwen3Config()
    configure_math = Mock()
    monkeypatch.setattr(vllm_aligned, "configure_math", configure_math)
    vllm_aligned.validate(model, engine)
    configure_math.assert_called_once_with()

    # Log parser handles both timing_s/ and perf/timing/
    log_text = (
        "\x1b[36mstep:16 - step/outer:1 - perf/timing/outer_step_seconds:60 "
        "- perf/timing/update_actor_seconds:30\x1b[0m\n"
        "step:32 - step/outer:2 - perf/timing/outer_step_seconds:30 - perf/timing/update_actor_seconds:15\n"
    )
    parsed = outer_training_8gpu.parse_trainer_log(log_text)
    assert [row["outer"] for row in parsed["outers"]] == [1, 2]
    assert parsed["outer_1_vs_outer_2"]["perf/timing/outer_step_seconds"]["outer_2_over_outer_1"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 5. offline_eval_gpu Tests
# ---------------------------------------------------------------------------


def test_offline_eval_variants_slice_protocol_and_safe_output(tmp_path: Path) -> None:
    bf16 = asdict(offline_eval_gpu.VARIANTS["bf16_grouped_094_s256"])
    fp8 = asdict(offline_eval_gpu.VARIANTS["fp8_grouped_094_s256"])
    assert bf16.pop("kv_cache_dtype") == "auto"
    assert fp8.pop("kv_cache_dtype") == "fp8"
    assert bf16 == fp8
    assert len(offline_eval_gpu.VARIANTS) == 6

    questions = [dict(dataset=ds, id=i) for ds in ["b", "a"] for i in [3, 1, 2]]
    assert offline_eval_gpu.select_slice(questions, {}, None) is questions
    assert offline_eval_gpu.select_slice(questions, {}, 2) == [
        dict(dataset="a", id=1),
        dict(dataset="a", id=2),
        dict(dataset="b", id=1),
        dict(dataset="b", id=2),
    ]
    with pytest.raises(ValueError):
        offline_eval_gpu.select_slice(questions, {}, 0)

    # Safe output rejects /tmp by default, accepts injectable allowed_root
    with pytest.raises(ValueError, match="temporary directory"):
        offline_eval_gpu.safe_output(tmp_path / "out")
    assert offline_eval_gpu.safe_output(tmp_path / "out", allowed_root=tmp_path) == (tmp_path / "out").resolve()

    # Exact extra_metrics protocol preservation
    from verl.trainer.evaluation.config import DatasetSpec

    datasets = {
        "MATH-500": DatasetSpec("MATH-500", "math", "math.parquet", "math", 2, "math"),
        "GPQA-Diamond": DatasetSpec("GPQA-Diamond", "science", "gpqa.parquet", "gpqa", 2, "science"),
    }
    scored = [
        {"dataset": "MATH-500", "sample_index": 0, "score": 1.0, "canonical_score": 1.0},
        {"dataset": "MATH-500", "sample_index": 1, "score": 0.0, "canonical_score": 0.5},
        {"dataset": "GPQA-Diamond", "sample_index": 0, "score": 1.0, "canonical_score": 1.0},
        {"dataset": "GPQA-Diamond", "sample_index": 1, "score": 0.0, "canonical_score": 0.0},
    ]
    metrics = offline_eval_gpu.extra_metrics(scored, datasets, canonical=True, primary_sample0=("GPQA-Diamond",))
    assert metrics == {
        "canonical/MATH-500/avg_at_n": pytest.approx(0.75),
        "four_domain_primary/GPQA-Diamond/avg_at_1": pytest.approx(1.0),
    }

    # Schema-1 config & workload integrity validation
    from verl.trainer.evaluation.artifacts import file_sha256
    from verl.trainer.evaluation.config import GenerationProtocol
    from verl.trainer.evaluation.standalone import GradingConfig

    model_dir = tmp_path / "toy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    (model_dir / "model.safetensors").write_bytes(b"stub")
    q_file = tmp_path / "questions.json"
    q_file.write_text(json.dumps([{"dataset": "MATH-500", "id": "q0", "prompt_ids": [1, 2]}]))
    cfg_file = tmp_path / "eval_cfg.json"
    cfg_payload = {
        "schema": 1,
        "model": {
            "path": str(model_dir),
            "identity": "sha-model",
            "files": offline_eval_gpu.model_inventory(model_dir),
        },
        "questions": {"path": str(q_file), "sha256": file_sha256(q_file)},
        "datasets": {"MATH-500": asdict(datasets["MATH-500"])},
        "protocols": {"math": GenerationProtocol(max_new_tokens=64, stop_token_ids=(151643,)).metadata()},
        "output": str(tmp_path / "out_eval"),
        "generation": offline_eval_gpu.VARIANTS["bf16_grouped_094_s256"].metadata(),
        "grading": asdict(GradingConfig()),
        "canonical": True,
        "primary_sample0": [],
    }
    cfg_file.write_text(json.dumps(cfg_payload))
    loaded_cfg, loaded_qs, loaded_ds, loaded_protos, loaded_inputs = offline_eval_gpu.workload(cfg_file)
    assert loaded_cfg["schema"] == 1
    assert len(loaded_qs) == 1
    assert loaded_ds["MATH-500"].verifier == "math"
    assert loaded_protos["math"].stop_token_ids == (151643,)
    assert loaded_inputs["model"] == "sha-model"


def test_offline_eval_dry_run_and_all_phase(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIRROROPD_DISABLE_LOCAL_VENV", "1")
    cfg_path = tmp_path / "config.json"
    out_dir = tmp_path / "eval_out"
    plan = offline_eval_gpu.main(
        [
            "--config",
            str(cfg_path),
            "--variant",
            "bf16_grouped_094_s256",
            "--output",
            str(out_dir),
            "--phase",
            "all",
            "--gpus",
            "4,5",
            "--num-shards",
            "2",
            "--dry-run",
        ],
        allowed_output_root=tmp_path,
    )
    assert [p["gpu"] for p in plan["processes"]] == ["4", "5", ""]
    assert "examples.mirroropd.benchmarks.offline_eval_gpu" in plan["processes"][0]["command"]
    assert not out_dir.exists()

    # Run mocked all-phase end-to-end
    config = dict(model=dict(path="unused"), canonical=True, primary_sample0=[])
    monkeypatch.setattr(offline_eval_gpu, "workload", lambda path: (config, [], {}, {}, {}))
    events: list[str] = []

    def fake_shards(args, *unused):
        events.append("merged")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = [dict(dataset="math", source_id="q0", sample_index=i, response_tokens=10) for i in range(2)]
        (out_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (out_dir / "generation-timing.json").write_text(json.dumps({"makespan_seconds": 2, "shards": []}))
        return [dict(index=0, wall_seconds=1), dict(index=1, wall_seconds=2)], 2.0

    def fake_score(command, **kwargs):
        assert events == ["merged"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        (out_dir / "metrics.json").write_text('{"accuracy": 0.5}')
        events.append("scored")

    monkeypatch.setattr(offline_eval_gpu, "run_shards", fake_shards)
    monkeypatch.setattr(offline_eval_gpu.subprocess, "run", fake_score)
    summary = offline_eval_gpu.main(
        [
            "--config",
            str(cfg_path),
            "--variant",
            "bf16_grouped_094_s256",
            "--output",
            str(out_dir),
            "--phase",
            "all",
            "--gpus",
            "4,5",
            "--num-shards",
            "2",
        ],
        allowed_output_root=tmp_path,
    )
    assert events == ["merged", "scored"]
    assert summary["responses"] == summary["unique_slots"] == 2
    assert summary["output_tokens"] == 20
    assert summary["metrics"] == {"accuracy": 0.5}


# ---------------------------------------------------------------------------
# 6. replay_packing, replay_eval_pool, operators_cuda & _cuda Tests
# ---------------------------------------------------------------------------


def test_replay_packing_unit_and_cli(tmp_path: Path) -> None:
    groups = replay_packing.partition([100, 200, 300, 400], ranks=2)
    assert len(groups) == 2 and all(len(g) == 2 for g in groups)
    assert sorted(sum(groups, [])) == [100, 200, 300, 400]

    count, peak = replay_packing.microbatches(groups, cap=600)
    assert count >= 1 and peak <= 600
    with pytest.raises(ValueError, match="candidate cap"):
        replay_packing.microbatches(groups, cap=100)

    # Synthetic rollout directory replay
    run_dir = tmp_path / "run_a"
    raw_dir = run_dir / "rollouts/raw/outer-000001"
    raw_dir.mkdir(parents=True)
    items = [
        {"uid": "u0", "prompt_ids": [1, 2], "response_ids": [3, 4, 5], "finish_reason": "stop"},
        {"uid": "u1", "prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6, 7], "finish_reason": "length"},
    ]
    for item in items:
        payload = {
            **item,
            "submission_outer": 1,
            "min_weight_version": 0,
            "max_weight_version": 0,
            "response_logprobs": [-0.1] * len(item["response_ids"]),
            "response_mask": [1] * len(item["response_ids"]),
        }
        raw = json.dumps(payload).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        (raw_dir / f"{digest}.json.gz").write_bytes(gzip.compress(raw))

    (run_dir / "rollouts/1.jsonl").write_text("\n".join(json.dumps({"uid": f"{it['uid']}_0"}) for it in items) + "\n")
    metrics = {
        "step/outer": 1,
        "step/optimizer": 2,
        "rollout/response_tokens": 7,
        "rollout/response_count": 2,
        "rollout/finish_reason/stop_count": 1,
        "rollout/finish_reason/length_count": 1,
        "perf/load_balance/balanced_min": 5,
        "perf/load_balance/balanced_max": 7,
        "perf/timing/outer_step_seconds": 12.5,
    }
    pool = SimpleNamespace(map=lambda fn, seq, chunksize=1: [fn(x) for x in seq])
    rec = replay_packing.replay(run_dir, metrics, pool, ranks=2, caps=(16,))
    assert rec["outer"] == 1 and rec["tokens"] == 7 and rec["batches_16"] == 1 and rec["peak_tokens_16"] == 7

    # Corrupt digest rejected
    bad_file = raw_dir / "deadbeef.json.gz"
    bad_file.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Corrupt raw record"):
        replay_packing.read_file(bad_file)

    # CLI --help works cleanly
    res = subprocess.run(
        [sys.executable, "-m", "examples.mirroropd.benchmarks.replay_packing", "--help"],
        cwd=paths.REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--output" in res.stdout


def test_replay_eval_pool_end_to_end_and_cli(tmp_path: Path, monkeypatch) -> None:
    from verl.trainer.evaluation.artifacts import identity
    from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
    from verl.trainer.evaluation.jsonl import dump
    from verl.trainer.evaluation.standalone import input_binding, summarize

    questions = [
        {"dataset": "MATH-500", "id": "q0", "prompt_ids": [1, 2, 3]},
        {"dataset": "MATH-500", "id": "q1", "prompt_ids": [4, 5]},
    ]
    datasets = {"MATH-500": DatasetSpec("MATH-500", "math", "math.parquet", "math", 1, "math")}
    protocols = {"math": GenerationProtocol(max_new_tokens=16, stop_token_ids=(151643, 151645))}
    qhash = "qhash-synthetic"
    model_sha = "model-sha-synthetic"
    inputs = {"model": model_sha, "questions": qhash, "canonical": True, "primary_sample0": []}

    source = tmp_path / "source_eval"
    source.mkdir()
    dump(source / "inputs.json", input_binding(inputs, datasets, protocols))

    rows = []
    scores = []
    for q in questions:
        key = (q["dataset"], q["id"], 0)
        row_id = identity([model_sha, key])
        row = {
            "id": row_id,
            "dataset": q["dataset"],
            "source_id": q["id"],
            "sample_index": 0,
            "seed": protocols["math"].sample_seed(*key),
            "protocol_id": protocols["math"].protocol_id,
            "prompt_ids": q["prompt_ids"],
            "response_ids": [10, 11, 151645],
            "response_tokens": 3,
            "response_text": r"\boxed{42}",
            "finish_reason": "stop",
        }
        rows.append(row)
        scores.append(
            {
                "id": row_id,
                "dataset": q["dataset"],
                "source_id": q["id"],
                "sample_index": 0,
                "status": "ok",
                "score": 1.0,
                "canonical_score": 1.0,
                "response_tokens": 3,
                "finish_reason": "stop",
                "parsed": "42",
                "ground_truth": "42",
            }
        )
    (source / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (source / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores) + "\n")
    assert summarize(
        source,
        questions,
        datasets,
        protocols,
        lambda sc, ds: replay_eval_pool._extra_metrics(sc, ds, canonical=True, primary_sample0=[]),
        raw=rows,
    )
    (source / "summary.json").write_text((source / "metrics.json").read_text())

    monkeypatch.setattr(
        replay_eval_pool.evaluation,
        "load_suite_questions",
        lambda suite: (questions, datasets, protocols, qhash),
    )
    out_report = tmp_path / "replay_report.json"
    result = replay_eval_pool.replay(source, out_report, workers=2, suite="math5_n32")
    assert result["rows"] == 2
    assert result["tokens"] == 6
    assert result["response_equality"] is True
    assert result["summary_equality"] is True
    assert json.loads(out_report.read_text())["rows"] == 2

    res = subprocess.run(
        [sys.executable, "-m", "examples.mirroropd.benchmarks.replay_eval_pool", "--help"],
        cwd=paths.REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--suite" in res.stdout


def test_operators_cuda_cli_help_and_cpu_helpers(tmp_path: Path) -> None:
    for sub_args in (
        ["--help"],
        ["robust-prox", "--help"],
        ["vllm-aligned", "--help"],
        ["prefix-budget", "--help"],
    ):
        res = subprocess.run(
            [sys.executable, "-m", "examples.mirroropd.benchmarks.operators_cuda", *sub_args],
            cwd=paths.REPO_ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            text=True,
            capture_output=True,
            check=True,
        )
        assert "usage:" in res.stdout.lower()

    parser = operators_cuda.build_parser()
    ns_rprox = parser.parse_args(["robust-prox", "--tokens", "512"])
    assert ns_rprox.subcommand == "robust-prox" and ns_rprox.tokens == 512 and ns_rprox.vocab == 151936

    ns_aligned = parser.parse_args(["vllm-aligned", "--lengths", "1024", "512"])
    assert ns_aligned.subcommand == "vllm-aligned" and ns_aligned.lengths == [1024, 512]

    ns_prefix = parser.parse_args(["prefix-budget", "--output", str(tmp_path / "pb.json"), "--rows", "64"])
    assert ns_prefix.subcommand == "prefix-budget" and ns_prefix.rows == 64

    # CPU numerical sanity on prefix_budget_reference
    p = torch.randn(4, 16)
    q = p.clone()
    actions = torch.arange(4)
    ref = operators_cuda.prefix_budget_reference(p, q, actions)
    assert ref.shape == (4, 8)
    assert torch.isfinite(ref).all()
    # Identical p == q => col 6 ((p - q) * u).sum == 0
    assert torch.allclose(ref[:, 6], torch.zeros(4, dtype=torch.float64), atol=1e-12)

    # _cuda argument validation
    with pytest.raises(ValueError, match="warmup"):
        _cuda.sync_time_ms(lambda: None, warmup=-1)
    with pytest.raises(ValueError, match="repeats"):
        _cuda.benchmark_cuda_fn(lambda: None, repeats=0)
