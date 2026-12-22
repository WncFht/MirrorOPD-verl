# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared test factories for CPU unit tests under tests/examples/.

Heavy ML imports (torch, transformers, tokenizers, verl) are kept lazy inside
helper bodies so pure-stdlib tests can import this module without paying
startup overhead or touching CUDA.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

# ---------------------------------------------------------------------------
# Mock FSDP2 / DTensor helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MockShard:
    dim: int


@dataclass(frozen=True)
class MockReplicate:
    pass


class MockDTensor:
    """Minimal duck-typed DTensor stub matching torch.distributed._tensor.DTensor."""

    def __init__(self, local_tensor: Any, full_shape: tuple[int, ...], placement: object) -> None:
        import torch

        self._local_tensor = local_tensor
        self.shape = torch.Size(full_shape)
        self.placements = (placement,)

    def to_local(self) -> Any:
        return self._local_tensor


# ---------------------------------------------------------------------------
# Tiny Qwen3 model, FP64 RMSNorm, and direction helpers
# ---------------------------------------------------------------------------


def fp64_rmsnorm_forward(self: Any, hidden_states: Any) -> Any:
    """Keep HF Qwen3RMSNorm in true FP64 instead of downcasting to FP32 during FD checks."""
    import torch

    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


def patch_fp64_rmsnorm(model: Any) -> None:
    """Patch all Qwen3RMSNorm submodules in ``model`` to execute strictly in FP64."""
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3RMSNorm":
            mod.forward = MethodType(fp64_rmsnorm_forward, mod)


def tiny_qwen3_config(
    *,
    vocab_size: int = 64,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int | None = None,
    tie_word_embeddings: bool = True,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
    attention_bias: bool = False,
    attention_dropout: float = 0.0,
    max_position_embeddings: int = 128,
    **extra: Any,
) -> Any:
    from transformers import Qwen3Config

    resolved_head_dim = hidden_size // num_attention_heads if head_dim is None else head_dim
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=resolved_head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        attention_bias=attention_bias,
        attention_dropout=attention_dropout,
        tie_word_embeddings=tie_word_embeddings,
        max_position_embeddings=max_position_embeddings,
        **extra,
    )


def make_tiny_qwen3(
    *,
    seed: int = 7,
    tie: bool = True,
    dtype: Any = None,
    **cfg_kwargs: Any,
) -> Any:
    import torch
    from transformers import Qwen3ForCausalLM

    resolved_dtype = torch.float64 if dtype is None else dtype
    torch.manual_seed(seed)
    cfg = tiny_qwen3_config(tie_word_embeddings=tie, **cfg_kwargs)
    model = Qwen3ForCausalLM(cfg).to(dtype=resolved_dtype)
    if resolved_dtype == torch.float64:
        patch_fp64_rmsnorm(model)
    model.eval()
    return model


def save_tiny_qwen3_hf(
    dst: Path,
    *,
    seed: int = 7,
    tie_word_embeddings: bool = True,
    dtype: Any = None,
    weight_scale: float | None = None,
    write_tokenizer_config: bool = False,
    patch_fp32_config_json: bool = False,
    **cfg_kwargs: Any,
) -> Any:
    """Create and save a tiny Qwen3 HF directory; returns the saved ``Qwen3ForCausalLM``."""
    import torch
    from transformers import Qwen3ForCausalLM

    dst.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = tiny_qwen3_config(tie_word_embeddings=tie_word_embeddings, **cfg_kwargs)
    model = Qwen3ForCausalLM(cfg)
    if dtype is not None:
        model = model.to(dtype=dtype)
    if weight_scale is not None:
        with torch.no_grad():
            for param in model.parameters():
                param.mul_(weight_scale)
    model.eval()
    model.save_pretrained(dst, safe_serialization=True)
    if patch_fp32_config_json:
        cfg_path = dst / "config.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["rope_theta"] = cfg_kwargs.get("rope_theta", 10000.0)
        cfg_data["dtype"] = "float32"
        cfg_data["torch_dtype"] = "float32"
        cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
    if write_tokenizer_config:
        (dst / "tokenizer_config.json").write_text(
            json.dumps({"model_max_length": 1024, "eos_token": "<eos>", "seed": seed}) + "\n",
            encoding="utf-8",
        )
    return model


def make_unit_dirs(
    model: Any,
    k: int,
    *,
    seed: int = 101,
    dtype: Any = None,
) -> dict[str, dict[str, Any]]:
    import torch

    resolved_dtype = torch.float64 if dtype is None else dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, dict[str, Any]] = {}
    for idx in range(k):
        raw = {n: torch.randn(p.shape, generator=gen, dtype=resolved_dtype) for n, p in model.named_parameters()}
        nrm = math.sqrt(sum(float((v * v).sum().item()) for v in raw.values()))
        out[f"d{idx}"] = {n: v / nrm for n, v in raw.items()}
    return out


def clone_params(model: Any) -> dict[str, Any]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def set_params(model: Any, state: dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))


# ---------------------------------------------------------------------------
# Launcher, checkpoint, HF directory, and formal Hydra config factories
# ---------------------------------------------------------------------------


def make_hf_dir(
    root: Path,
    *,
    model_type: str = "qwen3",
    architectures: list[str] | None = None,
    weights: bytes = b"hf-weights",
    with_tokenizer_config: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"model_type": model_type}
    if architectures is not None:
        cfg["architectures"] = architectures
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if with_tokenizer_config:
        (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(weights)
    return root


def make_tiny_real_hf_dir(root: Path, *, weights: bytes, hidden_size: int = 16) -> Path:
    """Create a tiny real HF config + fast tokenizer + weights dir loadable on CPU."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config

    root.mkdir(parents=True, exist_ok=True)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        architectures=["Qwen2ForCausalLM"],
    )
    cfg.save_pretrained(root)
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, "solve": 4, "x": 5, "1": 6, "2": 7}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    tok.save_pretrained(root)
    (root / "model.safetensors").write_bytes(weights)
    return root


def make_full_ckpt(
    root: Path,
    *,
    global_step: int = 5,
    update: int = 80,
    world_size: int = 2,
    with_reuse: bool = True,
    with_critic: bool = False,
) -> Path:
    roles = ("actor", "critic") if with_critic else ("actor",)
    for role in roles:
        role_dir = root / role
        role_dir.mkdir(parents=True, exist_ok=True)
        for rank in range(world_size):
            for kind in ("model", "optim", "extra_state"):
                (role_dir / f"{kind}_world_size_{world_size}_rank_{rank}.pt").write_bytes(
                    f"{role}-{kind}-{rank}".encode()
                )
    (root / "data.pt").write_bytes(b"dataloader-state")
    (root / "trainer_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "global_step": global_step,
                "actor_optimizer_step_attempts": update,
                "actor_optimizer_step": update,
            }
        ),
        encoding="utf-8",
    )
    if with_reuse:
        from verl.trainer.ppo.v1.reuse import ReuseController, ReuseOptions

        (root / "reuse_control.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "budget": {"total": update, "eval_every": 16, "save_every": 16},
                    "completed": update,
                    "controller": ReuseController(8, ReuseOptions(mode="fixed")).state_dict(),
                }
            ),
            encoding="utf-8",
        )
    return root


def make_model_only_ckpt(
    root: Path,
    *,
    update: int = 32,
    world_size: int = 2,
    global_step: int | None = None,
) -> Path:
    actor = root / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    for rank in range(world_size):
        (actor / f"model_world_size_{world_size}_rank_{rank}.pt").write_bytes(f"weights-{rank}".encode())
    payload: dict[str, object] = {"kind": "model_only", "applied_update": update}
    if global_step is not None:
        payload["global_step"] = global_step
    (root / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


@contextmanager
def readonly_model_dir(root: Path) -> Iterator[Path]:
    """Mark ``root`` and all files inside it read-only (0o555/0o444), restoring write bits on exit."""
    files = [p for p in root.rglob("*") if p.is_file()]
    dirs = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    try:
        for f in files:
            os.chmod(f, 0o444)
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            os.chmod(d, 0o555)
        yield root
    finally:
        for d in sorted(dirs, key=lambda p: len(p.parts)):
            if d.exists():
                os.chmod(d, 0o755)
        for f in files:
            if f.exists():
                os.chmod(f, 0o644)


def formal_cfg(
    root: Path,
    *,
    target: str | None = None,
    save_freq: int | None = None,
    update_budget: dict[str, Any] | None = None,
    extra_eval: dict[str, Any] | None = None,
    exp_subdir: bool = False,
) -> dict[str, Any]:
    """Build a valid formal training configuration dictionary rooted at ``root``."""
    from examples.mirroropd.launchers import policy

    base = root / "models" / "exp" if exp_subdir else root
    evaluation: dict[str, Any] = {
        "_target_": target or policy.COORDINATOR_TARGET,
        "output": str(base / "evaluation"),
        "bootstrap": str(base / "bootstrap"),
        "datasets": [
            {
                "name": "MATH-500",
                "domain": "math",
                "path": str(base / "questions.parquet"),
                "verifier": "math",
                "n": 1,
                "protocol": "public",
                "panel_ids": ["q0"],
            }
        ],
        "protocols": {"public": {"temperature": 1.0, "prompt_limit": 2048, "max_new_tokens": 4096}},
        "accuracy_enabled": False,
        "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
    }
    if extra_eval:
        evaluation.update(extra_eval)
    trainer_cfg: dict[str, Any] = {
        "logger": ["console", "swanlab"],
        "use_v1": True,
        "val_before_train": True,
        "resume_mode": "disable",
        "test_freq": -1,
        "v1": {"trainer_mode": "sync"},
        "default_local_dir": str(base / "ckpts"),
        "rollout_data_dir": str(base / "rollouts"),
        "evaluation": evaluation,
    }
    if save_freq is not None:
        trainer_cfg["save_freq"] = save_freq
    if update_budget is not None:
        trainer_cfg["update_budget"] = update_budget
    return {
        "trainer": trainer_cfg,
        "distillation": {"execution_mode": "shared_sync"},
        "actor_rollout_ref": {"model": {"path": "student"}, "rollout": {"n": 1}},
    }
