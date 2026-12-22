# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified HuggingFace FP32/BF16 model loader and three-path hidden-state extraction.

Explicitly separates three audited attention/forward paths:
1. ``hidden_singleton`` (and ``load(..., dtype="fp32")`` with ``mirror_efficient_fp32``):
   strictly causal unpadded ``[1, S]`` (or equal-length unmasked ``[B, S]`` with
   ``attention_mask=None``); dual-registered on ``AttentionInterface`` and
   ``AttentionMaskInterface`` so 2D/packed masks raise ``ValueError`` instead of
   being silently dropped by Transformers 5.x.
2. ``hidden_batched``: right-padded FP32/BF16 batches with validated ``pad_id`` and
   explicit 4D additive causal+padding mask (or ``B=1`` singleton path when
   ``exact_singleton=True`` or ``len(rows) == 1``). Never left-pads.
3. ``hidden_packed``: 1D varlen packed forward with reset ``position_ids`` and
   ``cu_seqlens`` (FA2 on CUDA, explicit 4D block-diagonal causal mask on CPU/SDPA),
   passing oversized sequences (``S > pack_cap``) through as complete singletons
   without truncation or splitting.

Zero third-party imports or CUDA initialization occur at module import time.
"""

from __future__ import annotations

import contextvars
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd.research.backends.params import assert_tied_head_consistent

if TYPE_CHECKING:
    import numpy as np
    import torch

EFFICIENT_FP32_ATTN_NAME = "mirror_efficient_fp32"
PACKED_FP32_ATTN_NAME = "mirror_packed_fp32"
_PACKED_FP32_SEQLENS: contextvars.ContextVar[tuple[int, ...] | None] = contextvars.ContextVar(
    "_mirror_packed_fp32_seqlens",
    default=None,
)

__all__ = [
    "EFFICIENT_FP32_ATTN_NAME",
    "PACKED_FP32_ATTN_NAME",
    "efficient_fp32_attention",
    "efficient_fp32_attention_mask",
    "hidden_batched",
    "hidden_packed",
    "hidden_singleton",
    "load",
    "load_frozen_teacher_head",
    "packed_fp32_attention",
    "packed_fp32_attention_mask",
    "plan_packed_chunks",
    "register_efficient_fp32_attention",
    "register_packed_fp32_attention",
    "rotary_base",
    "training_mode",
]


def _resolve_dtype(dtype: str | Any) -> Any:
    import torch

    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.float32, torch.bfloat16, torch.float64):
            raise ValueError(f"Unsupported dtype: {dtype!r}")
        return dtype
    if dtype == "fp32":
        return torch.float32
    if dtype == "bf16":
        return torch.bfloat16
    if dtype == "fp64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {dtype!r}; expected 'fp32' or 'bf16'")


def _decoder_module(model: Any) -> Any:
    if hasattr(model, "get_decoder"):
        decoder = model.get_decoder()
        if decoder is not None:
            return decoder
    if hasattr(model, "model"):
        return model.model
    raise ValueError(f"Model {type(model).__name__} exposes neither get_decoder() nor .model")


def _model_device_and_dtype(model: Any) -> tuple[Any, Any]:
    in_emb = model.get_input_embeddings()
    if in_emb is not None and hasattr(in_emb, "weight"):
        return in_emb.weight.device, in_emb.weight.dtype
    param = next(model.parameters())
    return param.device, param.dtype


def _model_vocab_size(model: Any) -> int:
    in_emb = model.get_input_embeddings()
    if in_emb is not None and hasattr(in_emb, "weight"):
        return int(in_emb.weight.shape[0])
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    if vocab_size is None:
        raise ValueError("Cannot infer vocab_size from model")
    return int(vocab_size)


def _validate_token_ids(tokens: Any, vocab_size: int, *, label: str) -> np.ndarray:
    import numpy as np
    import torch

    if isinstance(tokens, torch.Tensor):
        if tokens.ndim != 1 or tokens.numel() == 0:
            raise ValueError(f"{label} must be a non-empty 1D integer tensor")
        if tokens.dtype == torch.bool or tokens.is_floating_point() or tokens.is_complex():
            raise ValueError(f"{label} contains non-integer token dtype: {tokens.dtype}")
        arr = tokens.detach().cpu().to(dtype=torch.int64).numpy()
    elif isinstance(tokens, np.ndarray):
        if tokens.ndim != 1 or tokens.size == 0:
            raise ValueError(f"{label} must be a non-empty 1D integer array")
        if tokens.dtype == np.bool_ or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError(f"{label} contains non-integer token dtype: {tokens.dtype}")
        arr = np.ascontiguousarray(tokens, dtype=np.int64)
    else:
        if not tokens:
            raise ValueError(f"{label} must be non-empty")
        elem_types = set(map(type, tokens))
        if bool in elem_types or any(
            not issubclass(t, int | np.integer) or issubclass(t, bool | np.bool_) for t in elem_types
        ):
            raise ValueError(f"{label} contains non-integer token ID")
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"{label} must be 1D, got shape {arr.shape}")

    min_tok = int(arr.min())
    max_tok = int(arr.max())
    if min_tok < 0 or max_tok >= vocab_size:
        bad = min_tok if min_tok < 0 else max_tok
        raise ValueError(f"{label} token ID {bad} out of range [0, {vocab_size})")
    return arr


def _extract_prompt_response(row: Mapping[str, Any], vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    if "prompt_ids" in row and "response_ids" in row:
        raw_prompt, raw_resp = row["prompt_ids"], row["response_ids"]
    elif "prompt" in row and "response" in row:
        raw_prompt, raw_resp = row["prompt"], row["response"]
    else:
        raise KeyError("Row must contain ('prompt_ids', 'response_ids') or ('prompt', 'response')")
    prompt_ids = _validate_token_ids(raw_prompt, vocab_size, label="prompt_ids")
    response_ids = _validate_token_ids(raw_resp, vocab_size, label="response_ids")
    return prompt_ids, response_ids


def _validate_pad_id(pad_id: int, vocab_size: int) -> int:
    if isinstance(pad_id, bool) or not isinstance(pad_id, int):
        raise ValueError(f"pad_id must be an integer, got {pad_id!r}")
    if pad_id < 0 or pad_id >= vocab_size:
        raise ValueError(f"pad_id={pad_id} out of valid vocabulary range [0, {vocab_size})")
    return pad_id


def rotary_base(config: Any) -> float:
    """Resolve unscaled default rotary base across Transformers 4.51 and 5.x configs."""
    get = config.get if isinstance(config, Mapping) else lambda key, default=None: getattr(config, key, default)
    rope_params = get("rope_parameters")
    rope_scaling = get("rope_scaling")
    raw_theta = get("rope_theta")

    for block_name, block in (("rope_parameters", rope_params), ("rope_scaling", rope_scaling)):
        if block is None:
            continue
        if not isinstance(block, Mapping):
            raise ValueError(f"Unsupported {block_name} type: {type(block).__name__}")
        rope_type = block.get("rope_type", block.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"Unscaled default rotary embeddings required; got {block_name}.rope_type={rope_type!r}")
        if block.get("factor") not in (None, 1, 1.0):
            raise ValueError(f"Scaled rotary embeddings are not supported: {block_name}={dict(block)!r}")

    bases: set[float] = set()
    for candidate in (
        raw_theta,
        rope_params.get("rope_theta") if isinstance(rope_params, Mapping) else None,
        rope_scaling.get("rope_theta") if isinstance(rope_scaling, Mapping) else None,
    ):
        if candidate is not None:
            if isinstance(candidate, bool):
                raise ValueError(f"Rotary base must be numeric, got {candidate!r}")
            val = float(candidate)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Rotary base must be finite and positive, got {candidate!r}")
            bases.add(val)

    if len(bases) != 1:
        raise ValueError(f"Expected a single explicit rotary base, got {sorted(bases)}")
    return bases.pop()


def efficient_fp32_attention(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Memory-efficient strictly causal unpadded FP32 attention with explicit GQA expansion."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if attention_mask is not None:
        raise ValueError(
            f"{EFFICIENT_FP32_ATTN_NAME} rejects non-None attention_mask; "
            "use hidden_batched() for right-padded batches or hidden_packed() for packed sequences"
        )
    if dropout:
        raise ValueError(f"{EFFICIENT_FP32_ATTN_NAME} requires dropout == 0.0, got {dropout}")
    if kwargs.get("sliding_window") is not None:
        raise ValueError(f"{EFFICIENT_FP32_ATTN_NAME} does not support sliding_window")
    if query.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{EFFICIENT_FP32_ATTN_NAME} requires FP32/FP64 queries, got {query.dtype}")
    if query.shape[-2] != key.shape[-2]:
        raise ValueError(
            f"{EFFICIENT_FP32_ATTN_NAME} requires full uncached causal sequences "
            f"(q_len={query.shape[-2]} != kv_len={key.shape[-2]})"
        )

    groups = int(getattr(module, "num_key_value_groups", 1))
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)

    backend = SDPBackend.EFFICIENT_ATTENTION if (query.is_cuda and query.dtype == torch.float32) else SDPBackend.MATH
    with sdpa_kernel(backend):
        out = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            dropout_p=0.0,
            scale=scaling,
        )
    return out.transpose(1, 2).contiguous(), None


def efficient_fp32_attention_mask(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function: Any = None,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    **kwargs: Any,
) -> None:
    """Fail-closed Transformers 5.x AttentionMaskInterface validator for ``mirror_efficient_fp32``.

    Explicitly rejects 2D masks, packed ``position_ids`` resets, KV-cache offsets,
    and sliding/custom mask functions rather than letting Transformers silently drop them.
    """
    from transformers.masking_utils import causal_mask_function

    if attention_mask is not None:
        raise ValueError(
            f"{EFFICIENT_FP32_ATTN_NAME} rejects 2D/explicit attention_mask "
            "(use hidden_batched() for right-padded batches or pass attention_mask=None for unpadded causal inputs)"
        )
    if q_length != kv_length or q_offset != 0 or kv_offset != 0:
        raise ValueError(
            f"{EFFICIENT_FP32_ATTN_NAME} requires uncached full causal sequences "
            f"(q_length={q_length}, kv_length={kv_length}, q_offset={q_offset}, kv_offset={kv_offset})"
        )
    if local_size is not None:
        raise ValueError(f"{EFFICIENT_FP32_ATTN_NAME} does not support sliding/local attention masks")
    if mask_function is not None and mask_function is not causal_mask_function:
        raise ValueError(
            f"{EFFICIENT_FP32_ATTN_NAME} rejects packed sequences and custom mask overlays "
            "(use hidden_packed() for packed sequences)"
        )
    return None


def register_efficient_fp32_attention() -> str:
    """Dual-register ``mirror_efficient_fp32`` on both AttentionInterface and AttentionMaskInterface."""
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(EFFICIENT_FP32_ATTN_NAME, efficient_fp32_attention)
    AttentionMaskInterface.register(EFFICIENT_FP32_ATTN_NAME, efficient_fp32_attention_mask)
    return EFFICIENT_FP32_ATTN_NAME


def packed_fp32_attention(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Zero-padding 1D packed FP32 attention running per-subsequence ``is_causal=True`` EFFICIENT SDPA."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if attention_mask is not None:
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} requires attention_mask=None")
    if dropout:
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} requires dropout == 0.0, got {dropout}")
    if kwargs.get("sliding_window") is not None:
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} does not support sliding_window")
    if query.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} requires FP32/FP64 queries, got {query.dtype}")
    if query.shape[0] != 1 or query.shape[-2] != key.shape[-2]:
        raise ValueError(
            f"{PACKED_FP32_ATTN_NAME} requires packed [1, H, sum(L), D] uncached inputs, got {tuple(query.shape)}"
        )

    seqlens = _PACKED_FP32_SEQLENS.get()
    if not seqlens or sum(seqlens) != int(query.shape[-2]):
        raise ValueError(
            f"{PACKED_FP32_ATTN_NAME} invoked without matching active packed sequence lengths "
            f"(seqlens={seqlens!r}, total_len={int(query.shape[-2])})"
        )

    groups = int(getattr(module, "num_key_value_groups", 1))
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)

    spans: list[tuple[int, int]] = []
    offset = 0
    for length in seqlens:
        spans.append((offset, offset + length))
        offset += length

    backend = SDPBackend.EFFICIENT_ATTENTION if (query.is_cuda and query.dtype == torch.float32) else SDPBackend.MATH
    with sdpa_kernel(backend):
        if torch.is_grad_enabled():
            chunks = [
                torch.nn.functional.scaled_dot_product_attention(
                    query[:, :, start:end, :],
                    key[:, :, start:end, :],
                    value[:, :, start:end, :],
                    is_causal=True,
                    dropout_p=0.0,
                    scale=scaling,
                )
                for start, end in spans
            ]
            out = torch.cat(chunks, dim=2)
        else:
            out = torch.empty_like(query)
            for start, end in spans:
                out[:, :, start:end, :] = torch.nn.functional.scaled_dot_product_attention(
                    query[:, :, start:end, :],
                    key[:, :, start:end, :],
                    value[:, :, start:end, :],
                    is_causal=True,
                    dropout_p=0.0,
                    scale=scaling,
                )
    return out.transpose(1, 2).contiguous(), None


def packed_fp32_attention_mask(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function: Any = None,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    **kwargs: Any,
) -> None:
    """AttentionMaskInterface validator for ``mirror_packed_fp32`` (zero 4D mask materialization)."""
    if attention_mask is not None:
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} requires attention_mask=None")
    if batch_size != 1 or q_length != kv_length or q_offset != 0 or kv_offset != 0 or local_size is not None:
        raise ValueError(
            f"{PACKED_FP32_ATTN_NAME} requires uncached packed batch_size=1 inputs "
            f"(B={batch_size}, q={q_length}, kv={kv_length})"
        )
    seqlens = _PACKED_FP32_SEQLENS.get()
    if not seqlens or sum(seqlens) != q_length:
        raise ValueError(f"{PACKED_FP32_ATTN_NAME} requires active packed seqlens summing to {q_length}")
    return None


def register_packed_fp32_attention() -> str:
    """Dual-register ``mirror_packed_fp32`` on both AttentionInterface and AttentionMaskInterface."""
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(PACKED_FP32_ATTN_NAME, packed_fp32_attention)
    AttentionMaskInterface.register(PACKED_FP32_ATTN_NAME, packed_fp32_attention_mask)
    return PACKED_FP32_ATTN_NAME


def _validate_model_invariants(model: Any, *, target_dtype: Any, expected_theta: float | None) -> None:
    import torch

    from verl.models.transformers.full_vocab import linear_head_layout

    cfg = model.config
    linear_head_layout(cfg)

    if getattr(cfg, "sliding_window", None) is not None:
        raise ValueError(f"Sliding window attention is not supported: sliding_window={cfg.sliding_window!r}")
    layer_types = getattr(cfg, "layer_types", None) or ()
    if any(lt == "sliding_attention" for lt in layer_types):
        raise ValueError("Sliding attention layers are not supported")

    for attr in ("attention_dropout", "hidden_dropout", "resid_pdrop", "embd_pdrop", "attn_pdrop"):
        val = getattr(cfg, attr, None)
        if val is not None and float(val) != 0.0:
            raise ValueError(f"Non-zero dropout is forbidden: {attr}={val!r}")

    out_emb = model.get_output_embeddings()
    if not isinstance(out_emb, torch.nn.Linear) or out_emb.bias is not None:
        raise ValueError("Model requires an audited bias-free linear LM head")

    bad_dtypes = [
        (name, str(param.dtype))
        for name, param in model.named_parameters(remove_duplicate=False)
        if param.is_floating_point() and param.dtype != target_dtype
    ]
    if bad_dtypes:
        raise RuntimeError(f"Model parameter dtype mismatch (expected {target_dtype}): {bad_dtypes[:5]}")

    assert_tied_head_consistent(model)

    for name, buf in model.named_buffers():
        if "inv_freq" in name and buf.dtype != torch.float32:
            raise RuntimeError(f"Rotary buffer {name!r} must remain float32, got {buf.dtype}")

    if expected_theta is not None:
        decoder = _decoder_module(model)
        rotary_emb = getattr(decoder, "rotary_emb", None)
        inv_freq = getattr(rotary_emb, "inv_freq", None)
        if isinstance(inv_freq, torch.Tensor):
            head_dim = getattr(cfg, "head_dim", None)
            if head_dim is None:
                head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
            partial = float(getattr(cfg, "partial_rotary_factor", 1.0))
            rot_dim = int(int(head_dim) * partial)
            expected = expected_theta ** (-torch.arange(0, rot_dim, 2, dtype=torch.float32) / float(rot_dim))
            if tuple(inv_freq.shape) != tuple(expected.shape) or not torch.allclose(
                inv_freq.detach().cpu().float(), expected, rtol=1e-5, atol=1e-10
            ):
                raise RuntimeError("Loaded rotary inv_freq does not match configured rotary_base")


def load(
    model_path: str | Path,
    *,
    dtype: str | Any = "fp32",
    device: str | Any = "cpu",
    attn_implementation: str | None = None,
    trainable: bool = False,
    local_files_only: bool = True,
    trust_remote_code: bool = False,
    allow_tf32: bool = False,
) -> Any:
    """Load an audited HF causal LM in FP32 or BF16 with strict head, RoPE, and mask invariants."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from verl.models.transformers.full_vocab import linear_head_layout

    target_dtype = _resolve_dtype(dtype)
    if target_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"load() supports 'fp32' or 'bf16', got {dtype!r}")
    dev = torch.device(device)

    if target_dtype == torch.float32:
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)

    if attn_implementation is None:
        if target_dtype == torch.float32:
            resolved_attn = register_efficient_fp32_attention()
        else:
            resolved_attn = "flash_attention_2" if dev.type == "cuda" else "sdpa"
    else:
        resolved_attn = str(attn_implementation)
        if resolved_attn == EFFICIENT_FP32_ATTN_NAME:
            register_efficient_fp32_attention()
        elif resolved_attn == PACKED_FP32_ATTN_NAME:
            register_packed_fp32_attention()

    path_obj = Path(model_path)
    config_file = path_obj / "config.json"
    stored_cfg = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else None
    stored_theta: float | None = None
    if stored_cfg is not None:
        linear_head_layout(stored_cfg)
        if (
            stored_cfg.get("rope_theta") is not None
            or isinstance(stored_cfg.get("rope_parameters"), Mapping)
            or isinstance(stored_cfg.get("rope_scaling"), Mapping)
        ):
            stored_theta = rotary_base(stored_cfg)

    cfg = AutoConfig.from_pretrained(
        str(model_path),
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    if stored_theta is not None:
        if hasattr(cfg, "rope_theta"):
            cfg.rope_theta = stored_theta
        rope_params = getattr(cfg, "rope_parameters", None)
        if isinstance(rope_params, dict):
            rope_params["rope_theta"] = stored_theta
    else:
        has_rope = (
            getattr(cfg, "rope_theta", None) is not None
            or isinstance(getattr(cfg, "rope_parameters", None), Mapping)
            or isinstance(getattr(cfg, "rope_scaling", None), Mapping)
        )
        if has_rope:
            stored_theta = rotary_base(cfg)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        config=cfg,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        dtype=target_dtype,
        attn_implementation=resolved_attn,
    )
    model = model.to(dev)
    _validate_model_invariants(model, target_dtype=target_dtype, expected_theta=stored_theta)
    model.eval()
    model.requires_grad_(bool(trainable))
    return model


@contextmanager
def training_mode(model: Any, *, activation_checkpointing: bool = False) -> Iterator[Any]:
    """Context manager placing the decoder in train mode while keeping all Dropout modules in eval mode."""
    import torch

    prev_training = {mod: mod.training for mod in model.modules()}
    prev_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))
    try:
        if activation_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        _decoder_module(model).train()
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.eval()
        yield model
    finally:
        if prev_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        for mod, was_training in prev_training.items():
            mod.train(was_training)


@contextmanager
def _temporary_attn_implementation(model: Any, attn_implementation: str) -> Iterator[None]:
    prev = getattr(model.config, "_attn_implementation", None)
    if prev == attn_implementation:
        yield
        return
    model.set_attn_implementation(attn_implementation)
    try:
        yield
    finally:
        if prev is not None:
            model.set_attn_implementation(prev)


def hidden_singleton(
    model: Any,
    row_or_ids: Mapping[str, Any] | Sequence[int],
    *,
    response_only: bool = True,
) -> torch.Tensor:
    """Path 1: Strictly causal unpadded ``[1, S]`` forward (compatible with ``mirror_efficient_fp32``)."""
    import numpy as np
    import torch

    device, _ = _model_device_and_dtype(model)
    vocab_size = _model_vocab_size(model)
    if isinstance(row_or_ids, Mapping):
        prompt_ids, response_ids = _extract_prompt_response(row_or_ids, vocab_size)
        seq = np.concatenate((prompt_ids, response_ids[:-1])) if len(response_ids) > 1 else prompt_ids
        start_idx = len(prompt_ids) - 1 if response_only else 0
    else:
        seq = _validate_token_ids(row_or_ids, vocab_size, label="input_ids")
        start_idx = 0

    input_ids = torch.from_numpy(np.ascontiguousarray(seq, dtype=np.int64)).unsqueeze(0).to(device=device)
    out = _decoder_module(model)(input_ids=input_ids, attention_mask=None, use_cache=False).last_hidden_state
    return out[0, start_idx:].contiguous()


def _build_right_padded_causal_mask(
    lengths: Sequence[int],
    max_len: int,
    *,
    dtype: Any,
    device: Any,
) -> torch.Tensor:
    """Build explicit 4D additive causal+right-padding mask ``[B, 1, S, S]``.

    For each row ``i`` of length ``L_i >= 1``:
      ``allowed[i, 0, q, k] = (k <= q) & (k < L_i)``.
    Real queries ``q < L_i`` attend strictly causally to real tokens only (never pad tokens).
    Padded queries ``q >= L_i`` attend to real tokens ``0 .. L_i - 1`` (non-empty), avoiding
    all-``-inf`` softmax rows and preventing NaNs during forward or backward passes.
    """
    import torch

    idx = torch.arange(max_len, device=device)
    causal = idx[None, :] <= idx[:, None]  # [S, S]
    lens_t = torch.tensor(list(lengths), dtype=torch.long, device=device)  # [B]
    valid_key = idx[None, :] < lens_t[:, None]  # [B, S]
    allowed = causal[None, :, :] & valid_key[:, None, :]  # [B, S, S]
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.tensor(float("-inf"), dtype=dtype, device=device)
    return torch.where(allowed, zero, neg_inf).unsqueeze(1)


def hidden_batched(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    exact_singleton: bool = False,
    concat: bool = False,
) -> list[torch.Tensor] | torch.Tensor:
    """Path 2: Multi-sequence hidden extraction (zero-pad packed FP32 or right-padded SDPA).

    Validates ``0 <= pad_id < vocab_size``. Uses the exact ``B=1`` singleton path when
    ``exact_singleton=True`` or ``len(rows) == 1``. For ``B > 1`` under
    ``mirror_efficient_fp32``, packs all sequences into 1D ``[1, sum(L)]`` with zero
    padding and runs per-subsequence ``is_causal=True`` ``EFFICIENT_ATTENTION`` via
    ``mirror_packed_fp32`` (zero 4D mask, exact causal parity with ``B=1``). Other
    attention backends use a single-copy right-padded batch with an explicit 4D mask.
    """
    import numpy as np
    import torch

    if not rows:
        raise ValueError("rows must be non-empty")
    device, param_dtype = _model_device_and_dtype(model)
    vocab_size = _model_vocab_size(model)
    validated_pad_id = _validate_pad_id(pad_id, vocab_size)

    parsed = [_extract_prompt_response(row, vocab_size) for row in rows]
    attn_impl = getattr(model.config, "_attn_implementation", None)
    # Activation checkpointing recomputes attention during backward after _temporary_attn_implementation
    # and _PACKED_FP32_SEQLENS have exited; use exact singletons so recomputation never hits CheckpointError.
    if (
        torch.is_grad_enabled()
        and bool(getattr(model, "is_gradient_checkpointing", False))
        and attn_impl in (EFFICIENT_FP32_ATTN_NAME, "flash_attention_2")
    ):
        exact_singleton = True

    if exact_singleton or len(parsed) == 1:
        results = [hidden_singleton(model, {"prompt_ids": p, "response_ids": r}, response_only=True) for p, r in parsed]
        return torch.cat(results, dim=0) if concat else results

    seqs = [np.concatenate((p, r[:-1])) if len(r) > 1 else p for p, r in parsed]
    lengths = tuple(int(len(s)) for s in seqs)

    if attn_impl == EFFICIENT_FP32_ATTN_NAME:
        register_packed_fp32_attention()
        flat_ids = np.concatenate(seqs)
        flat_pos = np.concatenate([np.arange(seq_len, dtype=np.int64) for seq_len in lengths])
        input_ids = torch.from_numpy(np.ascontiguousarray(flat_ids, dtype=np.int64)).unsqueeze(0).to(device=device)
        position_ids = torch.from_numpy(np.ascontiguousarray(flat_pos, dtype=np.int64)).unsqueeze(0).to(device=device)

        token = _PACKED_FP32_SEQLENS.set(lengths)
        try:
            with _temporary_attn_implementation(model, PACKED_FP32_ATTN_NAME):
                hidden_out = _decoder_module(model)(
                    input_ids=input_ids,
                    attention_mask=None,
                    position_ids=position_ids,
                    use_cache=False,
                ).last_hidden_state
        finally:
            _PACKED_FP32_SEQLENS.reset(token)

        results = []
        offset = 0
        for (p, r), seq_len in zip(parsed, lengths, strict=True):
            start = offset + len(p) - 1
            results.append(hidden_out[0, start : start + len(r)].contiguous())
            offset += seq_len
        return torch.cat(results, dim=0) if concat else results

    max_len = max(lengths)
    bsz = len(seqs)
    ids_np = np.full((bsz, max_len), validated_pad_id, dtype=np.int64)
    for row_idx, seq in enumerate(seqs):
        ids_np[row_idx, : len(seq)] = seq
    input_ids = torch.from_numpy(ids_np).to(device=device)
    position_ids = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, max_len)
    mask_4d = _build_right_padded_causal_mask(lengths, max_len, dtype=param_dtype, device=device)

    target_attn = "sdpa" if attn_impl == "flash_attention_2" else (attn_impl or "sdpa")
    with _temporary_attn_implementation(model, target_attn):
        hidden_out = _decoder_module(model)(
            input_ids=input_ids,
            attention_mask=mask_4d,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state

    results = [hidden_out[i, len(p) - 1 : len(p) - 1 + len(r)].contiguous() for i, (p, r) in enumerate(parsed)]
    return torch.cat(results, dim=0) if concat else results


def plan_packed_chunks(lengths: Sequence[int], pack_cap: int | None) -> list[list[int]]:
    """Bin-pack sequence indices under ``pack_cap``; sequences with ``L > pack_cap`` pass through as singletons."""
    if not lengths:
        return []
    if pack_cap is None:
        return [list(range(len(lengths)))]
    if isinstance(pack_cap, bool) or not isinstance(pack_cap, int) or pack_cap < 1:
        raise ValueError(f"pack_cap must be a positive integer or None, got {pack_cap!r}")

    chunks: list[list[int]] = []
    open_bins: list[tuple[list[int], int]] = []
    for idx, seq_len in enumerate(lengths):
        if seq_len < 1:
            raise ValueError(f"Sequence length must be positive, got {seq_len} at index {idx}")
        if seq_len > pack_cap:
            # Complete oversized singleton pass-through: never truncate or split.
            chunks.append([idx])
            continue
        placed = False
        for bin_pos, (indices, used) in enumerate(open_bins):
            if used + seq_len <= pack_cap:
                indices.append(idx)
                open_bins[bin_pos] = (indices, used + seq_len)
                placed = True
                break
        if not placed:
            new_bin = [idx]
            open_bins.append((new_bin, seq_len))
            chunks.append(new_bin)
    return chunks


def _build_block_diagonal_causal_mask(
    cu_seqlens: Sequence[int],
    *,
    dtype: Any,
    device: Any,
) -> torch.Tensor:
    """Build explicit 4D additive block-diagonal causal mask ``[1, 1, S, S]`` for packed CPU/SDPA fallback."""
    import torch

    total = int(cu_seqlens[-1])
    doc_ids = torch.empty(total, dtype=torch.long, device=device)
    for doc_idx, (start, end) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True)):
        doc_ids[start:end] = doc_idx
    idx = torch.arange(total, device=device)
    allowed = (doc_ids[:, None] == doc_ids[None, :]) & (idx[None, :] <= idx[:, None])
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.tensor(float("-inf"), dtype=dtype, device=device)
    return torch.where(allowed, zero, neg_inf).unsqueeze(0).unsqueeze(0)


def hidden_packed(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    pack_cap: int | None = None,
    concat: bool = False,
) -> list[torch.Tensor] | torch.Tensor:
    """Path 3: 1D varlen packed forward with reset ``position_ids`` and ``cu_seqlens``.

    Uses native FA2 varlen kwargs when the model runs ``flash_attention_2`` and falls back to
    an explicit 4D block-diagonal causal mask on CPU/SDPA/eager for zero cross-document leakage.
    Any single sequence with ``S > pack_cap`` is passed through as a complete singleton ``[1, S]``
    without truncation or splitting.
    """
    import numpy as np
    import torch

    if not rows:
        raise ValueError("rows must be non-empty")
    device, param_dtype = _model_device_and_dtype(model)
    vocab_size = _model_vocab_size(model)
    parsed = [_extract_prompt_response(row, vocab_size) for row in rows]
    seqs = [np.concatenate((p, r[:-1])) if len(r) > 1 else p for p, r in parsed]
    lengths = [len(s) for s in seqs]
    chunks = plan_packed_chunks(lengths, pack_cap)

    attn_impl = getattr(model.config, "_attn_implementation", None)
    results: list[torch.Tensor | None] = [None] * len(parsed)

    for chunk in chunks:
        if len(chunk) == 1:
            row_idx = chunk[0]
            p, r = parsed[row_idx]
            results[row_idx] = hidden_singleton(model, {"prompt_ids": p, "response_ids": r}, response_only=True)
            continue

        if attn_impl == EFFICIENT_FP32_ATTN_NAME:
            raise ValueError(
                f"hidden_packed() cannot pack multiple sequences under {EFFICIENT_FP32_ATTN_NAME}; "
                "use flash_attention_2, sdpa, or eager"
            )

        chunk_seqs: list[np.ndarray] = []
        chunk_pos: list[np.ndarray] = []
        cu_seqlens_list: list[int] = [0]
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for row_idx in chunk:
            p, r = parsed[row_idx]
            seq = seqs[row_idx]
            seq_len = len(seq)
            chunk_seqs.append(seq)
            chunk_pos.append(np.arange(seq_len, dtype=np.int64))
            spans.append((row_idx, offset + len(p) - 1, offset + len(p) - 1 + len(r)))
            offset += seq_len
            cu_seqlens_list.append(offset)

        input_ids = torch.from_numpy(np.concatenate(chunk_seqs)).unsqueeze(0).to(device=device)
        position_ids = torch.from_numpy(np.concatenate(chunk_pos)).unsqueeze(0).to(device=device)

        if attn_impl == "flash_attention_2":
            cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int32, device=device)
            max_seqlen = max(lengths[i] for i in chunk)
            hidden_out = _decoder_module(model)(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                use_cache=False,
            ).last_hidden_state
        else:
            mask_4d = _build_block_diagonal_causal_mask(cu_seqlens_list, dtype=param_dtype, device=device)
            hidden_out = _decoder_module(model)(
                input_ids=input_ids,
                attention_mask=mask_4d,
                position_ids=position_ids,
                use_cache=False,
            ).last_hidden_state

        for row_idx, start, end in spans:
            results[row_idx] = hidden_out[0, start:end].contiguous()

    final_results = [tensor for tensor in results if tensor is not None]
    if len(final_results) != len(parsed):
        raise RuntimeError("Internal packing error: missing packed sequence output")
    return torch.cat(final_results, dim=0) if concat else final_results


def load_frozen_teacher_head(
    model_path: str | Path,
    *,
    dtype: str | Any = "bf16",
    device: str | Any = "cpu",
) -> torch.Tensor:
    """Load only the frozen teacher output projection weight via mainline ``FrozenTeacherHead``."""
    import torch

    from verl.trainer.distillation.hidden import FrozenTeacherHead

    target_dtype = _resolve_dtype(dtype)
    head = FrozenTeacherHead(str(model_path))
    return head.get(torch.device(device), target_dtype)
