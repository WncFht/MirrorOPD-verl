# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure analytical Qwen3 forward-mode tangent engine (JVP) emitting `(h, dh)`.

This Layer 2 backend intentionally contains NO vocabulary losses, NO study
constants, and NO top-level third-party imports (`torch`, `numpy`, `triton`),
so it imports cleanly under `python3 -S` with zero CUDA initialization.

Key design guarantees:
  - `prepare_directions` validates parameter keys, shapes, finiteness, and strict
    exact-dtype tied-head alias equality BEFORE casting (FP64 if either tensor is
    FP64, else FP32). Projection tangents are packed once in
    `[direction, projection, output]` order (`dw_qkv`, `dw_o`, `dw_gate_up`,
    `dw_down`) and `PreparedDirections.tensors[k]` exposes zero-copy contiguous
    views into those packed buffers so unpacked GPU duplicates are never kept.
    Tied models NEVER duplicate `d_head` storage; canonical SHA-256 hashes are
    computed ONCE per direction.
  - Linear JVP runs in `[S, K, H]` layout with merged QKV and GateUp projections:
    4 primal + 8 large tangent GEMMs per layer (`dh @ W^T + h @ dW^T` via
    in-place `addmm_` with zero extra activation buffers or transposes).
  - `tiled_causal_attention_jvp` runs zero-KV-copy `Hkv`-outer 3D `bmm` for
    `dQ @ K^T` and `W @ V`, in-place strided `baddbmm_` for `Q @ dK^T` and
    `P @ dV`, preallocated fixed tile scratch buffers, direct tile scatter into
    the output layout, and lazy `_jvp_triton.py` fused epilogue on CUDA FP32.
  - `forward_qwen3_hidden_and_tangents` guarantees bit-for-bit `torch.equal`
    primal `h` between `K = 0` and `K >= 1` on both CPU/FP64 and CUDA/FP32.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from examples.mirroropd.research.backends.params import (
    assert_tied_head_consistent,
    is_blas_row_major_3d,
    validate_positive_int,
)

if TYPE_CHECKING:
    import torch

_TRITON_UNSET: object = object()
_TRITON_BACKEND: Any = _TRITON_UNSET


# ---------------------------------------------------------------------------
# Wave 2B Triton Hook Point (Lazy, Zero Import Overhead on CPU)
# ---------------------------------------------------------------------------


def _load_triton_backend() -> Any | None:
    """Lazily load optional Wave 2B `_jvp_triton` kernel module if installed."""
    global _TRITON_BACKEND
    if _TRITON_BACKEND is not _TRITON_UNSET:
        return _TRITON_BACKEND
    try:
        _TRITON_BACKEND = importlib.import_module("examples.mirroropd.research.backends._jvp_triton")
    except ModuleNotFoundError as exc:
        if exc.name in ("examples.mirroropd.research.backends._jvp_triton", "_jvp_triton"):
            _TRITON_BACKEND = None
        else:
            raise
    return _TRITON_BACKEND


def has_triton_jvp_kernels() -> bool:
    """Return True if optional Wave 2B `_jvp_triton` kernels are importable and enabled."""
    mod = _load_triton_backend()
    if mod is None:
        return False
    check_fn = getattr(mod, "is_triton_available", None)
    return True if check_fn is None else bool(check_fn())


def reset_triton_backend_cache() -> None:
    """Reset cached Wave 2B backend lookup (intended for tests and dynamic loading)."""
    global _TRITON_BACKEND
    _TRITON_BACKEND = _TRITON_UNSET


# ---------------------------------------------------------------------------
# Qwen3 Boundary Validation & Immutable Packed Prepared Directions
# ---------------------------------------------------------------------------


def validate_qwen3_model(model: torch.nn.Module) -> None:
    """Validate that `model` matches the supported Qwen3 backbone contract once at boundary."""
    import torch

    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "qwen3":
        raise TypeError(f"qwen3_jvp requires Qwen3, got {type(cfg).__name__}")
    if getattr(cfg, "hidden_act", "silu") != "silu":
        raise ValueError(f"Unsupported Qwen3 hidden_act={getattr(cfg, 'hidden_act', None)!r}; expected 'silu'")
    if float(getattr(cfg, "attention_dropout", 0.0)) != 0.0:
        raise ValueError("Non-zero attention_dropout is unsupported in qwen3_jvp")

    backbone = getattr(model, "model", None)
    required_attrs = ("embed_tokens", "layers", "norm", "rotary_emb")
    if backbone is None or not all(hasattr(backbone, attr) for attr in required_attrs):
        raise TypeError("Expected Qwen3 model with `.model.{embed_tokens,layers,norm,rotary_emb}`")

    if any(getattr(layer.self_attn, "sliding_window", None) is not None for layer in backbone.layers):
        raise ValueError("Sliding-window attention is unsupported in qwen3_jvp")

    params = list(model.parameters())
    if not params:
        raise ValueError("Model has no parameters")
    if any(p.dtype not in (torch.float32, torch.float64) for p in params):
        raise TypeError("qwen3_jvp requires FP32 (production) or FP64 (reference) model weights")

    assert_tied_head_consistent(model)


def invalidate_primal_cache(model: torch.nn.Module) -> None:
    """Clear any cached concatenated primal QKV/GateUp weights attached to ``model``."""
    model._mirroropd_primal_cache = None  # type: ignore[attr-defined]


def _primal_tensor_stamps(model: torch.nn.Module) -> tuple[tuple[int, int], ...]:
    stamps: list[tuple[int, int]] = []
    for layer in model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj):
            w = proj.weight
            stamps.append((int(w.data_ptr()), int(w._version)))
            b = proj.bias
            stamps.append((-1, -1) if b is None else (int(b.data_ptr()), int(b._version)))
    return tuple(stamps)


def cache_primal_weights(model: torch.nn.Module) -> tuple[tuple[Any, ...], ...]:
    """Pre-concatenate per-layer primal QKV & GateUp projections on ``model`` (invalidated on any weight mutation)."""
    import torch

    backbone = model.model
    layers_cache: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]] = []
    with torch.no_grad():
        for layer in backbone.layers:
            attn, mlp = layer.self_attn, layer.mlp
            q_w, k_w, v_w = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
            g_w, u_w = mlp.gate_proj.weight, mlp.up_proj.weight
            w_qkv = torch.cat((q_w, k_w, v_w), dim=0)
            b_qkv = _cat_optional_biases(
                (attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias),
                (int(q_w.shape[0]), int(k_w.shape[0]), int(v_w.shape[0])),
                dtype=q_w.dtype,
                device=q_w.device,
            )
            w_gu = torch.cat((g_w, u_w), dim=0)
            b_gu = _cat_optional_biases(
                (mlp.gate_proj.bias, mlp.up_proj.bias),
                (int(g_w.shape[0]), int(u_w.shape[0])),
                dtype=g_w.dtype,
                device=g_w.device,
            )
            layers_cache.append((w_qkv, b_qkv, w_gu, b_gu))
    if not getattr(model, "_mirroropd_primal_hook_registered", False):
        model.register_load_state_dict_post_hook(lambda mod, _incompatible: invalidate_primal_cache(mod))
        model._mirroropd_primal_hook_registered = True  # type: ignore[attr-defined]
    entry = (int(getattr(model, "_mirroropd_weight_version", 0)), _primal_tensor_stamps(model), tuple(layers_cache))
    model._mirroropd_primal_cache = entry  # type: ignore[attr-defined]
    return entry[2]


def _get_cached_primal_weights(model: torch.nn.Module) -> tuple[Any, ...] | None:
    cached = getattr(model, "_mirroropd_primal_cache", None)
    if cached is None:
        return None
    ver, stamps, layers_cache = cached
    if ver != int(getattr(model, "_mirroropd_weight_version", 0)) or _primal_tensor_stamps(model) != stamps:
        model._mirroropd_primal_cache = None  # type: ignore[attr-defined]
        return None
    return layers_cache


def hash_direction_dict(state: Mapping[str, torch.Tensor]) -> str:
    """Canonical SHA-256 content hash over sorted parameter keys (zero-copy buffer read)."""
    import torch

    h = hashlib.sha256()
    for key in sorted(state.keys()):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        if t.numel() > 0:
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


@dataclass(frozen=True)
class PackedLayerTangents:
    """Pre-packed `[direction, projection, output]` layer tangents (zero unpacked duplicates)."""

    dw_input_ln: torch.Tensor
    dw_qkv: torch.Tensor
    db_qkv: torch.Tensor | None
    dw_q_norm: torch.Tensor
    dw_k_norm: torch.Tensor
    dw_o: torch.Tensor
    db_o: torch.Tensor | None
    dw_post_ln: torch.Tensor
    dw_gate_up: torch.Tensor
    db_gate_up: torch.Tensor | None
    dw_down: torch.Tensor
    db_down: torch.Tensor | None


@dataclass(frozen=True)
class PreparedDirections:
    """Pre-validated, pre-hashed, pre-packed directions bound to a specific model schema."""

    names: tuple[str, ...]
    tensors: tuple[dict[str, torch.Tensor], ...]
    hashes: dict[str, str]
    head_tangents: tuple[torch.Tensor, ...]
    model_param_signature: tuple[tuple[str, tuple[int, ...], str], ...]
    tied_embeddings: bool
    embed_tangents: tuple[torch.Tensor, ...] = ()
    packed_layers: tuple[PackedLayerTangents, ...] = ()
    dw_final_norm: torch.Tensor | None = None


def _pack_layer_tangents(
    model: torch.nn.Module,
    raw_dirs: Sequence[Mapping[str, torch.Tensor]],
    canon_dicts: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[tuple[PackedLayerTangents, ...], torch.Tensor | None, set[str]]:
    """Pack Qwen3 layer tangents into `[direction, projection, output]` tensors.

    When `canon_dicts` is supplied, every packed parameter key is bound into
    `canon_dicts[k][key]` as a zero-copy contiguous view into the packed storage,
    so no unpacked GPU duplicate is ever materialized or retained.
    """
    import torch

    n_dirs = len(raw_dirs)
    backbone = getattr(model, "model", None)
    if n_dirs == 0 or backbone is None or not hasattr(backbone, "layers") or not hasattr(backbone, "norm"):
        return (), None, set()

    packed_keys: set[str] = set()
    packed_layers: list[PackedLayerTangents] = []

    def _pack_1d(key: str, ref_p: torch.Tensor) -> torch.Tensor:
        packed_keys.add(key)
        buf = torch.empty((n_dirs, ref_p.shape[0]), dtype=ref_p.dtype, device=ref_p.device)
        for k_idx, raw in enumerate(raw_dirs):
            buf[k_idx].copy_(raw[key].detach())
            if canon_dicts is not None:
                canon_dicts[k_idx][key] = buf[k_idx]
        return buf

    def _pack_optional_1d(key: str, ref_p: torch.Tensor | None) -> torch.Tensor | None:
        if ref_p is None:
            return None
        return _pack_1d(key, ref_p)

    def _pack_2d(key: str, ref_p: torch.Tensor) -> torch.Tensor:
        packed_keys.add(key)
        buf = torch.empty((n_dirs, ref_p.shape[0], ref_p.shape[1]), dtype=ref_p.dtype, device=ref_p.device)
        for k_idx, raw in enumerate(raw_dirs):
            buf[k_idx].copy_(raw[key].detach())
            if canon_dicts is not None:
                canon_dicts[k_idx][key] = buf[k_idx]
        return buf

    def _pack_merged_2d(keys_and_refs: Sequence[tuple[str, torch.Tensor]]) -> torch.Tensor:
        total_out = sum(int(ref_p.shape[0]) for _, ref_p in keys_and_refs)
        in_dim = int(keys_and_refs[0][1].shape[1])
        dtype = keys_and_refs[0][1].dtype
        device = keys_and_refs[0][1].device
        buf = torch.empty((n_dirs, total_out, in_dim), dtype=dtype, device=device)
        offset = 0
        for key, ref_p in keys_and_refs:
            packed_keys.add(key)
            out_i = int(ref_p.shape[0])
            for k_idx, raw in enumerate(raw_dirs):
                dst = buf[k_idx, offset : offset + out_i, :]
                dst.copy_(raw[key].detach())
                if canon_dicts is not None:
                    canon_dicts[k_idx][key] = dst
            offset += out_i
        return buf

    def _pack_merged_optional_biases(
        keys_refs_dims: Sequence[tuple[str, torch.Tensor | None, int]],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if all(ref_b is None for _, ref_b, _ in keys_refs_dims):
            return None
        total_out = sum(dim for _, _, dim in keys_refs_dims)
        buf = torch.zeros((n_dirs, total_out), dtype=dtype, device=device)
        offset = 0
        for key, ref_b, dim in keys_refs_dims:
            if ref_b is not None:
                packed_keys.add(key)
                for k_idx, raw in enumerate(raw_dirs):
                    dst = buf[k_idx, offset : offset + dim]
                    dst.copy_(raw[key].detach())
                    if canon_dicts is not None:
                        canon_dicts[k_idx][key] = dst
            offset += dim
        return buf

    for li, layer in enumerate(backbone.layers):
        prefix = f"model.layers.{li}"
        attn, mlp = layer.self_attn, layer.mlp

        dw_input_ln = _pack_1d(f"{prefix}.input_layernorm.weight", layer.input_layernorm.weight)
        dw_qkv = _pack_merged_2d(
            (
                (f"{prefix}.self_attn.q_proj.weight", attn.q_proj.weight),
                (f"{prefix}.self_attn.k_proj.weight", attn.k_proj.weight),
                (f"{prefix}.self_attn.v_proj.weight", attn.v_proj.weight),
            )
        )
        db_qkv = _pack_merged_optional_biases(
            (
                (f"{prefix}.self_attn.q_proj.bias", attn.q_proj.bias, int(attn.q_proj.weight.shape[0])),
                (f"{prefix}.self_attn.k_proj.bias", attn.k_proj.bias, int(attn.k_proj.weight.shape[0])),
                (f"{prefix}.self_attn.v_proj.bias", attn.v_proj.bias, int(attn.v_proj.weight.shape[0])),
            ),
            dtype=attn.q_proj.weight.dtype,
            device=attn.q_proj.weight.device,
        )
        dw_q_norm = _pack_1d(f"{prefix}.self_attn.q_norm.weight", attn.q_norm.weight)
        dw_k_norm = _pack_1d(f"{prefix}.self_attn.k_norm.weight", attn.k_norm.weight)
        dw_o = _pack_2d(f"{prefix}.self_attn.o_proj.weight", attn.o_proj.weight)
        db_o = _pack_optional_1d(f"{prefix}.self_attn.o_proj.bias", attn.o_proj.bias)

        dw_post_ln = _pack_1d(f"{prefix}.post_attention_layernorm.weight", layer.post_attention_layernorm.weight)
        dw_gate_up = _pack_merged_2d(
            (
                (f"{prefix}.mlp.gate_proj.weight", mlp.gate_proj.weight),
                (f"{prefix}.mlp.up_proj.weight", mlp.up_proj.weight),
            )
        )
        db_gate_up = _pack_merged_optional_biases(
            (
                (f"{prefix}.mlp.gate_proj.bias", mlp.gate_proj.bias, int(mlp.gate_proj.weight.shape[0])),
                (f"{prefix}.mlp.up_proj.bias", mlp.up_proj.bias, int(mlp.up_proj.weight.shape[0])),
            ),
            dtype=mlp.gate_proj.weight.dtype,
            device=mlp.gate_proj.weight.device,
        )
        dw_down = _pack_2d(f"{prefix}.mlp.down_proj.weight", mlp.down_proj.weight)
        db_down = _pack_optional_1d(f"{prefix}.mlp.down_proj.bias", mlp.down_proj.bias)

        packed_layers.append(
            PackedLayerTangents(
                dw_input_ln=dw_input_ln,
                dw_qkv=dw_qkv,
                db_qkv=db_qkv,
                dw_q_norm=dw_q_norm,
                dw_k_norm=dw_k_norm,
                dw_o=dw_o,
                db_o=db_o,
                dw_post_ln=dw_post_ln,
                dw_gate_up=dw_gate_up,
                db_gate_up=db_gate_up,
                dw_down=dw_down,
                db_down=db_down,
            )
        )

    dw_final_norm = _pack_1d("model.norm.weight", backbone.norm.weight)
    return tuple(packed_layers), dw_final_norm, packed_keys


def prepare_directions(
    model: torch.nn.Module,
    u_dirs: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    precomputed_hashes: Mapping[str, str] | None = None,
    check_finite: bool = True,
    allow_empty: bool = False,
) -> PreparedDirections:
    """Validate keys, shapes, exact-dtype tied-head aliases, finiteness, and pack ONCE.

    Preserves strict tied-head alias equality checks BEFORE casting to model dtype
    (using FP64 if either tensor is FP64, else FP32). Projection tangents are
    packed directly into `[direction, projection, output]` storage and referenced
    via zero-copy contiguous views inside `tensors[k]`. In tied mode,
    `head_tangents[k]` aliases `tensors[k]["model.embed_tokens.weight"]` with
    zero duplicate storage.
    """
    import torch

    if not u_dirs and not allow_empty:
        raise ValueError("u_dirs must be non-empty (pass allow_empty=True for K=0 PreparedDirections)")

    tied, _ = assert_tied_head_consistent(model)

    expected_params = {n: p for n, p in model.named_parameters()}
    expected_keys = set(expected_params.keys())
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in expected_params.items())
    out_emb = model.get_output_embeddings()
    if out_emb is None or not hasattr(out_emb, "weight"):
        raise RuntimeError("Model does not expose output embeddings weight")
    s_head = out_emb.weight

    names = tuple(u_dirs.keys())
    resolved_raw_list: list[dict[str, torch.Tensor]] = []
    ok_by_dev: dict[torch.device, torch.Tensor] = {}

    def _record_finite(t: torch.Tensor) -> None:
        dev = t.device
        acc = ok_by_dev.get(dev)
        ok_by_dev[dev] = torch.isfinite(t).all() if acc is None else (acc & torch.isfinite(t).all())

    # 1. Validate every direction completely BEFORE allocating packed GPU storage (single batched sync!).
    for dn in names:
        raw = u_dirs[dn]
        if tied and "model.embed_tokens.weight" in raw and "lm_head.weight" in raw:
            t_in, t_out = raw["model.embed_tokens.weight"], raw["lm_head.weight"]
            if check_finite:
                _record_finite(t_in)
                _record_finite(t_out)
            cmp_dtype = (
                torch.float64 if (t_in.dtype == torch.float64 or t_out.dtype == torch.float64) else torch.float32
            )
            if tuple(t_in.shape) != tuple(t_out.shape) or not torch.equal(
                t_in.detach().cpu().to(cmp_dtype), t_out.detach().cpu().to(cmp_dtype)
            ):
                raise ValueError(f"Conflicting tied-head alias in direction {dn!r}: embed_tokens != lm_head")

        extra = set(raw.keys()) - expected_keys - ({"lm_head.weight", "model.embed_tokens.weight"} if tied else set())
        if extra:
            raise KeyError(f"Direction {dn!r} contains unexpected keys: {sorted(extra)[:5]}")

        resolved_raw: dict[str, torch.Tensor] = {}
        for key, ref_p in expected_params.items():
            if key in raw:
                t = raw[key]
            elif tied and key == "lm_head.weight" and "model.embed_tokens.weight" in raw:
                t = raw["model.embed_tokens.weight"]
            elif tied and key == "model.embed_tokens.weight" and "lm_head.weight" in raw:
                t = raw["lm_head.weight"]
            else:
                raise KeyError(f"Direction {dn!r} missing required key {key!r}")

            if tuple(t.shape) != tuple(ref_p.shape):
                raise ValueError(f"Direction {dn!r} shape mismatch on {key}: {tuple(t.shape)} vs {tuple(ref_p.shape)}")
            if check_finite:
                _record_finite(t)
            resolved_raw[key] = t
        resolved_raw_list.append(resolved_raw)

    if check_finite and any(not bool(ok_t.item()) for ok_t in ok_by_dev.values()):
        for dn, resolved_raw in zip(names, resolved_raw_list, strict=True):
            for key, t in resolved_raw.items():
                if not bool(torch.isfinite(t).all().item()):
                    raise FloatingPointError(f"Non-finite entries in direction {dn!r} on {key}")
        raise FloatingPointError("Non-finite entries detected in directions")

    # 2. Pack layer tangents directly into `[direction, projection, output]` storage
    #    and expose zero-copy contiguous views inside `tensors_list[k]`.
    tensors_list: list[dict[str, torch.Tensor]] = [{} for _ in names]
    packed_layers, dw_final_norm, packed_keys = _pack_layer_tangents(model, resolved_raw_list, tensors_list)

    embed_list: list[torch.Tensor] = []
    head_list: list[torch.Tensor] = []
    hashes: dict[str, str] = {}

    for k_idx, dn in enumerate(names):
        resolved_raw = resolved_raw_list[k_idx]
        canon = tensors_list[k_idx]
        for key, ref_p in expected_params.items():
            if key in packed_keys:
                continue
            t = resolved_raw[key]
            canon[key] = (
                t.detach()
                if (t.device == ref_p.device and t.dtype == ref_p.dtype)
                else t.detach().to(device=ref_p.device, dtype=ref_p.dtype)
            )

        if "model.embed_tokens.weight" in canon:
            embed_list.append(canon["model.embed_tokens.weight"])

        head_key = "model.embed_tokens.weight" if (tied and "model.embed_tokens.weight" in canon) else "lm_head.weight"
        head_t = canon[head_key]
        head_list.append(
            head_t
            if (head_t.device == s_head.device and head_t.dtype == s_head.dtype)
            else head_t.to(device=s_head.device, dtype=s_head.dtype)
        )
        hashes[dn] = (
            str(precomputed_hashes[dn])
            if (precomputed_hashes is not None and dn in precomputed_hashes)
            else hash_direction_dict(canon)
        )

    return PreparedDirections(
        names=names,
        tensors=tuple(tensors_list),
        hashes=hashes,
        head_tangents=tuple(head_list),
        model_param_signature=sig,
        tied_embeddings=tied,
        embed_tangents=tuple(embed_list),
        packed_layers=packed_layers,
        dw_final_norm=dw_final_norm,
    )


def check_prepared_compatible(model: torch.nn.Module, prepared: PreparedDirections) -> None:
    """Verify `prepared` matches `model`'s parameter names, shapes, dtypes, and tying."""
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in model.named_parameters())
    if sig != prepared.model_param_signature:
        raise ValueError("PreparedDirections schema/dtype mismatch against supplied model")
    if bool(getattr(model.config, "tie_word_embeddings", False)) != prepared.tied_embeddings:
        raise ValueError("PreparedDirections tied_embeddings flag mismatch against supplied model")


# ---------------------------------------------------------------------------
# Analytical Qwen3 Layer JVP Primitives (`[S, K, *]` Layout)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _cat_optional_biases(
    biases: Sequence[torch.Tensor | None],
    out_dims: Sequence[int],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if all(b is None for b in biases):
        return None
    import torch

    return torch.cat(
        [
            b if b is not None else torch.zeros((dim,), dtype=dtype, device=device)
            for b, dim in zip(biases, out_dims, strict=True)
        ],
        dim=0,
    )


def _rmsnorm_jvp_skh_torch(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch RMSNorm + JVP on `x [S, ..., D]` and `dx [S, K, ..., D]`."""
    import torch

    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    x_norm = x * inv_rms
    y = w * x_norm
    if dx.shape[1] == 0:
        return y, dx
    assert dw is not None
    x_u = x.unsqueeze(1)
    inv_u = inv_rms.unsqueeze(1)
    dot_mean = (x_u * dx).mean(dim=-1, keepdim=True)
    d_inv_rms = -(inv_u.pow(3)) * dot_mean
    mid_dims = x.ndim - 2  # 0 for [S, D], 1 for [S, H, D]
    w_v = w.view((1, 1) + (1,) * mid_dims + (w.shape[0],))
    dw_v = dw.view((1, dw.shape[0]) + (1,) * mid_dims + (dw.shape[1],))
    dy = dw_v * x_norm.unsqueeze(1) + w_v * (dx * inv_u + x_u * d_inv_rms)
    return y, dy


def _rmsnorm_jvp_2d(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw: torch.Tensor | None,
    eps: float,
    triton_mod: Any | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if triton_mod is not None:
        return triton_mod.triton_rmsnorm_jvp(x, dx, w, dw, eps)
    return _rmsnorm_jvp_skh_torch(x, dx, w, dw, eps)


def _merged_linear_jvp_skh(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw_packed: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    db_packed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merged linear JVP in `[S, K, *]` layout: 1 primal GEMM + 2 large tangent GEMMs.

    Given `x [S, I]`, `dx [S, K, I]` (contiguous), `w [O, I]`, and `dw_packed [K, O, I]`:
      - Primal: `y = F.linear(x, w, bias)` (`[S, O]`, identical for `K=0` and `K>0`).
      - Tangent:
          1) `dy = (dx.view(S * K, I) @ w.T).view(S, K, O)`
          2) `dy.view(S, K * O).addmm_(x, dw_packed.view(K * O, I).T)` (in-place, zero clone!)
    """
    import torch
    import torch.nn.functional as F

    y = F.linear(x, w, bias)
    seq_len, out_dim = int(y.shape[0]), int(y.shape[1])
    n_dirs = int(dx.shape[1])
    if n_dirs == 0:
        return y, torch.empty((seq_len, 0, out_dim), dtype=y.dtype, device=y.device)
    assert dw_packed is not None
    in_dim = int(x.shape[1])
    if not dx.is_contiguous():
        dx = dx.contiguous()
    if not dw_packed.is_contiguous():
        dw_packed = dw_packed.contiguous()

    dy = torch.matmul(dx.view(seq_len * n_dirs, in_dim), w.transpose(0, 1)).view(seq_len, n_dirs, out_dim)
    dy.view(seq_len, n_dirs * out_dim).addmm_(x, dw_packed.view(n_dirs * out_dim, in_dim).transpose(0, 1))
    if db_packed is not None:
        dy.add_(db_packed.unsqueeze(0))
    return y, dy


def _linear_jvp_residual_add_skh(
    h: torch.Tensor,
    dh: torch.Tensor,
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw_packed: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    db_packed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual linear JVP: `h_out = h + F.linear(x, w, bias)` and in-place `dh += dx@W^T + x@dW^T`."""
    import torch.nn.functional as F

    h_out = h + F.linear(x, w, bias)
    n_dirs = int(dx.shape[1])
    if n_dirs == 0:
        return h_out, dh
    assert dw_packed is not None
    seq_len, in_dim = int(x.shape[0]), int(x.shape[1])
    out_dim = int(w.shape[0])
    if not dx.is_contiguous():
        dx = dx.contiguous()
    if not dh.is_contiguous():
        dh = dh.contiguous()
    if not dw_packed.is_contiguous():
        dw_packed = dw_packed.contiguous()

    dh.view(seq_len * n_dirs, out_dim).addmm_(dx.view(seq_len * n_dirs, in_dim), w.transpose(0, 1))
    dh.view(seq_len, n_dirs * out_dim).addmm_(x, dw_packed.view(n_dirs * out_dim, in_dim).transpose(0, 1))
    if db_packed is not None:
        dh.add_(db_packed.unsqueeze(0))
    return h_out, dh


def _tiled_causal_attention_jvp_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    scaling: float,
    block_size: int,
    dout_layout: str,
    dk_layout: str = "khsd",
    dv_layout: str = "khsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy `Hkv`-outer 3D `bmm` + preallocated tile scratch PyTorch attention JVP."""
    import torch
    import torch.nn.functional as F

    hq, seq_len, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[0])
    n_dirs = int(dq.shape[0])
    g = hq // hkv
    scale_f = float(scaling)

    # Ensure contiguous / BLAS-compatible views ONCE before the tile loop (zero-op when already contiguous).
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if is_blas_row_major_3d(k) else k.contiguous()
    v_c = v if is_blas_row_major_3d(v) else v.contiguous()
    q_g = q_c.view(hkv, g, seq_len, head_dim)

    if n_dirs > 0:
        dq_c = dq if dq.is_contiguous() else dq.contiguous()
        dk_c = dk if dk.is_contiguous() else dk.contiguous()
        dv_c = dv if dv.is_contiguous() else dv.contiguous()
        dq_g = dq_c.view(n_dirs, hkv, g, seq_len, head_dim)
    else:
        dk_c = k_c
        dv_c = v_c
        dq_g = None

    # Allocate final outputs directly (eliminates full `[Hq, S, D]` / `[K, Hq, S, D]` intermediate buffers).
    out = torch.empty((seq_len, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
    out_4d = out.view(seq_len, hkv, g, head_dim)
    if dout_layout == "skh":
        dout = torch.empty((seq_len, n_dirs, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
        dout_5d = dout.view(seq_len, n_dirs, hkv, g, head_dim)
    else:
        dout = torch.empty((n_dirs, seq_len, hq * head_dim), dtype=q_c.dtype, device=q_c.device)
        dout_5d = dout.view(n_dirs, seq_len, hkv, g, head_dim)

    # Preallocate fixed tile scratch buffers ONCE per attention call (zero loop allocator churn).
    b_max = min(block_size, seq_len)
    m_max = g * b_max
    q_pack_buf = torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
    scores_buf = torch.empty((hkv * m_max * seq_len,), dtype=q_c.dtype, device=q_c.device)
    o_pack_buf = torch.empty((hkv * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
    triu_full = torch.triu(torch.ones((b_max, b_max), dtype=torch.bool, device=q_c.device), diagonal=1)

    if n_dirs > 0:
        dq_pack_buf = torch.empty((hkv * n_dirs * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
        ds_buf = torch.empty((hkv * n_dirs * m_max * seq_len,), dtype=q_c.dtype, device=q_c.device)
        do_pack_buf = torch.empty((hkv * n_dirs * m_max * head_dim,), dtype=q_c.dtype, device=q_c.device)
        row_dot_buf = torch.empty((hkv * n_dirs * m_max,), dtype=q_c.dtype, device=q_c.device)
    else:
        dq_pack_buf = q_pack_buf
        ds_buf = scores_buf
        do_pack_buf = o_pack_buf
        row_dot_buf = q_pack_buf

    for q0 in range(0, seq_len, block_size):
        q1 = min(seq_len, q0 + block_size)
        bq = q1 - q0
        m_dim = g * bq

        q_pack_4d = q_pack_buf[: hkv * m_dim * head_dim].view(hkv, g, bq, head_dim)
        q_pack_4d.copy_(q_g[:, :, q0:q1, :])
        q_pack = q_pack_4d.view(hkv, m_dim, head_dim)

        # Zero-copy KV views: column-major k_t [Hkv, D, q1] and row-major v_pref [Hkv, q1, D].
        k_t = k_c[:, :q1, :].transpose(1, 2)
        v_pref = v_c[:, :q1, :]

        # Primal attention (100% identical instructions for K=0 and K>0).
        scores = scores_buf[: hkv * m_dim * q1].view(hkv, m_dim, q1)
        torch.bmm(q_pack, k_t, out=scores)
        scores.mul_(scale_f)
        scores.view(hkv, g, bq, q1)[..., q0:q1].masked_fill_(triu_full[:bq, :bq], float("-inf"))
        probs = F.softmax(scores, dim=-1)

        o_pack = o_pack_buf[: hkv * m_dim * head_dim].view(hkv, m_dim, head_dim)
        torch.bmm(probs, v_pref, out=o_pack)
        out_4d[q0:q1].copy_(o_pack.view(hkv, g, bq, head_dim).permute(2, 0, 1, 3))

        if dq_g is not None:
            dq_pack_5d = dq_pack_buf[: hkv * n_dirs * m_dim * head_dim].view(hkv, n_dirs, g, bq, head_dim)
            dq_pack_5d.copy_(dq_g[:, :, :, q0:q1, :].transpose(0, 1))
            dq_pack = dq_pack_5d.view(hkv, n_dirs * m_dim, head_dim)

            ds = ds_buf[: hkv * n_dirs * m_dim * q1].view(hkv, n_dirs, m_dim, q1)
            # 1) Single Hkv-outer 3D bmm for dQ @ K^T (ZERO KV copy).
            torch.bmm(dq_pack, k_t, out=ds.view(hkv, n_dirs * m_dim, q1))

            # 2) Q @ dK^T (single 3D bmm when dk_layout=='hskd', else zero-copy strided baddbmm_).
            if dk_layout == "hskd":
                dk_t = dk_c[:, :q1, :, :].view(hkv, q1 * n_dirs, head_dim).transpose(1, 2)
                ds.add_(torch.bmm(q_pack, dk_t).view(hkv, m_dim, q1, n_dirs).permute(0, 3, 1, 2))
            else:
                for d_idx in range(n_dirs):
                    dk_t = dk_c[d_idx, :, :q1, :].transpose(1, 2)
                    ds[:, d_idx, :, :].baddbmm_(q_pack, dk_t)

            # 3) In-place causal epilogue on ds + row sum.
            ds.mul_(scale_f)
            ds.mul_(probs.unsqueeze(1))
            ds.view(hkv, n_dirs, g, bq, q1)[..., q0:q1].masked_fill_(triu_full[:bq, :bq], 0.0)
            row_dot = row_dot_buf[: hkv * n_dirs * m_dim].view(hkv, n_dirs, m_dim, 1)
            torch.sum(ds, dim=-1, keepdim=True, out=row_dot)

            # 4) Single Hkv-outer 3D bmm for W @ V (ZERO V copy).
            do_pack = do_pack_buf[: hkv * n_dirs * m_dim * head_dim].view(hkv, n_dirs, m_dim, head_dim)
            torch.bmm(ds.view(hkv, n_dirs * m_dim, q1), v_pref, out=do_pack.view(hkv, n_dirs * m_dim, head_dim))

            # 5) P @ dV (single 3D bmm when dv_layout=='hskd', else zero-copy strided baddbmm_).
            if dv_layout == "hskd":
                dv_pref = dv_c[:, :q1, :, :].view(hkv, q1, n_dirs * head_dim)
                do_pack.add_(torch.bmm(probs, dv_pref).view(hkv, m_dim, n_dirs, head_dim).transpose(1, 2))
            else:
                for d_idx in range(n_dirs):
                    do_pack[:, d_idx, :, :].baddbmm_(probs, dv_c[d_idx, :, :q1, :])

            # 6) Subtract row_dot * o_pack in-place and scatter directly into target layout.
            do_pack.addcmul_(o_pack.unsqueeze(1), row_dot, value=-1.0)
            do_5d = do_pack.view(hkv, n_dirs, g, bq, head_dim)
            if dout_layout == "skh":
                dout_5d[q0:q1].copy_(do_5d.permute(3, 1, 0, 2, 4))
            else:
                dout_5d[:, q0:q1].copy_(do_5d.permute(1, 3, 0, 2, 4))

    return out, dout


def tiled_causal_attention_jvp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    scaling: float,
    block_size: int = 256,
    dout_layout: str = "ksh",
    dk_layout: str = "khsd",
    dv_layout: str = "khsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy `Hkv`-outer 3D `bmm` causal GQA attention + exact analytical JVP.

    Args:
        q: `[Hq, S, D]` query states (post-RoPE).
        k: `[Hkv, S, D]` key states (post-RoPE).
        v: `[Hkv, S, D]` value states.
        dq: `[K, Hq, S, D]` query tangents (`K >= 0`).
        dk: `[K, Hkv, S, D]` (``dk_layout='khsd'``) or `[Hkv, S, K, D]` (``'hskd'``).
        dv: `[K, Hkv, S, D]` (``dv_layout='khsd'``) or `[Hkv, S, K, D]` (``'hskd'``).
        scaling: Attention logit scale factor (`1 / sqrt(D)`).
        block_size: Query tile size (default `256`; supports `512` cleanly).
        dout_layout: `"ksh"` returns `[K, S, Hq * D]` (public default);
            `"skh"` returns `[S, K, Hq * D]` (backbone zero-transpose path).
    """
    import torch

    validate_positive_int(block_size, "block_size")
    if dout_layout not in ("ksh", "skh"):
        raise ValueError(f"dout_layout must be 'ksh' or 'skh', got {dout_layout!r}")
    if dk_layout not in ("khsd", "hskd") or dv_layout not in ("khsd", "hskd"):
        raise ValueError(f"dk_layout/dv_layout must be 'khsd' or 'hskd', got {dk_layout!r}/{dv_layout!r}")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D q/k/v, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if dq.ndim != 4 or dk.ndim != 4 or dv.ndim != 4:
        raise ValueError(f"Expected 4D dq/dk/dv, got {tuple(dq.shape)}, {tuple(dk.shape)}, {tuple(dv.shape)}")

    hq, seq_len, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[0])
    n_dirs = int(dq.shape[0])
    if hkv <= 0 or hq % hkv != 0:
        raise ValueError(f"Hq ({hq}) must be a positive multiple of Hkv ({hkv})")
    if tuple(k.shape) != (hkv, seq_len, head_dim) or tuple(v.shape) != (hkv, seq_len, head_dim):
        raise ValueError(f"Incompatible k/v shapes {tuple(k.shape)} / {tuple(v.shape)} for q={tuple(q.shape)}")
    exp_dk = (hkv, seq_len, n_dirs, head_dim) if dk_layout == "hskd" else (n_dirs, hkv, seq_len, head_dim)
    exp_dv = (hkv, seq_len, n_dirs, head_dim) if dv_layout == "hskd" else (n_dirs, hkv, seq_len, head_dim)
    if tuple(dq.shape) != (n_dirs, hq, seq_len, head_dim) or tuple(dk.shape) != exp_dk or tuple(dv.shape) != exp_dv:
        raise ValueError("Incompatible tangent shapes for tiled_causal_attention_jvp")

    # Dispatch BOTH K=0 and K>0 through `_jvp_triton` on CUDA FP32 so primal `out`
    # executes the exact same kernels and stays bit-for-bit `torch.equal`.
    if q.is_cuda and q.dtype == torch.float32 and head_dim <= 1024:
        triton_mod = _load_triton_backend()
        if triton_mod is not None and bool(triton_mod.is_triton_available()):
            return triton_mod.tiled_causal_attention_jvp(
                q,
                k,
                v,
                dq,
                dk,
                dv,
                scaling=scaling,
                block_size=block_size,
                dout_layout=dout_layout,
                dk_layout=dk_layout,
                dv_layout=dv_layout,
            )

    return _tiled_causal_attention_jvp_torch(
        q,
        k,
        v,
        dq,
        dk,
        dv,
        scaling=scaling,
        block_size=block_size,
        dout_layout=dout_layout,
        dk_layout=dk_layout,
        dv_layout=dv_layout,
    )


def forward_qwen3_hidden_and_tangents(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prepared: PreparedDirections | Sequence[Mapping[str, torch.Tensor]] | None = None,
    *,
    block_size: int = 256,
    validate_model: bool = True,
    return_skh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute final Qwen3 hidden states `h [S, H]` and tangents (`[K, S, H]` or `[S, K, H]`) in one pass.

    Supports `K=0` (`prepared=None`, empty `PreparedDirections`, or `[]`) with zero
    tangent overhead and bit-for-bit identical primal `h` compared to `K >= 1`.
    Set `return_skh=True` to return zero-copy `[S, K, H]` without transposing.
    """
    import torch
    import torch.nn.functional as F

    validate_positive_int(block_size, "block_size")
    if validate_model:
        validate_qwen3_model(model)

    packed_layers: tuple[PackedLayerTangents, ...]
    embed_tangents: tuple[torch.Tensor, ...]
    dw_final_norm: torch.Tensor | None

    if prepared is None:
        n_dirs = 0
        packed_layers = ()
        embed_tangents = ()
        dw_final_norm = None
    elif isinstance(prepared, PreparedDirections):
        if validate_model:
            check_prepared_compatible(model, prepared)
        n_dirs = len(prepared.names)
        if n_dirs == 0:
            packed_layers = ()
            embed_tangents = ()
            dw_final_norm = None
        elif len(prepared.packed_layers) == len(model.model.layers) and prepared.dw_final_norm is not None:
            packed_layers = prepared.packed_layers
            embed_tangents = (
                prepared.embed_tangents
                if len(prepared.embed_tangents) == n_dirs
                else tuple(d["model.embed_tokens.weight"] for d in prepared.tensors)
            )
            dw_final_norm = prepared.dw_final_norm
        else:
            packed_layers, dw_final_norm, _ = _pack_layer_tangents(model, prepared.tensors)
            embed_tangents = tuple(d["model.embed_tokens.weight"] for d in prepared.tensors)
    else:
        n_dirs = len(prepared)
        if n_dirs == 0:
            packed_layers = ()
            embed_tangents = ()
            dw_final_norm = None
        else:
            packed_layers, dw_final_norm, _ = _pack_layer_tangents(model, prepared)
            embed_tangents = tuple(d["model.embed_tokens.weight"] for d in prepared)

    if input_ids.dtype == torch.bool or input_ids.is_floating_point() or input_ids.is_complex():
        raise ValueError(f"input_ids must have integer dtype, got {input_ids.dtype}")
    ids_1d = input_ids[0] if (input_ids.ndim == 2 and input_ids.shape[0] == 1) else input_ids
    if ids_1d.ndim != 1 or ids_1d.numel() == 0:
        raise ValueError(f"Expected non-empty 1D or [1, S] input_ids, got {tuple(input_ids.shape)}")

    backbone = model.model
    vocab_size = int(backbone.embed_tokens.weight.shape[0])
    ids_long = ids_1d.to(dtype=torch.long)
    if int(ids_long.min().item()) < 0 or int(ids_long.max().item()) >= vocab_size:
        raise ValueError(f"input_ids contains token ID outside [0, {vocab_size})")

    seq_len = int(ids_long.shape[0])
    device = ids_long.device

    with torch.no_grad():
        h = F.embedding(ids_long, backbone.embed_tokens.weight)
        dh = (
            torch.stack([F.embedding(ids_long, de) for de in embed_tangents], dim=1).contiguous()
            if n_dirs > 0
            else torch.empty((seq_len, 0, h.shape[-1]), dtype=h.dtype, device=device)
        )

        triton_mod = _load_triton_backend() if (h.is_cuda and h.dtype == torch.float32) else None
        if triton_mod is not None and not bool(getattr(triton_mod, "is_triton_available", lambda: True)()):
            triton_mod = None

        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        cos, sin = backbone.rotary_emb(h.unsqueeze(0), pos)
        cos, sin = cos.to(dtype=h.dtype), sin.to(dtype=h.dtype)
        cos_2d = cos[0].contiguous()
        sin_2d = sin[0].contiguous()
        cos4, sin4 = (cos.unsqueeze(0), sin.unsqueeze(0)) if n_dirs > 0 else (None, None)

        primal_cache = _get_cached_primal_weights(model)

        for li, layer in enumerate(backbone.layers):
            attn, mlp = layer.self_attn, layer.mlp
            pl = packed_layers[li] if n_dirs > 0 else None

            # 1. Input RMSNorm JVP (`[S, H]` & `[S, K, H]`).
            xn, dxn = _rmsnorm_jvp_2d(
                h,
                dh,
                layer.input_layernorm.weight,
                None if pl is None else pl.dw_input_ln,
                float(layer.input_layernorm.variance_epsilon),
                triton_mod,
            )

            # 2. Merged QKV linear JVP (reuses cached concatenated primal weights if opt-in cached).
            oq = int(attn.q_proj.weight.shape[0])
            ok = int(attn.k_proj.weight.shape[0])
            ov = int(attn.v_proj.weight.shape[0])
            if primal_cache is not None:
                w_qkv, b_qkv = primal_cache[li][0], primal_cache[li][1]
            else:
                w_qkv = torch.cat((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight), dim=0)
                b_qkv = _cat_optional_biases(
                    (attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias),
                    (oq, ok, ov),
                    dtype=h.dtype,
                    device=device,
                )
            qkv, dqkv = _merged_linear_jvp_skh(
                xn,
                dxn,
                w_qkv,
                None if pl is None else pl.dw_qkv,
                b_qkv,
                None if pl is None else pl.db_qkv,
            )
            if primal_cache is None:
                del w_qkv, b_qkv
            del xn, dxn

            # 3. Q-Norm + K-Norm + RoPE + Permute (`dk`/`dv` emitted in `[Hkv, S, K, D]` on Triton fast path).
            hd = int(attn.head_dim)
            hq, hkv = oq // hd, ok // hd
            ql_v = qkv[:, :oq].view(seq_len, hq, hd)
            kl_v = qkv[:, oq : oq + ok].view(seq_len, hkv, hd)
            vl_v = qkv[:, oq + ok :].view(seq_len, hkv, hd)
            dql_v = dqkv[:, :, :oq].view(seq_len, n_dirs, hq, hd)
            dkl_v = dqkv[:, :, oq : oq + ok].view(seq_len, n_dirs, hkv, hd)
            dvl_v = dqkv[:, :, oq + ok :].view(seq_len, n_dirs, hkv, hd)

            if triton_mod is not None and hd % 2 == 0 and hd <= 1024:
                q_rope, dq_rope = triton_mod.triton_rmsnorm_rope_jvp_permute(
                    ql_v,
                    dql_v,
                    attn.q_norm.weight,
                    None if pl is None else pl.dw_q_norm,
                    cos_2d,
                    sin_2d,
                    float(attn.q_norm.variance_epsilon),
                    dy_layout="khsd",
                )
                k_rope, dk_rope = triton_mod.triton_rmsnorm_rope_jvp_permute(
                    kl_v,
                    dkl_v,
                    attn.k_norm.weight,
                    None if pl is None else pl.dw_k_norm,
                    cos_2d,
                    sin_2d,
                    float(attn.k_norm.variance_epsilon),
                    dy_layout="hskd",
                )
                vh, dvh = triton_mod.triton_permute_v_jvp(vl_v, dvl_v, dvh_layout="hskd")
                kv_tang_layout = "hskd"
            else:
                qn, dqn = _rmsnorm_jvp_skh_torch(
                    ql_v,
                    dql_v,
                    attn.q_norm.weight,
                    None if pl is None else pl.dw_q_norm,
                    float(attn.q_norm.variance_epsilon),
                )
                kn, dkn = _rmsnorm_jvp_skh_torch(
                    kl_v,
                    dkl_v,
                    attn.k_norm.weight,
                    None if pl is None else pl.dw_k_norm,
                    float(attn.k_norm.variance_epsilon),
                )
                qh = qn.transpose(0, 1)
                kh = kn.transpose(0, 1)
                vh = vl_v.transpose(0, 1).contiguous()
                q_rope = (qh * cos + _rotate_half(qh) * sin).contiguous()
                k_rope = (kh * cos + _rotate_half(kh) * sin).contiguous()
                if n_dirs > 0:
                    assert cos4 is not None and sin4 is not None
                    dqh = dqn.permute(1, 2, 0, 3)
                    dkh = dkn.permute(1, 2, 0, 3)
                    dvh = dvl_v.permute(1, 2, 0, 3).contiguous()
                    dq_rope = (dqh * cos4 + _rotate_half(dqh) * sin4).contiguous()
                    dk_rope = (dkh * cos4 + _rotate_half(dkh) * sin4).contiguous()
                    del dqh, dkh
                else:
                    dq_rope = torch.empty((0, hq, seq_len, hd), dtype=h.dtype, device=device)
                    dk_rope = torch.empty((0, hkv, seq_len, hd), dtype=h.dtype, device=device)
                    dvh = torch.empty((0, hkv, seq_len, hd), dtype=h.dtype, device=device)
                del qn, dqn, kn, dkn, qh, kh
                kv_tang_layout = "khsd"
            del qkv, dqkv, ql_v, kl_v, vl_v, dql_v, dkl_v, dvl_v

            # 4. Zero-KV-copy causal GQA attention JVP emitting `ao [S, Oq]` & `dao [S, K, Oq]` directly.
            ao, dao = tiled_causal_attention_jvp(
                q_rope,
                k_rope,
                vh,
                dq_rope,
                dk_rope,
                dvh,
                scaling=float(attn.scaling),
                block_size=block_size,
                dout_layout="skh",
                dk_layout=kv_tang_layout,
                dv_layout=kv_tang_layout,
            )
            del q_rope, k_rope, vh, dq_rope, dk_rope, dvh

            # 5. O-proj linear JVP + residual add in-place into `dh [S, K, H]`.
            h, dh = _linear_jvp_residual_add_skh(
                h,
                dh,
                ao,
                dao,
                attn.o_proj.weight,
                None if pl is None else pl.dw_o,
                attn.o_proj.bias,
                None if pl is None else pl.db_o,
            )
            del ao, dao

            # 6. Post-attention RMSNorm JVP.
            mi, dmi = _rmsnorm_jvp_2d(
                h,
                dh,
                layer.post_attention_layernorm.weight,
                None if pl is None else pl.dw_post_ln,
                float(layer.post_attention_layernorm.variance_epsilon),
                triton_mod,
            )

            # 7. Merged GateUp linear JVP (reuses cached concatenated primal weights if opt-in cached).
            o_gate = int(mlp.gate_proj.weight.shape[0])
            o_up = int(mlp.up_proj.weight.shape[0])
            if primal_cache is not None:
                w_gu, b_gu = primal_cache[li][2], primal_cache[li][3]
            else:
                w_gu = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight), dim=0)
                b_gu = _cat_optional_biases(
                    (mlp.gate_proj.bias, mlp.up_proj.bias),
                    (o_gate, o_up),
                    dtype=h.dtype,
                    device=device,
                )
            gu, dgu = _merged_linear_jvp_skh(
                mi,
                dmi,
                w_gu,
                None if pl is None else pl.dw_gate_up,
                b_gu,
                None if pl is None else pl.db_gate_up,
            )
            if primal_cache is None:
                del w_gu, b_gu
            del mi, dmi

            # 8. SwiGLU JVP directly on merged `gu [S, 2*I]` & `dgu [S, K, 2*I]`.
            if triton_mod is not None and o_gate == o_up:
                mid, dmid = triton_mod.triton_swiglu_jvp(gu, dgu)
            else:
                gt = gu[:, :o_gate]
                up = gu[:, o_gate:]
                sig = torch.sigmoid(gt)
                silu_g = gt * sig
                mid = silu_g * up
                if n_dirs > 0:
                    dgt = dgu[:, :, :o_gate]
                    dup = dgu[:, :, o_gate:]
                    silu_p = sig * (1.0 + gt * (1.0 - sig))
                    dmid = (silu_p.unsqueeze(1) * dgt) * up.unsqueeze(1) + silu_g.unsqueeze(1) * dup
                    del dgt, dup, silu_p
                else:
                    dmid = torch.empty((seq_len, 0, o_gate), dtype=mid.dtype, device=device)
                del gt, up, sig, silu_g
            del gu, dgu

            # 9. Down-proj linear JVP + residual add in-place into `dh [S, K, H]`.
            h, dh = _linear_jvp_residual_add_skh(
                h,
                dh,
                mid,
                dmid,
                mlp.down_proj.weight,
                None if pl is None else pl.dw_down,
                mlp.down_proj.bias,
                None if pl is None else pl.db_down,
            )
            del mid, dmid

        # 10. Final RMSNorm JVP + `[S, K, H]` (zero-copy when return_skh=True) or `[K, S, H]`.
        h_final, dh_skh = _rmsnorm_jvp_2d(
            h,
            dh,
            backbone.norm.weight,
            dw_final_norm,
            float(backbone.norm.variance_epsilon),
            triton_mod,
        )
        if return_skh:
            if n_dirs > 0:
                return h_final, dh_skh
            return h_final, torch.empty((seq_len, 0, h_final.shape[-1]), dtype=h_final.dtype, device=device)
        if n_dirs > 0:
            return h_final, dh_skh.transpose(0, 1).contiguous()
        return h_final, torch.empty((0, seq_len, h_final.shape[-1]), dtype=h_final.dtype, device=device)


__all__ = [
    "PackedLayerTangents",
    "PreparedDirections",
    "cache_primal_weights",
    "check_prepared_compatible",
    "forward_qwen3_hidden_and_tangents",
    "has_triton_jvp_kernels",
    "hash_direction_dict",
    "invalidate_primal_cache",
    "prepare_directions",
    "reset_triton_backend_cache",
    "tiled_causal_attention_jvp",
    "validate_qwen3_model",
]
