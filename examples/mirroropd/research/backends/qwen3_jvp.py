# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure analytical Qwen3 forward-mode tangent engine (JVP) emitting `(h, dh)`.

This Layer 2 backend intentionally contains NO vocabulary losses, NO study
constants, and NO top-level third-party imports (`torch`, `numpy`, `triton`),
so it imports cleanly under `python3 -S` with zero CUDA initialization.

Key design guarantees:
  - `prepare_directions` validates parameter keys, shapes, finiteness, and strict
    exact-dtype tied-head alias equality BEFORE casting (FP64 if either tensor is
    FP64, else FP32). Tied models NEVER duplicate `d_head` storage; canonical
    SHA-256 hashes are computed ONCE per direction.
  - `tiled_causal_attention_jvp` implements the zero-KV-copy grouped-`bmm` causal
    GQA reference baseline (with a clean lazy hook for Wave 2B `_jvp_triton.py`).
  - `forward_qwen3_hidden_and_tangents` supports both the `K=0` primal-only fast
    path (zero tangent compute overhead, bit-for-bit `torch.equal` to `K>0`) and
    `K >= 1` analytical JVP across every Qwen3 layer (RMSNorm, Q/K norm, GQA RoPE,
    tiled causal GQA attention, SwiGLU MLP, final RMSNorm).
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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
    """Return True if optional Wave 2B `_jvp_triton` kernels are available."""
    return _load_triton_backend() is not None


def reset_triton_backend_cache() -> None:
    """Reset cached Wave 2B backend lookup (intended for tests and dynamic loading)."""
    global _TRITON_BACKEND
    _TRITON_BACKEND = _TRITON_UNSET


def _validate_positive_int(val: Any, name: str) -> int:
    if type(val) is not int or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


# ---------------------------------------------------------------------------
# Qwen3 Boundary Validation & Immutable Prepared Directions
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

    if bool(getattr(cfg, "tie_word_embeddings", False)):
        in_emb, out_emb = model.get_input_embeddings(), model.get_output_embeddings()
        if in_emb is None or out_emb is None or in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
            raise RuntimeError("tie_word_embeddings=True but input/output embedding pointers differ")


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
class PreparedDirections:
    """Pre-validated, pre-hashed directions bound to a specific model schema."""

    names: tuple[str, ...]
    tensors: tuple[dict[str, torch.Tensor], ...]
    hashes: dict[str, str]
    head_tangents: tuple[torch.Tensor, ...]
    model_param_signature: tuple[tuple[str, tuple[int, ...], str], ...]
    tied_embeddings: bool


def prepare_directions(
    model: torch.nn.Module,
    u_dirs: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    precomputed_hashes: Mapping[str, str] | None = None,
    check_finite: bool = True,
    allow_empty: bool = False,
) -> PreparedDirections:
    """Validate keys, shapes, exact-dtype tied-head aliases, finiteness, and hashes ONCE.

    Preserves strict tied-head alias equality checks BEFORE casting to model dtype
    (using FP64 if either tensor is FP64, else FP32). In tied mode, `head_tangents[k]`
    aliases `tensors[k]["model.embed_tokens.weight"]` with zero duplicate storage.
    """
    import torch

    if not u_dirs and not allow_empty:
        raise ValueError("u_dirs must be non-empty (pass allow_empty=True for K=0 PreparedDirections)")

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    if tied:
        in_emb, out_emb = model.get_input_embeddings(), model.get_output_embeddings()
        if in_emb is None or out_emb is None or in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
            raise RuntimeError("tie_word_embeddings=True but input/output embedding pointers differ")

    expected_params = {n: p for n, p in model.named_parameters()}
    expected_keys = set(expected_params.keys())
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in expected_params.items())
    out_emb = model.get_output_embeddings()
    if out_emb is None or not hasattr(out_emb, "weight"):
        raise RuntimeError("Model does not expose output embeddings weight")
    s_head = out_emb.weight

    names = tuple(u_dirs.keys())
    tensors_list: list[dict[str, torch.Tensor]] = []
    head_list: list[torch.Tensor] = []
    hashes: dict[str, str] = {}

    for dn in names:
        raw = u_dirs[dn]
        if tied and "model.embed_tokens.weight" in raw and "lm_head.weight" in raw:
            t_in, t_out = raw["model.embed_tokens.weight"], raw["lm_head.weight"]
            if check_finite:
                if not bool(torch.isfinite(t_in).all().item()):
                    raise FloatingPointError(f"Non-finite entries in direction {dn!r} on model.embed_tokens.weight")
                if not bool(torch.isfinite(t_out).all().item()):
                    raise FloatingPointError(f"Non-finite entries in direction {dn!r} on lm_head.weight")
            # Exact pre-cast comparison: FP64 if either is FP64, else FP32.
            cmp_dtype = (
                torch.float64 if (t_in.dtype == torch.float64 or t_out.dtype == torch.float64) else torch.float32
            )
            if tuple(t_in.shape) != tuple(t_out.shape) or not torch.equal(
                t_in.detach().cpu().to(cmp_dtype), t_out.detach().cpu().to(cmp_dtype)
            ):
                raise ValueError(f"Conflicting tied-head alias in direction {dn!r}: embed_tokens != lm_head")

        canon: dict[str, torch.Tensor] = {}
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
            if check_finite and not bool(torch.isfinite(t).all().item()):
                raise FloatingPointError(f"Non-finite entries in direction {dn!r} on {key}")
            canon[key] = (
                t.detach()
                if (t.device == ref_p.device and t.dtype == ref_p.dtype)
                else t.detach().to(device=ref_p.device, dtype=ref_p.dtype)
            )

        extra = set(raw.keys()) - expected_keys - ({"lm_head.weight", "model.embed_tokens.weight"} if tied else set())
        if extra:
            raise KeyError(f"Direction {dn!r} contains unexpected keys: {sorted(extra)[:5]}")

        head_key = "model.embed_tokens.weight" if (tied and "model.embed_tokens.weight" in canon) else "lm_head.weight"
        head_t = canon[head_key]
        # Share storage with `canon[head_key]` directly when device & dtype already match (always true when tied).
        head_list.append(
            head_t
            if (head_t.device == s_head.device and head_t.dtype == s_head.dtype)
            else head_t.to(device=s_head.device, dtype=s_head.dtype)
        )
        tensors_list.append(canon)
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
    )


def check_prepared_compatible(model: torch.nn.Module, prepared: PreparedDirections) -> None:
    """Verify `prepared` matches `model`'s parameter names, shapes, dtypes, and tying."""
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in model.named_parameters())
    if sig != prepared.model_param_signature:
        raise ValueError("PreparedDirections schema/dtype mismatch against supplied model")
    if bool(getattr(model.config, "tie_word_embeddings", False)) != prepared.tied_embeddings:
        raise ValueError("PreparedDirections tied_embeddings flag mismatch against supplied model")


# ---------------------------------------------------------------------------
# Analytical Qwen3 Layer JVP Primitives
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rmsnorm_jvp(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    x_norm = x * inv_rms
    y = w * x_norm
    if dx.shape[0] == 0:
        return y, dx
    assert dw is not None
    dot_mean = (x.unsqueeze(0) * dx).mean(dim=-1, keepdim=True)
    d_inv_rms = -(inv_rms.unsqueeze(0).pow(3)) * dot_mean
    ex = x.ndim - 1
    w_v = w.view((1,) * (ex + 1) + (w.shape[0],))
    dw_v = dw.view((dw.shape[0],) + (1,) * ex + (dw.shape[1],))
    dy = dw_v * x_norm.unsqueeze(0) + w_v * (dx * inv_rms.unsqueeze(0) + x.unsqueeze(0) * d_inv_rms)
    return y, dy


def _linear_jvp(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw_list: Sequence[torch.Tensor],
    bias: torch.Tensor | None = None,
    db_list: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch
    import torch.nn.functional as F

    y = F.linear(x, w, bias)
    if dx.shape[0] == 0:
        return y, torch.empty((0, y.shape[0], y.shape[1]), dtype=y.dtype, device=y.device)
    dy = F.linear(dx, w)
    for k, dw in enumerate(dw_list):
        dy[k].addmm_(x, dw.transpose(0, 1))
        if db_list is not None and db_list[k] is not None:
            dy[k].add_(db_list[k])
    return y, dy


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy grouped-`bmm` causal GQA attention + exact analytical JVP.

    Args:
        q: `[Hq, S, D]` query states (post-RoPE).
        k: `[Hkv, S, D]` key states (post-RoPE).
        v: `[Hkv, S, D]` value states.
        dq: `[K, Hq, S, D]` query tangents (`K >= 0`).
        dk: `[K, Hkv, S, D]` key tangents.
        dv: `[K, Hkv, S, D]` value tangents.
        scaling: Attention logit scale factor (`1 / sqrt(D)`).
        block_size: Query tile size (default `256`).

    Returns:
        `(out [S, Hq * D], dout [K, S, Hq * D])`.
    """
    import torch
    import torch.nn.functional as F

    _validate_positive_int(block_size, "block_size")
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
    if (
        tuple(dq.shape) != (n_dirs, hq, seq_len, head_dim)
        or tuple(dk.shape) != (n_dirs, hkv, seq_len, head_dim)
        or tuple(dv.shape) != (n_dirs, hkv, seq_len, head_dim)
    ):
        raise ValueError("Incompatible tangent shapes for tiled_causal_attention_jvp")

    if q.is_cuda and q.dtype == torch.float32 and n_dirs > 0:
        triton_mod = _load_triton_backend()
        if triton_mod is not None and hasattr(triton_mod, "tiled_causal_attention_jvp"):
            return triton_mod.tiled_causal_attention_jvp(q, k, v, dq, dk, dv, scaling=scaling, block_size=block_size)

    g = hq // hkv
    q_g = q.view(hkv, g, seq_len, head_dim)
    dq_g = dq.view(n_dirs, hkv, g, seq_len, head_dim) if n_dirs > 0 else None
    out = torch.empty((hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    dout = torch.empty((n_dirs, hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    triu_full = torch.triu(torch.ones((block_size, block_size), dtype=torch.bool, device=q.device), diagonal=1)
    scale_f = float(scaling)

    for q0 in range(0, seq_len, block_size):
        q1 = min(seq_len, q0 + block_size)
        bq = q1 - q0
        q_pack = q_g[:, :, q0:q1, :].reshape(hkv, g * bq, head_dim)
        k_t = k[:, :q1, :].transpose(1, 2)
        v_pref = v[:, :q1, :]

        scores = torch.bmm(q_pack, k_t)
        scores.mul_(scale_f)
        scores.view(hq, bq, q1)[..., q0:q1].masked_fill_(triu_full[:bq, :bq], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        del scores

        o_pack = torch.bmm(probs, v_pref)
        out[:, q0:q1, :] = o_pack.view(hq, bq, head_dim)

        if dq_g is not None:
            for d_idx in range(n_dirs):
                dq_pack = dq_g[d_idx, :, :, q0:q1, :].reshape(hkv, g * bq, head_dim)
                dk_t = dk[d_idx, :, :q1, :].transpose(1, 2)
                dv_pref = dv[d_idx, :, :q1, :]

                p_dot_s = torch.bmm(dq_pack, k_t)
                p_dot_s.baddbmm_(q_pack, dk_t)
                p_dot_s.mul_(scale_f)
                p_dot_s.mul_(probs)

                do_pack = torch.bmm(probs, dv_pref)
                do_pack.baddbmm_(p_dot_s, v_pref)
                do_pack.addcmul_(o_pack, p_dot_s.sum(dim=-1, keepdim=True), value=-1.0)
                dout[d_idx, :, q0:q1, :] = do_pack.view(hq, bq, head_dim)
                del p_dot_s, do_pack, dq_pack
        del probs, o_pack, q_pack

    return (
        out.transpose(0, 1).contiguous().view(seq_len, hq * head_dim),
        dout.transpose(1, 2).contiguous().view(n_dirs, seq_len, hq * head_dim),
    )


def forward_qwen3_hidden_and_tangents(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prepared: PreparedDirections | Sequence[Mapping[str, torch.Tensor]] | None = None,
    *,
    block_size: int = 256,
    validate_model: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute final Qwen3 hidden states `h [S, H]` and tangents `dh [K, S, H]` in one pass.

    Supports `K=0` (`prepared=None`, empty `PreparedDirections`, or `[]`) with zero
    tangent overhead and bit-for-bit identical primal `h` compared to `K >= 1`.

    Args:
        model: Qwen3 causal LM in FP32 or FP64.
        input_ids: 1D `[S]` or 2D `[1, S]` integer token IDs.
        prepared: `PreparedDirections`, sequence of direction dicts, or `None` (`K=0`).
        block_size: Query tile size for causal GQA attention JVP.
        validate_model: Validate Qwen3 architecture & `PreparedDirections` compatibility
            (callers that validated once at load/prepare time may pass `False` on hot loops).
    """
    import torch
    import torch.nn.functional as F

    _validate_positive_int(block_size, "block_size")
    if validate_model:
        validate_qwen3_model(model)

    if prepared is None:
        u_dirs_list: Sequence[Mapping[str, torch.Tensor]] = ()
    elif isinstance(prepared, PreparedDirections):
        if validate_model:
            check_prepared_compatible(model, prepared)
        u_dirs_list = prepared.tensors
    else:
        u_dirs_list = prepared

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
    n_dirs = len(u_dirs_list)

    def _dl(key: str) -> list[torch.Tensor]:
        return [d[key] for d in u_dirs_list] if n_dirs > 0 else []

    def _db(key: str, bias: torch.Tensor | None) -> list[torch.Tensor] | None:
        if bias is None or n_dirs == 0:
            return None
        return [d[key] for d in u_dirs_list]

    def _stack_dl(key: str) -> torch.Tensor | None:
        return torch.stack([d[key] for d in u_dirs_list], dim=0) if n_dirs > 0 else None

    with torch.no_grad():
        h = F.embedding(ids_long, backbone.embed_tokens.weight)
        dh = (
            torch.stack([F.embedding(ids_long, de) for de in _dl("model.embed_tokens.weight")], dim=0)
            if n_dirs > 0
            else torch.empty((0, seq_len, h.shape[-1]), dtype=h.dtype, device=device)
        )

        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        cos, sin = backbone.rotary_emb(h.unsqueeze(0), pos)
        cos, sin = cos.to(dtype=h.dtype), sin.to(dtype=h.dtype)
        cos4, sin4 = (cos.unsqueeze(0), sin.unsqueeze(0)) if n_dirs > 0 else (None, None)

        for li, layer in enumerate(backbone.layers):
            prefix = f"model.layers.{li}"
            attn, mlp = layer.self_attn, layer.mlp

            xn, dxn = _rmsnorm_jvp(
                h,
                dh,
                layer.input_layernorm.weight,
                _stack_dl(f"{prefix}.input_layernorm.weight"),
                layer.input_layernorm.variance_epsilon,
            )
            ql, dql = _linear_jvp(
                xn,
                dxn,
                attn.q_proj.weight,
                _dl(f"{prefix}.self_attn.q_proj.weight"),
                attn.q_proj.bias,
                _db(f"{prefix}.self_attn.q_proj.bias", attn.q_proj.bias),
            )
            kl, dkl = _linear_jvp(
                xn,
                dxn,
                attn.k_proj.weight,
                _dl(f"{prefix}.self_attn.k_proj.weight"),
                attn.k_proj.bias,
                _db(f"{prefix}.self_attn.k_proj.bias", attn.k_proj.bias),
            )
            vl, dvl = _linear_jvp(
                xn,
                dxn,
                attn.v_proj.weight,
                _dl(f"{prefix}.self_attn.v_proj.weight"),
                attn.v_proj.bias,
                _db(f"{prefix}.self_attn.v_proj.bias", attn.v_proj.bias),
            )
            del xn, dxn

            hd = int(attn.head_dim)
            hq, hkv = int(ql.shape[-1]) // hd, int(kl.shape[-1]) // hd
            qn, dqn = _rmsnorm_jvp(
                ql.view(seq_len, hq, hd),
                dql.view(n_dirs, seq_len, hq, hd),
                attn.q_norm.weight,
                _stack_dl(f"{prefix}.self_attn.q_norm.weight"),
                attn.q_norm.variance_epsilon,
            )
            kn, dkn = _rmsnorm_jvp(
                kl.view(seq_len, hkv, hd),
                dkl.view(n_dirs, seq_len, hkv, hd),
                attn.k_norm.weight,
                _stack_dl(f"{prefix}.self_attn.k_norm.weight"),
                attn.k_norm.variance_epsilon,
            )
            del ql, dql, kl, dkl

            qh = qn.transpose(0, 1)
            kh = kn.transpose(0, 1)
            vh = vl.view(seq_len, hkv, hd).transpose(0, 1).contiguous()
            q_rope = (qh * cos + _rotate_half(qh) * sin).contiguous()
            k_rope = (kh * cos + _rotate_half(kh) * sin).contiguous()

            if n_dirs > 0:
                assert cos4 is not None and sin4 is not None
                dqh = dqn.transpose(1, 2)
                dkh = dkn.transpose(1, 2)
                dvh = dvl.view(n_dirs, seq_len, hkv, hd).transpose(1, 2).contiguous()
                dq_rope = (dqh * cos4 + _rotate_half(dqh) * sin4).contiguous()
                dk_rope = (dkh * cos4 + _rotate_half(dkh) * sin4).contiguous()
                del dqh, dkh
            else:
                dq_rope = torch.empty((0, hq, seq_len, hd), dtype=h.dtype, device=device)
                dk_rope = torch.empty((0, hkv, seq_len, hd), dtype=h.dtype, device=device)
                dvh = torch.empty((0, hkv, seq_len, hd), dtype=h.dtype, device=device)
            del qn, dqn, kn, dkn, vl, dvl, qh, kh

            ao, dao = tiled_causal_attention_jvp(
                q_rope,
                k_rope,
                vh,
                dq_rope,
                dk_rope,
                dvh,
                scaling=float(attn.scaling),
                block_size=block_size,
            )
            del q_rope, k_rope, vh, dq_rope, dk_rope, dvh

            oo, doo = _linear_jvp(
                ao,
                dao,
                attn.o_proj.weight,
                _dl(f"{prefix}.self_attn.o_proj.weight"),
                attn.o_proj.bias,
                _db(f"{prefix}.self_attn.o_proj.bias", attn.o_proj.bias),
            )
            h = h + oo
            if n_dirs > 0:
                dh = dh + doo
            del ao, dao, oo, doo

            mi, dmi = _rmsnorm_jvp(
                h,
                dh,
                layer.post_attention_layernorm.weight,
                _stack_dl(f"{prefix}.post_attention_layernorm.weight"),
                layer.post_attention_layernorm.variance_epsilon,
            )
            gt, dgt = _linear_jvp(
                mi,
                dmi,
                mlp.gate_proj.weight,
                _dl(f"{prefix}.mlp.gate_proj.weight"),
                mlp.gate_proj.bias,
                _db(f"{prefix}.mlp.gate_proj.bias", mlp.gate_proj.bias),
            )
            up, dup = _linear_jvp(
                mi,
                dmi,
                mlp.up_proj.weight,
                _dl(f"{prefix}.mlp.up_proj.weight"),
                mlp.up_proj.bias,
                _db(f"{prefix}.mlp.up_proj.bias", mlp.up_proj.bias),
            )
            del mi, dmi

            sig = torch.sigmoid(gt)
            silu_g = gt * sig
            mid = silu_g * up
            if n_dirs > 0:
                silu_p = sig * (1.0 + gt * (1.0 - sig))
                dmid = (silu_p.unsqueeze(0) * dgt) * up.unsqueeze(0) + silu_g.unsqueeze(0) * dup
                del silu_p
            else:
                dmid = torch.empty((0, seq_len, mid.shape[-1]), dtype=mid.dtype, device=device)
            del gt, dgt, up, dup, sig, silu_g

            mo, dmo = _linear_jvp(
                mid,
                dmid,
                mlp.down_proj.weight,
                _dl(f"{prefix}.mlp.down_proj.weight"),
                mlp.down_proj.bias,
                _db(f"{prefix}.mlp.down_proj.bias", mlp.down_proj.bias),
            )
            h = h + mo
            if n_dirs > 0:
                dh = dh + dmo
            del mid, dmid, mo, dmo

        return _rmsnorm_jvp(
            h,
            dh,
            backbone.norm.weight,
            _stack_dl("model.norm.weight"),
            backbone.norm.variance_epsilon,
        )


__all__ = [
    "PreparedDirections",
    "check_prepared_compatible",
    "forward_qwen3_hidden_and_tangents",
    "has_triton_jvp_kernels",
    "hash_direction_dict",
    "prepare_directions",
    "reset_triton_backend_cache",
    "tiled_causal_attention_jvp",
    "validate_qwen3_model",
]
