# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone vLLM worker extension with lazy runtime imports and verified weight reload.

This module MUST stay pure-stdlib at top level (safe under ``python3 -S``) and MUST NOT
subclass ``vLLMColocateWorkerExtension`` so CPU-only CI never triggers ``VLLMHijack``
or accelerator side effects on import.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

from examples.mirroropd.research.backends.params import assert_tied_head_consistent

ARITHMETIC_MODES: dict[str, dict[str, Any]] = {
    "ieee": {
        "allow_tf32": False,
        "matmul_precision": "highest",
        "triton_f32_default": "ieee",
        "vllm_matmul_precision": "highest",
    },
    "tf32": {
        "allow_tf32": True,
        "matmul_precision": "high",
        "triton_f32_default": "tf32",
        "vllm_matmul_precision": "high",
    },
}

_LARGE_TENSOR_NUMEL = 16_000_000


def normalize_arithmetic(arithmetic: str) -> str:
    """Validate and normalize an arithmetic mode name (``'ieee'`` or ``'tf32'``)."""
    if not isinstance(arithmetic, str):
        raise ValueError(f"Expected arithmetic mode in {sorted(ARITHMETIC_MODES)}, got {arithmetic!r}")
    mode = arithmetic.strip().lower()
    if mode not in ARITHMETIC_MODES:
        raise ValueError(f"Unsupported arithmetic mode {arithmetic!r}; expected one of {sorted(ARITHMETIC_MODES)}")
    return mode


def _parse_torch_dtype(expected_dtype_str: str) -> Any:
    import torch

    norm = str(expected_dtype_str).strip().lower()
    if norm in {"fp32", "float32", "torch.float32"}:
        return torch.float32
    if norm in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if norm in {"fp16", "float16", "torch.float16"}:
        return torch.float16
    raise ValueError(f"Unsupported dtype string: {expected_dtype_str!r}")


def select_weight_sample_keys(keys: Sequence[str]) -> list[str]:
    """Select canonical cross-layer verification probe keys (embed, early/mid/late attn+mlp, norm)."""
    key_set = set(keys)
    layer_indices = sorted(
        {
            int(parts[2])
            for key in keys
            if key.startswith("model.layers.") and len(parts := key.split(".")) > 2 and parts[2].isdigit()
        }
    )
    probe_layers = (
        sorted({layer_indices[0], layer_indices[len(layer_indices) // 2], layer_indices[-1]}) if layer_indices else []
    )
    candidates = ["model.embed_tokens.weight"]
    for li in probe_layers:
        candidates.extend(
            [
                f"model.layers.{li}.self_attn.q_proj.weight",
                f"model.layers.{li}.self_attn.k_proj.weight",
                f"model.layers.{li}.self_attn.v_proj.weight",
                f"model.layers.{li}.mlp.gate_proj.weight",
                f"model.layers.{li}.mlp.up_proj.weight",
                f"model.layers.{li}.mlp.down_proj.weight",
            ]
        )
    candidates.append("model.norm.weight")
    chosen = [sk for sk in candidates if sk in key_set]
    return chosen if chosen else ([keys[0]] if keys else [])


def read_safetensors_head_slice(fh: Any, key: str, *, n: int = 8) -> Any:
    """Read only the first ``n`` flattened elements of ``key`` via ``safe_open.get_slice``."""
    sl = fh.get_slice(key)
    shape = tuple(sl.get_shape())
    if len(shape) == 0:
        return fh.get_tensor(key).reshape(-1)[:n]
    if len(shape) == 1:
        return sl[: min(n, shape[0])].reshape(-1)
    row_elems = math.prod(shape[1:])
    if row_elems == 0:
        return sl[:0].reshape(-1)
    n_rows = min(shape[0], (n + row_elems - 1) // row_elems)
    if n_rows == 1 and len(shape) == 2:
        return sl[0, : min(n, shape[1])].reshape(-1)
    return sl[:n_rows].reshape(-1)[:n]


def extract_model_weight_sample(
    model: Any,
    hf_key: str,
    *,
    n: int = 8,
    params_map: Mapping[str, Any] | None = None,
) -> Any:
    """Locate the first ``n`` flattened elements of an HF weight key inside a vLLM model."""
    params = params_map if params_map is not None else dict(model.named_parameters(remove_duplicate=False))
    if hf_key in params:
        return params[hf_key].detach().reshape(-1)[:n].cpu()

    for kind in ("weight", "bias"):
        for proj, idx in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
            suffix = f".{proj}.{kind}"
            if hf_key.endswith(suffix):
                packed_key = hf_key[: -len(suffix)] + f".qkv_proj.{kind}"
                if packed_key in params:
                    tensor = params[packed_key].detach()
                    cfg = getattr(model, "config", None)
                    if cfg is None:
                        return None
                    head_dim = getattr(cfg, "head_dim", None)
                    if head_dim is None:
                        head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
                    q_rows = int(cfg.num_attention_heads) * int(head_dim)
                    kv_rows = int(cfg.num_key_value_heads) * int(head_dim)
                    offsets = (0, q_rows, q_rows + kv_rows)
                    lengths = (q_rows, kv_rows, kv_rows)
                    return tensor[offsets[idx] : offsets[idx] + lengths[idx]].reshape(-1)[:n].cpu()

        for proj, idx in (("gate_proj", 0), ("up_proj", 1)):
            suffix = f".{proj}.{kind}"
            if hf_key.endswith(suffix):
                packed_key = hf_key[: -len(suffix)] + f".gate_up_proj.{kind}"
                if packed_key in params:
                    tensor = params[packed_key].detach()
                    half = tensor.shape[0] // 2
                    sliced = tensor[:half] if idx == 0 else tensor[half:]
                    return sliced.reshape(-1)[:n].cpu()

    return None


def linear_combine_cast_cpu(
    base_tensor: Any,
    delta_tensor: Any | None,
    scale: float,
    target_dtype: Any,
) -> Any:
    """Independent CPU FP64 reference for ``cast(base + scale * delta, target_dtype)``."""
    import torch

    s = float(scale)
    if delta_tensor is not None and s != 0.0:
        combined = base_tensor.to(device="cpu", dtype=torch.float64) + s * delta_tensor.to(
            device="cpu", dtype=torch.float64
        )
        return combined.to(dtype=target_dtype).contiguous()
    return base_tensor.to(device="cpu", dtype=target_dtype).contiguous()


def _row_chunked_linear_combine(
    base_tensor: Any,
    delta_tensor: Any | None,
    scale: float,
    target_dtype: Any,
    *,
    row_chunk_size: int = 8192,
    compute_device: Any = None,
) -> Any:
    """Compute ``base + scale * delta`` in FP64 on ``compute_device`` with VRAM-safe CPU fallback."""
    import torch

    dev = compute_device if compute_device is not None else torch.device("cpu")
    s = float(scale)
    elem_bytes = torch.empty((), dtype=target_dtype).element_size()
    out_bytes = int(base_tensor.numel()) * elem_bytes
    vram_headroom = 512 * 1024 * 1024

    if delta_tensor is None or s == 0.0:
        if dev.type == "cuda" and base_tensor.numel() > _LARGE_TENSOR_NUMEL:
            if int(torch.cuda.mem_get_info(dev)[0]) < out_bytes + vram_headroom:
                dev = torch.device("cpu")
        return base_tensor.to(device=dev, dtype=target_dtype).contiguous()

    if base_tensor.shape != delta_tensor.shape:
        raise ValueError(f"Base/delta shape mismatch: {tuple(base_tensor.shape)} vs {tuple(delta_tensor.shape)}")

    with torch.no_grad():
        if base_tensor.ndim >= 2 and base_tensor.numel() > _LARGE_TENSOR_NUMEL and row_chunk_size > 0:
            rows = int(base_tensor.shape[0])
            step = max(1, int(row_chunk_size))
            if dev.type == "cuda":
                chunk_rows = min(rows, step)
                row_cols = int(base_tensor.numel()) // max(1, rows)
                chunk_bytes = chunk_rows * row_cols * 8
                if int(torch.cuda.mem_get_info(dev)[0]) < out_bytes + 3 * chunk_bytes + vram_headroom:
                    dev = torch.device("cpu")
            out = torch.empty(base_tensor.shape, dtype=target_dtype, device=dev)
            for r0 in range(0, rows, step):
                r1 = min(rows, r0 + step)
                b_chunk = base_tensor[r0:r1].to(device=dev, dtype=torch.float64)
                d_chunk = delta_tensor[r0:r1].to(device=dev, dtype=torch.float64)
                out[r0:r1].copy_((b_chunk + s * d_chunk).to(dtype=target_dtype))
                del b_chunk, d_chunk
            return out
        b_f64 = base_tensor.to(device=dev, dtype=torch.float64)
        d_f64 = delta_tensor.to(device=dev, dtype=torch.float64)
        return (b_f64 + s * d_f64).to(dtype=target_dtype).contiguous()


def _check_tied_pointers(model: Any) -> tuple[bool, bool]:
    """Return ``(tie_word_embeddings, tied_ptr_equal)`` for a model."""
    return assert_tied_head_consistent(model, raise_on_mismatch=False, allow_missing=True)


def derive_expected_hf_keys_from_model(
    model: Any,
    tied_aliases: Sequence[str] | set[str] = (),
    *,
    tie_word_embeddings: bool = False,
) -> tuple[set[str], dict[str, tuple[str, ...]]]:
    """Independently derive expected HF weight keys and packed subprojections from live model parameters.

    Expands vLLM packed projections:
      - ``*.qkv_proj.{weight,bias}`` -> ``{q_proj, k_proj, v_proj}``
      - ``*.gate_up_proj.{weight,bias}`` -> ``{gate_proj, up_proj}``
    while retaining all other parameters verbatim (excluding tied ``lm_head.weight`` / tied aliases).
    """
    tied_set = set(tied_aliases)
    expected_hf_keys: set[str] = set()
    packed_subprojections: dict[str, tuple[str, ...]] = {}

    for name, _ in model.named_parameters(remove_duplicate=True):
        if name in tied_set or (tie_word_embeddings and name == "lm_head.weight"):
            continue
        if name.endswith(".qkv_proj.weight"):
            prefix = name[: -len(".qkv_proj.weight")]
            subs = (f"{prefix}.q_proj.weight", f"{prefix}.k_proj.weight", f"{prefix}.v_proj.weight")
            packed_subprojections[name] = subs
            expected_hf_keys.update(subs)
        elif name.endswith(".qkv_proj.bias"):
            prefix = name[: -len(".qkv_proj.bias")]
            subs = (f"{prefix}.q_proj.bias", f"{prefix}.k_proj.bias", f"{prefix}.v_proj.bias")
            packed_subprojections[name] = subs
            expected_hf_keys.update(subs)
        elif name.endswith(".gate_up_proj.weight"):
            prefix = name[: -len(".gate_up_proj.weight")]
            subs = (f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight")
            packed_subprojections[name] = subs
            expected_hf_keys.update(subs)
        elif name.endswith(".gate_up_proj.bias"):
            prefix = name[: -len(".gate_up_proj.bias")]
            subs = (f"{prefix}.gate_proj.bias", f"{prefix}.up_proj.bias")
            packed_subprojections[name] = subs
            expected_hf_keys.update(subs)
        else:
            expected_hf_keys.add(name)

    return expected_hf_keys, packed_subprojections


class ResearchVLLMWorkerExtension:
    """Standalone vLLM worker extension for research rollouts with lazy runtime imports."""

    def _target_model(self) -> Any:
        return self.model_runner.model

    def apply_legal_vocab_mask(
        self,
        legal_vocab_size: int | None = None,
        *,
        legal_token_ids: Sequence[int] | None = None,
        banned_token_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Mask out-of-vocab and banned logits lazily via ``verl`` ``monkey_patch_compute_logits``."""
        from verl.workers.rollout.vllm_rollout.utils import monkey_patch_compute_logits

        if legal_token_ids is not None:
            resolved_legal = sorted({int(tid) for tid in legal_token_ids})
            if not resolved_legal or resolved_legal[0] < 0:
                raise ValueError("legal_token_ids must be a non-empty sequence of non-negative integers")
        elif legal_vocab_size is not None:
            if isinstance(legal_vocab_size, bool) or not isinstance(legal_vocab_size, int) or legal_vocab_size <= 0:
                raise ValueError(f"legal_vocab_size must be a positive integer, got {legal_vocab_size!r}")
            resolved_legal = list(range(legal_vocab_size))
        else:
            raise ValueError("Must specify either legal_vocab_size or legal_token_ids")

        banned = sorted({int(tid) for tid in (banned_token_ids or ())})
        effective_legal = sorted(set(resolved_legal) - set(banned))
        sig = (tuple(resolved_legal), tuple(banned))

        model = self._target_model()
        if hasattr(model, "_mirroropd_original_compute_logits"):
            if getattr(model, "_mirroropd_legal_vocab_mask_sig", None) == sig:
                return {
                    "patched": True,
                    "legal_count": len(effective_legal),
                    "banned_count": len(banned),
                    "legal_vocab_size": legal_vocab_size,
                }
            model.compute_logits = model._mirroropd_original_compute_logits
            delattr(model, "_mirroropd_original_compute_logits")

        monkey_patch_compute_logits(model, resolved_legal, banned_token_ids=banned or None)
        model._mirroropd_legal_vocab_mask_sig = sig
        return {
            "patched": True,
            "legal_count": len(effective_legal),
            "banned_count": len(banned),
            "legal_vocab_size": legal_vocab_size,
        }

    def configure_arithmetic(self, arithmetic: str = "ieee") -> dict[str, Any]:
        """Enforce IEEE FP32 (default) or explicit TF32 ablation flags and verify active state."""
        import torch

        mode = normalize_arithmetic(arithmetic)
        spec = ARITHMETIC_MODES[mode]
        allow_tf32 = bool(spec["allow_tf32"])
        matmul_precision = str(spec["matmul_precision"])
        triton_default = str(spec["triton_f32_default"])
        vllm_matmul_precision = str(spec["vllm_matmul_precision"])

        os.environ["TRITON_F32_DEFAULT"] = triton_default
        os.environ["VLLM_FLOAT32_MATMUL_PRECISION"] = vllm_matmul_precision
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.set_float32_matmul_precision(matmul_precision)

        active = {
            "arithmetic": mode,
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
            "TRITON_F32_DEFAULT": os.environ.get("TRITON_F32_DEFAULT", ""),
            "VLLM_FLOAT32_MATMUL_PRECISION": os.environ.get("VLLM_FLOAT32_MATMUL_PRECISION", ""),
        }
        verified = (
            active["cuda_matmul_allow_tf32"] is allow_tf32
            and active["cudnn_allow_tf32"] is allow_tf32
            and active["float32_matmul_precision"] == matmul_precision
            and active["TRITON_F32_DEFAULT"] == triton_default
            and active["VLLM_FLOAT32_MATMUL_PRECISION"] == vllm_matmul_precision
        )
        if not verified:
            raise RuntimeError(f"Failed to verify {mode!r} arithmetic flags: {active}")
        active["verified"] = True
        return active

    def extract_weight_sample(
        self,
        param_names: Sequence[str] | str,
        *,
        n: int = 8,
    ) -> dict[str, list[float] | None]:
        """Extract first ``n`` float values for each HF parameter name (including packed QKV/gate_up)."""
        model = self._target_model()
        params_map = dict(model.named_parameters(remove_duplicate=False))
        names = [param_names] if isinstance(param_names, str) else list(param_names)
        samples: dict[str, list[float] | None] = {}
        for name in names:
            tensor = extract_model_weight_sample(model, name, n=n, params_map=params_map)
            samples[name] = [float(x) for x in tensor.float().tolist()] if tensor is not None else None
        return samples

    def inspect_tied_aliases(self) -> dict[str, Any]:
        """Inspect tied-embedding aliases lazily via ``verl`` ``tied_embedding_aliases``."""
        from verl.workers.rollout.vllm_rollout.weight_update_utils import tied_embedding_aliases

        model = self._target_model()
        aliases = sorted(tied_embedding_aliases(model))
        tie_enabled, tied_ptr_equal = _check_tied_pointers(model)
        return {
            "aliases": aliases,
            "tie_word_embeddings": tie_enabled,
            "tied_ptr_equal": tied_ptr_equal,
        }

    def verify_loaded_weights(
        self,
        expected_samples: Mapping[str, Sequence[float]],
        expected_dtype_str: str = "float32",
    ) -> dict[str, Any]:
        """Verify parameter dtypes, tied-pointer identity, and bit-exact sample values."""
        import torch

        model = self._target_model()
        expected_dtype = _parse_torch_dtype(expected_dtype_str)
        params_map = dict(model.named_parameters(remove_duplicate=False))
        wrong_dtypes = [
            f"{name}:{param.dtype}"
            for name, param in params_map.items()
            if param.is_floating_point() and param.dtype != expected_dtype
        ]
        _, tied_ok = _check_tied_pointers(model)

        if not isinstance(expected_samples, Mapping) or len(expected_samples) == 0:
            return {
                "ok": False,
                "tied_ok": tied_ok,
                "expected_dtype": str(expected_dtype),
                "wrong_dtypes": wrong_dtypes[:10],
                "checked": [],
                "mismatches": ["empty_expected_samples"],
                "failed_samples": [],
                "max_abs_diff": 0.0,
            }

        checked: list[str] = []
        mismatches: list[str] = []
        failed_samples: list[str] = []
        max_abs_diff = 0.0
        for hf_key, exp_vals in expected_samples.items():
            vals_list = list(exp_vals)
            if not vals_list:
                mismatches.append(f"{hf_key}:empty_sample")
                failed_samples.append(hf_key)
                continue
            got = extract_model_weight_sample(model, hf_key, n=len(vals_list), params_map=params_map)
            if got is None:
                mismatches.append(f"{hf_key}:not_found")
                failed_samples.append(hf_key)
                continue
            exp_t = torch.tensor(vals_list, dtype=torch.float32).to(dtype=expected_dtype)
            if got.dtype != expected_dtype:
                max_diff = float((got.float() - exp_t.float()).abs().max().item())
                max_abs_diff = float("inf") if not math.isfinite(max_diff) else max(max_abs_diff, max_diff)
                mismatches.append(f"{hf_key}:dtype={got.dtype}!=expected({expected_dtype}),max_diff={max_diff:.3e}")
                failed_samples.append(hf_key)
                continue
            if not torch.isfinite(got).all() or not torch.equal(got, exp_t):
                max_diff = float((got.float() - exp_t.float()).abs().max().item())
                max_abs_diff = float("inf") if not math.isfinite(max_diff) else max(max_abs_diff, max_diff)
                mismatches.append(f"{hf_key}:max_diff={max_diff:.3e}")
                failed_samples.append(hf_key)
            else:
                checked.append(hf_key)

        return {
            "ok": bool(
                tied_ok
                and not wrong_dtypes
                and not mismatches
                and len(checked) == len(expected_samples)
                and len(checked) > 0
            ),
            "tied_ok": tied_ok,
            "expected_dtype": str(expected_dtype),
            "wrong_dtypes": wrong_dtypes[:10],
            "checked": checked,
            "mismatches": mismatches,
            "failed_samples": failed_samples,
            "max_abs_diff": max_abs_diff,
        }

    def reload_linear_weights(
        self,
        base_safetensors_path: str | None = None,
        *,
        delta_safetensors_path: str | None = None,
        scale: float = 0.0,
        expected_hf_keys: Sequence[str] | None = None,
        expected_samples: Mapping[str, Sequence[float]] | None = None,
        expected_dtype_str: str = "float32",
        safetensors_path: str | None = None,
        row_chunk_size: int = 8192,
    ) -> dict[str, Any]:
        """Reload ``base + scale * delta`` weights in-place with full key, pointer, tied, and sample verification."""
        import torch
        from safetensors import safe_open

        base_path = base_safetensors_path if base_safetensors_path is not None else safetensors_path
        if not base_path:
            raise ValueError("reload_linear_weights requires base_safetensors_path (or safetensors_path)")

        model = self._target_model()
        target_dtype = _parse_torch_dtype(expected_dtype_str)
        params_before = dict(model.named_parameters(remove_duplicate=False))
        ptrs_before = {name: int(p.data_ptr()) for name, p in params_before.items()}
        dtypes_before = {name: p.dtype for name, p in params_before.items()}
        tied_info_before = self.inspect_tied_aliases()
        tied_aliases = set(tied_info_before["aliases"])

        expected_vllm_params = {name for name, _ in model.named_parameters(remove_duplicate=True)} - tied_aliases
        if tied_info_before["tie_word_embeddings"]:
            expected_vllm_params.discard("lm_head.weight")
        model_expected_hf_keys, packed_subprojections = derive_expected_hf_keys_from_model(
            model,
            tied_aliases,
            tie_word_embeddings=bool(tied_info_before["tie_word_embeddings"]),
        )

        first_param = next(model.parameters(), None)
        compute_device = first_param.device if first_param is not None else None
        s = float(scale)
        use_delta = delta_safetensors_path is not None and s != 0.0

        delivered_hf_keys: set[str] = set()
        ref_samples: dict[str, list[float]] = {}

        with safe_open(str(base_path), framework="pt", device="cpu") as base_fh:
            base_keys = sorted(base_fh.keys())
            if not base_keys:
                raise ValueError(f"Empty base safetensors file: {base_path}")

            delta_fh = safe_open(str(delta_safetensors_path), framework="pt", device="cpu") if use_delta else None
            try:
                if delta_fh is not None:
                    delta_keys = sorted(delta_fh.keys())
                    if set(delta_keys) != set(base_keys):
                        raise KeyError(
                            f"Base/delta safetensors key mismatch: "
                            f"missing_in_delta={sorted(set(base_keys) - set(delta_keys))[:5]}, "
                            f"extra_in_delta={sorted(set(delta_keys) - set(base_keys))[:5]}"
                        )

                explicit_expected = set(expected_hf_keys) if expected_hf_keys is not None else None
                deliverable_keys: list[str] = []
                for key in base_keys:
                    is_tied_lm_head = (
                        key == "lm_head.weight"
                        and "model.embed_tokens.weight" in base_keys
                        and (tied_info_before["tie_word_embeddings"] or key in tied_aliases)
                        and (explicit_expected is None or key not in explicit_expected)
                    )
                    if is_tied_lm_head or (
                        key in tied_aliases and (explicit_expected is None or key not in explicit_expected)
                    ):
                        continue
                    deliverable_keys.append(key)

                if expected_samples is not None:
                    ref_samples = {k: [float(v) for v in vals] for k, vals in expected_samples.items()}
                else:
                    for sk in select_weight_sample_keys(deliverable_keys):
                        base_t = read_safetensors_head_slice(base_fh, sk, n=8)
                        delta_t = read_safetensors_head_slice(delta_fh, sk, n=8) if delta_fh is not None else None
                        # Non-circular reference: compute independently on CPU FP64 from source files.
                        ref_t = linear_combine_cast_cpu(base_t, delta_t, s, target_dtype)
                        ref_samples[sk] = [float(x) for x in ref_t.float().tolist()]

                # Verify every packed QKV / GateUp subprojection slice independently via fast get_slice.
                if expected_samples is None or len(expected_samples) > 0:
                    deliverable_set = set(deliverable_keys)
                    for sub_keys in packed_subprojections.values():
                        for sub_key in sub_keys:
                            if (
                                sub_key in deliverable_set
                                and sub_key not in ref_samples
                                and extract_model_weight_sample(model, sub_key, n=8, params_map=params_before)
                                is not None
                            ):
                                base_t = read_safetensors_head_slice(base_fh, sub_key, n=8)
                                delta_t = (
                                    read_safetensors_head_slice(delta_fh, sub_key, n=8)
                                    if delta_fh is not None
                                    else None
                                )
                                ref_t = linear_combine_cast_cpu(base_t, delta_t, s, target_dtype)
                                ref_samples[sub_key] = [float(x) for x in ref_t.float().tolist()]

                finite_checks: dict[Any, Any] = {}

                def _iter_weights():
                    for key in deliverable_keys:
                        base_t = base_fh.get_tensor(key)
                        delta_t = delta_fh.get_tensor(key) if delta_fh is not None else None
                        weight = _row_chunked_linear_combine(
                            base_t,
                            delta_t,
                            s,
                            target_dtype,
                            row_chunk_size=row_chunk_size,
                            compute_device=compute_device,
                        )
                        del base_t, delta_t
                        w_dev = weight.device
                        is_fin = torch.isfinite(weight).all()
                        prev_fin = finite_checks.get(w_dev)
                        finite_checks[w_dev] = is_fin if prev_fin is None else (prev_fin & is_fin)
                        yield key, weight
                        del weight
                        delivered_hf_keys.add(key)

                loaded = model.load_weights(_iter_weights())
                weights_finite = all(bool(ok_t.item()) for ok_t in finite_checks.values())
            finally:
                if delta_fh is not None and hasattr(delta_fh, "__exit__"):
                    delta_fh.__exit__(None, None, None)

        expected_keys_set = (
            set(expected_hf_keys) | model_expected_hf_keys
            if expected_hf_keys is not None
            else set(model_expected_hf_keys)
        )
        missing_subprojections = sorted(
            sub_key
            for sub_keys in packed_subprojections.values()
            for sub_key in sub_keys
            if sub_key not in delivered_hf_keys
        )
        missing_hf_keys = sorted(expected_keys_set - delivered_hf_keys)
        unexpected_hf_keys = sorted(delivered_hf_keys - expected_keys_set)

        loaded_set = set(loaded) if loaded is not None else set()
        missing_vllm_params = (
            sorted(expected_vllm_params - loaded_set) if loaded is not None else ["<load_weights_returned_none>"]
        )

        ptrs_after = {name: int(p.data_ptr()) for name, p in model.named_parameters(remove_duplicate=False)}
        dtypes_after = {name: p.dtype for name, p in model.named_parameters(remove_duplicate=False)}
        ptr_changed = [name for name, ptr in ptrs_before.items() if ptrs_after.get(name) != ptr]
        dtype_changed = [name for name, dt in dtypes_before.items() if dtypes_after.get(name) != dt]

        tied_info_after = self.inspect_tied_aliases()
        ver = self.verify_loaded_weights(ref_samples, expected_dtype_str=expected_dtype_str)
        all_packed_subkeys = {sub_key for sub_keys in packed_subprojections.values() for sub_key in sub_keys}
        ver["packed_subprojection_samples_verified"] = sum(1 for key in ver["checked"] if key in all_packed_subkeys)
        ver["tied_aliases"] = tied_info_after["aliases"]
        ver["tied_ok"] = bool(ver["tied_ok"] and tied_info_after["tied_ptr_equal"])
        ver["ptr_changed"] = ptr_changed
        ver["dtype_changed"] = dtype_changed
        ver["delivered_hf_keys_count"] = len(delivered_hf_keys)
        ver["expected_hf_keys_count"] = len(expected_keys_set)
        ver["missing_subprojections"] = missing_subprojections
        ver["missing_hf_keys"] = missing_hf_keys
        ver["unexpected_hf_keys"] = unexpected_hf_keys
        ver["missing_vllm_params"] = missing_vllm_params
        ver["weights_finite"] = weights_finite
        ver["n_loaded_vllm_params"] = len(loaded_set)
        ver["n_expected_vllm_params"] = len(expected_vllm_params)
        ver["ok"] = bool(
            ver["ok"]
            and weights_finite
            and not ptr_changed
            and not dtype_changed
            and not missing_subprojections
            and not missing_hf_keys
            and not unexpected_hf_keys
            and not missing_vllm_params
            and delivered_hf_keys == expected_keys_set
        )
        return ver
