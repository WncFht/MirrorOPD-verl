# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Hidden-state caches with explicit model/trajectory identity, never file hashes.

Old tensor-only caches are left untouched. A new namespace stores the actual
input IDs alongside the tensor, so a reused ID cannot silently select a stale
prefix. Model paths must identify immutable weights; callers loading a new
checkpoint must use that checkpoint's path.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import quote

from examples.mirroropd import paths
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint

FIELDS = ("source", "id", "replicate", "seed", "generation_seed", "generation_checkpoint", "generation_arm")
_UNSET = object()
_HF_WEIGHT_MARKERS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
_DTYPE_ALIASES = {
    "bf16": ("torch.bfloat16", "bf16"),
    "bfloat16": ("torch.bfloat16", "bf16"),
    "torch.bfloat16": ("torch.bfloat16", "bf16"),
    "fp32": ("torch.float32", "fp32"),
    "float32": ("torch.float32", "fp32"),
    "torch.float32": ("torch.float32", "fp32"),
    "fp64": ("torch.float64", "fp64"),
    "float64": ("torch.float64", "fp64"),
    "torch.float64": ("torch.float64", "fp64"),
    "fp16": ("torch.float16", "fp16"),
    "float16": ("torch.float16", "fp16"),
    "torch.float16": ("torch.float16", "fp16"),
}
_ATTN_TAGS = {
    "flash_attention_2": "fa2",
    "mirror_efficient_fp32": "efficient-fp32",
    "mirror_packed_fp32": "packed-fp32",
    "sdpa": "sdpa",
    "eager": "eager",
}


def _normalize_parameter_dtype(parameter_dtype: Any) -> tuple[str, str]:
    raw = str(parameter_dtype).strip()
    mapped = _DTYPE_ALIASES.get(raw.lower())
    if mapped is not None:
        return mapped
    short = raw.removeprefix("torch.").lower() or "unknown"
    return raw, short


def _derive_hidden_protocol(parameter_dtype: Any, attention: str | None) -> str:
    _, dtype_tag = _normalize_parameter_dtype(parameter_dtype)
    attn_raw = "" if attention is None else str(attention).strip().lower()
    if not attn_raw:
        return f"native-{dtype_tag}-backbone-v1"
    attn_tag = _ATTN_TAGS.get(attn_raw, attn_raw.replace("_", "-"))
    return f"native-{dtype_tag}-{attn_tag}-backbone-v1"


def _compute_disk_weight_digest(resolved_path: Path) -> str | None:
    """Compute a content-derived weight digest for an on-disk checkpoint, or ``None`` if absent."""
    if resolved_path.is_dir():
        has_hf_weights = (resolved_path / "config.json").is_file() and any(
            (resolved_path / marker).is_file() for marker in _HF_WEIGHT_MARKERS
        )
        if has_hf_weights:
            from verl.experimental.rollout_policy.identity import checkpoint_identity

            return str(checkpoint_identity(resolved_path))

        weight_files = sorted(
            p
            for p in resolved_path.rglob("*")
            if p.is_file() and (p.name == "config.json" or p.suffix in {".safetensors", ".bin", ".pt"})
        )
        if weight_files:
            manifest = [[p.relative_to(resolved_path).as_posix(), file_hash(p)] for p in weight_files]
            return fingerprint(manifest)

    if resolved_path.is_file():
        return str(file_hash(resolved_path))
    return None


def _hash_live_model_parameters(model: Any, resolved_path: Path) -> str:
    import torch

    live_params = sorted(model.named_parameters(), key=lambda kv: kv[0])
    if not live_params:
        raise ValueError(
            f"Cannot compute weight_digest for model with no parameters and no disk weights: {resolved_path}"
        )
    digest = hashlib.sha256()
    for name, param in live_params:
        tensor = param.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(b"\0")
        if tensor.numel() > 0:
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _compute_model_weight_digest(model: Any, resolved_path: Path) -> str:
    """Compute a content-derived weight digest for disk checkpoints, mutated models, or synthetic models."""
    if bool(getattr(model, "_mirroropd_weight_dirty", False)):
        override = getattr(model, "_mirroropd_weight_digest", None)
        if isinstance(override, str) and override:
            return override
        return _hash_live_model_parameters(model, resolved_path)

    disk_digest = _compute_disk_weight_digest(resolved_path)
    if disk_digest is not None:
        return disk_digest
    return _hash_live_model_parameters(model, resolved_path)


def model_identity_from_path(
    path: str | os.PathLike[str],
    *,
    parameter_dtype: Any = "torch.bfloat16",
    attention: str | None = None,
    hidden_protocol: str | None = None,
    model_type: str | None = None,
) -> dict[str, Any]:
    """Compute model identity strictly on CPU/disk without instantiating weights on CUDA."""
    raw_path = str(path)
    if not raw_path:
        raise ValueError("Cached models require an explicit immutable model/checkpoint path")
    resolved_path = Path(raw_path).expanduser().resolve()
    weight_digest = _compute_disk_weight_digest(resolved_path)
    if weight_digest is None:
        raise FileNotFoundError(f"No weight files found at checkpoint path: {resolved_path}")

    resolved_model_type = model_type
    if resolved_model_type is None:
        cfg_file = resolved_path / "config.json" if resolved_path.is_dir() else resolved_path.parent / "config.json"
        if cfg_file.is_file():
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(cfg_data, Mapping):
                resolved_model_type = cfg_data.get("model_type")

    dtype_str, _ = _normalize_parameter_dtype(parameter_dtype)
    protocol = _derive_hidden_protocol(dtype_str, attention) if hidden_protocol is None else str(hidden_protocol)
    return {
        "path": str(resolved_path),
        "weight_digest": weight_digest,
        "model_type": resolved_model_type,
        "parameter_dtype": dtype_str,
        "attention": attention,
        "hidden_protocol": protocol,
    }


def model_identity(model) -> dict:
    config = model.config
    path = str(getattr(config, "_name_or_path", ""))
    if not path:
        raise ValueError("Cached models require an explicit immutable model/checkpoint path")
    resolved_path = Path(path).expanduser().resolve()
    param_dtype, _ = _normalize_parameter_dtype(next(model.parameters()).dtype)
    attn = getattr(config, "_attn_implementation", None)
    return {
        "path": str(resolved_path),
        "weight_digest": _compute_model_weight_digest(model, resolved_path),
        "model_type": config.model_type,
        "parameter_dtype": param_dtype,
        "attention": attn,
        "hidden_protocol": _derive_hidden_protocol(param_dtype, attn),
    }


def trajectory_identity(row) -> dict:
    if not row.get("prompt_ids") or not row.get("response_ids"):
        raise ValueError("A trajectory must contain nonempty prompt and response token IDs")
    return {key: row.get(key) for key in FIELDS} | {
        "prompt_ids": list(row["prompt_ids"]),
        "response_ids": list(row["response_ids"]),
    }


class HiddenCache:
    """Cache one frozen model's response-aligned hidden states on CPU."""

    def __init__(self, root: Path, namespace: str, model: dict):
        self.root = Path(root) / "validated-hidden-v1" / quote(str(namespace), safe="")
        self.model = model

    def path(self, row) -> Path:
        parts = [f"{key}={quote(str(row.get(key)), safe='')}" for key in FIELDS]
        return self.root.joinpath(*parts, "hidden.pt")

    def load(self, row):
        import torch

        payload = torch.load(self.path(row), map_location="cpu", weights_only=True)
        expected = {"model": self.model, "trajectory": trajectory_identity(row)}
        if not isinstance(payload, dict) or payload.get("identity") != expected:
            raise ValueError(
                f"Hidden cache identity mismatch: {self.path(row)}; use a separate cache for changed inputs/models"
            )
        hidden = payload["hidden"]
        if hidden.ndim != 2 or len(hidden) != len(row["response_ids"]):
            raise ValueError(f"Invalid response-aligned hidden shape: {self.path(row)}")
        return hidden

    def get(self, row, compute):
        import torch

        trajectory = trajectory_identity(row)
        path = self.path(row)
        if path.exists():
            return self.load(row)
        hidden = compute().detach().cpu()
        if hidden.ndim != 2 or len(hidden) != len(row["response_ids"]):
            raise ValueError("Computed hidden states do not match response token count")
        payload = {"identity": {"model": self.model, "trajectory": trajectory}, "hidden": hidden}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, prefix="hidden.", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return hidden


def _validate_bank_hidden(hidden: Any, lengths: Sequence[int]):
    import torch

    expected_total = sum(lengths)
    if isinstance(hidden, torch.Tensor):
        tensor = hidden.detach().cpu()
        if tensor.ndim != 2 or int(tensor.shape[0]) != expected_total:
            raise ValueError(
                f"Invalid bank hidden shape {tuple(tensor.shape)}; expected ({expected_total}, hidden_dim)"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError("Bank hidden tensor contains non-finite values")
        return tensor

    if isinstance(hidden, list | tuple):
        if len(hidden) != len(lengths):
            raise ValueError(f"Bank hidden list length {len(hidden)} does not match lengths count {len(lengths)}")
        tensors = []
        hidden_dim: int | None = None
        for idx, (entry, expected_rows) in enumerate(zip(hidden, lengths, strict=True)):
            if not isinstance(entry, torch.Tensor):
                raise ValueError(f"Bank hidden entry {idx} must be a torch.Tensor, got {type(entry).__name__}")
            tensor = entry.detach().cpu()
            if tensor.ndim != 2 or int(tensor.shape[0]) != expected_rows:
                raise ValueError(
                    f"Invalid bank hidden entry {idx} shape {tuple(tensor.shape)}; "
                    f"expected ({expected_rows}, hidden_dim)"
                )
            if hidden_dim is None:
                hidden_dim = int(tensor.shape[1])
            elif int(tensor.shape[1]) != hidden_dim:
                raise ValueError(f"Inconsistent hidden_dim at entry {idx}: {int(tensor.shape[1])} != {hidden_dim}")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Bank hidden entry {idx} contains non-finite values")
            tensors.append(tensor)
        return tensors

    raise ValueError(f"Bank hidden must be a 2D torch.Tensor or sequence of 2D tensors, got {type(hidden).__name__}")


class BankHiddenCache:
    """Cache frozen-model bank-level hidden states under ``tmp_root()/research-cache`` (never ``analyses/``)."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        namespace: str = "teacher",
        model: Mapping[str, Any] | None = None,
        *,
        hidden_protocol: str | None = None,
        pack_cap: int | None = None,
    ) -> None:
        if not isinstance(namespace, str) or not namespace:
            raise ValueError(f"BankHiddenCache requires a nonempty namespace, got {namespace!r}")
        if not isinstance(model, Mapping) or not model:
            raise ValueError("BankHiddenCache requires a nonempty model identity mapping")

        base_root = (paths.tmp_root() / "research-cache") if root is None else Path(root)
        resolved_root = base_root.expanduser().resolve()
        analyses = paths.analyses_root().resolve()
        if resolved_root.is_relative_to(analyses):
            raise ValueError(f"BankHiddenCache root must not reside inside analyses_root ({analyses}): {resolved_root}")

        self.base_root = resolved_root
        self.root = resolved_root / "validated-bank-hidden-v1" / quote(namespace, safe="")
        self.namespace = namespace
        self.model = dict(model)
        self.hidden_protocol = (
            str(self.model.get("hidden_protocol", "packed-fa2-bf16-v1"))
            if hidden_protocol is None
            else str(hidden_protocol)
        )
        self.pack_cap = pack_cap

    def identity(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ) -> dict[str, Any]:
        if not isinstance(bank_key, str) or not bank_key:
            raise ValueError(f"bank_key must be a nonempty string, got {bank_key!r}")
        if not isinstance(bank_sha256, str) or not bank_sha256:
            raise ValueError(f"bank_sha256 must be a nonempty string, got {bank_sha256!r}")
        q_list = list(q_ids)
        len_list = list(lengths)
        if not q_list or len(q_list) != len(len_list):
            raise ValueError("q_ids and lengths must be nonempty and have equal length")
        normalized_lengths: list[int] = []
        for entry in len_list:
            if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                raise ValueError(f"lengths must contain non-negative integers, got {entry!r}")
            normalized_lengths.append(entry)
        protocol = self.hidden_protocol if hidden_protocol is None else str(hidden_protocol)
        cap = self.pack_cap if pack_cap is _UNSET else pack_cap
        return {
            "model_identity": self.model,
            "hidden_protocol": protocol,
            "pack_cap": cap,
            "bank_key": bank_key,
            "bank_sha256": bank_sha256,
            "q_ids": q_list,
            "lengths": normalized_lengths,
        }

    def cache_key(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ) -> str:
        ident = self.identity(
            bank_key,
            bank_sha256,
            q_ids,
            lengths,
            hidden_protocol=hidden_protocol,
            pack_cap=pack_cap,
        )
        return fingerprint(ident)

    def path(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ) -> Path:
        digest = self.cache_key(
            bank_key,
            bank_sha256,
            q_ids,
            lengths,
            hidden_protocol=hidden_protocol,
            pack_cap=pack_cap,
        )
        return self.root / f"{quote(bank_key, safe='')}__{digest[:16]}.pt"

    def _write_bank(self, ident: dict[str, Any], hidden: Any) -> tuple[Path, Any]:
        import torch

        validated = _validate_bank_hidden(hidden, ident["lengths"])
        target = self.root / f"{quote(ident['bank_key'], safe='')}__{fingerprint(ident)[:16]}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"identity": ident, "hidden": validated}
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(
                dir=target.parent,
                prefix="bank-hidden.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
            torch.save(payload, temporary)
            temporary.replace(target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return target, validated

    def put(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        hidden: Any,
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ) -> Path:
        ident = self.identity(
            bank_key,
            bank_sha256,
            q_ids,
            lengths,
            hidden_protocol=hidden_protocol,
            pack_cap=pack_cap,
        )
        target, _ = self._write_bank(ident, hidden)
        return target

    def load(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ):
        import torch

        expected = self.identity(
            bank_key,
            bank_sha256,
            q_ids,
            lengths,
            hidden_protocol=hidden_protocol,
            pack_cap=pack_cap,
        )
        target = self.root / f"{quote(bank_key, safe='')}__{fingerprint(expected)[:16]}.pt"
        payload = torch.load(target, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("identity") != expected:
            raise ValueError(
                f"Bank hidden cache identity mismatch: {target}; use a separate cache key for changed inputs/models"
            )
        return _validate_bank_hidden(payload.get("hidden"), expected["lengths"])

    def get(
        self,
        bank_key: str,
        bank_sha256: str,
        q_ids: Sequence[Any],
        lengths: Sequence[int],
        compute: Callable[[], Any],
        *,
        hidden_protocol: str | None = None,
        pack_cap: Any = _UNSET,
    ):
        ident = self.identity(
            bank_key,
            bank_sha256,
            q_ids,
            lengths,
            hidden_protocol=hidden_protocol,
            pack_cap=pack_cap,
        )
        target = self.root / f"{quote(bank_key, safe='')}__{fingerprint(ident)[:16]}.pt"
        if target.exists():
            return self.load(
                bank_key,
                bank_sha256,
                q_ids,
                lengths,
                hidden_protocol=hidden_protocol,
                pack_cap=pack_cap,
            )
        _, validated = self._write_bank(ident, compute())
        return validated
