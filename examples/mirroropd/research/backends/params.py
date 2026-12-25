# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical FP32 parameter IO, tied-head dedup, streaming safetensors/SVD, and narrow Metric ops.

Design invariants:
- Tied embedding/LM-head deduplication is driven strictly by trusted ``config.json`` or explicit
  ``tie_word_embeddings``: ambiguous standalone weight files/FSDP2 dirs containing both keys without
  config are rejected, conflicting tied aliases are checked in raw/higher precision BEFORE FP32
  casting, and untied heads preserve both keys intact.
- ``checkpoint_fingerprint`` wraps mainline ``checkpoint_identity`` for HF checkpoints and hashes
  all verified shards for FSDP2 checkpoints; memoization occurs ONLY inside an explicit caller-owned
  ``immutable_cache`` keyed by ``(resolved_path, tuple(inventory))`` so file drift is detected.
- ``Metric(d_diag=None)`` is narrow and immutable: validates positive/finite diagonal once at
  construction, caches ``d`` and ``inv_d``, and performs single-pass streaming FP64 reductions with
  inline ``isfinite`` checks. Optimizer moment reading stays cleanly separated from ``Metric``.

Zero third-party imports or CUDA initialization occur at module import time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from examples.mirroropd.launchers import policy
from examples.mirroropd.research.core.artifacts import file_hash

if TYPE_CHECKING:
    import torch

EMBED_KEY = "model.embed_tokens.weight"
LM_HEAD_KEY = "lm_head.weight"
_LARGE_TENSOR_NUMEL = 16_000_000
_DEFAULT_ROW_CHUNK = 8192

__all__ = [
    "OptimizerMoments",
    "Metric",
    "TensorCheckpoint",
    "apply_linear_weights_inplace",
    "assert_tied_head_consistent",
    "checkpoint_fingerprint",
    "classify_param_group",
    "dtensor_local",
    "export_frozen_adam_diag_from_fsdp",
    "gather_fsdp2_dtensor",
    "hash_state_dict",
    "inspect_fsdp_adamw_preconditioner",
    "is_blas_row_major_3d",
    "linear_combine_cast",
    "load_fsdp_optimizer_moments",
    "load_state_dict_f32_cpu",
    "save_state_dict_safetensors_atomic",
    "singular_values",
    "snapshot_weights_cpu",
    "tensor_digest",
    "thin_svd",
    "validate_positive_int",
]


def validate_positive_int(val: Any, name: str) -> int:
    """Validate that ``val`` is a strict positive Python integer (rejecting bool/float)."""
    if type(val) is not int or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def is_blas_row_major_3d(t: torch.Tensor) -> bool:
    """Return True iff 3D tensor ``t`` has a zero-copy BLAS row-major batched layout."""
    if t.ndim != 3:
        return False
    rows, cols = int(t.shape[1]), int(t.shape[2])
    s0, s1, s2 = int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
    return s2 == 1 and s1 >= max(1, cols) and s0 >= s1 * rows


def assert_tied_head_consistent(
    model: Any,
    *,
    raise_on_mismatch: bool = True,
    allow_missing: bool = False,
) -> tuple[bool, bool]:
    """Check tied-embedding storage sharing; returns ``(tie_enabled, ptrs_equal)``."""
    tie_enabled = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
    if not tie_enabled:
        return False, True

    emb_weight = None
    in_emb_fn = getattr(model, "get_input_embeddings", None)
    if callable(in_emb_fn):
        in_emb = in_emb_fn()
        if in_emb is not None and hasattr(in_emb, "weight"):
            emb_weight = in_emb.weight
    if emb_weight is None:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "weight"):
            emb_weight = inner.embed_tokens.weight

    head_weight = None
    out_emb_fn = getattr(model, "get_output_embeddings", None)
    if callable(out_emb_fn):
        out_emb = out_emb_fn()
        if out_emb is not None and hasattr(out_emb, "weight"):
            head_weight = out_emb.weight
    if head_weight is None and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        head_weight = model.lm_head.weight

    if emb_weight is None or head_weight is None:
        if allow_missing:
            return True, True
        if raise_on_mismatch:
            raise RuntimeError("tie_word_embeddings=True but input/output embedding weights do not share storage")
        return True, False

    equal = int(emb_weight.data_ptr()) == int(head_weight.data_ptr())
    if not equal and raise_on_mismatch:
        raise RuntimeError("tie_word_embeddings=True but input/output embedding weights do not share storage")
    return True, equal


def classify_param_group(pname: str) -> tuple[str, str]:
    """Partition a parameter name into module bucket (attn/mlp/norm/emb) and depth bucket."""
    if "embed_tokens" in pname or "lm_head" in pname:
        return "emb", "emb"
    if any(tok in pname for tok in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")):
        mod = "attn"
    elif any(tok in pname for tok in ("gate_proj", "up_proj", "down_proj")):
        mod = "mlp"
    else:
        mod = "norm"
    if "layers." in pname:
        try:
            idx = int(pname.split("layers.")[1].split(".")[0])
            depth = "early" if idx <= 9 else ("mid" if idx <= 18 else "late")
        except (IndexError, ValueError):
            depth = "other"
    else:
        depth = "other"
    return mod, depth


def dtensor_local(tensor: Any) -> torch.Tensor:
    """Return the local tensor backing a PyTorch DTensor, mock DTensor, or plain Tensor."""
    to_local = getattr(tensor, "to_local", None)
    if callable(to_local):
        return to_local()
    if hasattr(tensor, "_local_tensor"):
        return tensor._local_tensor
    return tensor


def gather_fsdp2_dtensor(shards: Sequence[Any], *, param_name: str = "") -> torch.Tensor:
    """Reconstruct a full CPU tensor from verified FSDP2 DTensor (Shard/Replicate) or single plain shard."""
    import torch

    if not shards:
        raise ValueError(f"Empty shard list for {param_name!r}")
    first = shards[0]
    placements = getattr(first, "placements", None)
    if placements:
        if len(placements) != 1:
            raise RuntimeError(f"Unsupported multi-axis DTensor placements for {param_name!r}: {placements}")
        pl = placements[0]
        pl_name = type(pl).__name__
        if pl_name == "Shard" or hasattr(pl, "dim"):
            shard_dim = int(pl.dim)
            locals_list = []
            for rank, shard in enumerate(shards):
                t_pl = getattr(shard, "placements", None)
                if not t_pl or getattr(t_pl[0], "dim", None) != shard_dim:
                    raise RuntimeError(f"Inconsistent Shard dim on rank {rank} for {param_name!r}")
                locals_list.append(dtensor_local(shard).detach().cpu())
            full = torch.cat(locals_list, dim=shard_dim)
            expected_shape = getattr(first, "shape", None)
            if expected_shape is not None and tuple(full.shape) != tuple(expected_shape):
                raise RuntimeError(
                    f"Gathered shape {tuple(full.shape)} != DTensor shape {tuple(expected_shape)} for {param_name!r}"
                )
            return full
        if pl_name == "Replicate":
            ref = dtensor_local(first).detach().cpu()
            for rank, shard in enumerate(shards[1:], start=1):
                cur = dtensor_local(shard).detach().cpu()
                if tuple(cur.shape) != tuple(ref.shape) or not torch.equal(cur, ref):
                    raise RuntimeError(f"Replicated shard mismatch on rank {rank} for {param_name!r}")
            return ref
        raise RuntimeError(f"Unsupported DTensor placement {pl!r} for {param_name!r}")
    if len(shards) == 1:
        return dtensor_local(first).detach().cpu()
    raise RuntimeError(f"Multi-rank shards for {param_name!r} lack DTensor placements metadata")


def _load_torch_shards_parallel(paths: Sequence[Path], *, max_workers: int = 8) -> list[Any]:
    import torch

    path_list = [Path(p) for p in paths]
    if len(path_list) <= 1:
        return [torch.load(p, map_location="cpu", weights_only=False) for p in path_list]
    n_workers = min(len(path_list), max(1, int(max_workers)))
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        return list(executor.map(lambda p: torch.load(p, map_location="cpu", weights_only=False), path_list))


def _discover_fsdp2_shards(directory: Path, prefix: str) -> tuple[list[Path], int]:
    shards = sorted(
        directory.glob(f"{prefix}_world_size_*_rank_*.pt"),
        key=lambda fp: int(fp.stem.split("_rank_")[1]),
    )
    if not shards:
        return [], 0
    worlds = {int(fp.stem.split(f"{prefix}_world_size_")[1].split("_rank_")[0]) for fp in shards}
    if len(worlds) != 1:
        raise RuntimeError(f"Ambiguous FSDP2 {prefix} world sizes under {directory}: {sorted(worlds)}")
    world = worlds.pop()
    ranks = [int(fp.stem.split("_rank_")[1]) for fp in shards]
    if ranks != list(range(world)):
        raise RuntimeError(f"Incomplete FSDP2 {prefix} ranks under {directory}: expected 0..{world - 1}, got {ranks}")
    return shards, world


def _extract_tie_from_config(config: Any) -> bool | None:
    if config is None:
        return None
    if isinstance(config, str | os.PathLike):
        cfg_path = Path(config)
        if cfg_path.is_dir():
            cfg_path = cfg_path / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Config JSON must be an object: {cfg_path}")
        return bool(parsed["tie_word_embeddings"]) if "tie_word_embeddings" in parsed else None
    if isinstance(config, Mapping):
        return bool(config["tie_word_embeddings"]) if "tie_word_embeddings" in config else None
    if hasattr(config, "tie_word_embeddings"):
        return bool(config.tie_word_embeddings)
    raise TypeError(f"Unsupported config type: {type(config).__name__}")


def _resolve_tie_policy(
    path: Path,
    *,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> bool | None:
    cfg_tied = _extract_tie_from_config(config)
    if cfg_tied is None and config is None and path.is_dir():
        for candidate in (
            path / "config.json",
            path / "huggingface" / "config.json",
            path / "actor" / "huggingface" / "config.json",
        ):
            if candidate.is_file():
                cfg_tied = _extract_tie_from_config(candidate)
                break
    if tie_word_embeddings is not None:
        explicit = bool(tie_word_embeddings)
        if cfg_tied is not None and cfg_tied != explicit:
            raise ValueError(
                f"Conflicting tie_word_embeddings={explicit} vs config.tie_word_embeddings={cfg_tied} for {path}"
            )
        return explicit
    return cfg_tied


def _check_and_canonicalize_tied_raw(
    raw_tensors: dict[str, torch.Tensor],
    *,
    tied: bool | None,
    source_desc: str,
) -> dict[str, torch.Tensor]:
    """Validate and canonicalize raw (pre-FP32-cast) tensors according to explicit tie policy."""
    import torch

    has_both = EMBED_KEY in raw_tensors and LM_HEAD_KEY in raw_tensors
    if has_both:
        if tied is None:
            raise ValueError(
                f"Ambiguous checkpoint {source_desc!r} contains both {EMBED_KEY!r} and {LM_HEAD_KEY!r} "
                "without trusted config.json or explicit tie_word_embeddings"
            )
        if tied:
            t_in = raw_tensors[EMBED_KEY]
            t_out = raw_tensors[LM_HEAD_KEY]
            cmp_dtype = (
                torch.float64 if (t_in.dtype == torch.float64 or t_out.dtype == torch.float64) else torch.float32
            )
            if tuple(t_in.shape) != tuple(t_out.shape) or not torch.equal(
                t_in.detach().cpu().to(cmp_dtype), t_out.detach().cpu().to(cmp_dtype)
            ):
                raise ValueError(f"Conflicting tied-head alias in {source_desc!r}: {EMBED_KEY} != {LM_HEAD_KEY}")
            raw_tensors = {k: v for k, v in raw_tensors.items() if k != LM_HEAD_KEY}
    return {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in raw_tensors.items()}


def load_state_dict_f32_cpu(
    path_or_dir: str | Path,
    *,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Load canonical FP32 CPU state_dict from single safetensors, sharded HF dir, or FSDP2 dir."""
    from safetensors import safe_open

    path = Path(path_or_dir).expanduser()
    tied = _resolve_tie_policy(path, config=config, tie_word_embeddings=tie_word_embeddings)
    raw: dict[str, torch.Tensor] = {}

    if path.is_file() and path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as stream:
            for key in stream.keys():
                raw[key] = stream.get_tensor(key)
        return _check_and_canonicalize_tied_raw(raw, tied=tied, source_desc=str(path))

    if not path.is_dir():
        raise FileNotFoundError(f"Weight path not found or unsupported: {path}")

    idx_path = path / "model.safetensors.index.json"
    single_st = path / "model.safetensors"
    actor_dir = path / "actor" if (path / "actor").is_dir() else path
    fsdp_shards, _ = _discover_fsdp2_shards(actor_dir, "model")

    if idx_path.is_file():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            rel = Path(filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Safetensors shard escapes checkpoint directory: {filename!r}")
            by_file.setdefault(filename, []).append(key)
        shard_items = sorted(by_file.items())
        if len(shard_items) == 1:
            filename, keys = shard_items[0]
            with safe_open(str(path / filename), framework="pt", device="cpu") as stream:
                for key in keys:
                    raw[key] = stream.get_tensor(key)
        else:

            def _read_shard(item: tuple[str, list[str]]) -> dict[str, torch.Tensor]:
                fname, shard_keys = item
                out_shard: dict[str, torch.Tensor] = {}
                with safe_open(str(path / fname), framework="pt", device="cpu") as stream:
                    for k in shard_keys:
                        out_shard[k] = stream.get_tensor(k)
                return out_shard

            with ThreadPoolExecutor(max_workers=min(len(shard_items), 8)) as executor:
                for shard_dict in executor.map(_read_shard, shard_items):
                    raw.update(shard_dict)
    elif single_st.is_file():
        with safe_open(str(single_st), framework="pt", device="cpu") as stream:
            for key in stream.keys():
                raw[key] = stream.get_tensor(key)
    elif fsdp_shards:
        loaded = _load_torch_shards_parallel(fsdp_shards, max_workers=8)
        raw_keys = list(loaded[0].keys())
        for rank, shard_dict in enumerate(loaded[1:], start=1):
            if list(shard_dict.keys()) != raw_keys:
                raise RuntimeError(f"FSDP2 model shard key mismatch on rank {rank} under {actor_dir}")
        for raw_key in raw_keys:
            clean_key = raw_key.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
            raw[clean_key] = gather_fsdp2_dtensor([sd[raw_key] for sd in loaded], param_name=clean_key)
        del loaded
    else:
        raise FileNotFoundError(f"No safetensors or FSDP2 model shards found under {path}")

    return _check_and_canonicalize_tied_raw(raw, tied=tied, source_desc=str(path))


def tensor_digest(tensor: torch.Tensor) -> str:
    """Compute canonical SHA-256 digest of a tensor's raw bytes (supports bfloat16 and 0-D tensors)."""
    import torch

    t = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    if t.numel() > 0:
        digest.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def hash_state_dict(state: Mapping[str, torch.Tensor]) -> str:
    """Compute canonical SHA-256 over sorted keys, shapes, dtypes, and contiguous bytes."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state.keys()):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(b"\0")
        if tensor.numel() > 0:
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def save_state_dict_safetensors_atomic(
    state: Mapping[str, torch.Tensor],
    path: str | Path,
    *,
    compute_hash: bool = True,
) -> str | None:
    """Atomically write a CPU state_dict to ``.safetensors`` (temp + ``os.replace``)."""
    from safetensors.torch import save_file

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".tmp", delete=False) as fh:
            tmp_path = Path(fh.name)
        save_file(payload, str(tmp_path))
        digest = file_hash(tmp_path) if compute_hash else None
        os.replace(tmp_path, out)
        tmp_path = None
        return digest
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _stat_inventory(root: Path, files: Sequence[Path]) -> tuple[tuple[str, int, int, int], ...]:
    entries = []
    for file_path in sorted(files):
        st = file_path.stat()
        entries.append((str(file_path.relative_to(root)), st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(entries)


def _hash_one_checked(root: Path, file_path: Path) -> tuple[str, str]:
    before = file_path.stat()
    content_sha = file_hash(file_path)
    after = file_path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"Checkpoint file changed while fingerprinting: {file_path}")
    return str(file_path.relative_to(root)), content_sha


def _hash_files_checked(root: Path, files: Sequence[Path], *, max_workers: int = 8) -> str:
    sorted_files = sorted(files)
    if len(sorted_files) <= 1:
        hashed = [_hash_one_checked(root, p) for p in sorted_files]
    else:
        with ThreadPoolExecutor(max_workers=min(len(sorted_files), max(1, int(max_workers)))) as executor:
            hashed = list(executor.map(lambda p: _hash_one_checked(root, p), sorted_files))
    digest = hashlib.sha256()
    for rel, content_sha in hashed:
        digest.update(json.dumps([rel, content_sha]).encode("utf-8"))
    return digest.hexdigest()


def checkpoint_fingerprint(
    path_or_dir: str | Path,
    *,
    immutable_cache: dict[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Content fingerprint for HF dirs, FSDP2 shard dirs, or standalone safetensors files.

    Wraps mainline ``checkpoint_identity`` for HF dirs. Memoization happens ONLY inside an
    explicit caller-owned ``immutable_cache`` keyed by ``(resolved_path, tuple(inventory))``
    so any file replacement/modification invalidates cached entries immediately.
    """
    root = Path(path_or_dir).expanduser().resolve()

    if root.is_file() and root.suffix == ".safetensors":
        st = root.stat()
        inv = ((root.name, st.st_size, st.st_mtime_ns, st.st_ino),)
        cache_key = (str(root), inv)
        if immutable_cache is not None and cache_key in immutable_cache:
            return dict(immutable_cache[cache_key])
        identity_sha = _hash_files_checked(root.parent, [root])
        if ((root.name, root.stat().st_size, root.stat().st_mtime_ns, root.stat().st_ino),) != inv:
            raise ValueError(f"Checkpoint changed while fingerprinting: {root}")
        result = {
            "kind": "safetensors_file",
            "path": str(root),
            "identity": identity_sha,
            "inventory": [list(entry) for entry in inv],
        }
        if immutable_cache is not None:
            immutable_cache[cache_key] = dict(result)
        return result

    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint path not found: {root}")

    is_hf_dir = (root / "config.json").is_file() and any(
        (root / fname).is_file()
        for fname in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    )
    if is_hf_dir:
        from verl.experimental.rollout_policy.identity import checkpoint_files, checkpoint_identity

        files = checkpoint_files(root)
        inv = _stat_inventory(root, files)
        cache_key = (str(root), inv)
        if immutable_cache is not None and cache_key in immutable_cache:
            return dict(immutable_cache[cache_key])
        identity_sha = checkpoint_identity(root)
        if _stat_inventory(root, checkpoint_files(root)) != inv:
            raise ValueError(f"HF checkpoint inventory changed while fingerprinting: {root}")
        result = {
            "kind": "hf_checkpoint",
            "path": str(root),
            "identity": identity_sha,
            "inventory": [list(entry) for entry in inv],
        }
        if immutable_cache is not None:
            immutable_cache[cache_key] = dict(result)
        return result

    actor_dir = root / "actor" if (root / "actor").is_dir() else root
    model_shards, world = _discover_fsdp2_shards(actor_dir, "model")
    if model_shards:
        optim_shards, optim_world = _discover_fsdp2_shards(actor_dir, "optim")
        if optim_shards and optim_world != world:
            raise RuntimeError(f"FSDP2 optim world_size={optim_world} != model world_size={world} under {actor_dir}")
        meta_candidates = [
            root / "config.json",
            root / "huggingface" / "config.json",
            root / "actor" / "huggingface" / "config.json",
            root / "trainer_state.json",
            root / "snapshot.json",
            root / "reuse_control.json",
        ]
        all_files = sorted({*model_shards, *optim_shards, *(p for p in meta_candidates if p.is_file())})
        inv = _stat_inventory(root, all_files)
        cache_key = (str(root), inv)
        if immutable_cache is not None and cache_key in immutable_cache:
            return dict(immutable_cache[cache_key])
        identity_sha = _hash_files_checked(root, all_files)
        if _stat_inventory(root, all_files) != inv:
            raise ValueError(f"FSDP2 checkpoint inventory changed while fingerprinting: {root}")
        result = {
            "kind": "fsdp2_checkpoint",
            "path": str(root),
            "world_size": world,
            "identity": identity_sha,
            "inventory": [list(entry) for entry in inv],
        }
        if immutable_cache is not None:
            immutable_cache[cache_key] = dict(result)
        return result

    raise FileNotFoundError(f"No HF weights or FSDP2 model shards found in {root}")


class TensorCheckpoint:
    """Memory-bounded streaming safetensors reader; loads one tensor at a time without instantiating a model."""

    def __init__(
        self,
        path: str | Path,
        *,
        immutable_cache: dict[Any, dict[str, Any]] | None = None,
    ) -> None:
        from safetensors import safe_open

        self.path = Path(path).expanduser().resolve()
        receipt = self.path / "spectral-intervention.json"
        if receipt.exists() and not json.loads(receipt.read_text(encoding="utf-8")).get("complete"):
            raise ValueError(f"Incomplete spectral export: {self.path}")
        self.fingerprint = checkpoint_fingerprint(self.path, immutable_cache=immutable_cache)
        self.identity: str = self.fingerprint["identity"]
        cfg = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.tied = bool(cfg.get("tie_word_embeddings", False))
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            for filename in set(weight_map.values()):
                rel = Path(filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Shard path escapes checkpoint directory: {filename!r}")
            self.files: dict[str, str] = dict(weight_map)
        else:
            with safe_open(str(self.path / "model.safetensors"), framework="pt", device="cpu") as stream:
                self.files = dict.fromkeys(stream.keys(), "model.safetensors")

        self.shapes: dict[str, tuple[int, ...]] = {}
        for filename in sorted(set(self.files.values())):
            with safe_open(str(self.path / filename), framework="pt", device="cpu") as stream:
                for key in stream.keys():
                    if self.files.get(key) == filename:
                        self.shapes[key] = tuple(stream.get_slice(key).get_shape())
        if set(self.shapes) != set(self.files):
            raise ValueError(f"Index contains missing tensors: {self.path}")

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.files.keys()))

    def __len__(self) -> int:
        return len(self.files)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self.files:
            return True
        return key == LM_HEAD_KEY and self.tied and EMBED_KEY in self.files

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        resolved = EMBED_KEY if (key == LM_HEAD_KEY and key not in self.files and self.tied) else key
        with safe_open(str(self.path / self.files[resolved]), framework="pt", device="cpu") as stream:
            return stream.get_tensor(resolved)

    def compatible(self, other: TensorCheckpoint) -> None:
        def _coords(ckpt: TensorCheckpoint) -> dict[str, tuple[int, ...]]:
            return {
                k: v
                for k, v in ckpt.shapes.items()
                if not (ckpt.tied and k == LM_HEAD_KEY and EMBED_KEY in ckpt.shapes)
            }

        if _coords(self) != _coords(other) or self.tied != other.tied:
            raise ValueError(
                "Weight operations require matching tensor coordinates (allowing an omitted tied head alias)"
            )

    def selected(self, pattern: str) -> list[str]:
        keys = [k for k, shape in self.shapes.items() if re.search(pattern, k) and len(shape) == 2]
        if not keys:
            raise ValueError(f"No 2D matrices match scope {pattern!r}")
        return sorted(keys)


def thin_svd(
    matrix: torch.Tensor,
    *,
    driver: str | None = None,
    transpose_wide: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Thin SVD (``full_matrices=False``), optionally transposing wide matrices for faster factorization."""
    import torch

    if matrix.ndim != 2:
        raise ValueError(f"thin_svd requires a 2D matrix, got shape {tuple(matrix.shape)}")
    if transpose_wide and matrix.shape[0] < matrix.shape[1]:
        ut, singular, vht = torch.linalg.svd(matrix.T.contiguous(), full_matrices=False, driver=driver)
        return vht.T.contiguous(), singular, ut.T.contiguous()
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False, driver=driver)
    return u, singular, vh


def singular_values(
    matrix: torch.Tensor,
    *,
    driver: str | None = None,
    transpose_wide: bool = False,
) -> torch.Tensor:
    """Compute singular values of a 2D matrix, optionally transposing wide matrices."""
    import torch

    if matrix.ndim != 2:
        raise ValueError(f"singular_values requires a 2D matrix, got shape {tuple(matrix.shape)}")
    target = matrix.T.contiguous() if (transpose_wide and matrix.shape[0] < matrix.shape[1]) else matrix
    return torch.linalg.svdvals(target, driver=driver)


@dataclass(frozen=True)
class OptimizerMoments:
    """Verified FSDP2 AdamW first/second moments and per-parameter hyperparameters (independent of ``Metric``)."""

    exp_avg: dict[str, torch.Tensor]
    exp_avg_sq: dict[str, torch.Tensor]
    steps: dict[str, int]
    hparams: dict[str, dict[str, float]]
    meta: dict[str, Any]


def _read_fsdp2_optimizer_state(
    ckpt_dir: str | Path,
    *,
    reference_param_names: Sequence[str] | None = None,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
    require_exp_avg: bool = True,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, int],
    dict[str, dict[str, float]],
    str,
]:
    import torch

    root = Path(ckpt_dir).expanduser()
    actor_dir = root / "actor" if (root / "actor").is_dir() else root
    opt_shards, opt_world = _discover_fsdp2_shards(actor_dir, "optim")
    if not opt_shards:
        raise FileNotFoundError(f"No FSDP2 optimizer shards under {actor_dir}")
    model_shards, model_world = _discover_fsdp2_shards(actor_dir, "model")
    if model_shards and model_world != opt_world:
        raise RuntimeError(f"Inconsistent FSDP2 world sizes under {actor_dir}: optim={opt_world} model={model_world}")

    ref_names_list: list[str] | None = None
    if reference_param_names is not None:
        ref_names_list = [
            str(n).removeprefix("_fsdp_wrapped_module.").removeprefix("module.") for n in reference_param_names
        ]
        if len(set(ref_names_list)) != len(ref_names_list):
            raise ValueError("reference_param_names contains duplicate parameter names")

    tied = _resolve_tie_policy(root, config=config, tie_word_embeddings=tie_word_embeddings)
    expected_shapes: dict[str, tuple[int, ...]] = {}
    dedup_names: list[str] = []

    if model_shards:
        models = _load_torch_shards_parallel(model_shards, max_workers=8)
        raw_keys = list(models[0].keys())
        for rank, shard in enumerate(models[1:], start=1):
            if list(shard.keys()) != raw_keys:
                raise RuntimeError(f"Model shard key mismatch on rank {rank} under {actor_dir}")
        raw_gathered: dict[str, torch.Tensor] = {}
        ordered_clean: list[str] = []
        for rk in raw_keys:
            ck = rk.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
            raw_gathered[ck] = gather_fsdp2_dtensor([m[rk] for m in models], param_name=ck)
            ordered_clean.append(ck)
        del models

        if EMBED_KEY in raw_gathered and LM_HEAD_KEY in raw_gathered and tied is None and ref_names_list is not None:
            ref_set = set(ref_names_list)
            if EMBED_KEY in ref_set and LM_HEAD_KEY not in ref_set:
                tied = True
            elif EMBED_KEY in ref_set and LM_HEAD_KEY in ref_set:
                tied = False

        canonical = _check_and_canonicalize_tied_raw(raw_gathered, tied=tied, source_desc=str(actor_dir))
        del raw_gathered
        dedup_names = [ck for ck in ordered_clean if ck in canonical]
        expected_shapes = {ck: tuple(canonical[ck].shape) for ck in dedup_names}
        del canonical
        if ref_names_list is not None and set(ref_names_list) != set(dedup_names):
            raise RuntimeError("reference_param_names does not match FSDP2 model parameter set")
    elif ref_names_list is not None:
        dedup_names = list(ref_names_list)
    else:
        raise FileNotFoundError(f"No FSDP2 model shards under {actor_dir} and no reference_param_names supplied")

    opts = _load_torch_shards_parallel(opt_shards, max_workers=8)

    def _pg_sig(osd: Mapping[str, Any]) -> list[tuple[Any, ...]]:
        return [
            (
                list(pg["params"]),
                list(pg.get("param_names", [])),
                float(pg["lr"]),
                float(pg["betas"][0]),
                float(pg["betas"][1]),
                float(pg["eps"]),
                float(pg.get("weight_decay", 0.0)),
                bool(pg.get("amsgrad", False)),
            )
            for pg in osd["param_groups"]
        ]

    sig0 = _pg_sig(opts[0])
    for rank, osd in enumerate(opts[1:], start=1):
        if _pg_sig(osd) != sig0:
            raise RuntimeError(f"Optimizer param_groups mismatch on rank {rank} vs rank 0 under {actor_dir}")
    if any(bool(pg.get("amsgrad", False)) for pg in opts[0]["param_groups"]):
        raise ValueError("AMSGrad is not supported by FSDP2 optimizer reader")

    ordered_pids: list[tuple[Any, dict[str, float]]] = []
    ordered_pnames: list[str] = []
    any_pnames = any("param_names" in pg for pg in opts[0]["param_groups"])
    for pg in opts[0]["param_groups"]:
        hp = {
            "lr": float(pg["lr"]),
            "beta1": float(pg["betas"][0]),
            "beta2": float(pg["betas"][1]),
            "eps": float(pg["eps"]),
            "weight_decay": float(pg.get("weight_decay", 0.0)),
        }
        if any_pnames:
            pnames_pg = pg.get("param_names")
            if not isinstance(pnames_pg, Sequence) or isinstance(pnames_pg, str) or len(pnames_pg) != len(pg["params"]):
                raise RuntimeError("Optimizer param_groups has incomplete or mismatched param_names")
            ordered_pnames.extend(str(x) for x in pnames_pg)
        for pid in pg["params"]:
            ordered_pids.append((pid, hp))

    if len(ordered_pids) != len(dedup_names):
        raise RuntimeError(f"Optimizer param count {len(ordered_pids)} != canonical model count {len(dedup_names)}")
    if len({pid for pid, _ in ordered_pids}) != len(ordered_pids):
        raise RuntimeError("Duplicate optimizer parameter IDs detected")

    dedup_set = set(dedup_names)
    all_str_ids = all(isinstance(pid, str) for pid, _ in ordered_pids)
    if any_pnames or all_str_ids:
        raw_name_list = ordered_pnames if any_pnames else [str(pid) for pid, _ in ordered_pids]
        mapped_pairs: list[tuple[Any, dict[str, float], str]] = []
        seen_clean: set[str] = set()
        for (pid, hp), raw_nm in zip(ordered_pids, raw_name_list, strict=True):
            clean_nm = raw_nm.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
            if clean_nm not in dedup_set or clean_nm in seen_clean:
                raise KeyError(f"Named optimizer param {raw_nm!r} ({clean_nm!r}) invalid or duplicate")
            seen_clean.add(clean_nm)
            mapped_pairs.append((pid, hp, clean_nm))
        if seen_clean != dedup_set:
            raise RuntimeError("Named optimizer parameters do not form a bijection with model parameters")
        mapping_mode = "explicit_param_names_field" if any_pnames else "explicit_string_param_ids"
    else:
        mapped_pairs = [(pid, hp, ck) for (pid, hp), ck in zip(ordered_pids, dedup_names, strict=True)]
        mapping_mode = "positional_fsdp_order"

    exp_avg_out: dict[str, torch.Tensor] = {}
    exp_avg_sq_out: dict[str, torch.Tensor] = {}
    steps_out: dict[str, int] = {}
    hparams_out: dict[str, dict[str, float]] = {}

    for pid, hp, clean_k in mapped_pairs:
        if any(pid not in o["state"] for o in opts):
            raise KeyError(f"Missing optimizer state for {clean_k!r} ({pid!r})")
        rank_steps = [
            int(o["state"][pid]["step"].item())
            if isinstance(o["state"][pid]["step"], torch.Tensor)
            else int(o["state"][pid]["step"])
            for o in opts
        ]
        if len(set(rank_steps)) != 1 or rank_steps[0] <= 0:
            raise RuntimeError(f"Invalid or mismatched Adam step on {clean_k!r}: {rank_steps}")
        steps_out[clean_k] = rank_steps[0]
        hparams_out[clean_k] = dict(hp)

        v = gather_fsdp2_dtensor([o["state"][pid]["exp_avg_sq"] for o in opts], param_name=f"{clean_k}.exp_avg_sq")
        v64 = v.double()
        if clean_k in expected_shapes and tuple(v64.shape) != expected_shapes[clean_k]:
            raise ValueError(
                f"exp_avg_sq shape mismatch on {clean_k!r}: {tuple(v64.shape)} vs {expected_shapes[clean_k]}"
            )
        if not bool(torch.isfinite(v64).all().item()) or float(v64.min().item()) < 0.0:
            raise ValueError(f"Invalid non-finite or negative exp_avg_sq on {clean_k!r}")
        exp_avg_sq_out[clean_k] = v64

        has_m = all("exp_avg" in o["state"][pid] for o in opts)
        if require_exp_avg and not has_m:
            raise KeyError(f"Missing exp_avg optimizer moment on {clean_k!r}")
        if has_m:
            m = gather_fsdp2_dtensor([o["state"][pid]["exp_avg"] for o in opts], param_name=f"{clean_k}.exp_avg")
            m32 = m.to(torch.float32).contiguous()
            if clean_k in expected_shapes and tuple(m32.shape) != expected_shapes[clean_k]:
                raise ValueError(
                    f"exp_avg shape mismatch on {clean_k!r}: {tuple(m32.shape)} vs {expected_shapes[clean_k]}"
                )
            if not bool(torch.isfinite(m32).all().item()):
                raise ValueError(f"Non-finite exp_avg on {clean_k!r}")
            exp_avg_out[clean_k] = m32

    del opts
    return exp_avg_out, exp_avg_sq_out, steps_out, hparams_out, mapping_mode


def load_fsdp_optimizer_moments(
    ckpt_dir: str | Path,
    *,
    reference_param_names: Sequence[str] | None = None,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> OptimizerMoments:
    """Read verified full FSDP2 AdamW ``exp_avg`` and ``exp_avg_sq`` moments (independent of ``Metric``)."""
    import torch

    exp_avg, exp_avg_sq_f64, steps, hparams, mapping_mode = _read_fsdp2_optimizer_state(
        ckpt_dir,
        reference_param_names=reference_param_names,
        config=config,
        tie_word_embeddings=tie_word_embeddings,
        require_exp_avg=True,
    )
    exp_avg_sq = {k: v.to(torch.float32).contiguous() for k, v in exp_avg_sq_f64.items()}
    meta = {
        "ckpt_dir": str(Path(ckpt_dir).expanduser()),
        "adam_step": max(steps.values()),
        "n_params": len(exp_avg),
        "stored_dtype": "float32",
        "mapping_mode": mapping_mode,
        "exp_avg_sha256": hash_state_dict(exp_avg),
        "exp_avg_sq_sha256": hash_state_dict(exp_avg_sq),
    }
    return OptimizerMoments(
        exp_avg=exp_avg,
        exp_avg_sq=exp_avg_sq,
        steps=steps,
        hparams=hparams,
        meta=meta,
    )


def export_frozen_adam_diag_from_fsdp(
    ckpt_dir: str | Path,
    *,
    reference_param_names: Sequence[str] | None = None,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Export rank-verified FSDP2 frozen AdamW diagonal ``1 / (sqrt(v_hat) + eps)`` in FP32."""
    import torch

    _, exp_avg_sq_f64, steps, hparams, mapping_mode = _read_fsdp2_optimizer_state(
        ckpt_dir,
        reference_param_names=reference_param_names,
        config=config,
        tie_word_embeddings=tie_word_embeddings,
        require_exp_avg=False,
    )
    d_diag: dict[str, torch.Tensor] = {}
    for key, v64 in exp_avg_sq_f64.items():
        hp = hparams[key]
        step = steps[key]
        bias_corr2 = 1.0 - (hp["beta2"] ** step)
        p64 = 1.0 / (torch.sqrt(v64 / bias_corr2) + hp["eps"])
        p32 = p64.to(torch.float32).contiguous()
        if not bool(torch.isfinite(p32).all().item()) or float(p32.min().item()) <= 0.0:
            raise FloatingPointError(f"Non-finite or non-positive FP32 Adam diagonal on {key!r}")
        d_diag[key] = p32
    meta = {
        "ckpt_dir": str(Path(ckpt_dir).expanduser()),
        "adam_step": max(steps.values()),
        "n_params": len(d_diag),
        "stored_dtype": "float32",
        "mapping_mode": mapping_mode,
        "sha256": hash_state_dict(d_diag),
    }
    return d_diag, meta


class Metric:
    """Narrow immutable SPD diagonal metric (or Euclidean identity) with streaming FP64 ops.

    When ``d_diag`` is supplied, strict positivity and finiteness of both ``d`` and ``1 / d``
    are validated ONCE at construction, and FP64 ``d`` and ``inv_d`` are cached immutably.
    Every reduction runs in a single streaming pass in FP64 (on CUDA when tensors or ``device``
    are CUDA, else CPU FP64) with an inline fused ``isfinite`` check and a single host sync.
    """

    __slots__ = ("_d", "_device", "_inv_d", "_is_identity", "_keys", "_locked", "_shapes")

    def __init__(
        self,
        d_diag: Mapping[str, torch.Tensor] | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        import torch

        object.__setattr__(self, "_locked", False)
        exec_dev = torch.device(device) if device is not None else None
        object.__setattr__(self, "_device", exec_dev)

        if d_diag is None:
            object.__setattr__(self, "_is_identity", True)
            object.__setattr__(self, "_keys", None)
            object.__setattr__(self, "_shapes", None)
            object.__setattr__(self, "_d", None)
            object.__setattr__(self, "_inv_d", None)
            object.__setattr__(self, "_locked", True)
            return

        if not isinstance(d_diag, Mapping) or len(d_diag) == 0:
            raise ValueError("d_diag must be a non-empty mapping of parameter tensors")

        keys = tuple(sorted(d_diag.keys()))
        shapes: dict[str, tuple[int, ...]] = {}
        d_cache: dict[str, torch.Tensor] = {}
        inv_d_cache: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key in keys:
                raw = d_diag[key]
                val_dev = exec_dev if exec_dev is not None else raw.device
                d64_dev = raw.detach().to(device=val_dev, dtype=torch.float64)
                inv64_dev = 1.0 / d64_dev
                ok = (
                    torch.isfinite(d64_dev).all()
                    & (d64_dev > 0.0).all()
                    & torch.isfinite(inv64_dev).all()
                    & (inv64_dev > 0.0).all()
                )
                if not bool(ok.item()):
                    raise ValueError(f"SPD metric diagonal must be strictly positive and finite on {key!r}")
                shapes[key] = tuple(raw.shape)
                d_cache[key] = d64_dev.cpu().contiguous()
                inv_d_cache[key] = inv64_dev.cpu().contiguous()

        object.__setattr__(self, "_is_identity", False)
        object.__setattr__(self, "_keys", keys)
        object.__setattr__(self, "_shapes", MappingProxyType(shapes))
        object.__setattr__(self, "_d", MappingProxyType(d_cache))
        object.__setattr__(self, "_inv_d", MappingProxyType(inv_d_cache))
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("Metric instances are immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Metric instances are immutable")

    @property
    def is_identity(self) -> bool:
        return bool(self._is_identity)

    @property
    def keys(self) -> tuple[str, ...] | None:
        return self._keys

    @property
    def d(self) -> Mapping[str, torch.Tensor] | None:
        return self._d

    @property
    def inv_d(self) -> Mapping[str, torch.Tensor] | None:
        return self._inv_d

    @property
    def device(self) -> torch.device | None:
        return self._device

    def _weights(self, *, inverse: bool) -> Mapping[str, torch.Tensor] | None:
        if self._is_identity:
            return None
        return self._inv_d if inverse else self._d

    def _validate_states(self, *states: Mapping[str, torch.Tensor]) -> tuple[str, ...]:
        if not states or not states[0]:
            raise KeyError("State dict must be non-empty")
        first = states[0]
        if self._shapes is not None:
            if set(first.keys()) != set(self._shapes.keys()):
                raise KeyError("State dict keys do not match Metric keys")
            keys = self._keys
            assert keys is not None
            for key in keys:
                if tuple(first[key].shape) != self._shapes[key]:
                    raise ValueError(
                        f"Shape mismatch on {key!r}: {tuple(first[key].shape)} vs Metric {self._shapes[key]}"
                    )
        else:
            keys = tuple(sorted(first.keys()))
        for other in states[1:]:
            if set(other.keys()) != set(keys):
                raise KeyError("Mismatched state dict keys")
            for key in keys:
                if tuple(other[key].shape) != tuple(first[key].shape):
                    raise ValueError(
                        f"Shape mismatch on {key!r}: {tuple(other[key].shape)} vs {tuple(first[key].shape)}"
                    )
        return keys

    def _exec_device(self, *states: Mapping[str, torch.Tensor]) -> torch.device:
        import torch

        if self._device is not None:
            return self._device
        for state in states:
            for tensor in state.values():
                if tensor.device.type == "cuda":
                    return tensor.device
                break
        return torch.device("cpu")

    def dot(
        self,
        a: Mapping[str, torch.Tensor],
        b: Mapping[str, torch.Tensor],
        *,
        inverse: bool = False,
    ) -> float:
        """Single-pass streaming FP64 inner product ``<a, b>_M`` with fused finiteness check."""
        import torch

        keys = self._validate_states(a, b)
        dev = self._exec_device(a, b)
        weights = self._weights(inverse=inverse)
        with torch.no_grad():
            acc = torch.zeros((), dtype=torch.float64, device=dev)
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                ta = a[key].detach().to(device=dev, dtype=torch.float64)
                tb = b[key].detach().to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(ta).all() & torch.isfinite(tb).all()
                prod = ta * tb
                if weights is not None:
                    prod = prod * weights[key].to(device=dev, dtype=torch.float64)
                acc = acc + prod.sum()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite entries detected in Metric.dot")
            val = float(acc.item())
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite Metric.dot result: {val}")
        return val

    def norm(self, a: Mapping[str, torch.Tensor], *, inverse: bool = False) -> float:
        """Single-pass streaming FP64 norm ``||a||_M`` with fused finiteness check."""
        import torch

        keys = self._validate_states(a)
        dev = self._exec_device(a)
        weights = self._weights(inverse=inverse)
        with torch.no_grad():
            acc = torch.zeros((), dtype=torch.float64, device=dev)
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                ta = a[key].detach().to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(ta).all()
                sq = ta * ta
                if weights is not None:
                    sq = sq * weights[key].to(device=dev, dtype=torch.float64)
                acc = acc + sq.sum()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite entries detected in Metric.norm")
            val = float(acc.item())
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite squared norm: {val}")
        if val < 0.0:
            raise ArithmeticError(f"Negative squared norm under SPD metric: {val}")
        return math.sqrt(val)

    def diff_norm(
        self,
        a: Mapping[str, torch.Tensor],
        b: Mapping[str, torch.Tensor],
        *,
        inverse: bool = False,
    ) -> float:
        """Single-pass streaming FP64 distance ``||a - b||_M`` without materializing ``a - b``."""
        import torch

        keys = self._validate_states(a, b)
        dev = self._exec_device(a, b)
        weights = self._weights(inverse=inverse)
        with torch.no_grad():
            acc = torch.zeros((), dtype=torch.float64, device=dev)
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                ta = a[key].detach().to(device=dev, dtype=torch.float64)
                tb = b[key].detach().to(device=dev, dtype=torch.float64)
                diff = ta - tb
                ok = ok & torch.isfinite(ta).all() & torch.isfinite(tb).all() & torch.isfinite(diff).all()
                sq = diff * diff
                if weights is not None:
                    sq = sq * weights[key].to(device=dev, dtype=torch.float64)
                acc = acc + sq.sum()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite entries detected in Metric.diff_norm")
            val = float(acc.item())
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite squared diff norm: {val}")
        if val < 0.0:
            raise ArithmeticError(f"Negative squared diff norm under SPD metric: {val}")
        return math.sqrt(val)

    def axpby(
        self,
        alpha: float,
        x: Mapping[str, torch.Tensor],
        beta: float,
        y: Mapping[str, torch.Tensor],
        *,
        out_dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute ``alpha * x + beta * y`` in FP64 with inline finiteness checks."""
        import torch

        if isinstance(alpha, bool) or isinstance(beta, bool):
            raise ValueError("alpha and beta must be real scalars")
        af, bf = float(alpha), float(beta)
        if not (math.isfinite(af) and math.isfinite(bf)):
            raise ValueError(f"Non-finite coefficients alpha={alpha!r}, beta={beta!r}")
        keys = self._validate_states(x, y)
        dev = self._exec_device(x, y)
        target_dtype = torch.float64 if out_dtype is None else out_dtype
        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                tx = x[key].detach().to(device=dev, dtype=torch.float64)
                ty = y[key].detach().to(device=dev, dtype=torch.float64)
                res = (af * tx + bf * ty).to(target_dtype)
                ok = ok & torch.isfinite(tx).all() & torch.isfinite(ty).all() & torch.isfinite(res).all()
                out[key] = res.cpu().contiguous()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite input or output detected in Metric.axpby")
        return out

    def central_diff(
        self,
        x_plus: Mapping[str, torch.Tensor],
        x_minus: Mapping[str, torch.Tensor],
        eps: float,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute centered finite difference ``(x_plus - x_minus) / (2 * eps)`` in FP64."""
        if isinstance(eps, bool) or not isinstance(eps, int | float):
            raise ValueError(f"eps must be a finite positive number, got {eps!r}")
        ef = float(eps)
        if not math.isfinite(ef) or ef <= 0.0:
            raise ValueError(f"eps must be finite and positive, got {eps!r}")
        scale = 1.0 / (2.0 * ef)
        return self.axpby(scale, x_plus, -scale, x_minus, out_dtype=out_dtype)

    def unit_dir(
        self,
        v: Mapping[str, torch.Tensor],
        *,
        inverse: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[dict[str, torch.Tensor], float]:
        """Return ``(v / ||v||_M, ||v||_M)`` in FP64 (or ``out_dtype``); rejects zero-norm vectors."""
        import torch

        keys = self._validate_states(v)
        nrm = self.norm(v, inverse=inverse)
        if nrm <= 1e-18:
            raise ValueError(f"Degenerate zero-norm direction: ||v||={nrm}")
        target_dtype = torch.float64 if out_dtype is None else out_dtype
        dev = self._exec_device(v)
        inv_n = 1.0 / nrm
        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                tv = v[key].detach().to(device=dev, dtype=torch.float64)
                res = (tv * inv_n).to(target_dtype)
                ok = ok & torch.isfinite(res).all()
                out[key] = res.cpu().contiguous()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite result in Metric.unit_dir")
        return out, nrm

    def orthonormalize(
        self,
        dirs: Mapping[str, Mapping[str, torch.Tensor]] | Sequence[Mapping[str, torch.Tensor]],
        *,
        inverse: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> dict[str, dict[str, torch.Tensor]] | list[dict[str, torch.Tensor]]:
        """Two-pass Modified Gram-Schmidt orthonormalization under ``self`` in FP64."""
        import torch

        if not dirs:
            raise ValueError("dirs must be non-empty")
        is_mapping = isinstance(dirs, Mapping)
        items: list[tuple[str | None, Mapping[str, torch.Tensor]]] = (
            [(str(k), v) for k, v in dirs.items()] if is_mapping else [(None, v) for v in dirs]
        )
        keys = self._validate_states(*(vec for _, vec in items))
        target_dtype = torch.float64 if out_dtype is None else out_dtype

        basis_f64: list[dict[str, torch.Tensor]] = []
        result_entries: list[tuple[str | None, dict[str, torch.Tensor]]] = []
        with torch.no_grad():
            for name, raw_vec in items:
                cur = {k: raw_vec[k].detach().cpu().to(torch.float64).clone() for k in keys}
                # Two passes of Modified Gram-Schmidt for machine-precision orthogonality.
                for _ in range(2):
                    for prev in basis_f64:
                        proj = self.dot(cur, prev, inverse=inverse)
                        for k in keys:
                            cur[k].add_(prev[k], alpha=-proj)
                nrm = self.norm(cur, inverse=inverse)
                if nrm <= 1e-18:
                    raise ValueError(
                        f"Linearly dependent or zero-norm direction encountered during orthonormalize: {name!r}"
                    )
                inv_n = 1.0 / nrm
                for k in keys:
                    cur[k].mul_(inv_n)
                basis_f64.append(cur)
                casted = (
                    {k: v.contiguous() for k, v in cur.items()}
                    if target_dtype == torch.float64
                    else {k: v.to(target_dtype).contiguous() for k, v in cur.items()}
                )
                result_entries.append((name, casted))

        if is_mapping:
            return {name: vec for name, vec in result_entries if name is not None}
        return [vec for _, vec in result_entries]

    def per_param_null(
        self,
        ref_dir: Mapping[str, torch.Tensor],
        *,
        seed: int = 20261222,
        orthogonalize: bool = True,
        scalar_block_policy: str = "reject",
        inverse: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Generate a per-parameter norm-matched (and optionally blockwise-orthogonal) random null direction."""
        import torch

        if scalar_block_policy not in ("reject", "relax_scalar_orth"):
            raise ValueError(f"Invalid scalar_block_policy: {scalar_block_policy!r}")
        keys = self._validate_states(ref_dir)
        dev = self._exec_device(ref_dir)
        weights = self._weights(inverse=inverse)
        target_dtype = torch.float64 if out_dtype is None else out_dtype

        ref_norms: dict[str, float] = {}
        ref_n2 = 0.0
        with torch.no_grad():
            for key in keys:
                v64 = ref_dir[key].detach().to(device=dev, dtype=torch.float64)
                if not bool(torch.isfinite(v64).all().item()):
                    raise FloatingPointError(f"Non-finite ref_dir tensor on {key!r}")
                sq = v64 * v64
                if weights is not None:
                    sq = sq * weights[key].to(device=dev, dtype=torch.float64)
                vn2 = float(sq.sum().item())
                if not math.isfinite(vn2) or vn2 < 0.0:
                    raise FloatingPointError(f"Invalid block squared norm on {key!r}: {vn2}")
                vn = math.sqrt(vn2)
                ref_norms[key] = vn
                ref_n2 += vn2

        if ref_n2 <= 1e-30:
            raise ValueError("Degenerate zero-norm ref_dir")

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        out: dict[str, torch.Tensor] = {}
        zero_blocks: list[str] = []
        relaxed: list[str] = []

        with torch.no_grad():
            for key in keys:
                v64 = ref_dir[key].detach().to(device=dev, dtype=torch.float64)
                w64 = weights[key].to(device=dev, dtype=torch.float64) if weights is not None else None
                vn = ref_norms[key]
                if vn <= 1e-18:
                    out[key] = torch.zeros(v64.shape, dtype=target_dtype)
                    zero_blocks.append(key)
                    continue
                if v64.numel() == 1:
                    if orthogonalize and scalar_block_policy == "reject":
                        raise ValueError(
                            f"Non-zero 1-element block {key!r} cannot be both norm-matched and blockwise orthogonal"
                        )
                    relaxed.append(key)
                    sign = 1.0 if float(torch.randn((), generator=gen).item()) >= 0.0 else -1.0
                    mag = abs(float(v64.reshape(-1)[0].item()))
                    out[key] = torch.full(v64.shape, sign * mag, dtype=target_dtype)
                    continue

                rn = 0.0
                r64: torch.Tensor | None = None
                for _attempt in range(8):
                    cand = torch.randn(v64.shape, generator=gen, dtype=torch.float64).to(device=dev)
                    if orthogonalize:
                        vn2 = vn * vn
                        for _ in range(2):
                            dot_rv = float(((cand * v64 * w64) if w64 is not None else (cand * v64)).sum().item())
                            cand = cand - (dot_rv / vn2) * v64
                    rn2 = float(((cand * cand * w64) if w64 is not None else (cand * cand)).sum().item())
                    if rn2 > 1e-30:
                        rn = math.sqrt(rn2)
                        r64 = cand
                        break
                if r64 is None:
                    raise RuntimeError(f"Failed to sample non-degenerate orthogonal block for {key!r}")
                out[key] = (r64 * (vn / rn)).to(target_dtype).cpu().contiguous()

        max_err = 0.0
        max_cos = 0.0
        g_dot = 0.0
        g_n2 = 0.0
        with torch.no_grad():
            for key in keys:
                u64 = out[key].to(device=dev, dtype=torch.float64)
                v64 = ref_dir[key].detach().to(device=dev, dtype=torch.float64)
                w64 = weights[key].to(device=dev, dtype=torch.float64) if weights is not None else None
                un2 = float(((u64 * u64 * w64) if w64 is not None else (u64 * u64)).sum().item())
                un = math.sqrt(max(0.0, un2))
                vn = ref_norms[key]
                dk = float(((u64 * v64 * w64) if w64 is not None else (u64 * v64)).sum().item())
                g_dot += dk
                g_n2 += un2
                if vn > 1e-18:
                    max_err = max(max_err, abs(un - vn) / vn)
                    if un > 1e-18:
                        max_cos = max(max_cos, abs(dk) / (un * vn))

        if max_err > 1e-4:
            raise RuntimeError(f"Per-parameter norm match tolerance exceeded: {max_err}")
        if orthogonalize and not relaxed and max_cos > 1e-4:
            raise RuntimeError(f"Per-parameter orthogonality tolerance exceeded: {max_cos}")

        meta = {
            "kind": "per_param_tensor_norm_matched_random",
            "seed": int(seed),
            "orthogonalize": bool(orthogonalize),
            "inverse": bool(inverse),
            "scalar_block_policy": scalar_block_policy,
            "n_blocks": len(keys),
            "zero_blocks": zero_blocks,
            "relaxed_scalar_blocks": relaxed,
            "global_norm": math.sqrt(g_n2),
            "reference_global_norm": math.sqrt(ref_n2),
            "global_dot_with_reference": g_dot,
            "max_block_norm_rel_err": max_err,
            "max_block_abs_cos_with_reference": max_cos,
            "sha256": hash_state_dict(out),
        }
        return out, meta

    def reduce_projection(
        self,
        grad_or_delta: Mapping[str, torch.Tensor] | torch.Tensor,
        basis_dirs: Mapping[str, Any],
        *,
        inverse: bool = False,
    ) -> tuple[float, dict[str, dict[str, float | None]]]:
        """Single-pass streaming FP64 norm and basis projections for a state_dict or single tensor.

        Returns ``(vec_norm, {name: {"dot": dot, "norm": dir_norm, "unit_derivative": ...}})``.
        """
        import torch

        if not isinstance(basis_dirs, Mapping) or len(basis_dirs) == 0:
            raise ValueError("basis_dirs must be a non-empty mapping")

        if isinstance(grad_or_delta, torch.Tensor):
            if not self._is_identity:
                raise ValueError("Single-tensor reduce_projection requires an identity Metric")
            dev = self._device if self._device is not None else grad_or_delta.device
            with torch.no_grad():
                g = grad_or_delta.detach().to(device=dev, dtype=torch.float64)
                ok = torch.isfinite(g).all()
                scalars = [(g * g).sum()]
                names = list(basis_dirs.keys())
                for name in names:
                    d_tensor = basis_dirs[name]
                    if not isinstance(d_tensor, torch.Tensor) or tuple(d_tensor.shape) != tuple(g.shape):
                        raise ValueError(f"Direction {name!r} shape mismatch against gradient tensor")
                    dt = d_tensor.detach().to(device=dev, dtype=torch.float64)
                    ok = ok & torch.isfinite(dt).all()
                    scalars.append((g * dt).sum())
                    scalars.append((dt * dt).sum())
                if not bool(ok.item()):
                    raise FloatingPointError("Non-finite tensor in reduce_projection")
                vals = torch.stack(scalars).cpu().tolist()
            vec_norm = math.sqrt(max(0.0, float(vals[0])))
            out: dict[str, dict[str, float | None]] = {}
            for idx, name in enumerate(names):
                dot_val = float(vals[1 + 2 * idx])
                dir_norm = math.sqrt(max(0.0, float(vals[2 + 2 * idx])))
                out[name] = {
                    "dot": dot_val,
                    "norm": dir_norm,
                    "unit_derivative": (dot_val / dir_norm) if dir_norm > 0.0 else None,
                }
            return vec_norm, out

        names = list(basis_dirs.keys())
        keys = self._validate_states(grad_or_delta, *(basis_dirs[n] for n in names))
        dev = self._exec_device(grad_or_delta, *(basis_dirs[n] for n in names))
        weights = self._weights(inverse=inverse)

        with torch.no_grad():
            vec_n2 = torch.zeros((), dtype=torch.float64, device=dev)
            dots = [torch.zeros((), dtype=torch.float64, device=dev) for _ in names]
            dir_n2s = [torch.zeros((), dtype=torch.float64, device=dev) for _ in names]
            ok = torch.ones((), dtype=torch.bool, device=dev)
            for key in keys:
                g = grad_or_delta[key].detach().to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(g).all()
                w = weights[key].to(device=dev, dtype=torch.float64) if weights is not None else None
                gw = (g * w) if w is not None else g
                vec_n2 = vec_n2 + (g * gw).sum()
                for idx, name in enumerate(names):
                    dt = basis_dirs[name][key].detach().to(device=dev, dtype=torch.float64)
                    ok = ok & torch.isfinite(dt).all()
                    dots[idx] = dots[idx] + (gw * dt).sum()
                    dir_n2s[idx] = dir_n2s[idx] + ((dt * dt * w) if w is not None else (dt * dt)).sum()
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite state entries in reduce_projection")
            packed = torch.stack([vec_n2, *dots, *dir_n2s]).cpu().tolist()

        if any(not math.isfinite(float(x)) for x in packed):
            raise FloatingPointError("Non-finite scalar result in reduce_projection")
        vec_norm = math.sqrt(max(0.0, float(packed[0])))
        n_dirs = len(names)
        out = {}
        for idx, name in enumerate(names):
            dot_val = float(packed[1 + idx])
            dir_norm = math.sqrt(max(0.0, float(packed[1 + n_dirs + idx])))
            out[name] = {
                "dot": dot_val,
                "norm": dir_norm,
                "unit_derivative": (dot_val / dir_norm) if dir_norm > 0.0 else None,
            }
        return vec_norm, out


def _linear_combine_into(
    dst: torch.Tensor,
    base: torch.Tensor,
    direction: torch.Tensor | None,
    scale: float,
    *,
    target_dtype: torch.dtype,
    dev: torch.device,
    ok_scalar: torch.Tensor,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK,
) -> torch.Tensor:
    """Compute FP64 ``base + scale * direction`` cast to ``target_dtype`` into ``dst``, updating ``ok_scalar``."""
    import torch

    use_dir = direction is not None and scale != 0.0
    if use_dir:
        assert direction is not None
        if tuple(direction.shape) != tuple(base.shape):
            raise ValueError("direction tensor must match base tensor shape")

    if base.ndim >= 2 and base.numel() > _LARGE_TENSOR_NUMEL and row_chunk_size > 0:
        rows = int(base.shape[0])
        step = max(1, int(row_chunk_size))
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            if use_dir:
                assert direction is not None
                b64 = base[r0:r1].detach().to(device=dev, dtype=torch.float64)
                d64 = direction[r0:r1].detach().to(device=dev, dtype=torch.float64)
                chunk = (b64 + scale * d64).to(dtype=target_dtype)
                del b64, d64
            else:
                chunk = base[r0:r1].detach().to(device=dev, dtype=target_dtype)
            ok_scalar = ok_scalar & torch.isfinite(chunk).all()
            dst[r0:r1].copy_(chunk)
            del chunk
        return ok_scalar

    if use_dir:
        assert direction is not None
        b64 = base.detach().to(device=dev, dtype=torch.float64)
        d64 = direction.detach().to(device=dev, dtype=torch.float64)
        combined = (b64 + scale * d64).to(dtype=target_dtype)
        del b64, d64
    else:
        combined = base.detach().to(device=dev, dtype=target_dtype)
    ok_scalar = ok_scalar & torch.isfinite(combined).all()
    dst.copy_(combined)
    del combined
    return ok_scalar


def linear_combine_cast(
    base: torch.Tensor | Mapping[str, torch.Tensor],
    direction: torch.Tensor | Mapping[str, torch.Tensor] | None,
    scale: float,
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Compute exact IEEE-754 FP64 ``base + scale * direction`` before casting to ``dtype``."""
    import torch

    if isinstance(scale, bool) or not isinstance(scale, int | float):
        raise ValueError(f"scale must be a finite real scalar, got {scale!r}")
    sf = float(scale)
    if not math.isfinite(sf):
        raise ValueError(f"scale must be finite, got {scale!r}")

    if isinstance(base, torch.Tensor):
        if direction is not None and not isinstance(direction, torch.Tensor):
            raise ValueError("direction must be a Tensor when base is a Tensor")
        dev = torch.device(device) if device is not None else base.device
        target_dtype = base.dtype if dtype is None else dtype
        with torch.no_grad():
            out = torch.empty(base.shape, dtype=target_dtype, device=dev)
            ok = torch.ones((), dtype=torch.bool, device=dev)
            ok = _linear_combine_into(
                out,
                base,
                direction,
                sf,
                target_dtype=target_dtype,
                dev=dev,
                ok_scalar=ok,
                row_chunk_size=row_chunk_size,
            )
            if not bool(ok.item()):
                raise FloatingPointError("Non-finite output in linear_combine_cast")
            return out

    if not isinstance(base, Mapping) or len(base) == 0:
        raise ValueError("base must be a Tensor or non-empty state_dict mapping")
    keys = sorted(base.keys())
    if direction is not None:
        if not isinstance(direction, Mapping) or set(direction.keys()) != set(keys):
            raise KeyError("direction keys must match base keys")

    combined: dict[str, torch.Tensor] = {}
    ok_by_dev: dict[torch.device, torch.Tensor] = {}
    with torch.no_grad():
        for key in keys:
            b_t = base[key]
            dir_t = direction[key] if direction is not None else None
            dev = torch.device(device) if device is not None else b_t.device
            target_dtype = b_t.dtype if dtype is None else dtype
            out = torch.empty(b_t.shape, dtype=target_dtype, device=dev)
            ok_dev = ok_by_dev.get(dev)
            if ok_dev is None:
                ok_dev = torch.ones((), dtype=torch.bool, device=dev)
            ok_by_dev[dev] = _linear_combine_into(
                out,
                b_t,
                dir_t,
                sf,
                target_dtype=target_dtype,
                dev=dev,
                ok_scalar=ok_dev,
                row_chunk_size=row_chunk_size,
            )
            combined[key] = out
        for ok_t in ok_by_dev.values():
            if not bool(ok_t.item()):
                raise FloatingPointError("Non-finite output in linear_combine_cast")
    return combined


def apply_linear_weights_inplace(
    model: Any,
    base: Mapping[str, torch.Tensor],
    direction: Mapping[str, torch.Tensor] | None,
    scale: float,
    *,
    dtype: torch.dtype | None = None,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK,
) -> None:
    """In-place copy ``linear_combine_cast(base, direction, scale)`` into ``model`` preserving pointers."""
    import torch

    if isinstance(scale, bool) or not isinstance(scale, int | float):
        raise ValueError(f"scale must be a finite real scalar, got {scale!r}")
    sf = float(scale)
    if not math.isfinite(sf):
        raise ValueError(f"scale must be finite, got {scale!r}")

    assert_tied_head_consistent(model)
    named = dict(model.named_parameters())
    expected_keys = set(named.keys())
    if set(base.keys()) != expected_keys:
        raise KeyError("base state_dict keys must exactly match model.named_parameters()")
    if direction is not None and set(direction.keys()) != expected_keys:
        raise KeyError("direction state_dict keys must exactly match model.named_parameters()")

    for pname, param in named.items():
        if tuple(base[pname].shape) != tuple(param.shape):
            raise ValueError(f"base shape mismatch on {pname!r}: {tuple(base[pname].shape)} vs {tuple(param.shape)}")
        if direction is not None and tuple(direction[pname].shape) != tuple(param.shape):
            raise ValueError(
                f"direction shape mismatch on {pname!r}: {tuple(direction[pname].shape)} vs {tuple(param.shape)}"
            )

    ok_by_dev: dict[torch.device, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for pname, param in named.items():
                target_dtype = param.dtype if dtype is None else dtype
                dev = param.device
                ok_dev = ok_by_dev.get(dev)
                if ok_dev is None:
                    ok_dev = torch.ones((), dtype=torch.bool, device=dev)
                ok_by_dev[dev] = _linear_combine_into(
                    param.data,
                    base[pname],
                    direction[pname] if direction is not None else None,
                    sf,
                    target_dtype=target_dtype,
                    dev=dev,
                    ok_scalar=ok_dev,
                    row_chunk_size=row_chunk_size,
                )
            for ok_t in ok_by_dev.values():
                if not bool(ok_t.item()):
                    raise FloatingPointError("Non-finite output in apply_linear_weights_inplace")
    finally:
        # Always mark in-memory weights dirty and invalidate primal caches even on mid-loop failure.
        model._mirroropd_weight_dirty = True
        model._mirroropd_weight_digest = None
        model._mirroropd_weight_version = int(getattr(model, "_mirroropd_weight_version", 0)) + 1
        if hasattr(model, "_mirroropd_primal_cache"):
            model._mirroropd_primal_cache = None
    assert_tied_head_consistent(model)


def snapshot_weights_cpu(model: Any) -> dict[str, torch.Tensor]:
    """Snapshot all canonical model parameters as cloned FP32/native CPU tensors (DTensor-safe)."""
    return {name: dtensor_local(param).detach().cpu().clone() for name, param in model.named_parameters()}


def inspect_fsdp_adamw_preconditioner(
    fsdp_ckpt_dir: str | Path,
    directions_f32: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    *,
    dir_shm_map: Mapping[str, str | Path] | None = None,
    save_base_safetensors_path: Path | None = None,
    compute_device: str | torch.device = "cpu",
    eos_primary_id: int = policy.EOS_PRIMARY_ID,
    eos_alt_id: int = policy.EOS_ALT_ID,
    config: Any = None,
    tie_word_embeddings: bool | None = None,
) -> dict[str, Any]:
    """Audit FSDP2 AdamW preconditioner & directional alignment (strict key checks + ||u||_2 cosine norm)."""
    import torch

    if directions_f32 is None and dir_shm_map is None:
        raise ValueError("Provide either directions_f32 or dir_shm_map")

    root = Path(fsdp_ckpt_dir).expanduser()
    actor_dir = root / "actor" if (root / "actor").is_dir() else root
    dir_names = list(directions_f32.keys()) if directions_f32 is not None else list(dir_shm_map.keys())  # type: ignore[union-attr]

    resolved_tied = _resolve_tie_policy(root, config=config, tie_word_embeddings=tie_word_embeddings)
    if resolved_tied is None and dir_names:
        if directions_f32 is not None:
            sample_keys = set(directions_f32[dir_names[0]].keys())
        else:
            from safetensors import safe_open

            assert dir_shm_map is not None
            with safe_open(str(dir_shm_map[dir_names[0]]), framework="pt", device="cpu") as fh:
                sample_keys = set(fh.keys())
        if EMBED_KEY in sample_keys and LM_HEAD_KEY not in sample_keys:
            resolved_tied = True
        elif EMBED_KEY in sample_keys and LM_HEAD_KEY in sample_keys:
            resolved_tied = False

    weights_f32 = load_state_dict_f32_cpu(root, config=config, tie_word_embeddings=resolved_tied)
    if save_base_safetensors_path is not None:
        save_state_dict_safetensors_atomic(weights_f32, Path(save_base_safetensors_path), compute_hash=False)
    moments = load_fsdp_optimizer_moments(root, config=config, tie_word_embeddings=resolved_tied)

    dev = torch.device(compute_device)
    _z = lambda: torch.zeros((), dtype=torch.float64, device=dev)
    u_norm2_t = {dn: _z() for dn in dir_names}
    u_p_u_t = {dn: _z() for dn in dir_names}
    u_p_u_bb_t = {dn: _z() for dn in dir_names}
    u_p_u_emb_t = {dn: _z() for dn in dir_names}
    u_dot_pnm_t = {dn: _z() for dn in dir_names}
    u_dot_disp_t = {dn: _z() for dn in dir_names}
    u_dot_m_t = {dn: _z() for dn in dir_names}

    pnm_norm2_t, disp_norm2_t, m_norm2_t = _z(), _z(), _z()
    pnm_dot_m_t, disp_dot_m_t, p_bb_sum_t, p_emb_sum_t = _z(), _z(), _z(), _z()
    p_bb_cnt = p_emb_cnt = 0.0
    e45_p_mean_t: torch.Tensor | None = None
    e43_p_mean_t: torch.Tensor | None = None
    optim_keys = set(moments.exp_avg.keys())
    tied_dedup = EMBED_KEY in moments.exp_avg and LM_HEAD_KEY not in moments.exp_avg

    with contextlib.ExitStack() as stack, torch.no_grad():
        dir_handles: dict[str, tuple[Any, set[str]]] = {}
        if directions_f32 is None:
            from safetensors import safe_open

            assert dir_shm_map is not None
            for dn in dir_names:
                fh = stack.enter_context(safe_open(str(dir_shm_map[dn]), framework="pt", device="cpu"))
                dir_handles[dn] = (fh, set(fh.keys()))

        for dn in dir_names:
            avail_keys = set(directions_f32[dn].keys()) if directions_f32 is not None else dir_handles[dn][1]
            missing = sorted(optim_keys - avail_keys)
            if missing:
                raise KeyError(f"Direction {dn!r} missing required optimizer key(s): {missing[:5]}")
            extra = sorted(avail_keys - optim_keys - ({LM_HEAD_KEY} if tied_dedup else set()))
            if extra:
                raise KeyError(f"Direction {dn!r} contains unexpected extra key(s): {extra[:5]}")

        for clean_k, exp_avg in moments.exp_avg.items():
            hp = moments.hparams[clean_k]
            step_num = moments.steps[clean_k]
            bc1 = 1.0 - (hp["beta1"] ** max(1, step_num))
            bc2 = 1.0 - (hp["beta2"] ** max(1, step_num))

            w64 = weights_f32[clean_k].to(device=dev, dtype=torch.float64)
            m64 = exp_avg.to(device=dev, dtype=torch.float64)
            v64 = moments.exp_avg_sq[clean_k].to(device=dev, dtype=torch.float64)
            p_diag = 1.0 / (torch.sqrt(v64 / bc2) + hp["eps"])

            m_hat = m64 / bc1
            precond_neg_m = -m_hat * p_diag
            full_disp = -hp["lr"] * (m_hat * p_diag + hp["weight_decay"] * w64)

            pnm_norm2_t.add_((precond_neg_m * precond_neg_m).sum())
            disp_norm2_t.add_((full_disp * full_disp).sum())
            m_norm2_t.add_((m_hat * m_hat).sum())
            pnm_dot_m_t.add_((precond_neg_m * (-m_hat)).sum())
            disp_dot_m_t.add_((full_disp * (-m_hat)).sum())

            mb, _ = classify_param_group(clean_k)
            if mb == "emb":
                p_emb_sum_t.add_(p_diag.sum())
                p_emb_cnt += float(p_diag.numel())
                if "embed_tokens" in clean_k and p_diag.ndim == 2 and p_diag.shape[0] > max(eos_primary_id, eos_alt_id):
                    e45_p_mean_t = p_diag[eos_primary_id].mean()
                    e43_p_mean_t = p_diag[eos_alt_id].mean()
            else:
                p_bb_sum_t.add_(p_diag.sum())
                p_bb_cnt += float(p_diag.numel())

            for dn in dir_names:
                u_t = (
                    directions_f32[dn][clean_k]
                    if directions_f32 is not None
                    else dir_handles[dn][0].get_tensor(clean_k)
                )
                if tuple(u_t.shape) != tuple(p_diag.shape):
                    raise RuntimeError(
                        f"Direction shape mismatch on {clean_k}: dir={tuple(u_t.shape)} vs optim={tuple(p_diag.shape)}"
                    )
                u64 = u_t.to(device=dev, dtype=torch.float64)
                u_norm2_t[dn].add_((u64 * u64).sum())
                val_upu = ((u64 * u64) * p_diag).sum()
                u_p_u_t[dn].add_(val_upu)
                (u_p_u_emb_t if mb == "emb" else u_p_u_bb_t)[dn].add_(val_upu)
                u_dot_pnm_t[dn].add_((u64 * precond_neg_m).sum())
                u_dot_disp_t[dn].add_((u64 * full_disp).sum())
                u_dot_m_t[dn].add_((u64 * (-m_hat)).sum())

    pnm_norm = math.sqrt(max(1e-30, float(pnm_norm2_t.item())))
    disp_norm = math.sqrt(max(1e-30, float(disp_norm2_t.item())))
    m_norm = math.sqrt(max(1e-30, float(m_norm2_t.item())))
    first_hp = next(iter(moments.hparams.values()))
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    by_dir_out: dict[str, dict[str, float]] = {}
    for dn in dir_names:
        u_n2 = float(u_norm2_t[dn].item())
        if not math.isfinite(u_n2) or u_n2 <= 0.0:
            raise ValueError(f"Direction {dn!r} has non-positive or non-finite squared norm: {u_n2}")
        u_norm = math.sqrt(u_n2)
        by_dir_out[dn] = {
            "u_norm": u_norm,
            "u_P_u": float(u_p_u_t[dn].item()),
            "u_P_u_backbone": float(u_p_u_bb_t[dn].item()),
            "u_P_u_emb": float(u_p_u_emb_t[dn].item()),
            "cos_preconditioned_neg_momentum_u": float(u_dot_pnm_t[dn].item()) / (pnm_norm * u_norm),
            "cos_idealized_post_update_adamw_direction_u": float(u_dot_disp_t[dn].item()) / (disp_norm * u_norm),
            "cos_neg_mhat_u": float(u_dot_m_t[dn].item()) / (m_norm * u_norm),
        }

    return {
        "ckpt_dir": str(root),
        "n_shards": len(list(actor_dir.glob("optim_world_size_*_rank_*.pt"))),
        "n_dedup_params": len(moments.exp_avg),
        "tied_lm_head_deduplicated": tied_dedup,
        "adam_step": int(moments.meta["adam_step"]),
        "mapping_mode": str(moments.meta["mapping_mode"]),
        "lr": float(first_hp["lr"]),
        "weight_decay": float(first_hp["weight_decay"]),
        "betas": [float(first_hp["beta1"]), float(first_hp["beta2"])],
        "eps": float(first_hp["eps"]),
        "cos_preconditioned_neg_momentum_vs_neg_mhat": float(pnm_dot_m_t.item()) / (pnm_norm * m_norm),
        "cos_idealized_post_update_adamw_direction_vs_neg_mhat": float(disp_dot_m_t.item()) / (disp_norm * m_norm),
        "preconditioned_neg_momentum_norm": pnm_norm,
        "idealized_post_update_adamw_direction_norm": disp_norm,
        "neg_mhat_norm": m_norm,
        "mean_p_diag_backbone": float(p_bb_sum_t.item()) / max(1.0, p_bb_cnt),
        "mean_p_diag_emb": float(p_emb_sum_t.item()) / max(1.0, p_emb_cnt),
        "mean_p_diag_e45": float(e45_p_mean_t.item()) if e45_p_mean_t is not None else None,
        "mean_p_diag_e43": float(e43_p_mean_t.item()) if e43_p_mean_t is not None else None,
        "by_direction": by_dir_out,
    }
