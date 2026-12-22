# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Domain-agnostic persistent vLLM rollout backend with IEEE FP32 lock and verified bootstrap.

This module uses pure-stdlib top-level imports so it can always be imported cleanly under
``python3 -S`` without triggering ``torch``, ``vllm``, or CUDA initialization.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import statistics
import struct
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ARITHMETIC = "ieee"
WORKER_EXTENSION_CLS = "examples.mirroropd.research.backends._vllm_worker.ResearchVLLMWorkerExtension"

ARITHMETIC_ENV: dict[str, dict[str, str]] = {
    "ieee": {
        "TRITON_F32_DEFAULT": "ieee",
        "VLLM_FLOAT32_MATMUL_PRECISION": "highest",
    },
    "tf32": {
        "TRITON_F32_DEFAULT": "tf32",
        "VLLM_FLOAT32_MATMUL_PRECISION": "high",
    },
}

DEFAULT_NESTED_HORIZONS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)
_NON_WEIGHT_COPY_SKIP = frozenset({"model.safetensors", "model.safetensors.index.json", "config.json"})
_BOOTSTRAP_RECEIPT = "bootstrap_source.json"


# ---------------------------------------------------------------------------
# Arithmetic Lock & vLLM Engine Configuration
# ---------------------------------------------------------------------------


def normalize_arithmetic(arithmetic: str) -> str:
    """Validate and normalize an arithmetic mode name (``'ieee'`` or ``'tf32'``)."""
    if not isinstance(arithmetic, str):
        raise ValueError(f"Arithmetic mode must be 'ieee' or 'tf32', got {arithmetic!r}")
    mode = arithmetic.strip().lower()
    if mode not in ARITHMETIC_ENV:
        raise ValueError(f"Unsupported arithmetic mode {arithmetic!r}; expected one of {sorted(ARITHMETIC_ENV)}")
    return mode


def assert_matching_arithmetic(bank_arithmetic: str | None, scorer_arithmetic: str) -> str:
    """Hard-reject arithmetic mismatch between a rollout bank and a scorer."""
    scorer_mode = normalize_arithmetic(scorer_arithmetic)
    if bank_arithmetic is None or not str(bank_arithmetic).strip():
        raise ValueError(
            f"Rollout bank is missing rollout_arithmetic metadata; cannot verify match with scorer={scorer_mode!r}"
        )
    bank_mode = normalize_arithmetic(str(bank_arithmetic))
    if bank_mode != scorer_mode:
        raise ValueError(
            f"Rollout/scorer arithmetic mismatch: bank={bank_mode!r} != scorer={scorer_mode!r}. "
            "Refusing to reuse rollouts generated under mismatched floating-point arithmetic."
        )
    return bank_mode


def build_vllm_env(
    arithmetic: str = DEFAULT_ARITHMETIC,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build vLLM subprocess environment variables locked to ``arithmetic`` (default IEEE FP32)."""
    mode = normalize_arithmetic(arithmetic)
    env = dict(base_env) if base_env is not None else {}
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env.update(ARITHMETIC_ENV[mode])
    return env


def build_vllm_engine_kwargs(
    model_dir: str | os.PathLike[str],
    *,
    dtype_str: str = "fp32",
    max_new_tokens: int = 16384,
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 16384,
    gpu_memory_utilization: float = 0.90,
    arithmetic: str = DEFAULT_ARITHMETIC,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct canonical vLLM ``LLM(...)`` kwargs enforcing ``enable_prefix_caching=False``."""
    normalize_arithmetic(arithmetic)
    norm_dtype = str(dtype_str).strip().lower()
    if norm_dtype in {"fp32", "float32"}:
        vllm_dtype = "float32"
    elif norm_dtype in {"bf16", "bfloat16"}:
        vllm_dtype = "bfloat16"
    else:
        raise ValueError(f"Unsupported rollout dtype_str={dtype_str!r}; expected 'fp32' or 'bf16'")

    kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "dtype": vllm_dtype,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_new_tokens) + 4096,
        "max_num_seqs": int(max_num_seqs),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "attention_config": {"backend": "TRITON_ATTN"},
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL"},
        "enable_prefix_caching": False,
        "worker_extension_cls": WORKER_EXTENSION_CLS,
        "trust_remote_code": True,
        "enforce_eager": False,
    }
    if vllm_dtype == "bfloat16":
        kwargs["hf_overrides"] = {"head_dtype": "float32"}
    if extra_kwargs:
        if extra_kwargs.get("enable_prefix_caching") is True:
            raise ValueError("Research vLLM rollout backend forbids enable_prefix_caching=True")
        kwargs.update(extra_kwargs)
        kwargs["enable_prefix_caching"] = False
    return kwargs


# ---------------------------------------------------------------------------
# Valid FP32 HF Bootstrap Verification & Explicit Materialization (Astra P1-9)
# ---------------------------------------------------------------------------


def inspect_safetensors_dtypes(safetensors_path: str | os.PathLike[str]) -> dict[str, str]:
    """Read tensor dtypes from a ``.safetensors`` header using pure stdlib and verify file length."""
    path = Path(safetensors_path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated safetensors file ({file_size} bytes): {path}")
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length ({header_len}) in {path}")
        header_raw = fh.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Expected JSON object in safetensors header: {path}")

    dtypes: dict[str, str] = {}
    data_size = file_size - 8 - header_len
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "dtype" not in meta or "data_offsets" not in meta:
            raise ValueError(f"Malformed tensor entry {name!r} in {path}")
        offsets = meta["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or int(offsets[0]) < 0
            or int(offsets[1]) < int(offsets[0])
            or int(offsets[1]) > data_size
        ):
            raise ValueError(f"Out-of-bounds tensor offsets {offsets!r} for {name!r} in {path}")
        dtypes[str(name)] = str(meta["dtype"])
    if not dtypes:
        raise ValueError(f"Empty safetensors file (0 tensors): {path}")
    return dtypes


def _is_fsdp_checkpoint_dir(directory: Path) -> bool:
    actor_dir = directory / "actor" if (directory / "actor").is_dir() else directory
    return any(actor_dir.glob("model_world_size_*_rank_*.pt"))


def validate_fp32_hf_dir(model_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Validate that ``model_dir`` is a complete, genuine FP32 HuggingFace safetensors directory.

    Rejects FSDP ``.pt`` shard directories, symlinks pointing to ``.pt`` files or non-F32
    safetensors, truncated shards, non-F32 tensor dtypes (e.g. BF16/F16), and mismatched
    ``config.json`` dtype declarations.
    """
    root = Path(model_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"FP32 HF bootstrap directory does not exist: {root}")

    for entry in root.iterdir():
        if entry.is_symlink():
            target = entry.resolve(strict=False)
            if target.suffix == ".pt":
                raise ValueError(
                    f"Refusing FP32 bootstrap directory with symlink to FSDP .pt file: {entry} -> {target}"
                )

    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        if _is_fsdp_checkpoint_dir(root):
            raise ValueError(f"Source {root} is an FSDP2 .pt checkpoint, not a valid FP32 HF directory")
        raise FileNotFoundError(f"Missing config.json in FP32 HF directory: {root}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config.json object in {root}")
    for dtype_key in ("dtype", "torch_dtype"):
        declared = cfg.get(dtype_key)
        if declared is not None and str(declared).strip().lower() not in {"float32", "fp32"}:
            raise TypeError(
                f"FP32 HF bootstrap directory {root} declares {dtype_key}={declared!r} in config.json; "
                "expected 'float32'"
            )

    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    shard_paths: list[Path] = []
    if index_path.is_file():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_obj.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        shard_names = sorted({str(fname) for fname in weight_map.values()})
        for fname in shard_names:
            shard = root / fname
            if shard.suffix != ".safetensors" or shard.resolve(strict=False).suffix != ".safetensors":
                raise ValueError(f"Non-safetensors weight entry {fname!r} referenced by {index_path}")
            if not shard.is_file():
                raise FileNotFoundError(f"Missing sharded safetensors file {shard} referenced by {index_path}")
            shard_paths.append(shard)
    elif single_path.is_file():
        if single_path.resolve(strict=False).suffix != ".safetensors":
            raise ValueError(f"model.safetensors points to non-safetensors target: {single_path.resolve(strict=False)}")
        shard_paths.append(single_path)
    else:
        if _is_fsdp_checkpoint_dir(root):
            raise ValueError(f"Source {root} contains FSDP2 .pt shards without FP32 HF safetensors")
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {root}")

    all_dtypes: dict[str, str] = {}
    bad_dtypes: list[str] = []
    for shard in shard_paths:
        shard_dtypes = inspect_safetensors_dtypes(shard)
        for key, dt in shard_dtypes.items():
            all_dtypes[key] = dt
            if dt != "F32":
                bad_dtypes.append(f"{key}:{dt}")
    if bad_dtypes:
        raise TypeError(
            f"FP32 HF bootstrap directory {root} contains non-F32 tensors (will not symlink BF16/FP16 as FP32): "
            f"{bad_dtypes[:8]}"
        )

    return {
        "path": str(root.resolve()),
        "num_shards": len(shard_paths),
        "num_tensors": len(all_dtypes),
        "shards": [p.name for p in shard_paths],
    }


def _bootstrap_source_manifest(source: Path) -> dict[str, Any]:
    resolved = source.resolve()
    files: list[list[Any]] = []
    for candidate in sorted(resolved.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.suffix in {".safetensors", ".pt"} or candidate.name in {
            "config.json",
            "model.safetensors.index.json",
        }:
            st = candidate.stat()
            files.append([candidate.relative_to(resolved).as_posix(), st.st_size, st.st_mtime_ns])
    return {"source": str(resolved), "files": files}


def _gather_fsdp2_tensor(shards: Sequence[Any], param_name: str) -> Any:
    import torch

    first = shards[0]
    if hasattr(first, "to_local") and hasattr(first, "placements"):
        placements = tuple(first.placements)
        if len(placements) == 1:
            pl = placements[0]
            if pl.is_shard():
                dim = int(pl.dim)
                locals_list = [s.to_local().detach().cpu() for s in shards]
                return torch.cat(locals_list, dim=dim).contiguous()
            if pl.is_replicate():
                ref = first.to_local().detach().cpu()
                for rank, shard in enumerate(shards[1:], start=1):
                    if not torch.equal(ref, shard.to_local().detach().cpu()):
                        raise RuntimeError(f"Replicated shard mismatch on rank {rank} for {param_name}")
                return ref
        raise RuntimeError(f"Unsupported DTensor placements {placements!r} for {param_name}")
    if len(shards) == 1:
        return first.detach().cpu()
    raise RuntimeError(f"Multi-rank FSDP2 shards for {param_name} lack DTensor placements metadata")


def _load_source_state_dict_fp32(source: Path) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    if _is_fsdp_checkpoint_dir(source) and not (
        (source / "model.safetensors").is_file() or (source / "model.safetensors.index.json").is_file()
    ):
        actor_dir = source / "actor" if (source / "actor").is_dir() else source
        shard_paths = sorted(
            actor_dir.glob("model_world_size_*_rank_*.pt"),
            key=lambda fp: int(fp.stem.split("_rank_")[1]),
        )
        worlds = {int(fp.stem.split("model_world_size_")[1].split("_rank_")[0]) for fp in shard_paths}
        if len(worlds) != 1:
            raise RuntimeError(f"Ambiguous FSDP2 world sizes under {actor_dir}: {worlds}")
        world = worlds.pop()
        ranks = [int(fp.stem.split("_rank_")[1]) for fp in shard_paths]
        if ranks != list(range(world)):
            raise RuntimeError(f"Incomplete FSDP2 ranks under {actor_dir}: expected 0..{world - 1}, got {ranks}")
        loaded = [torch.load(fp, map_location="cpu", weights_only=False) for fp in shard_paths]
        raw_keys = list(loaded[0].keys())
        for rank, sd in enumerate(loaded[1:], start=1):
            if list(sd.keys()) != raw_keys:
                raise RuntimeError(f"FSDP2 shard key mismatch on rank {rank} under {actor_dir}")
        state: dict[str, Any] = {}
        for raw_key in raw_keys:
            clean_key = raw_key.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
            state[clean_key] = _gather_fsdp2_tensor([sd[raw_key] for sd in loaded], clean_key).float().contiguous()
        if (
            "lm_head.weight" in state
            and "model.embed_tokens.weight" in state
            and torch.equal(state["lm_head.weight"], state["model.embed_tokens.weight"])
        ):
            del state["lm_head.weight"]
        return state

    index_path = source / "model.safetensors.index.json"
    state = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, fname in weight_map.items():
            by_file.setdefault(str(fname), []).append(str(key))
        for fname, keys in by_file.items():
            with safe_open(str(source / fname), framework="pt", device="cpu") as fh:
                for key in keys:
                    state[key] = fh.get_tensor(key).float().contiguous()
        return state

    single_path = source / "model.safetensors"
    if not single_path.is_file():
        raise FileNotFoundError(f"No safetensors or FSDP2 model shards found under {source}")
    with safe_open(str(single_path), framework="pt", device="cpu") as fh:
        for key in fh.keys():
            state[key] = fh.get_tensor(key).float().contiguous()
    return state


def _resolve_config_template(source: Path, template_dir: str | os.PathLike[str] | None) -> Path:
    if template_dir is not None:
        tmpl = Path(template_dir).expanduser().resolve()
        if not (tmpl / "config.json").is_file():
            raise FileNotFoundError(f"template_dir is missing config.json: {tmpl}")
        return tmpl
    for candidate in (source, source / "huggingface", source / "actor" / "huggingface", source / "hf"):
        if (candidate / "config.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Cannot locate HF config.json for {source}; pass template_dir explicitly when materializing FSDP2 weights"
    )


def prepare_fp32_bootstrap_dir(
    source: str | os.PathLike[str],
    out_dir: str | os.PathLike[str] | None = None,
    *,
    template_dir: str | os.PathLike[str] | None = None,
    allow_cast: bool = False,
) -> Path:
    """Return a validated complete FP32 HF directory for vLLM bootstrap.

    NEVER symlinks BF16/FP16 safetensors or FSDP2 ``.pt`` shards to masquerade as FP32 HF weights:
    - If ``source`` already passes ``validate_fp32_hf_dir``, returns ``source`` directly.
    - Otherwise raises unless ``allow_cast=True`` and ``out_dir`` is provided, in which case
      it explicitly materializes and validates a complete FP32 HF directory at ``out_dir``
      (reusing an already-materialized directory when its source manifest matches).
    """
    src_path = Path(source).expanduser()
    try:
        validate_fp32_hf_dir(src_path)
        return src_path.resolve()
    except (FileNotFoundError, TypeError, ValueError) as exc:
        if not allow_cast:
            raise ValueError(
                f"Source {src_path} is not a valid FP32 HF directory ({exc}). "
                "Refusing to symlink non-FP32 or FSDP2 files as FP32; pass allow_cast=True and out_dir "
                "to materialize a validated FP32 HF bootstrap directory."
            ) from exc

    if out_dir is None:
        raise ValueError("out_dir is required when allow_cast=True for a non-FP32 source")

    dst = Path(out_dir).expanduser().resolve()
    manifest = _bootstrap_source_manifest(src_path)
    receipt_path = dst / _BOOTSTRAP_RECEIPT
    if dst.is_dir() and receipt_path.is_file():
        try:
            existing_manifest = json.loads(receipt_path.read_text(encoding="utf-8"))
            if existing_manifest == manifest:
                validate_fp32_hf_dir(dst)
                return dst
        except Exception:
            pass

    from safetensors.torch import save_file

    tmpl = _resolve_config_template(src_path, template_dir)
    state_fp32 = _load_source_state_dict_fp32(src_path)
    if not state_fp32:
        raise ValueError(f"Loaded empty state dict from {src_path}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    try:
        for entry in sorted(tmpl.iterdir()):
            if entry.name in _NON_WEIGHT_COPY_SKIP or entry.suffix in {".safetensors", ".pt", ".bin"}:
                continue
            if entry.is_file():
                shutil.copy2(entry.resolve(), staging / entry.name)
            elif entry.is_dir() and entry.name not in {"actor", "critic", "__pycache__"}:
                shutil.copytree(entry.resolve(), staging / entry.name)

        cfg = json.loads((tmpl / "config.json").read_text(encoding="utf-8"))
        cfg["dtype"] = "float32"
        cfg["torch_dtype"] = "float32"
        (staging / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        save_file(state_fp32, str(staging / "model.safetensors"))
        validate_fp32_hf_dir(staging)
        (staging / _BOOTSTRAP_RECEIPT).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if dst.exists():
            shutil.rmtree(dst)
        os.replace(staging, dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return dst


# ---------------------------------------------------------------------------
# Domain-Agnostic Rollout Data, Stopping Contract & Statistics Helpers
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return int(obj)
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_json(obj.item())
    return obj


def derive_question_seed(base_seed: int, q_id: Any, rep_idx: int = 0) -> int:
    """Stable independent 63-bit per-(question, replicate) seed shared across perturbations."""
    tag = f"{base_seed}:{q_id}" if rep_idx == 0 else f"{base_seed}:{q_id}:rep{rep_idx}"
    digest = hashlib.sha256(tag.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def build_illegal_token_ids(vocab_size: int, legal_token_ids: Sequence[int]) -> list[int]:
    """Return sorted token IDs in ``[0, vocab_size)`` excluded from ``legal_token_ids``."""
    legal = {int(t) for t in legal_token_ids}
    return sorted(set(range(int(vocab_size))) - legal)


def check_vllm_tail_repetition(
    token_ids: Sequence[int],
    min_pattern_size: int = 16,
    max_pattern_size: int = 128,
    min_count: int = 8,
) -> bool:
    """Exact mirror of ``vllm.v1.core.sched.utils.check_sequence_repetition``."""
    n = len(token_ids)
    if min_pattern_size <= 0:
        min_pattern_size = 1
    if max_pattern_size <= 0 or min_count < 2 or min_pattern_size > max_pattern_size:
        return False
    for pattern_len in range(min_pattern_size, max_pattern_size + 1):
        if pattern_len * min_count > n:
            return False
        matched = True
        for offset in range(1, pattern_len + 1):
            target = token_ids[-offset]
            for rep in range(1, min_count):
                if token_ids[-(pattern_len * rep + offset)] != target:
                    matched = False
                    break
            if not matched:
                break
        if matched:
            return True
    return False


def replay_production_stopping(
    raw_token_ids: Sequence[int],
    *,
    stop_token_ids: Sequence[int] = (),
    max_new_tokens: int = 16384,
    min_pattern_size: int = 16,
    max_pattern_size: int = 128,
    min_count: int = 8,
) -> tuple[list[int], str, int | str | None]:
    """Replay vLLM ``check_stop`` priority order: (1) EOS -> (2) length -> (3) tail repetition."""
    stop_set = {int(t) for t in stop_token_ids}
    emitted: list[int] = []
    for tid in raw_token_ids:
        t = int(tid)
        emitted.append(t)
        if t in stop_set:
            return emitted, "stop", t
        if len(emitted) >= max_new_tokens:
            return emitted, "length", None
        if check_vllm_tail_repetition(emitted, min_pattern_size, max_pattern_size, min_count):
            return emitted, "repetition", "repetition_detected"
    return emitted, "length", None


def normalize_vllm_completion(
    token_ids: Sequence[int],
    finish_reason: Any,
    stop_reason: Any,
    *,
    stop_token_ids: Sequence[int] = (),
    max_new_tokens: int = 16384,
) -> tuple[list[int], str, int | str | None]:
    """Normalize vLLM ``CompletionOutput`` finish/stop metadata and reject empty/aborted/inconsistent rows."""
    rids = [int(t) for t in token_ids]
    if not rids:
        raise RuntimeError(f"Empty vLLM completion (finish_reason={finish_reason!r}, stop_reason={stop_reason!r})")
    fr_raw = str(finish_reason).lower()
    if fr_raw in ("abort", "aborted", "error", "none"):
        raise RuntimeError(f"Invalid vLLM completion finish_reason={finish_reason!r} (stop_reason={stop_reason!r})")
    if stop_reason == "repetition_detected" or "repetition" in fr_raw:
        return rids, "repetition", "repetition_detected"
    if fr_raw == "stop":
        stop_set = {int(t) for t in stop_token_ids}
        if stop_set:
            sr = int(rids[-1]) if rids[-1] in stop_set else stop_reason
            if sr not in stop_set:
                raise RuntimeError(f"Unexpected stop_reason={sr!r} (last_tok={rids[-1]}) for finish_reason='stop'")
            return rids, "stop", sr
        sr = stop_reason if stop_reason is not None else int(rids[-1])
        return rids, "stop", sr
    if fr_raw == "length":
        if len(rids) != max_new_tokens:
            raise RuntimeError(
                f"finish_reason='length' but len(token_ids)={len(rids)} != max_new_tokens={max_new_tokens}"
            )
        return rids, "length", None
    raise RuntimeError(f"Unrecognized vLLM finish_reason={finish_reason!r} (stop_reason={stop_reason!r})")


def _linear_percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (q / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def compute_nested_horizon_rollout_stats(
    records: Sequence[Mapping[str, Any]],
    horizons: Sequence[int] = DEFAULT_NESTED_HORIZONS,
    *,
    stop_token_ids: Sequence[int] = (),
) -> dict[str, dict[str, Any]]:
    """Retrospective nested-horizon stopping stats with strict ``L < H`` precedence for repetition vs cap."""
    n = max(1, len(records))
    tracked_stops = [int(t) for t in stop_token_ids]
    out: dict[str, dict[str, Any]] = {}
    for h in horizons:
        stop_c = rep_c = cap_c = 0
        stop_by_tid: dict[int, int] = {tid: 0 for tid in tracked_stops}
        lens: list[float] = []
        for rec in records:
            rids = rec["response_ids"]
            fr = rec.get("finish_reason", "unknown")
            sr = rec.get("stop_reason")
            length = len(rids)
            if length <= h and fr == "stop":
                stop_c += 1
                matched_tid: int | None = None
                if isinstance(sr, int) and not isinstance(sr, bool):
                    matched_tid = int(sr)
                elif rids:
                    matched_tid = int(rids[-1])
                if matched_tid is not None:
                    stop_by_tid[matched_tid] = stop_by_tid.get(matched_tid, 0) + 1
                lens.append(float(length))
            elif length < h and fr == "repetition":
                rep_c += 1
                lens.append(float(length))
            else:
                cap_c += 1
                lens.append(float(min(length, h)))
        sorted_lens = sorted(lens)
        entry: dict[str, Any] = {
            "n_prompts": len(records),
            "stop_rate": stop_c / n,
            "rep_rate": rep_c / n,
            "len_cap_rate": cap_c / n,
            "mean_len": float(sum(sorted_lens) / len(sorted_lens)) if sorted_lens else 0.0,
            "median_len": float(statistics.median(sorted_lens)) if sorted_lens else 0.0,
            "p90_len": _linear_percentile(sorted_lens, 90.0),
        }
        for tid in tracked_stops:
            entry[f"stop_{tid}_rate"] = stop_by_tid.get(tid, 0) / n
        if stop_by_tid:
            entry["stop_token_rates"] = {str(tid): count / n for tid, count in sorted(stop_by_tid.items())}
        out[str(h)] = entry
    return out


def save_rollouts_gz(
    path: str | os.PathLike[str],
    records: Sequence[Mapping[str, Any]],
    manifest_sha: str,
    rollout_stats: Mapping[str, Any],
    *,
    generator_role: str | None = None,
    generator_model_identity: str | None = None,
    generation_protocol: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write strict JSON gzip rollout bank with optional provenance stamping."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stats_out = dict(rollout_stats)
    if generator_role is not None:
        if generator_role not in {"student", "teacher"}:
            raise ValueError(f"Unsupported generator_role={generator_role!r}; expected 'student' or 'teacher'")
        stats_out["generator_role"] = generator_role
    if generator_model_identity is not None:
        stats_out["generator_model_identity"] = str(generator_model_identity)
    if generation_protocol is not None:
        stats_out["generation_protocol"] = dict(generation_protocol)
    payload = _sanitize_json(
        {
            "manifest_sha256": str(manifest_sha),
            "rollout_stats": stats_out,
            "records": [dict(r) for r in records],
        }
    )
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw:
            tmp_path = raw.name
            with gzip.GzipFile(fileobj=raw, mode="wb") as gz:
                gz.write(json.dumps(payload, allow_nan=False).encode("utf-8"))
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return target


def load_rollouts_gz(
    path: str | os.PathLike[str],
    expected_sha: str,
    *,
    expected_prompts: Sequence[Mapping[str, Any]] | None = None,
    base_seed: int | None = None,
    rep_idx: int = 0,
    require_logprobs: bool = False,
    expected_job_id: str | None = None,
    expected_perturb_dir: str | None = None,
    expected_delta_signed: float | None = None,
    check_perturb_dir: bool = False,
    expected_arithmetic: str | None = None,
    expected_generator_role: str | None = None,
    expected_generator_model_identity: str | None = None,
    expected_generation_protocol: Mapping[str, Any] | None = None,
    require_provenance: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Load and validate a rollout ``.json.gz`` bank.

    Raises ``ValueError`` (never returns ``None``) if ``require_provenance=True`` finds
    missing/empty provenance metadata, or if ``expected_arithmetic`` or explicit generator
    provenance checks disagree with ``rollout_stats``.
    """
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with gzip.open(target, "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        if not isinstance(obj, dict) or obj.get("manifest_sha256") != expected_sha:
            return None
        stats = obj["rollout_stats"]
        recs = obj["records"]
        if not isinstance(stats, dict) or not isinstance(recs, list):
            return None
    except Exception:
        return None

    if require_provenance:
        raw_role = stats.get("generator_role")
        if not isinstance(raw_role, str) or not raw_role.strip():
            raise ValueError(f"Rollout bank {target} is missing generator_role provenance metadata")
        raw_model_id = stats.get("generator_model_identity")
        if not isinstance(raw_model_id, str) or not raw_model_id.strip():
            raise ValueError(f"Rollout bank {target} is missing generator_model_identity provenance metadata")
        raw_arith = stats.get("rollout_arithmetic")
        if not isinstance(raw_arith, str) or not raw_arith.strip():
            raise ValueError(f"Rollout bank {target} is missing rollout_arithmetic provenance metadata")

    if expected_arithmetic is not None:
        assert_matching_arithmetic(stats.get("rollout_arithmetic"), expected_arithmetic)

    if expected_generator_role is not None:
        actual_role = stats.get("generator_role")
        if actual_role != expected_generator_role:
            raise ValueError(
                f"Rollout bank {target} generator_role provenance mismatch: "
                f"expected {expected_generator_role!r}, got {actual_role!r}"
            )
    if expected_generator_model_identity is not None:
        actual_id = stats.get("generator_model_identity")
        if not isinstance(actual_id, str) or actual_id != expected_generator_model_identity:
            raise ValueError(
                f"Rollout bank {target} generator_model_identity provenance mismatch: "
                f"expected {expected_generator_model_identity!r}, got {actual_id!r}"
            )
    if expected_generation_protocol is not None:
        actual_proto = stats.get("generation_protocol")
        if not isinstance(actual_proto, Mapping):
            raise ValueError(f"Rollout bank {target} is missing generation_protocol provenance metadata")
        for key, exp_val in expected_generation_protocol.items():
            if actual_proto.get(key) != exp_val:
                raise ValueError(
                    f"Rollout bank {target} generation_protocol[{key!r}] mismatch: "
                    f"expected {exp_val!r}, got {actual_proto.get(key)!r}"
                )

    if expected_job_id is not None and stats.get("job_id") != expected_job_id:
        return None
    if check_perturb_dir and stats.get("perturb_dir") != expected_perturb_dir:
        return None
    if expected_delta_signed is not None:
        ds = stats.get("delta_signed")
        if ds is None or abs(float(ds) - float(expected_delta_signed)) > 1e-12:
            return None
    if expected_prompts is not None:
        if len(recs) != len(expected_prompts):
            return None
        for rec, exp in zip(recs, expected_prompts, strict=True):
            if rec.get("q") != exp["q"] or rec.get("prompt_ids") != exp["prompt"]:
                return None
            if "rep_idx" in rec and int(rec["rep_idx"]) != int(rep_idx):
                return None
            if base_seed is not None:
                if "seed" not in rec:
                    return None
                if rec["seed"] != derive_question_seed(base_seed, exp["q"], rep_idx=rep_idx):
                    return None
            if require_logprobs:
                lps = rec.get("response_logprobs")
                rids = rec.get("response_ids") or []
                if not isinstance(lps, list) or len(lps) != len(rids):
                    return None
                if any(
                    isinstance(x, bool) or (not isinstance(x, int | float)) or (not math.isfinite(float(x)))
                    for x in lps
                ):
                    return None
    return recs, stats


# ---------------------------------------------------------------------------
# Sharded Persistent Multi-GPU vLLM Rollout Execution
# ---------------------------------------------------------------------------


def compute_safetensors_weight_samples(
    base_safetensors_path: str | os.PathLike[str],
    *,
    delta_safetensors_path: str | os.PathLike[str] | None = None,
    scale: float = 0.0,
    dtype_str: str = "fp32",
    n: int = 8,
    tie_word_embeddings: bool | None = None,
) -> tuple[dict[str, list[float]], tuple[str, ...]]:
    """Compute non-empty bit-exact probe samples and expected HF keys for a ``RolloutSpec``.

    Computes ``cast(base + scale * delta, target_dtype)`` independently in CPU FP64 so
    worker-side weight verification is always non-empty and non-circular.
    """
    from safetensors import safe_open

    from examples.mirroropd.research.backends import _vllm_worker

    target_dtype = _vllm_worker._parse_torch_dtype(dtype_str)
    s = float(scale)
    use_delta = delta_safetensors_path is not None and s != 0.0
    samples: dict[str, list[float]] = {}

    with safe_open(str(base_safetensors_path), framework="pt", device="cpu") as base_fh:
        base_keys = sorted(base_fh.keys())
        if not base_keys:
            raise ValueError(f"Empty base safetensors file: {base_safetensors_path}")
        deliverable_keys = [
            k
            for k in base_keys
            if not (tie_word_embeddings and k == "lm_head.weight" and "model.embed_tokens.weight" in base_keys)
        ]
        probe_keys = _vllm_worker.select_weight_sample_keys(deliverable_keys)
        if not probe_keys:
            raise ValueError(f"No probe keys selected from safetensors file: {base_safetensors_path}")

        delta_fh = safe_open(str(delta_safetensors_path), framework="pt", device="cpu") if use_delta else None
        try:
            for sk in probe_keys:
                base_t = base_fh.get_tensor(sk)
                delta_t = delta_fh.get_tensor(sk) if delta_fh is not None else None
                ref_t = _vllm_worker.linear_combine_cast_cpu(base_t, delta_t, s, target_dtype)
                samples[sk] = [float(x) for x in ref_t.reshape(-1)[: int(n)].float().tolist()]
        finally:
            if delta_fh is not None and hasattr(delta_fh, "__exit__"):
                delta_fh.__exit__(None, None, None)

    return samples, tuple(deliverable_keys)


@dataclass(frozen=True)
class RolloutSpec:
    job_id: str
    stage_dir: str
    safetensors_path: str
    weight_samples: dict[str, list[float]]
    out_path: str
    rep_idx: int = 0
    capture_logprobs: bool = False
    manifest_sha: str | None = None
    delta_safetensors_path: str | None = None
    scale: float = 0.0
    expected_hf_keys: tuple[str, ...] | None = None
    generator_role: str = "student"
    generator_model_identity: str | None = None

    def __post_init__(self) -> None:
        if self.generator_role not in {"student", "teacher"}:
            raise ValueError(f"Unsupported generator_role={self.generator_role!r}; expected 'student' or 'teacher'")


def _ensure_worker_weights_loaded(
    llm: Any,
    spec: RolloutSpec,
    *,
    loaded_key: tuple[str, str | None, float] | None,
    dtype_str: str,
) -> tuple[tuple[str, str | None, float], dict[str, Any] | None]:
    """Ensure the vLLM worker holds the exact weights requested by ``spec``.

    NEVER skips loading on a cold or restarted worker (``loaded_key is None``), even
    when ``spec.scale == 0.0``, because ``spec.stage_dir`` may be a shared bootstrap
    template whose weights differ from ``spec.safetensors_path``.
    """
    weight_key = (str(spec.safetensors_path), spec.delta_safetensors_path, float(spec.scale))
    if loaded_key == weight_key:
        return loaded_key, None
    rpc_out = llm.collective_rpc(
        "reload_linear_weights",
        kwargs={
            "base_safetensors_path": spec.safetensors_path,
            "delta_safetensors_path": spec.delta_safetensors_path,
            "scale": float(spec.scale),
            "expected_hf_keys": list(spec.expected_hf_keys) if spec.expected_hf_keys else None,
            "expected_samples": spec.weight_samples if spec.weight_samples else None,
            "expected_dtype_str": dtype_str,
        },
    )[0]
    if not rpc_out.get("ok", False):
        raise RuntimeError(f"Weight reload verification failed on {spec.job_id}: {rpc_out}")
    return weight_key, rpc_out


def _persistent_vllm_rollout_worker(payload: dict[str, Any]) -> dict[str, Any]:
    rank = int(payload["rank"])
    gpu_token = str(payload["gpu_token"])
    task_queue = payload["task_queue"]
    specs_by_id: dict[str, RolloutSpec] = payload["specs_by_id"]
    prompt_shards: list[list[dict[str, Any]]] = payload["prompt_shards"]
    shard_out_dir = Path(payload["shard_out_dir"])
    tokenizer_path = str(payload["tokenizer_path"])
    manifest_sha = str(payload["manifest_sha"])
    dtype_str = str(payload["dtype_str"])
    arithmetic = normalize_arithmetic(str(payload["arithmetic"]))
    stop_token_ids = tuple(int(t) for t in payload["stop_token_ids"])
    max_new_tokens = int(payload["max_new_tokens"])
    max_num_seqs = int(payload["max_num_seqs"])
    seed = int(payload["seed"])
    rep_min_pattern = int(payload["rep_min_pattern"])
    rep_max_pattern = int(payload["rep_max_pattern"])
    rep_min_count = int(payload["rep_min_count"])

    os.environ.update(build_vllm_env(arithmetic))

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RepetitionDetectionParams

    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

    configure_worker_device(allow_tf32=(arithmetic == "tf32"))
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[vllm-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, local_files_only=True)
    legal_ids = sorted({int(v) for v in tok.get_vocab().values()})
    legal_set = set(legal_ids)

    llm = None
    loaded_key: tuple[str, str | None, float] | None = None
    completed_shards = 0
    try:
        while True:
            bundle = task_queue.get()
            if bundle is None:
                break
            items = bundle if isinstance(bundle, list) else [bundle]
            for job_id, shard_idx in items:
                spec = specs_by_id[job_id]
                spec_sha = spec.manifest_sha or manifest_sha
                shard_prompts = prompt_shards[shard_idx]
                shard_path = shard_out_dir / f"{job_id}__s{shard_idx:02d}.json.gz"
                if load_rollouts_gz(shard_path, spec_sha, expected_arithmetic=arithmetic) is not None:
                    completed_shards += 1
                    continue

                t0 = time.monotonic()
                if llm is None:
                    engine_kwargs = build_vllm_engine_kwargs(
                        spec.stage_dir,
                        dtype_str=dtype_str,
                        max_new_tokens=max_new_tokens,
                        max_num_seqs=max_num_seqs,
                        arithmetic=arithmetic,
                    )
                    llm = LLM(**engine_kwargs)
                    llm.collective_rpc("configure_arithmetic", kwargs={"arithmetic": arithmetic})
                    llm.collective_rpc("apply_legal_vocab_mask", kwargs={"legal_token_ids": legal_ids})
                    loaded_key = None

                loaded_key, _ = _ensure_worker_weights_loaded(
                    llm,
                    spec,
                    loaded_key=loaded_key,
                    dtype_str=dtype_str,
                )

                base_sp = SamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=max_new_tokens,
                    seed=seed,
                    stop_token_ids=list(stop_token_ids),
                    logprobs=1 if spec.capture_logprobs else None,
                    repetition_detection=RepetitionDetectionParams(
                        min_pattern_size=rep_min_pattern,
                        max_pattern_size=rep_max_pattern,
                        min_count=rep_min_count,
                    ),
                )
                per_q_params = []
                per_q_seeds = []
                for p_item in shard_prompts:
                    q_seed = derive_question_seed(seed, p_item["q"], rep_idx=spec.rep_idx)
                    p_sp = base_sp.clone()
                    p_sp.seed = q_seed
                    per_q_params.append(p_sp)
                    per_q_seeds.append(q_seed)
                vllm_prompts = [TokensPrompt(prompt_token_ids=p_item["prompt"]) for p_item in shard_prompts]
                outputs = llm.generate(vllm_prompts, per_q_params, use_tqdm=False)

                records: list[dict[str, Any]] = []
                for p_item, q_seed, req_out in zip(shard_prompts, per_q_seeds, outputs, strict=True):
                    comp = req_out.outputs[0]
                    resp_ids, finish_reason, stop_reason = normalize_vllm_completion(
                        comp.token_ids,
                        comp.finish_reason,
                        comp.stop_reason,
                        stop_token_ids=stop_token_ids,
                        max_new_tokens=max_new_tokens,
                    )
                    bad_toks = [t for t in resp_ids if t not in legal_set]
                    if bad_toks:
                        raise RuntimeError(f"Illegal token(s) sampled despite GPU vocab mask: {bad_toks[:5]}")
                    rec: dict[str, Any] = {
                        "q": p_item["q"],
                        "seed": q_seed,
                        "rep_idx": spec.rep_idx,
                        "prompt_ids": list(p_item["prompt"]),
                        "response_ids": resp_ids,
                        "finish_reason": finish_reason,
                        "stop_reason": stop_reason,
                    }
                    if spec.capture_logprobs:
                        if comp.logprobs is None or len(comp.logprobs) != len(resp_ids):
                            raise RuntimeError(
                                f"Missing or mismatched vLLM response logprobs for {job_id} q={p_item['q']}"
                            )
                        resp_lp: list[float] = []
                        for tid, lp_dict in zip(resp_ids, comp.logprobs, strict=True):
                            if lp_dict is None or tid not in lp_dict:
                                raise RuntimeError(f"Missing sampled token logprob for tid={tid} in {job_id}")
                            lp_val = float(lp_dict[tid].logprob)
                            if not math.isfinite(lp_val):
                                raise RuntimeError(
                                    f"Non-finite sampled token logprob ({lp_val}) for tid={tid} in {job_id}"
                                )
                            resp_lp.append(lp_val)
                        rec["response_logprobs"] = resp_lp
                    records.append(rec)

                dt = max(1e-3, time.monotonic() - t0)
                save_rollouts_gz(
                    shard_path,
                    records,
                    spec_sha,
                    {
                        "shard_idx": shard_idx,
                        "gen_elapsed_s": round(dt, 1),
                        "rollout_arithmetic": arithmetic,
                        "enable_prefix_caching": False,
                    },
                )
                completed_shards += 1
    finally:
        if llm is not None:
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"rank": rank, "gpu_token": gpu_token, "completed_shards": completed_shards}


def run_sharded_vllm_rollouts(
    specs: Sequence[RolloutSpec],
    prompts: Sequence[Mapping[str, Any]],
    prompt_shards: Sequence[Sequence[Mapping[str, Any]]],
    gpu_tokens: Sequence[str],
    run_shm_dir: str | os.PathLike[str],
    tokenizer_path: str,
    manifest_sha: str,
    *,
    stop_token_ids: Sequence[int] = (),
    dtype_str: str = "fp32",
    arithmetic: str = DEFAULT_ARITHMETIC,
    max_new_tokens: int = 16384,
    max_num_seqs: int = 64,
    seed: int = 42,
    rep_min_pattern: int = 16,
    rep_max_pattern: int = 128,
    rep_min_count: int = 8,
    horizons: Sequence[int] = DEFAULT_NESTED_HORIZONS,
    extra_stats_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Path]:
    """Execute ``RolloutSpec`` jobs across GPUs via ``research.runtime.worker_pool`` with IEEE lock."""
    spec_list = list(specs)
    if not spec_list:
        return []

    mode = normalize_arithmetic(arithmetic)
    from examples.mirroropd.research.runtime.worker_pool import compute_shard_count, run_pool_fail_fast

    shard_root = Path(run_shm_dir)
    shard_out_dir = Path(tempfile.mkdtemp(prefix="vllm_shards_", dir=str(shard_root)))
    prompt_list = [dict(p) for p in prompts]
    shards_list = [[dict(p) for p in shard] for shard in prompt_shards]
    prompt_order = {r["q"]: idx for idx, r in enumerate(prompt_list)}
    specs_by_id = {s.job_id: s for s in spec_list}

    by_weight_shard: dict[tuple[str, str | None, float, int], list[tuple[str, int]]] = {}
    for spec in spec_list:
        for si in range(len(shards_list)):
            key = (spec.safetensors_path, spec.delta_safetensors_path, float(spec.scale), si)
            by_weight_shard.setdefault(key, []).append((spec.job_id, si))

    work_bundles = sorted(by_weight_shard.values(), key=len, reverse=True)
    n_workers = compute_shard_count(len(work_bundles), len(gpu_tokens))
    ctx = multiprocessing.get_context("spawn")
    task_queue = ctx.Queue()
    for bundle in work_bundles:
        task_queue.put(bundle)
    for _ in range(n_workers):
        task_queue.put(None)

    base_vllm_env = build_vllm_env(mode)
    env_overrides = [{**base_vllm_env, "CUDA_VISIBLE_DEVICES": str(gpu_tokens[rank])} for rank in range(n_workers)]
    payloads = [
        {
            "rank": rank,
            "gpu_token": str(gpu_tokens[rank]),
            "task_queue": task_queue,
            "specs_by_id": specs_by_id,
            "prompt_shards": shards_list,
            "shard_out_dir": str(shard_out_dir),
            "tokenizer_path": tokenizer_path,
            "manifest_sha": manifest_sha,
            "dtype_str": dtype_str,
            "arithmetic": mode,
            "stop_token_ids": tuple(int(t) for t in stop_token_ids),
            "max_new_tokens": int(max_new_tokens),
            "max_num_seqs": int(max_num_seqs),
            "seed": int(seed),
            "rep_min_pattern": int(rep_min_pattern),
            "rep_max_pattern": int(rep_max_pattern),
            "rep_min_count": int(rep_min_count),
        }
        for rank in range(n_workers)
    ]

    outputs: list[Path] = []
    try:
        run_pool_fail_fast(
            _persistent_vllm_rollout_worker,
            payloads,
            env_overrides=env_overrides,
            start_method="spawn",
            task_queue=task_queue,
        )
        for spec in spec_list:
            spec_sha = spec.manifest_sha or manifest_sha
            merged: list[dict[str, Any]] = []
            shard_times: list[float] = []
            for si in range(len(shards_list)):
                sp = shard_out_dir / f"{spec.job_id}__s{si:02d}.json.gz"
                loaded = load_rollouts_gz(sp, spec_sha, expected_arithmetic=mode)
                if loaded is None:
                    raise RuntimeError(f"Missing rollout shard {sp}")
                merged.extend(loaded[0])
                shard_times.append(float(loaded[1].get("gen_elapsed_s", 0.0)))
            merged.sort(key=lambda r: prompt_order[r["q"]])
            if [r["q"] for r in merged] != [p["q"] for p in prompt_list]:
                raise RuntimeError(f"Merged shard question order mismatch for {spec.job_id}")

            nested = compute_nested_horizon_rollout_stats(merged, horizons=horizons, stop_token_ids=stop_token_ids)
            top_stats = (
                dict(nested[str(max_new_tokens)])
                if str(max_new_tokens) in nested
                else dict(
                    compute_nested_horizon_rollout_stats(merged, [max_new_tokens], stop_token_ids=stop_token_ids)[
                        str(max_new_tokens)
                    ]
                )
            )
            top_stats["nested_horizons"] = nested
            top_stats["rollout_engine"] = "vllm"
            top_stats["rollout_arithmetic"] = mode
            top_stats["enable_prefix_caching"] = False
            top_stats["job_id"] = spec.job_id
            top_stats["rep_idx"] = spec.rep_idx
            top_stats["n_shards"] = len(shards_list)
            top_stats["max_shard_elapsed_s"] = round(max(shard_times) if shard_times else 0.0, 1)
            gen_model_id = spec.generator_model_identity
            if not gen_model_id:
                from examples.mirroropd.research.core.artifacts import file_hash, fingerprint

                st_p = Path(spec.safetensors_path)
                base_id = file_hash(st_p) if st_p.is_file() else str(spec.safetensors_path)
                if spec.delta_safetensors_path and float(spec.scale) != 0.0:
                    dt_p = Path(spec.delta_safetensors_path)
                    delta_id = file_hash(dt_p) if dt_p.is_file() else str(spec.delta_safetensors_path)
                    gen_model_id = fingerprint({"base": base_id, "delta": delta_id, "scale": float(spec.scale)})
                else:
                    gen_model_id = base_id
            generation_protocol = {
                "engine": "vllm",
                "dtype": str(dtype_str),
                "arithmetic": mode,
                "max_new_tokens": int(max_new_tokens),
                "stop_token_ids": [int(t) for t in stop_token_ids],
                "seed": int(seed),
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "enable_prefix_caching": False,
                "rep_min_pattern": int(rep_min_pattern),
                "rep_max_pattern": int(rep_max_pattern),
                "rep_min_count": int(rep_min_count),
            }
            if extra_stats_by_id and spec.job_id in extra_stats_by_id:
                top_stats.update(extra_stats_by_id[spec.job_id])
            outputs.append(
                save_rollouts_gz(
                    Path(spec.out_path),
                    merged,
                    spec_sha,
                    top_stats,
                    generator_role=spec.generator_role,
                    generator_model_identity=gen_model_id,
                    generation_protocol=generation_protocol,
                )
            )
    finally:
        shutil.rmtree(shard_out_dir, ignore_errors=True)
    return outputs
