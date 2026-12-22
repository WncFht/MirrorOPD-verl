# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared multi-GPU orchestration, smart staging, CPU model identity, and affinity scheduling.

Design invariants:
  - Pure-stdlib at top level (safe under ``python3 -S``; zero CUDA initialization in parent).
  - Eliminates `/dev/shm` bloat by loading unmodified HF safetensors directly from disk,
    staging only FSDP2/sharded-vLLM/derived tensors in parallel with ``compute_hash=False``,
    and falling back gracefully to ``paths.tmp_root()`` when ``/dev/shm`` headroom is low.
  - Parallelizes ``populate_teacher_hiddens_multi_gpu`` across all visible GPUs (by bank or
    by trajectory shard when fewer banks than GPUs) without ever touching CUDA in parent.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint
from examples.mirroropd.research.runtime.worker_pool import (
    compute_shard_count,
    run_pool_fail_fast,
    sort_lpt_quadratic,
    split_interleaved,
)

_SHM_HEADROOM_BYTES = 8 * (1024**3)
_HF_WEIGHT_MARKERS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)

__all__ = [
    "build_rollout_spec",
    "claim_next_affinity_task",
    "is_valid_json_artifact",
    "make_staging_dir",
    "populate_teacher_hiddens_multi_gpu",
    "resolve_teacher_model_identity_cpu",
    "run_affinity_worker_pool",
    "run_queue_worker_pool",
    "save_state_dict_safetensors_compat",
    "stage_checkpoints_smart",
    "stage_directions_parallel",
]


def save_state_dict_safetensors_compat(
    state: Mapping[str, Any],
    path: str | Path,
    *,
    compute_hash: bool = False,
) -> str | None:
    """Save CPU state_dict atomically, skipping discarded SHA-256 readback when ``compute_hash=False``."""
    from examples.mirroropd.research.backends import params

    return params.save_state_dict_safetensors_atomic(state, path, compute_hash=compute_hash)


def resolve_teacher_model_identity_cpu(
    teacher_path: str | Path,
    *,
    parameter_dtype: str = "torch.bfloat16",
    attention: str | None = None,
    gpu_tokens: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build ``BankHiddenCache`` model identity purely from disk path matching ``hf.load`` attention."""
    from examples.mirroropd.research.core import cache as research_cache

    resolved_attn = attention if attention is not None else ("flash_attention_2" if gpu_tokens else "sdpa")
    return dict(
        research_cache.model_identity_from_path(
            teacher_path,
            parameter_dtype=parameter_dtype,
            attention=resolved_attn,
        )
    )


def make_staging_dir(prefix: str, *, estimated_bytes: int = 0) -> Path:
    """Allocate temporary staging dir on ``/dev/shm`` when free space suffices, else ``paths.tmp_root()``."""
    shm = Path("/dev/shm")
    if shm.is_dir():
        try:
            free = shutil.disk_usage(shm).free
            if free >= max(0, int(estimated_bytes)) + _SHM_HEADROOM_BYTES:
                return Path(tempfile.mkdtemp(prefix=prefix, dir=str(shm)))
        except OSError:
            pass
    fallback = paths.tmp_root() / "study-staging"
    fallback.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(fallback)))


def _is_hf_dir(root: Path) -> bool:
    return (
        root.is_dir()
        and (root / "config.json").is_file()
        and ((root / "model.safetensors").is_file() or (root / "model.safetensors.index.json").is_file())
    )


def _has_redundant_tied_lm_head(st_path: Path) -> bool:
    dtypes = vllm_rollout.inspect_safetensors_dtypes(st_path)
    return "lm_head.weight" in dtypes and "model.embed_tokens.weight" in dtypes


def _direct_vllm_safetensors(root: Path, *, tie_word_embeddings: bool, may_use_delta: bool) -> str | None:
    """Return on-disk ``model.safetensors`` directly when vLLM can reload it without staging."""
    single_st = root / "model.safetensors"
    if not (root.is_dir() and (root / "config.json").is_file() and single_st.is_file()):
        return None
    if (root / "model.safetensors.index.json").is_file():
        return None
    if may_use_delta and tie_word_embeddings and _has_redundant_tied_lm_head(single_st):
        return None
    return str(single_st.resolve())


def stage_checkpoints_smart(
    ckpt_pairs: Sequence[tuple[str, str]],
    staging_dir: Path,
    *,
    need_vllm_labels: Sequence[str] | None = None,
    tie_word_embeddings: bool = False,
    may_use_delta: bool = False,
    max_workers: int = 4,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(base_load_map, base_vllm_map)`` avoiding redundant 6.88 GiB ``/dev/shm`` copies."""
    from examples.mirroropd.research.backends import params

    vllm_needed = set(lbl for lbl, _ in ckpt_pairs) if need_vllm_labels is None else set(need_vllm_labels)
    base_load_map: dict[str, str] = {}
    base_vllm_map: dict[str, str] = {}
    to_stage: list[tuple[str, str, bool]] = []

    for lbl, raw_cp in ckpt_pairs:
        cp_path = Path(raw_cp).expanduser().resolve()
        if cp_path.is_file() and cp_path.suffix == ".safetensors":
            if tie_word_embeddings and _has_redundant_tied_lm_head(cp_path):
                to_stage.append((lbl, str(cp_path), True))
            else:
                base_load_map[lbl] = str(cp_path)
                if lbl in vllm_needed:
                    base_vllm_map[lbl] = str(cp_path)
            continue

        if _is_hf_dir(cp_path):
            base_load_map[lbl] = str(cp_path)
            if lbl in vllm_needed:
                direct = _direct_vllm_safetensors(
                    cp_path, tie_word_embeddings=tie_word_embeddings, may_use_delta=may_use_delta
                )
                if direct is not None:
                    base_vllm_map[lbl] = direct
                else:
                    to_stage.append((lbl, str(cp_path), False))
        else:
            # FSDP2 .pt checkpoint: gather once into staging_dir for both PyTorch & vLLM workers.
            to_stage.append((lbl, str(cp_path), True))

    if to_stage:

        def _stage_one(entry: tuple[str, str, bool]) -> tuple[str, str, bool]:
            lbl, cp_str, use_for_load = entry
            out_st = staging_dir / "bases" / f"{lbl}.safetensors"
            cp_p = Path(cp_str)
            tie_arg = tie_word_embeddings if (cp_p.is_file() and cp_p.suffix == ".safetensors") else None
            sd = params.load_state_dict_f32_cpu(cp_str, tie_word_embeddings=tie_arg)
            save_state_dict_safetensors_compat(sd, out_st, compute_hash=False)
            del sd
            return lbl, str(out_st), use_for_load

        n_threads = min(max(1, int(max_workers)), len(to_stage))
        if n_threads == 1:
            staged = [_stage_one(e) for e in to_stage]
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                staged = list(pool.map(_stage_one, to_stage))
        for lbl, out_str, use_for_load in staged:
            if use_for_load:
                base_load_map[lbl] = out_str
            if lbl in vllm_needed:
                base_vllm_map[lbl] = out_str

    return base_load_map, base_vllm_map


def stage_directions_parallel(
    dirs_f32: Mapping[str, Mapping[str, Any]],
    staging_dir: Path,
    *,
    existing_hashes: Mapping[str, str] | None = None,
    max_workers: int = 4,
) -> tuple[dict[str, str], dict[str, str]]:
    """Stage derived direction state_dicts in parallel with ``compute_hash=False``."""
    from examples.mirroropd.research.backends import params

    items = list(dirs_f32.items())
    if not items:
        return {}, {}

    def _stage_one(entry: tuple[str, Mapping[str, Any]]) -> tuple[str, str, str]:
        dn, d_sd = entry
        out_st = staging_dir / "dirs" / f"{dn}.safetensors"
        save_state_dict_safetensors_compat(d_sd, out_st, compute_hash=False)
        d_hash = (
            str(existing_hashes[dn])
            if (existing_hashes is not None and dn in existing_hashes)
            else params.hash_state_dict(d_sd)
        )
        return dn, str(out_st), d_hash

    n_threads = min(max(1, int(max_workers)), len(items))
    if n_threads == 1:
        staged = [_stage_one(e) for e in items]
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            staged = list(pool.map(_stage_one, items))

    dir_map = {dn: path_str for dn, path_str, _ in staged}
    dir_hashes = {dn: h for dn, _, h in staged}
    return dir_map, dir_hashes


def is_valid_json_artifact(
    meta_path: Path,
    expected_artifact_id: str,
    file_hash_fields: Sequence[str] = (),
    *,
    expected_file_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any] | None:
    if not meta_path.is_file():
        return None
    try:
        obj = research_io.read(meta_path)
        if obj.get("artifact_id") != expected_artifact_id:
            return None
        for key in file_hash_fields:
            rec = obj.get(key)
            if not isinstance(rec, Mapping):
                return None
            exp_sha = str(rec.get("sha256", ""))
            if not exp_sha:
                return None
            if expected_file_paths is not None and key in expected_file_paths:
                fp = Path(expected_file_paths[key]).resolve()
            elif rec.get("filename"):
                fp = (meta_path.parent / str(rec["filename"])).resolve()
            else:
                fp = Path(str(rec.get("path", "")))
            if not fp.is_file() or file_hash(fp) != exp_sha:
                return None
        return obj
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def build_rollout_spec(
    *,
    job_id: str,
    stage_dir: str | Path,
    safetensors_path: str | Path,
    out_path: str | Path,
    rep_idx: int,
    capture_logprobs: bool,
    manifest_sha: str,
    generator_role: str = "student",
    generator_model_identity: str,
    delta_safetensors_path: str | Path | None = None,
    scale: float = 0.0,
    dtype_str: str = "fp32",
    tie_word_embeddings: bool | None = None,
) -> vllm_rollout.RolloutSpec:
    samples, expected_keys = vllm_rollout.compute_safetensors_weight_samples(
        safetensors_path,
        delta_safetensors_path=delta_safetensors_path,
        scale=float(scale),
        dtype_str=dtype_str,
        tie_word_embeddings=tie_word_embeddings,
    )
    return vllm_rollout.RolloutSpec(
        job_id=job_id,
        stage_dir=str(stage_dir),
        safetensors_path=str(safetensors_path),
        weight_samples=samples,
        out_path=str(out_path),
        rep_idx=int(rep_idx),
        capture_logprobs=bool(capture_logprobs),
        manifest_sha=str(manifest_sha),
        delta_safetensors_path=str(delta_safetensors_path) if delta_safetensors_path is not None else None,
        scale=float(scale),
        expected_hf_keys=expected_keys,
        generator_role=generator_role,
        generator_model_identity=str(generator_model_identity),
    )


# ---------------------------------------------------------------------------
# Multi-GPU Teacher Hidden Population (Zero Parent CUDA)
# ---------------------------------------------------------------------------


def _teacher_hidden_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf
    from examples.mirroropd.research.core.cache import BankHiddenCache
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl.jvp_scoring import load_rollout_records_fast

    rank = int(payload["rank"])
    tasks = payload["tasks"]
    cfg = payload["cfg"]

    configure_worker_device(allow_tf32=False, cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_mod = hf.load(cfg["teacher_path"], dtype="bf16", device=dev)
    cache = BankHiddenCache(
        root=cfg["cache_root"],
        namespace=cfg["namespace"],
        model=cfg["model_identity"],
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=cfg["pack_cap"],
    )

    done = 0
    with torch.no_grad():
        for task in tasks:
            mode = task["mode"]
            if mode == "whole_bank":
                bkey = task["bank_key"]
                trajs = load_rollout_records_fast(task["bank_path"])
                q_ids = [tr.get("q", idx) for idx, tr in enumerate(trajs)]
                lengths = [len(tr["response_ids"]) for tr in trajs]
                hts = hf.hidden_packed(teacher_mod, trajs, pack_cap=cfg["pack_cap"], concat=False)
                cache.put(bkey, task["bank_sha"], q_ids, lengths, hts)
                del hts
            else:
                trajs = load_rollout_records_fast(task["bank_path"])
                idxs: list[int] = task["indices"]
                sub_trajs = [trajs[i] for i in idxs]
                hts = [
                    t.detach().cpu()
                    for t in hf.hidden_packed(teacher_mod, sub_trajs, pack_cap=cfg["pack_cap"], concat=False)
                ]
                out_path = Path(task["shard_out_path"])
                tmp_path = out_path.with_suffix(".pt.tmp")
                torch.save({"indices": idxs, "hiddens": hts}, tmp_path)
                tmp_path.replace(out_path)
                del hts
            done += 1

    del teacher_mod
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"rank": rank, "completed": done}


def populate_teacher_hiddens_multi_gpu(
    teacher_path: str,
    bank_paths: Mapping[str, str],
    bank_shas: Mapping[str, str],
    *,
    gpu_tokens: Sequence[str],
    cache_root: Path,
    namespace: str = "teacher",
    pack_cap: int = 16384,
    model_identity: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Populate ``BankHiddenCache`` across ALL visible GPUs without initializing CUDA in parent."""
    from examples.mirroropd.research.core.cache import BankHiddenCache
    from examples.mirroropd.research.studies.offline_fkl.jvp_scoring import load_rollout_records_fast

    t_ident = (
        dict(model_identity)
        if model_identity is not None
        else resolve_teacher_model_identity_cpu(
            teacher_path,
            parameter_dtype="torch.bfloat16",
            attention=("flash_attention_2" if gpu_tokens else "sdpa"),
        )
    )
    cache = BankHiddenCache(
        root=cache_root,
        namespace=namespace,
        model=t_ident,
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=pack_cap,
    )

    missing: list[dict[str, Any]] = []
    for bkey in sorted(bank_paths):
        bpath, bsha = bank_paths[bkey], bank_shas[bkey]
        trajs = load_rollout_records_fast(bpath)
        q_ids = [tr.get("q", idx) for idx, tr in enumerate(trajs)]
        lengths = [len(tr["response_ids"]) for tr in trajs]
        if cache.path(bkey, bsha, q_ids, lengths).is_file():
            continue
        missing.append({"bank_key": bkey, "bank_path": bpath, "bank_sha": bsha, "q_ids": q_ids, "lengths": lengths})

    if not missing:
        return cache, t_ident

    # CPU-only mode (e.g. tiny-Qwen3 unit tests): run directly in-process to avoid spawn overhead.
    if not gpu_tokens:
        import torch

        from examples.mirroropd.research.backends import hf

        teacher_mod = hf.load(teacher_path, dtype="bf16", device=torch.device("cpu"))
        with torch.no_grad():
            for info in missing:
                trajs = load_rollout_records_fast(info["bank_path"])
                hts = hf.hidden_packed(teacher_mod, trajs, pack_cap=pack_cap, concat=False)
                cache.put(info["bank_key"], info["bank_sha"], info["q_ids"], info["lengths"], hts)
        del teacher_mod
        return cache, t_ident

    n_gpus = len(gpu_tokens)
    w_cfg = {
        "teacher_path": str(teacher_path),
        "cache_root": str(cache_root),
        "namespace": namespace,
        "model_identity": t_ident,
        "pack_cap": int(pack_cap),
    }

    if len(missing) >= n_gpus or max(len(m["lengths"]) for m in missing) < 2:
        ordered = sort_lpt_quadratic(missing, lambda m: m["lengths"], alpha=1.0, beta=1e-4)
        n_w = compute_shard_count(len(ordered), n_gpus)
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_w)]
        loads = [0.0] * n_w
        for m in ordered:
            target = min(range(n_w), key=lambda r: (loads[r], r))
            buckets[target].append({"mode": "whole_bank", **m})
            loads[target] += float(sum(m["lengths"]))
        payloads = [{"rank": r, "tasks": buckets[r], "cfg": w_cfg} for r in range(n_w)]
        env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)]
        run_pool_fail_fast(_teacher_hidden_worker, payloads, env_overrides=env_overrides)
        return cache, t_ident

    # Fewer missing banks than GPUs (e.g. 5 Stage-4A banks or 1 stationary bank on 8 GPUs):
    # shard trajectories across all visible GPUs and reassemble atomically on CPU.
    import torch

    cache.root.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tempfile.mkdtemp(prefix="teacher_shards_", dir=str(cache.root.parent)))
    try:
        shard_tasks: list[tuple[float, dict[str, Any]]] = []
        bank_shard_files: dict[str, list[Path]] = {}
        shards_per_bank = max(2, (n_gpus + len(missing) - 1) // len(missing))
        for m in missing:
            bkey = m["bank_key"]
            n_tr = len(m["lengths"])
            # Sort indices longest-first before interleaved sharding for balanced GPU load.
            sorted_idx = sorted(range(n_tr), key=lambda i: -m["lengths"][i])
            idx_shards = split_interleaved(sorted_idx, min(shards_per_bank, n_tr))
            bank_shard_files[bkey] = []
            for s_i, idxs in enumerate(idx_shards):
                spath = shard_dir / f"{fingerprint({'k': bkey, 's': s_i})[:16]}.pt"
                bank_shard_files[bkey].append(spath)
                cost = float(sum(m["lengths"][i] for i in idxs))
                shard_tasks.append(
                    (
                        cost,
                        {
                            "mode": "traj_shard",
                            "bank_key": bkey,
                            "bank_path": m["bank_path"],
                            "indices": idxs,
                            "shard_out_path": str(spath),
                        },
                    )
                )

        shard_tasks.sort(key=lambda x: -x[0])
        n_w = compute_shard_count(len(shard_tasks), n_gpus)
        buckets = [[] for _ in range(n_w)]
        loads = [0.0] * n_w
        for cost, task in shard_tasks:
            target = min(range(n_w), key=lambda r: (loads[r], r))
            buckets[target].append(task)
            loads[target] += cost

        payloads = [{"rank": r, "tasks": buckets[r], "cfg": w_cfg} for r in range(n_w)]
        env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)]
        run_pool_fail_fast(_teacher_hidden_worker, payloads, env_overrides=env_overrides)

        for m in missing:
            bkey = m["bank_key"]
            assembled: list[Any] = [None] * len(m["lengths"])
            for spath in bank_shard_files[bkey]:
                shard_obj = torch.load(spath, map_location="cpu", weights_only=True)
                for idx_i, h_t in zip(shard_obj["indices"], shard_obj["hiddens"], strict=True):
                    assembled[idx_i] = h_t
            cache.put(bkey, m["bank_sha"], m["q_ids"], m["lengths"], assembled)
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)

    return cache, t_ident


# ---------------------------------------------------------------------------
# Affinity-Aware Work-Stealing Pool & Generic Queue Pool
# ---------------------------------------------------------------------------


def claim_next_affinity_task(
    task_metas: Sequence[tuple[int, float]],
    claimed_flags: Any,
    active_groups: Any,
    claim_lock: Any,
    rank: int,
    current_group: int,
) -> tuple[int, int] | None:
    """Atomically claim the next unclaimed task prioritizing ``current_group`` affinity + LPT cost.

    ``task_metas`` is ordered descending by cost and stores ``(group_id, cost)`` per task.
    Returns ``(task_idx, group_id)`` or ``None`` when all tasks have been claimed.
    """
    with claim_lock:
        # 1. Prefer highest-cost unclaimed task matching our already-loaded checkpoint/scorer group.
        if current_group >= 0:
            for idx, (gid, _) in enumerate(task_metas):
                if claimed_flags[idx] == 0 and gid == current_group:
                    claimed_flags[idx] = 1
                    active_groups[rank] = gid
                    return idx, gid

        # 2. Otherwise prefer highest-cost unclaimed task from a group not currently active on another GPU.
        busy_groups = {active_groups[i] for i in range(len(active_groups)) if i != rank and active_groups[i] >= 0}
        for idx, (gid, _) in enumerate(task_metas):
            if claimed_flags[idx] == 0 and gid not in busy_groups:
                claimed_flags[idx] = 1
                active_groups[rank] = gid
                return idx, gid

        # 3. Dynamic work-stealing fallback: claim highest-cost remaining task overall.
        for idx, (gid, _) in enumerate(task_metas):
            if claimed_flags[idx] == 0:
                claimed_flags[idx] = 1
                active_groups[rank] = gid
                return idx, gid

        active_groups[rank] = -1
        return None


def run_affinity_worker_pool(
    worker_fn: Callable[[dict[str, Any]], Any],
    items: Sequence[tuple[Any, float, Any]],
    cfg: Mapping[str, Any],
    gpu_tokens: Sequence[str],
) -> list[Any]:
    """Run ``worker_fn`` across GPUs with dynamic scorer/ckpt affinity work-stealing.

    Each element of ``items`` is ``(affinity_key, cost, payload)``.
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda x: -float(x[1]))
    group_map: dict[Any, int] = {}
    task_metas: list[tuple[int, float]] = []
    task_payloads: list[Any] = []
    for akey, cost, item_payload in ordered:
        gid = group_map.setdefault(akey, len(group_map))
        task_metas.append((gid, float(cost)))
        task_payloads.append(item_payload)

    n_w = compute_shard_count(len(task_payloads), max(1, len(gpu_tokens)))
    ctx = multiprocessing.get_context("spawn")
    claimed_flags = ctx.Array("b", len(task_payloads), lock=False)
    active_groups = ctx.Array("i", [-1] * n_w, lock=False)
    claim_lock = ctx.Lock()

    worker_payloads = [
        {
            "rank": r,
            "tasks": task_payloads,
            "task_metas": task_metas,
            "claimed_flags": claimed_flags,
            "active_groups": active_groups,
            "claim_lock": claim_lock,
            "cfg": dict(cfg),
        }
        for r in range(n_w)
    ]
    env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
    return run_pool_fail_fast(worker_fn, worker_payloads, env_overrides=env_overrides)


def run_queue_worker_pool(
    worker_fn: Callable[[dict[str, Any]], Any],
    items: Sequence[Any],
    cfg: Mapping[str, Any],
    gpu_tokens: Sequence[str],
) -> list[Any]:
    """Run ``worker_fn`` over a simple FIFO spawn queue across visible GPUs."""
    if not items:
        return []
    n_w = compute_shard_count(len(items), max(1, len(gpu_tokens)))
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    for item in items:
        q.put(item)
    for _ in range(n_w):
        q.put(None)

    payloads = [{"rank": r, "task_queue": q, "cfg": dict(cfg)} for r in range(n_w)]
    env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
    return run_pool_fail_fast(worker_fn, payloads, env_overrides=env_overrides, task_queue=q)
