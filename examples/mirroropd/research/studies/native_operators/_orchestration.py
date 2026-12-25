# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared multi-GPU orchestration, smart staging, argument validation, and affinity scheduling.

Design invariants:
  - Pure-stdlib at top level (safe under ``python3 -S``; zero CUDA initialization in parent).
  - Loads unmodified HF safetensors directly from disk; stages only FSDP2/derived tensors.
  - Parallelizes ``populate_teacher_hiddens_multi_gpu`` across all visible GPUs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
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
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint
from examples.mirroropd.research.runtime.worker_pool import (
    compute_shard_count,
    run_pool_fail_fast,
    sort_lpt_quadratic,
    split_interleaved,
)

_SHM_HEADROOM_BYTES = 8 * (1024**3)

__all__ = [
    "assert_disjoint_panels",
    "build_response_pair_identity",
    "build_rollout_spec",
    "build_stage4a_cell_identity",
    "claim_next_affinity_task",
    "is_valid_json_artifact",
    "load_excluded_prompts_and_q_ids",
    "load_response_prompt_panels",
    "load_study_prompts",
    "load_verified_paired_response",
    "make_staging_dir",
    "parse_kv_pairs",
    "populate_teacher_hiddens_multi_gpu",
    "resolve_teacher_model_identity_cpu",
    "resolve_template_hf",
    "run_affinity_worker_pool",
    "run_queue_worker_pool",
    "stage_checkpoints_smart",
    "stage_directions_parallel",
    "validate_cross_eval_args",
    "validate_radii",
    "validate_response_args",
    "validate_stationary_bank",
]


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
    """Return ``(base_load_map, base_vllm_map)`` avoiding redundant ``/dev/shm`` copies."""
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
            to_stage.append((lbl, str(cp_path), True))

    if to_stage:

        def _stage_one(entry: tuple[str, str, bool]) -> tuple[str, str, bool]:
            lbl, cp_str, use_for_load = entry
            out_st = staging_dir / "bases" / f"{lbl}.safetensors"
            cp_p = Path(cp_str)
            tie_arg = tie_word_embeddings if (cp_p.is_file() and cp_p.suffix == ".safetensors") else None
            sd = params.load_state_dict_f32_cpu(cp_str, tie_word_embeddings=tie_arg)
            params.save_state_dict_safetensors_atomic(sd, out_st, compute_hash=False)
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
        params.save_state_dict_safetensors_atomic(d_sd, out_st, compute_hash=False)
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


def _teacher_hidden_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf
    from examples.mirroropd.research.core.cache import BankHiddenCache
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.native_operators.jvp_scoring import load_rollout_records_fast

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
    from examples.mirroropd.research.studies.native_operators.jvp_scoring import load_rollout_records_fast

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


def claim_next_affinity_task(
    task_metas: Sequence[tuple[int, float]],
    claimed_flags: Any,
    active_groups: Any,
    claim_lock: Any,
    rank: int,
    current_group: int,
) -> tuple[int, int] | None:
    """Atomically claim the next unclaimed task prioritizing ``current_group`` affinity + LPT cost."""
    with claim_lock:
        if current_group >= 0:
            for idx, (gid, _) in enumerate(task_metas):
                if claimed_flags[idx] == 0 and gid == current_group:
                    claimed_flags[idx] = 1
                    active_groups[rank] = gid
                    return idx, gid

        busy_groups = {active_groups[i] for i in range(len(active_groups)) if i != rank and active_groups[i] >= 0}
        for idx, (gid, _) in enumerate(task_metas):
            if claimed_flags[idx] == 0 and gid not in busy_groups:
                claimed_flags[idx] = 1
                active_groups[rank] = gid
                return idx, gid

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
    """Run ``worker_fn`` across GPUs with dynamic scorer/ckpt affinity work-stealing."""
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


# ---------------------------------------------------------------------------
# Pure-Stdlib Argument, Panel & Provenance Validators
# ---------------------------------------------------------------------------


def parse_kv_pairs(items: Sequence[str], flag: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag} expects KEY=VAL, got {raw!r}")
        key, val = (part.strip() for part in raw.split("=", 1))
        if not key or not val or key in seen:
            raise ValueError(f"Invalid or duplicate entry in {flag}: {raw!r}")
        seen.add(key)
        out.append((key, val))
    return out


def validate_radii(raw: str) -> list[float]:
    if not raw.strip():
        return []
    radii = sorted(float(x.strip()) for x in raw.split(",") if x.strip())
    if any((not math.isfinite(r)) or r <= 0.0 for r in radii):
        raise ValueError(f"Radii must be finite positive, got {radii!r}")
    tags = [f"r{int(round(r * 10000)):05d}" for r in radii]
    keys = [f"{r:g}" for r in radii]
    if len(set(tags)) != len(tags) or len(set(keys)) != len(keys):
        raise ValueError(f"Radius tag/key collision in {radii!r}")
    return radii


def load_excluded_prompts_and_q_ids(panel_gz: Path | None, exclude_json: str = "") -> tuple[list[list[int]], list[Any]]:
    """Extract BOTH prompt token sequences and ``q`` IDs for strict dual disjointness."""
    from examples.mirroropd.research.studies.native_operators.jvp_scoring import load_frozen_panel

    excl_prompts: list[list[int]] = []
    excl_q_ids: list[Any] = []
    if panel_gz is not None and panel_gz.is_file():
        for bank_rows in load_frozen_panel(panel_gz, n_questions=None).values():
            for row in bank_rows:
                excl_prompts.append([int(t) for t in row["prompt"]])
                if "q" in row:
                    excl_q_ids.append(row["q"])
    if exclude_json:
        ep = Path(exclude_json).expanduser().resolve()
        loaded = json.loads(ep.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"--exclude-prompts-json must contain a JSON list, got {type(loaded).__name__}")
        for row in loaded:
            excl_prompts.append([int(t) for t in row["prompt"]])
            if "q" in row:
                excl_q_ids.append(row["q"])
    return excl_prompts, excl_q_ids


def assert_disjoint_panels(
    fit_prompts: Sequence[Mapping[str, Any]], confirm_prompts: Sequence[Mapping[str, Any]]
) -> None:
    """Assert strict dual disjointness between fit and confirmation panels on BOTH ``q`` IDs and tokens."""
    if not fit_prompts or not confirm_prompts:
        raise ValueError(f"Both fit ({len(fit_prompts)}) and confirm ({len(confirm_prompts)}) panels must be non-empty")

    def _collect(panel: Sequence[Mapping[str, Any]], label: str) -> tuple[set[Any], set[tuple[int, ...]]]:
        qs: set[Any] = set()
        toks: set[tuple[int, ...]] = set()
        for idx, row in enumerate(panel):
            q_id = row.get("q")
            t_seq = tuple(int(t) for t in row.get("prompt", ()))
            if q_id is None or not t_seq:
                raise ValueError(f"Invalid {label} prompt entry at index {idx}: {row!r}")
            if q_id in qs:
                raise ValueError(f"Duplicate q ID {q_id!r} inside {label} prompt panel")
            if t_seq in toks:
                raise ValueError(f"Duplicate prompt token sequence inside {label} prompt panel (q={q_id!r})")
            qs.add(q_id)
            toks.add(t_seq)
        return qs, toks

    fit_qs, fit_toks = _collect(fit_prompts, "fit")
    confirm_qs, confirm_toks = _collect(confirm_prompts, "confirm")
    if fit_qs & confirm_qs:
        raise ValueError(
            f"Fit and confirm prompt panels share overlapping q IDs: {sorted(map(str, fit_qs & confirm_qs))[:5]}"
        )
    if fit_toks & confirm_toks:
        raise ValueError(
            f"Fit and confirm prompt panels share {len(fit_toks & confirm_toks)} overlapping prompt token sequence(s)"
        )


def _validate_bank_provenance_stats(
    stats_map: Mapping[str, Any],
    source_desc: str | Path,
    *,
    expected_arithmetic: str | None = None,
    expected_generator_role: str | None = None,
    expected_generator_model_identity: str | None = None,
    expected_generation_protocol: Mapping[str, Any] | None = None,
    require_provenance: bool = True,
) -> None:
    if expected_arithmetic is not None:
        vllm_rollout.assert_matching_arithmetic(stats_map.get("rollout_arithmetic"), expected_arithmetic)
    if not (
        require_provenance
        or expected_generator_role
        or expected_generator_model_identity
        or expected_generation_protocol
    ):
        return

    actual_role = stats_map.get("generator_role")
    if actual_role not in {"student", "teacher"}:
        raise ValueError(f"Rollout bank {source_desc} missing valid generator_role provenance (got {actual_role!r})")
    if expected_generator_role is not None and actual_role != expected_generator_role:
        raise ValueError(
            f"Rollout bank {source_desc} generator_role mismatch: "
            f"expected {expected_generator_role!r}, got {actual_role!r}"
        )

    actual_model_id = stats_map.get("generator_model_identity")
    if not isinstance(actual_model_id, str) or not actual_model_id.strip():
        raise ValueError(f"Rollout bank {source_desc} missing generator_model_identity provenance")
    if expected_generator_model_identity is not None and actual_model_id != expected_generator_model_identity:
        raise ValueError(
            f"Rollout bank {source_desc} generator_model_identity mismatch: "
            f"expected {expected_generator_model_identity!r}, got {actual_model_id!r}"
        )

    actual_proto = stats_map.get("generation_protocol")
    if not isinstance(actual_proto, Mapping) or not actual_proto:
        raise ValueError(f"Rollout bank {source_desc} missing generation_protocol provenance")
    if expected_arithmetic is not None and "arithmetic" in actual_proto:
        vllm_rollout.assert_matching_arithmetic(str(actual_proto["arithmetic"]), expected_arithmetic)
    if expected_generation_protocol is not None:
        for key, exp_val in expected_generation_protocol.items():
            if actual_proto.get(key) != exp_val:
                raise ValueError(
                    f"Rollout bank {source_desc} generation_protocol[{key!r}] mismatch: "
                    f"expected {exp_val!r}, got {actual_proto.get(key)!r}"
                )


def validate_stationary_bank(
    bank_path: str | Path,
    prompts: Sequence[Mapping[str, Any]],
    prompts_sha: str,
    *,
    expected_arithmetic: str | None = None,
    expected_generator_role: str | None = None,
    expected_generator_model_identity: str | None = None,
    expected_generation_protocol: Mapping[str, Any] | None = None,
    require_provenance: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    target = Path(bank_path).expanduser().resolve()
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    records = payload["records"]
    stats_map = dict(payload.get("rollout_stats") or {})
    if [r.get("q") for r in records] != [p["q"] for p in prompts]:
        raise ValueError(f"Stationary bank {target} question order mismatch")
    actual_prompt_check = [{"q": r["q"], "prompt": list(r["prompt_ids"])} for r in records]
    if prompts_sha not in (canonical_json_digest(actual_prompt_check), fingerprint(actual_prompt_check)):
        raise ValueError(f"Stationary bank {target} prompts_sha256 mismatch")
    _validate_bank_provenance_stats(
        stats_map,
        target,
        expected_arithmetic=expected_arithmetic,
        expected_generator_role=expected_generator_role,
        expected_generator_model_identity=expected_generator_model_identity,
        expected_generation_protocol=expected_generation_protocol,
        require_provenance=require_provenance,
    )
    return records, stats_map, file_hash(target)


def validate_cross_eval_args(args: argparse.Namespace, *, expected_teacher_identity: str | None = None) -> None:
    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    stationary = bool(str(args.stationary_bank_path or "").strip())
    if args.generator_role == "teacher" and not stationary:
        raise ValueError("--generator-role teacher requires a verified teacher-generated --stationary-bank-path")
    budgets = [float(k) for k, _ in parse_kv_pairs(args.checkpoints, "--checkpoints")]
    if len(budgets) < 2 or any((not math.isfinite(b)) or b <= 0.0 for b in budgets):
        raise ValueError(f"cross-eval requires >=2 finite positive budgets, got {budgets!r}")
    if any(b2 <= b1 for b1, b2 in zip(budgets[:-1], budgets[1:], strict=True)):
        raise ValueError(f"cross-eval budgets must be strictly increasing, got {budgets!r}")
    if stationary:
        sb = Path(str(args.stationary_bank_path)).expanduser().resolve()
        with gzip.open(sb, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        exp_model_id = expected_teacher_identity if args.generator_role == "teacher" else None
        if args.generator_role == "teacher" and exp_model_id is None:
            t_arg = str(getattr(args, "teacher_model", "") or "").strip()
            if t_arg and Path(t_arg).expanduser().exists():
                from examples.mirroropd.research.backends import params

                exp_model_id = params.checkpoint_fingerprint(Path(t_arg).expanduser())["identity"]
        _validate_bank_provenance_stats(
            payload["rollout_stats"],
            sb,
            expected_arithmetic=arith,
            expected_generator_role=str(args.generator_role),
            expected_generator_model_identity=exp_model_id,
            require_provenance=True,
        )


def validate_response_args(args: argparse.Namespace) -> None:
    vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    for flag, val in (("--eps", args.eps), ("--delta-h", args.delta_h), ("--target-step-norm", args.target_step_norm)):
        if not (math.isfinite(float(val)) and float(val) > 0.0):
            raise ValueError(f"{flag} must be finite positive, got {val!r}")
    branches = [x.strip() for x in str(args.branches).split(",") if x.strip()]
    if not branches or any(b not in ("centered", "raw") for b in branches):
        raise ValueError(f"Invalid --branches={args.branches!r}")
    avail_preconds = ["euclid"] + (["adam_diag"] if str(args.fsdp_ckpt or "").strip() else [])
    if args.preconds != "all":
        req = [x.strip() for x in str(args.preconds).split(",") if x.strip()]
        if not req or any(p not in avail_preconds for p in req):
            raise ValueError(f"Invalid --preconds={args.preconds!r}; available={avail_preconds}")
    steps = [int(x.strip()) for x in str(args.steps).split(",") if x.strip()]
    if not steps or any(s <= 0 for s in steps):
        raise ValueError(f"Invalid --steps={args.steps!r}")


def resolve_template_hf(candidates: Sequence[str], explicit: str = "") -> str:
    for raw in ([explicit] if explicit else []) + list(candidates):
        p = Path(raw).expanduser()
        if (p / "config.json").is_file():
            return str(p.resolve())
        if (p / "hf" / "config.json").is_file():
            return str((p / "hf").resolve())
    raise FileNotFoundError("Could not resolve HF template directory; pass --template-hf-dir explicitly")


def load_study_prompts(args: argparse.Namespace, template_hf: str) -> tuple[list[dict[str, Any]], str]:
    from examples.mirroropd.research.studies.native_operators._constants import (
        default_canonical_panel_path,
        default_math500_parquet,
    )
    from examples.mirroropd.research.studies.native_operators.jvp_scoring import (
        load_fresh_heldout_prompts,
        load_frozen_panel,
    )

    panel_p = Path(args.panel_gz) if getattr(args, "panel_gz", "") else default_canonical_panel_path()
    fresh_p = Path(args.fresh_parquet) if getattr(args, "fresh_parquet", "") else default_math500_parquet()
    exclude_json = str(getattr(args, "exclude_prompts_json", "") or "")

    if args.prompt_source == "fresh64":
        excl_prompts, excl_q_ids = load_excluded_prompts_and_q_ids(panel_p, exclude_json)
        prompts = load_fresh_heldout_prompts(
            fresh_p,
            template_hf,
            n_questions=int(args.n_questions),
            exclude_prompts=excl_prompts,
            exclude_q_ids=excl_q_ids,
            seed=int(args.prompt_seed),
        )
    elif args.prompt_source == "panel64":
        if exclude_json:
            raise ValueError("--exclude-prompts-json is unsupported with --prompt-source panel64")
        prompts = [
            {"q": r["q"], "prompt": list(r["prompt"])}
            for r in load_frozen_panel(panel_p, n_questions=int(args.n_questions))["initial"]
        ]
    else:
        raise ValueError(f"Unknown --prompt-source={args.prompt_source!r}")
    return prompts, canonical_json_digest(prompts)


def load_response_prompt_panels(
    args: argparse.Namespace, template_hf: str
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], str]:
    from examples.mirroropd.research.studies.native_operators._constants import (
        default_canonical_panel_path,
        default_math500_parquet,
    )
    from examples.mirroropd.research.studies.native_operators.jvp_scoring import (
        load_fresh_heldout_prompts,
        load_frozen_panel,
    )

    fit_prompts, fit_sha = load_study_prompts(args, template_hf)
    if args.independence_protocol == "independent_regeneration":
        return fit_prompts, fit_sha, fit_prompts, fit_sha
    if args.independence_protocol != "disjoint_prompt_panels":
        raise ValueError(f"Unsupported --independence-protocol={args.independence_protocol!r}")

    panel_p = Path(args.panel_gz) if getattr(args, "panel_gz", "") else default_canonical_panel_path()
    fresh_p = Path(args.fresh_parquet) if getattr(args, "fresh_parquet", "") else default_math500_parquet()
    n_q = int(args.n_questions)
    if args.prompt_source == "fresh64":
        excl_p, excl_q = load_excluded_prompts_and_q_ids(panel_p, str(getattr(args, "exclude_prompts_json", "") or ""))
        for row in fit_prompts:
            excl_p.append([int(t) for t in row["prompt"]])
            excl_q.append(row["q"])
        confirm_prompts = load_fresh_heldout_prompts(
            fresh_p,
            template_hf,
            n_questions=n_q,
            exclude_prompts=excl_p,
            exclude_q_ids=excl_q,
            seed=int(args.prompt_seed) + 1,
        )
    else:
        fit_qs = {row["q"] for row in fit_prompts}
        fit_toks = {tuple(int(t) for t in row["prompt"]) for row in fit_prompts}
        confirm_prompts: list[dict[str, Any]] = []
        seen_qs: set[Any] = set()
        seen_toks: set[tuple[int, ...]] = set()
        for r in load_frozen_panel(panel_p, n_questions=None)["initial"]:
            tk = tuple(int(t) for t in r["prompt"])
            if r["q"] in fit_qs or tk in fit_toks or r["q"] in seen_qs or tk in seen_toks:
                continue
            seen_qs.add(r["q"])
            seen_toks.add(tk)
            confirm_prompts.append({"q": r["q"], "prompt": list(r["prompt"])})
            if len(confirm_prompts) == n_q:
                break
        if len(confirm_prompts) < n_q:
            raise ValueError(
                f"disjoint_prompt_panels requires {n_q} disjoint confirmation prompts, "
                f"only {len(confirm_prompts)} remain"
            )
    assert_disjoint_panels(fit_prompts, confirm_prompts)
    return fit_prompts, fit_sha, confirm_prompts, canonical_json_digest(confirm_prompts)


def build_stage4a_cell_identity(
    *,
    bank_sha256: str,
    scorer_identity: str,
    teacher_model_id: str,
    arithmetic: str,
    vocab_precision: str,
    batch_size: int,
    chunk_size: int,
    impl_digest: str,
) -> dict[str, Any]:
    bs, cs = int(batch_size), int(chunk_size)
    return {
        "bk": str(bank_sha256),
        "sc": str(scorer_identity),
        "tm": str(teacher_model_id),
        "arith": str(arithmetic),
        "vp": str(vocab_precision),
        "batch_size": bs,
        "chunk_size": cs,
        "exact_singleton": bool(bs == 1 or str(vocab_precision) == "fp64_ref"),
        "impl": str(impl_digest),
    }


def build_response_pair_identity(
    *,
    pair_id: str,
    kind: str,
    panel_role: str,
    prompts_sha256: str,
    loss_mode: str,
    teacher_identity: str,
    student_identity: str,
    direction_hash: str,
    preconditioner_identity: Mapping[str, Any],
    step_size: float,
    eps: float,
    steps: Sequence[int],
    arithmetic: str,
    precision: str,
    bank_pos_sha256: str,
    bank_neg_sha256: str,
    branch_mode: str,
    common_g0_sha256: str | None,
    init_sgn: int,
    chunk_size: int,
    impl_digest: str,
) -> dict[str, Any]:
    if branch_mode not in ("centered", "raw"):
        raise ValueError(f"Invalid branch_mode={branch_mode!r}")
    if branch_mode == "centered" and (not isinstance(common_g0_sha256, str) or not common_g0_sha256.strip()):
        raise ValueError("Centered Stage 4B response branch requires a non-empty common_g0_sha256")
    step_list = [int(s) for s in steps]
    return {
        "pair_id": str(pair_id),
        "kind": str(kind),
        "panel_role": str(panel_role),
        "prompts_sha256": str(prompts_sha256),
        "loss_mode": str(loss_mode),
        "teacher_identity": str(teacher_identity),
        "student_identity": str(student_identity),
        "direction_hash": str(direction_hash),
        "preconditioner_identity": dict(preconditioner_identity),
        "step_size": float(step_size),
        "eps": float(eps),
        "n_steps": len(step_list),
        "steps": step_list,
        "arithmetic": str(arithmetic),
        "precision": str(precision),
        "bank_pos_sha256": str(bank_pos_sha256),
        "bank_neg_sha256": str(bank_neg_sha256),
        "branch_mode": str(branch_mode),
        "common_g0_sha256": str(common_g0_sha256) if branch_mode == "centered" else None,
        "init_sgn": int(init_sgn),
        "chunk_size": int(chunk_size),
        "impl_digest": str(impl_digest),
    }


def load_verified_paired_response(branch_dir: str | Path, pair_id: str, expected_artifact_id: str) -> dict[str, Any]:
    from examples.mirroropd.research.studies.native_operators.response_engine import load_paired_response

    bdir = Path(branch_dir).expanduser().resolve()
    meta_p, pt_p = bdir / f"{pair_id}.json", bdir / f"{pair_id}.pt"
    meta = is_valid_json_artifact(
        meta_p, expected_artifact_id, ("paired_file",), expected_file_paths={"paired_file": pt_p}
    )
    if meta is None:
        raise RuntimeError(f"Missing, stale, or corrupted Stage 4B pair artifact: {meta_p} / {pt_p}")
    return load_paired_response(
        pt_p, expected_sha256=str(meta["paired_file"]["sha256"]), expected_artifact_id=expected_artifact_id
    )
