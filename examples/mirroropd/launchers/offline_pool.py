# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline trajectory pool generator using MirrorOPD's OfflineCheckpointEngine.

Audit-hardened invariants:
- Separates ``--prompt-tokenizer`` (student model) from ``--teacher-model`` (rollout generator)
  and asserts identical vocabularies.
- Enforces protocol binding on resume via shard metadata; reuses ``verl.trainer.evaluation.jsonl``
  for crash-safe JSONL recovery.
- Pure-stdlib at module import time (passes ``python3 -S``); uses ``launchers.runtime`` fail-fast pool.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import offline_data, runtime


def _checkpoint_identity(model_path: str | Path) -> str:
    from verl.experimental.rollout_policy.identity import checkpoint_identity

    return str(checkpoint_identity(Path(model_path).resolve()))


def _load_existing_jsonl(jsonl_path: Path, *, allow_truncate_corrupt_tail: bool = True) -> dict[str, dict[str, Any]]:
    """Read completed JSONL records via ``verl.trainer.evaluation.jsonl`` with strict schema validation."""
    from verl.trainer.evaluation import jsonl as eval_jsonl

    completed: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return completed
    try:
        rows = eval_jsonl.records(jsonl_path, repair=allow_truncate_corrupt_tail)
    except Exception as exc:
        raise RuntimeError(f"Corrupt JSONL in {jsonl_path}: {exc}") from exc

    for idx, rec in enumerate(rows):
        if not isinstance(rec, dict):
            raise RuntimeError(f"Expected JSON object at {jsonl_path}:{idx + 1}")
        try:
            offline_data.validate_trajectory_record(rec)
        except Exception as exc:
            raise RuntimeError(f"Invalid trajectory at {jsonl_path}:{idx + 1}: {exc}") from exc
        tid = str(rec["trajectory_id"])
        if tid in completed:
            raise RuntimeError(f"Duplicate trajectory_id {tid!r} in {jsonl_path}")
        completed[tid] = rec
    return completed


def _protocol_fingerprint(
    *,
    prompt_parquet_sha256: str,
    prompt_tokenizer_identity: str,
    teacher_identity: str,
    samples_per_prompt: int,
    base_seed: int,
    max_prompt_tokens: int,
    sampling_meta: dict[str, Any],
    max_prompts: int | None,
) -> dict[str, Any]:
    return {
        "schema": 1,
        "prompt_parquet_sha256": prompt_parquet_sha256,
        "prompt_tokenizer_identity": prompt_tokenizer_identity,
        "teacher_checkpoint_identity": teacher_identity,
        "samples_per_prompt": samples_per_prompt,
        "base_seed": base_seed,
        "max_prompt_tokens": max_prompt_tokens,
        "max_prompts": max_prompts,
        "sampling_config": sampling_meta,
    }


def _check_or_write_protocol(meta_path: Path, expected: dict[str, Any], has_existing_data: bool) -> None:
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != expected:
            raise RuntimeError(
                f"Shard protocol mismatch at {meta_path}: refusing to mix trajectories from a different protocol.\n"
                f"Saved:    {saved}\nExpected: {expected}"
            )
    elif has_existing_data:
        raise RuntimeError(f"Found existing shard data without protocol metadata {meta_path}; refusing unsafe resume.")
    else:
        paths.write_json_atomic(meta_path, expected)


def run_shard(
    *,
    teacher_model: str,
    prompt_tokenizer_model: str,
    prompt_parquet: str,
    output_dir: Path,
    shard_index: int,
    num_shards: int,
    samples_per_prompt: int = 4,
    base_seed: int = 42,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    repetition_penalty: float = 1.0,
    max_prompt_tokens: int = 4096,
    max_response_tokens: int = 16384,
    enable_thinking: bool = False,
    generation_prompt_suffix_ids: Sequence[int] = (),
    stop_token_ids: Sequence[int] = (),
    repetition_detection: dict[str, int] | None = None,
    expected_parquet_sha256: str | None = None,
    expected_prompts: int | None = None,
    max_prompts: int | None = None,
    max_num_seqs: int = 64,
    request_window: int = 128,
    max_num_batched_tokens: int = 32768,
    gpu_memory_utilization: float = 0.90,
    kv_cache_dtype: str = "auto",
    enforce_eager: bool = False,
    compilation_mode: int = 0,
    tensor_parallel_size: int = 1,
) -> Path:
    """Run one tensor-parallel OfflineCheckpointEngine shard and persist completed trajectories to JSONL."""
    from transformers import AutoTokenizer

    from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig
    from verl.workers.config.rollout import validate_repetition_detection

    if request_window < max_num_seqs:
        raise ValueError(f"request_window ({request_window}) must be >= max_num_seqs ({max_num_seqs})")

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / f"shard_{shard_index:02d}_of_{num_shards:02d}.jsonl"
    proto_path = output_dir / f"shard_{shard_index:02d}_of_{num_shards:02d}.protocol.json"
    stats_path = output_dir / f"shard_{shard_index:02d}_of_{num_shards:02d}.stats.json"

    prompt_tokenizer = AutoTokenizer.from_pretrained(prompt_tokenizer_model, trust_remote_code=True)
    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=True)
    if prompt_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("Prompt tokenizer and teacher tokenizer must share an identical vocabulary mapping")

    all_tasks = offline_data.load_prompt_tasks(
        prompt_parquet,
        prompt_tokenizer,
        samples_per_prompt=samples_per_prompt,
        base_seed=base_seed,
        max_prompt_tokens=max_prompt_tokens,
        enable_thinking=enable_thinking,
        expected_sha256=expected_parquet_sha256,
        expected_prompts=expected_prompts,
        max_prompts=max_prompts,
    )
    my_tasks = offline_data.shard_tasks(all_tasks, shard_index, num_shards)

    suffix_ids = [int(t) for t in generation_prompt_suffix_ids]
    if len(suffix_ids) >= max_response_tokens:
        raise ValueError(
            f"generation_prompt_suffix_ids len ({len(suffix_ids)}) >= max_response_tokens ({max_response_tokens})"
        )
    stops = [int(t) for t in stop_token_ids]
    rep_cfg = validate_repetition_detection(repetition_detection) if repetition_detection is not None else None
    teacher_id = _checkpoint_identity(teacher_model)
    prompt_tok_id = _checkpoint_identity(prompt_tokenizer_model)
    pq_sha = paths.file_sha256(prompt_parquet)
    sampling_meta: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_response_tokens,
        "enable_thinking": enable_thinking,
        "kv_cache_dtype": kv_cache_dtype,
    }
    if suffix_ids:
        sampling_meta["generation_prompt_suffix_ids"] = suffix_ids
    if stops:
        sampling_meta["stop_token_ids"] = stops
    if rep_cfg is not None:
        sampling_meta["repetition_detection"] = dict(rep_cfg)
    if tensor_parallel_size != 1:
        sampling_meta["tensor_parallel_size"] = int(tensor_parallel_size)

    proto = _protocol_fingerprint(
        prompt_parquet_sha256=pq_sha,
        prompt_tokenizer_identity=prompt_tok_id,
        teacher_identity=teacher_id,
        samples_per_prompt=samples_per_prompt,
        base_seed=base_seed,
        max_prompt_tokens=max_prompt_tokens,
        sampling_meta=sampling_meta,
        max_prompts=max_prompts,
    )
    _check_or_write_protocol(
        proto_path, proto, has_existing_data=shard_path.is_file() and shard_path.stat().st_size > 0
    )
    existing = _load_existing_jsonl(shard_path, allow_truncate_corrupt_tail=True)
    pending: list[offline_data.PromptTask] = [t for t in my_tasks if t.trajectory_id not in existing]

    started = time.monotonic()
    generated_now = 0
    response_tokens_now = 0

    if pending:
        gen_cfg = OfflineGenerationConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            request_window=request_window,
            gpu_memory_utilization=gpu_memory_utilization,
            kv_cache_dtype=kv_cache_dtype,
            enforce_eager=enforce_eager,
            compilation_mode=compilation_mode,
            max_model_len=max_prompt_tokens + max_response_tokens,
            safetensors_load_strategy="prefetch",
            tensor_parallel_size=tensor_parallel_size,
        )
        engine = OfflineCheckpointEngine(teacher_model, teacher_tokenizer, gen_cfg)
        gen_max_tokens = max_response_tokens - len(suffix_ids)

        def _request_iter():
            for task in pending:
                params: dict[str, Any] = {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                    "max_tokens": gen_max_tokens,
                    "seed": task.seed,
                }
                if stops:
                    params["stop_token_ids"] = list(stops)
                if rep_cfg is not None:
                    params["repetition_detection"] = dict(rep_cfg)
                yield (task.trajectory_id, task, list(task.prompt_ids) + suffix_ids, params)

        try:
            with shard_path.open("a", encoding="utf-8") as fout:
                for task, output in engine.generate(_request_iter()):
                    gen_ids = [int(t) for t in output.token_ids]
                    resp_ids = suffix_ids + gen_ids
                    resp_mask = [0] * len(suffix_ids) + [1] * len(gen_ids)
                    record = {
                        "question_id": task.question_id,
                        "sample_index": task.sample_index,
                        "trajectory_id": task.trajectory_id,
                        "seed": task.seed,
                        "prompt_ids": list(task.prompt_ids),
                        "response_ids": resp_ids,
                        "response_mask": resp_mask,
                        "finish_reason": str(getattr(output, "finish_reason", "unknown")),
                        "teacher_checkpoint_identity": teacher_id,
                        "sampling_config": sampling_meta,
                    }
                    offline_data.validate_trajectory_record(record)
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    generated_now += 1
                    response_tokens_now += len(resp_ids)
                    if generated_now % 64 == 0:
                        fout.flush()
                        elapsed = max(time.monotonic() - started, 1e-6)
                        print(
                            f"[shard {shard_index}/{num_shards}] {len(existing) + generated_now}/{len(my_tasks)} "
                            f"({response_tokens_now / elapsed:.1f} tok/s)",
                            flush=True,
                        )
                fout.flush()
        finally:
            engine.close()

    elapsed = max(time.monotonic() - started, 1e-6)
    paths.write_json_atomic(
        stats_path,
        {
            "shard_index": shard_index,
            "num_shards": num_shards,
            "assigned": len(my_tasks),
            "resumed": len(existing),
            "generated_now": generated_now,
            "response_tokens_now": response_tokens_now,
            "elapsed_seconds": elapsed,
            "tokens_per_second": response_tokens_now / elapsed if generated_now else 0.0,
            "teacher_checkpoint_identity": teacher_id,
            "prompt_tokenizer_identity": prompt_tok_id,
        },
    )
    return shard_path


def merge_shards(
    *,
    output_dir: Path,
    num_shards: int,
    shuffle_seed: int = 42,
    expected_total: int | None = None,
    epoch_stratified_shuffle: bool = False,
) -> Path:
    """Merge all shard JSONLs, verify protocol consistency & completeness, shuffle globally, and save Parquet."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    finish_counts: Counter[str] = Counter()
    total_resp_tokens = 0
    total_prompt_tokens = 0
    protocols: list[dict[str, Any]] = []

    for idx in range(num_shards):
        shard_path = output_dir / f"shard_{idx:02d}_of_{num_shards:02d}.jsonl"
        proto_path = output_dir / f"shard_{idx:02d}_of_{num_shards:02d}.protocol.json"
        protocols.append(json.loads(proto_path.read_text(encoding="utf-8")))
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard file: {shard_path}")
        shard_map = _load_existing_jsonl(shard_path, allow_truncate_corrupt_tail=False)
        for tid, rec in shard_map.items():
            if tid in seen:
                raise ValueError(f"Duplicate trajectory_id across shards: {tid}")
            seen.add(tid)
            finish_counts[str(rec["finish_reason"])] += 1
            total_prompt_tokens += len(rec["prompt_ids"])
            total_resp_tokens += len(rec["response_ids"])
            records.append(rec)

    if protocols and any(p != protocols[0] for p in protocols[1:]):
        raise ValueError("Shard protocol metadata disagrees across shards")
    if expected_total is not None and len(records) != expected_total:
        raise ValueError(f"Expected {expected_total} trajectories, merged {len(records)}")

    shuffled = (
        offline_data.shuffle_records_stratified(records, seed=shuffle_seed)
        if epoch_stratified_shuffle
        else offline_data.shuffle_records(records, seed=shuffle_seed)
    )
    parquet_path = output_dir / "trajectories_shuffled.parquet"
    offline_data.save_trajectories_parquet(shuffled, parquet_path)

    paths.write_json_atomic(
        output_dir / "manifest.json",
        {
            "schema": 1,
            "num_trajectories": len(shuffled),
            "num_shards": num_shards,
            "shuffle_seed": shuffle_seed,
            "epoch_stratified_shuffle": bool(epoch_stratified_shuffle),
            "protocol": protocols[0] if protocols else None,
            "total_prompt_tokens": total_prompt_tokens,
            "total_response_tokens": total_resp_tokens,
            "mean_response_tokens": total_resp_tokens / max(len(shuffled), 1),
            "finish_reason_counts": dict(finish_counts),
            "parquet_path": str(parquet_path.resolve()),
            "parquet_sha256": paths.file_sha256(parquet_path),
        },
    )
    return parquet_path


def _pool_shard_worker(payload: dict[str, Any]) -> str:
    kwargs = dict(payload)
    kwargs["output_dir"] = Path(kwargs["output_dir"])
    return str(run_shard(**kwargs))


def _parse_int_csv(raw: str | None) -> tuple[int, ...]:
    if not raw or not raw.strip():
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _launch_local_pool(args: argparse.Namespace) -> None:
    if args.gpus.strip().lower() == "auto":
        gpu_ids = runtime.resolve_visible_gpu_tokens() or runtime.resolve_visible_gpu_tokens(8)
    else:
        gpu_ids = runtime.resolve_visible_gpu_tokens(env_value=args.gpus)
    tp = int(args.tensor_parallel_size)
    if tp < 1 or not gpu_ids or len(gpu_ids) % tp != 0:
        raise ValueError(f"Visible GPUs ({len(gpu_ids)}) must be a positive multiple of tensor_parallel_size={tp}")
    gpu_groups = [",".join(gpu_ids[i : i + tp]) for i in range(0, len(gpu_ids), tp)]
    num_shards = len(gpu_groups)
    suffix_ids = _parse_int_csv(args.generation_prompt_suffix_ids)
    stop_ids = _parse_int_csv(args.stop_token_ids)
    rep_det = json.loads(args.repetition_detection_json) if args.repetition_detection_json else None
    payloads = [
        {
            "teacher_model": args.teacher_model,
            "prompt_tokenizer_model": args.prompt_tokenizer,
            "prompt_parquet": args.prompt_parquet,
            "output_dir": str(args.output_dir),
            "shard_index": shard_idx,
            "num_shards": num_shards,
            "samples_per_prompt": args.samples_per_prompt,
            "base_seed": args.base_seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_response_tokens": args.max_response_tokens,
            "enable_thinking": args.enable_thinking,
            "generation_prompt_suffix_ids": suffix_ids,
            "stop_token_ids": stop_ids,
            "repetition_detection": rep_det,
            "expected_parquet_sha256": args.expected_parquet_sha256,
            "expected_prompts": args.expected_prompts,
            "max_prompts": args.max_prompts,
            "max_num_seqs": args.max_num_seqs,
            "request_window": args.request_window,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "kv_cache_dtype": args.kv_cache_dtype,
            "enforce_eager": args.enforce_eager,
            "compilation_mode": args.compilation_mode,
            "tensor_parallel_size": tp,
        }
        for shard_idx in range(num_shards)
    ]
    env_overrides = [{"CUDA_VISIBLE_DEVICES": group} for group in gpu_groups]
    runtime.run_pool_fail_fast(_pool_shard_worker, payloads, env_overrides=env_overrides)
    merge_shards(
        output_dir=Path(args.output_dir),
        num_shards=num_shards,
        shuffle_seed=args.shuffle_seed,
        expected_total=args.expected_total,
        epoch_stratified_shuffle=args.epoch_stratified_shuffle,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline rollout pool generator for full-vocabulary distillation.")
    p.add_argument("--mode", choices=("pool", "shard", "merge"), default="pool")
    p.add_argument("--teacher-model", default=None)
    p.add_argument(
        "--prompt-tokenizer",
        default=None,
        help="Student tokenizer path used to render chat template (must match teacher vocab)",
    )
    p.add_argument("--prompt-parquet", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gpus", default="auto", help="GPU IDs for --mode pool ('auto' inherits CUDA_VISIBLE_DEVICES)")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=8)
    p.add_argument("--samples-per-prompt", type=int, default=4)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--max-prompt-tokens", type=int, default=4096)
    p.add_argument("--max-response-tokens", type=int, default=16384)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument(
        "--generation-prompt-suffix-ids",
        default=None,
        help="Comma-separated token IDs appended only for generation, stored at response_ids start with mask=0",
    )
    p.add_argument("--stop-token-ids", default=None, help="Comma-separated stop token IDs for vLLM SamplingParams")
    p.add_argument(
        "--repetition-detection-json", default=None, help="Optional JSON mapping for vLLM repetition_detection"
    )
    p.add_argument(
        "--epoch-stratified-shuffle",
        action="store_true",
        help="Shuffle each sample_index stratum separately so epoch 1 contains unique questions",
    )
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--expected-parquet-sha256", default=None)
    p.add_argument("--expected-prompts", type=int, default=None)
    p.add_argument("--max-prompts", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--request-window", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"), default="auto")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--compilation-mode", type=int, choices=(0, 3), default=0)
    p.add_argument("--expected-total", type=int, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode in ("pool", "shard"):
        missing = [
            flag
            for flag, val in (
                ("--teacher-model", args.teacher_model),
                ("--prompt-tokenizer", args.prompt_tokenizer),
                ("--prompt-parquet", args.prompt_parquet),
            )
            if not val
        ]
        if missing:
            raise ValueError(f"--mode {args.mode} requires {', '.join(missing)}")
    if args.mode == "pool":
        _launch_local_pool(args)
    elif args.mode == "shard":
        run_shard(
            teacher_model=args.teacher_model,
            prompt_tokenizer_model=args.prompt_tokenizer,
            prompt_parquet=args.prompt_parquet,
            output_dir=Path(args.output_dir),
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            samples_per_prompt=args.samples_per_prompt,
            base_seed=args.base_seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            max_prompt_tokens=args.max_prompt_tokens,
            max_response_tokens=args.max_response_tokens,
            enable_thinking=args.enable_thinking,
            generation_prompt_suffix_ids=_parse_int_csv(args.generation_prompt_suffix_ids),
            stop_token_ids=_parse_int_csv(args.stop_token_ids),
            repetition_detection=json.loads(args.repetition_detection_json) if args.repetition_detection_json else None,
            expected_parquet_sha256=args.expected_parquet_sha256,
            expected_prompts=args.expected_prompts,
            max_prompts=args.max_prompts,
            max_num_seqs=args.max_num_seqs,
            request_window=args.request_window,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            kv_cache_dtype=args.kv_cache_dtype,
            enforce_eager=args.enforce_eager,
            compilation_mode=args.compilation_mode,
            tensor_parallel_size=args.tensor_parallel_size,
        )
    elif args.mode == "merge":
        merge_shards(
            output_dir=Path(args.output_dir),
            num_shards=args.num_shards,
            shuffle_seed=args.shuffle_seed,
            expected_total=args.expected_total,
            epoch_stratified_shuffle=args.epoch_stratified_shuffle,
        )


__all__ = [
    "main",
    "merge_shards",
    "parse_args",
    "run_shard",
]

if __name__ == "__main__":
    main()
