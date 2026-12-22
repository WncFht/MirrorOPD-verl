# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 offline teacher trajectory generator using MirrorOPD's OfflineCheckpointEngine.

Audit-hardened fixes:
- Separates --prompt-tokenizer (student model, e.g. Qwen3-1.7B, enable_thinking=False)
  from --teacher-model (Qwen3-4B-Instruct-2507) and asserts identical vocabularies.
- Enforces protocol binding on resume via shard metadata; truncates partial crash tail lines.
- Validates non-empty response_ids, binary response_mask, and valid finish_reason.
- Uses launchers.runtime.resolve_python() when launching local multi-GPU pools.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd.launchers.runtime import resolve_python
from examples.mirroropd.research.core.artifacts import file_hash

if TYPE_CHECKING:
    from examples.mirroropd.research.studies.offline_fkl.dataset import PromptTask


def _checkpoint_identity(model_path: str | Path) -> str:
    from verl.experimental.rollout_policy.identity import checkpoint_identity

    return str(checkpoint_identity(Path(model_path).resolve()))


def _load_existing_jsonl(jsonl_path: Path, *, allow_truncate_corrupt_tail: bool = True) -> dict[str, dict[str, Any]]:
    """Load completed records; if the very last line was half-written on crash, safely truncate it."""
    from examples.mirroropd.research.studies.offline_fkl.dataset import validate_trajectory_record

    completed: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return completed
    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True)
    valid_bytes = 0
    truncated_tail = False
    for idx, raw in enumerate(raw_lines):
        line = raw.strip()
        if not line:
            valid_bytes += len(raw.encode("utf-8"))
            continue
        is_last = idx == len(raw_lines) - 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            if is_last and allow_truncate_corrupt_tail:
                truncated_tail = True
                break
            raise RuntimeError(f"Corrupt JSON at {jsonl_path}:{idx + 1}: {exc}") from exc
        if is_last and not raw.endswith("\n"):
            if allow_truncate_corrupt_tail:
                truncated_tail = True
                break
            raise RuntimeError(f"Unterminated final line at {jsonl_path}:{idx + 1}")
        try:
            validate_trajectory_record(rec)
        except Exception as exc:
            raise RuntimeError(f"Invalid trajectory at {jsonl_path}:{idx + 1}: {exc}") from exc
        tid = str(rec["trajectory_id"])
        if tid in completed:
            raise RuntimeError(f"Duplicate trajectory_id {tid!r} in {jsonl_path}")
        completed[tid] = rec
        valid_bytes += len(raw.encode("utf-8"))
    if truncated_tail:
        with jsonl_path.open("r+b") as fb:
            fb.truncate(valid_bytes)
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
        meta_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    expected_parquet_sha256: str | None = None,
    expected_prompts: int | None = None,
    max_prompts: int | None = None,
    max_num_seqs: int = 64,
    request_window: int = 128,
    max_num_batched_tokens: int = 32768,
    gpu_memory_utilization: float = 0.90,
    kv_cache_dtype: str = "auto",
    enforce_eager: bool = False,
) -> Path:
    """Run one TP1 OfflineCheckpointEngine shard and persist completed trajectories to JSONL."""
    from transformers import AutoTokenizer

    from examples.mirroropd.research.studies.offline_fkl.dataset import (
        load_prompt_tasks,
        shard_tasks,
        validate_trajectory_record,
    )
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig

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

    all_tasks = load_prompt_tasks(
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
    my_tasks = shard_tasks(all_tasks, shard_index, num_shards)

    teacher_id = _checkpoint_identity(teacher_model)
    prompt_tok_id = _checkpoint_identity(prompt_tokenizer_model)
    pq_sha = file_hash(prompt_parquet)
    sampling_meta = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_response_tokens,
        "enable_thinking": enable_thinking,
        "kv_cache_dtype": kv_cache_dtype,
    }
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
    # Check protocol BEFORE mutating/truncating any existing shard file.
    _check_or_write_protocol(
        proto_path, proto, has_existing_data=shard_path.is_file() and shard_path.stat().st_size > 0
    )
    existing = _load_existing_jsonl(shard_path, allow_truncate_corrupt_tail=True)
    pending: list[PromptTask] = [t for t in my_tasks if t.trajectory_id not in existing]

    started = time.monotonic()
    generated_now = 0
    response_tokens_now = 0

    if pending:
        max_model_len = max_prompt_tokens + max_response_tokens
        gen_cfg = OfflineGenerationConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            request_window=request_window,
            gpu_memory_utilization=gpu_memory_utilization,
            kv_cache_dtype=kv_cache_dtype,
            enforce_eager=enforce_eager,
            max_model_len=max_model_len,
            safetensors_load_strategy="prefetch",
        )
        engine = OfflineCheckpointEngine(teacher_model, teacher_tokenizer, gen_cfg)

        def _request_iter():
            for task in pending:
                params = {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                    "max_tokens": max_response_tokens,
                    "seed": task.seed,
                }
                yield (task.trajectory_id, task, list(task.prompt_ids), params)

        try:
            with shard_path.open("a", encoding="utf-8") as fout:
                for task, output in engine.generate(_request_iter()):
                    resp_ids = [int(t) for t in output.token_ids]
                    record = {
                        "question_id": task.question_id,
                        "sample_index": task.sample_index,
                        "trajectory_id": task.trajectory_id,
                        "seed": task.seed,
                        "prompt_ids": list(task.prompt_ids),
                        "response_ids": resp_ids,
                        "response_mask": [1] * len(resp_ids),
                        "finish_reason": str(getattr(output, "finish_reason", "unknown")),
                        "teacher_checkpoint_identity": teacher_id,
                        "sampling_config": sampling_meta,
                    }
                    validate_trajectory_record(record)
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
    stats = {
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
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return shard_path


def merge_shards(
    *,
    output_dir: Path,
    num_shards: int,
    shuffle_seed: int = 42,
    expected_total: int | None = None,
) -> Path:
    """Merge all shard JSONLs, verify protocol consistency & completeness, shuffle globally, and save Parquet."""
    from examples.mirroropd.research.studies.offline_fkl.dataset import save_trajectories_parquet, shuffle_records

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    finish_counts: Counter[str] = Counter()
    total_resp_tokens = 0
    total_prompt_tokens = 0
    protocols: list[dict[str, Any]] = []

    for idx in range(num_shards):
        shard_path = output_dir / f"shard_{idx:02d}_of_{num_shards:02d}.jsonl"
        proto_path = output_dir / f"shard_{idx:02d}_of_{num_shards:02d}.protocol.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard file: {shard_path}")
        if not proto_path.is_file():
            raise FileNotFoundError(f"Missing shard protocol metadata: {proto_path}")
        protocols.append(json.loads(proto_path.read_text(encoding="utf-8")))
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

    shuffled = shuffle_records(records, seed=shuffle_seed)
    parquet_path = output_dir / "trajectories_shuffled.parquet"
    save_trajectories_parquet(shuffled, parquet_path)

    manifest = {
        "schema": 1,
        "num_trajectories": len(shuffled),
        "num_shards": num_shards,
        "shuffle_seed": shuffle_seed,
        "protocol": protocols[0] if protocols else None,
        "total_prompt_tokens": total_prompt_tokens,
        "total_response_tokens": total_resp_tokens,
        "mean_response_tokens": total_resp_tokens / max(len(shuffled), 1),
        "finish_reason_counts": dict(finish_counts),
        "parquet_path": str(parquet_path.resolve()),
        "parquet_sha256": file_hash(parquet_path),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return parquet_path


def _launch_local_pool(args: argparse.Namespace) -> None:
    if args.gpus.strip().lower() == "auto":
        env_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        gpu_ids = [g.strip() for g in env_gpus.split(",") if g.strip()] if env_gpus else [str(i) for i in range(8)]
    else:
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    num_shards = len(gpu_ids)
    py_exe = str(resolve_python())
    procs: list[tuple[int, subprocess.Popen]] = []
    for shard_idx, gpu_id in enumerate(gpu_ids):
        cmd = [
            py_exe,
            "-m",
            "examples.mirroropd.research.studies.offline_fkl.generate_teacher",
            "--mode",
            "shard",
            "--teacher-model",
            args.teacher_model,
            "--prompt-tokenizer",
            args.prompt_tokenizer,
            "--prompt-parquet",
            args.prompt_parquet,
            "--output-dir",
            args.output_dir,
            "--shard-index",
            str(shard_idx),
            "--num-shards",
            str(num_shards),
            "--samples-per-prompt",
            str(args.samples_per_prompt),
            "--base-seed",
            str(args.base_seed),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--top-k",
            str(args.top_k),
            "--repetition-penalty",
            str(args.repetition_penalty),
            "--max-prompt-tokens",
            str(args.max_prompt_tokens),
            "--max-response-tokens",
            str(args.max_response_tokens),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--request-window",
            str(args.request_window),
            "--max-num-batched-tokens",
            str(args.max_num_batched_tokens),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--kv-cache-dtype",
            str(args.kv_cache_dtype),
        ]
        if args.enable_thinking:
            cmd.append("--enable-thinking")
        if args.expected_parquet_sha256 is not None:
            cmd.extend(["--expected-parquet-sha256", args.expected_parquet_sha256])
        if args.expected_prompts is not None:
            cmd.extend(["--expected-prompts", str(args.expected_prompts)])
        if args.max_prompts is not None:
            cmd.extend(["--max-prompts", str(args.max_prompts)])
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_id)
        procs.append((shard_idx, subprocess.Popen(cmd, env=env)))

    failed = []
    for shard_idx, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((shard_idx, rc))
    if failed:
        raise RuntimeError(f"Shard generation failed: {failed}")

    merge_shards(
        output_dir=Path(args.output_dir),
        num_shards=num_shards,
        shuffle_seed=args.shuffle_seed,
        expected_total=args.expected_total,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline teacher rollout generator (P0) for Full-FKL distillation.")
    p.add_argument("--mode", choices=("pool", "shard", "merge"), default="pool")
    p.add_argument("--teacher-model", required=True)
    p.add_argument(
        "--prompt-tokenizer",
        required=True,
        help="Student tokenizer path used to render chat template (must match teacher vocab, e.g. Qwen3-1.7B)",
    )
    p.add_argument("--prompt-parquet", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--gpus",
        default="auto",
        help="GPU IDs for --mode pool ('auto' inherits CUDA_VISIBLE_DEVICES from HQ/gpu_guard)",
    )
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
    p.add_argument("--expected-parquet-sha256", default=None)
    p.add_argument("--expected-prompts", type=int, default=None)
    p.add_argument("--max-prompts", type=int, default=None, help="Limit prompts (e.g., 256 for 1024-sample bench)")
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--request-window", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"), default="auto")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--expected-total", type=int, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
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
            expected_parquet_sha256=args.expected_parquet_sha256,
            expected_prompts=args.expected_prompts,
            max_prompts=args.max_prompts,
            max_num_seqs=args.max_num_seqs,
            request_window=args.request_window,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            kv_cache_dtype=args.kv_cache_dtype,
            enforce_eager=args.enforce_eager,
        )
    elif args.mode == "merge":
        merge_shards(
            output_dir=Path(args.output_dir),
            num_shards=args.num_shards,
            shuffle_seed=args.shuffle_seed,
            expected_total=args.expected_total,
        )


if __name__ == "__main__":
    main()
