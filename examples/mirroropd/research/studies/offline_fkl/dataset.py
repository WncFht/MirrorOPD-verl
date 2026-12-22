# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Dataset preparation, deterministic Kx expansion, global shuffling, and B64 DP packing."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.mirroropd.research.core.artifacts import file_hash

CLEANED_DAPO_TRAIN_SHA256 = "d4f8939271967757edf9036cedb3101492b6315f522d5b9b72445f6ed66799cb"
CLEANED_DAPO_NUM_QUESTIONS = 16919

TRAJECTORY_REQUIRED_FIELDS = (
    "question_id",
    "sample_index",
    "trajectory_id",
    "seed",
    "prompt_ids",
    "response_ids",
    "response_mask",
    "finish_reason",
    "teacher_checkpoint_identity",
    "sampling_config",
)
VALID_FINISH_REASONS = frozenset({"stop", "length", "repetition"})


@dataclass(frozen=True)
class PromptTask:
    question_id: str
    sample_index: int
    trajectory_id: str
    seed: int
    prompt_ids: tuple[int, ...]


def derive_seed(base_seed: int, question_id: str, sample_index: int) -> int:
    """Derive a deterministic 31-bit non-negative seed per (question_id, sample_index)."""
    digest = hashlib.sha256(f"{base_seed}:{question_id}:{sample_index}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _extract_prompt_messages(raw_prompt: Any) -> list[dict[str, str]]:
    if isinstance(raw_prompt, str):
        return [{"role": "user", "content": raw_prompt}]
    if hasattr(raw_prompt, "tolist"):
        raw_prompt = raw_prompt.tolist()
    if isinstance(raw_prompt, Sequence) and raw_prompt and isinstance(raw_prompt[0], dict):
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_prompt]
    raise ValueError(f"Unsupported prompt format: {type(raw_prompt)!r}")


def _extract_question_id(row: dict[str, Any], row_idx: int) -> str:
    extra = row.get("extra_info")
    if isinstance(extra, dict) and extra.get("index") is not None:
        return str(extra["index"])
    if row.get("question_id") is not None:
        return str(row["question_id"])
    return f"row-{row_idx}"


def _check_binary_mask(response_mask: Any, tid: Any, *, require_nonempty: bool) -> None:
    import numpy as np

    arr = np.asarray(response_mask)
    if arr.ndim != 1:
        raise ValueError(f"response_mask must be 1D for {tid}")
    if arr.size > 0:
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Non-binary response_mask values in {tid}")
        if int(arr.min()) < 0 or int(arr.max()) > 1:
            raise ValueError(f"Non-binary response_mask values in {tid}")
    if require_nonempty and int(arr.sum()) == 0:
        raise ValueError(f"All-zero response_mask for {tid}")


def load_prompt_tasks(
    parquet_path: str | Path,
    prompt_tokenizer: Any,
    *,
    samples_per_prompt: int = 4,
    base_seed: int = 42,
    max_prompt_tokens: int = 4096,
    enable_thinking: bool = False,
    expected_sha256: str | None = None,
    expected_prompts: int | None = None,
    max_prompts: int | None = None,
) -> list[PromptTask]:
    """Load prompts from parquet using the student prompt tokenizer and expand Kx.

    Refuses silent truncation, silent template fallback, and duplicate question_ids.
    """
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    pq_path = Path(parquet_path)
    if expected_sha256 is not None:
        actual = file_hash(pq_path)
        if actual != expected_sha256:
            raise ValueError(f"Prompt parquet SHA256 mismatch: expected {expected_sha256}, got {actual}")

    import pandas as pd

    df = pd.read_parquet(pq_path)
    if expected_prompts is not None and len(df) != expected_prompts:
        raise ValueError(f"Expected {expected_prompts} prompts in {pq_path}, found {len(df)}")

    tasks: list[PromptTask] = []
    seen_qids: set[str] = set()
    seen_seeds: set[int] = set()

    for row_idx, row in enumerate(df.to_dict(orient="records")):
        if "prompt_ids" in row and row["prompt_ids"] is not None:
            raw_ids = row["prompt_ids"].tolist() if hasattr(row["prompt_ids"], "tolist") else list(row["prompt_ids"])
            prompt_ids = tuple(int(t) for t in raw_ids)
        else:
            messages = _extract_prompt_messages(row["prompt"])
            encoded = prompt_tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            prompt_ids = tuple(int(t) for t in encoded)

        if not prompt_ids:
            raise ValueError(f"Empty prompt_ids at row {row_idx}")
        if len(prompt_ids) > max_prompt_tokens:
            raise ValueError(
                f"Prompt at row {row_idx} has {len(prompt_ids)} tokens > max_prompt_tokens={max_prompt_tokens}; "
                "refusing silent truncation"
            )

        qid = _extract_question_id(row, row_idx)
        if qid in seen_qids:
            raise ValueError(f"Duplicate question_id {qid!r} at row {row_idx}")
        seen_qids.add(qid)

        for sample_index in range(samples_per_prompt):
            tid = f"{qid}::s{sample_index}"
            seed = derive_seed(base_seed, qid, sample_index)
            if seed in seen_seeds:
                raise ValueError(f"Seed collision ({seed}) on {tid}; adjust base_seed")
            seen_seeds.add(seed)
            tasks.append(
                PromptTask(
                    question_id=qid,
                    sample_index=sample_index,
                    trajectory_id=tid,
                    seed=seed,
                    prompt_ids=prompt_ids,
                )
            )
        if max_prompts is not None and len(seen_qids) >= max_prompts:
            break

    return tasks


def shard_tasks(tasks: Sequence[PromptTask], shard_index: int, num_shards: int) -> list[PromptTask]:
    """Group-aware LPT sharding by question_id so all K samples share vLLM prefix cache on one GPU."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard ({shard_index}/{num_shards})")
    groups: list[list[PromptTask]] = []
    qid_to_idx: dict[str, int] = {}
    for task in tasks:
        idx = qid_to_idx.get(task.question_id)
        if idx is None:
            qid_to_idx[task.question_id] = len(groups)
            groups.append([task])
        else:
            groups[idx].append(task)
    groups.sort(key=lambda g: (-len(g[0].prompt_ids), g[0].question_id))
    return [task for group in groups[shard_index::num_shards] for task in group]


def validate_trajectory_record(record: dict[str, Any], *, require_nonempty_response: bool = True) -> None:
    missing = [k for k in TRAJECTORY_REQUIRED_FIELDS if k not in record]
    if missing:
        raise ValueError(f"Trajectory record missing required fields: {missing}")
    tid = record["trajectory_id"]
    prompt_ids = record["prompt_ids"]
    response_ids = record["response_ids"]
    response_mask = record["response_mask"]
    if not prompt_ids:
        raise ValueError(f"Empty prompt_ids for {tid}")
    if len(response_ids) != len(response_mask):
        raise ValueError(f"response_ids ({len(response_ids)}) != response_mask ({len(response_mask)}) for {tid}")
    if require_nonempty_response and len(response_ids) == 0:
        raise ValueError(f"Empty response_ids for {tid}")
    _check_binary_mask(response_mask, tid, require_nonempty=require_nonempty_response)
    finish_reason = str(record["finish_reason"])
    if finish_reason not in VALID_FINISH_REASONS:
        raise ValueError(f"Invalid finish_reason {finish_reason!r} for {tid}; expected one of {VALID_FINISH_REASONS}")


def shuffle_records(records: Sequence[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically shuffle trajectories globally (sorted by trajectory_id first)."""
    ordered = sorted(records, key=lambda r: str(r["trajectory_id"]))
    random.Random(seed).shuffle(ordered)
    return ordered


def save_trajectories_parquet(records: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    import pandas as pd

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    normalized = []
    for rec in records:
        validate_trajectory_record(rec)
        item = dict(rec)
        item["prompt_ids"] = [int(t) for t in rec["prompt_ids"]]
        item["response_ids"] = [int(t) for t in rec["response_ids"]]
        item["response_mask"] = [int(m) for m in rec["response_mask"]]
        if not isinstance(item["sampling_config"], str):
            item["sampling_config"] = json.dumps(item["sampling_config"], sort_keys=True)
        normalized.append(item)
    tmp = out.with_suffix(out.suffix + ".tmp")
    pd.DataFrame(normalized).to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


class TrajectoryStore:
    """Memory-efficient Arrow-backed trajectory store avoiding 8-rank full Python dict duplication."""

    def __init__(self, parquet_path: str | Path):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        self.path = Path(parquet_path)
        cols = ["trajectory_id", "prompt_ids", "response_ids", "response_mask", "finish_reason"]
        self._table = pq.read_table(self.path, columns=cols)
        self._tids = self._table["trajectory_id"]
        self._pids = self._table["prompt_ids"]
        self._rids = self._table["response_ids"]
        self._rmasks = self._table["response_mask"]
        self._finishes = self._table["finish_reason"]
        self.num_rows = self._table.num_rows
        p_lens = pc.list_value_length(self._pids).to_pylist()
        r_lens = pc.list_value_length(self._rids).to_pylist()
        self.seq_lengths: list[int] = [int(p) + int(r) for p, r in zip(p_lens, r_lens, strict=True)]

    def __len__(self) -> int:
        return self.num_rows

    def get_record(self, idx: int) -> dict[str, Any]:
        return {
            "trajectory_id": str(self._tids[idx].as_py()),
            "prompt_ids": [int(x) for x in self._pids[idx].as_py()],
            "response_ids": [int(x) for x in self._rids[idx].as_py()],
            "response_mask": [int(x) for x in self._rmasks[idx].as_py()],
            "finish_reason": str(self._finishes[idx].as_py()),
        }


def load_trajectories_parquet(parquet_path: str | Path) -> list[dict[str, Any]]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        for col in ("prompt_ids", "response_ids", "response_mask"):
            val = row[col]
            row[col] = [int(x) for x in (val.tolist() if hasattr(val, "tolist") else val)]
        validate_trajectory_record(row)
        records.append(row)
    return records


def build_global_index_batches(
    num_rows: int,
    *,
    global_batch_size: int = 64,
    shuffle_seed: int | None = None,
) -> list[list[int]]:
    """Slice row indices into exact global batches without dropping the final remainder."""
    if global_batch_size < 1:
        raise ValueError("global_batch_size must be >= 1")
    indices = list(range(num_rows))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)
    return [indices[i : i + global_batch_size] for i in range(0, num_rows, global_batch_size)]


def build_global_batches(
    records: Sequence[dict[str, Any]],
    *,
    global_batch_size: int = 64,
    shuffle_seed: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Slice all records into exact global batches without dropping the final remainder."""
    if global_batch_size < 1:
        raise ValueError("global_batch_size must be >= 1")
    ordered = shuffle_records(records, seed=shuffle_seed) if shuffle_seed is not None else list(records)
    return [ordered[i : i + global_batch_size] for i in range(0, len(ordered), global_batch_size)]


def partition_indices_lpt(
    batch_indices: Sequence[int],
    seq_lengths: Sequence[int],
    world_size: int,
) -> list[list[int]]:
    """Balance one already-randomized global batch of row indices across DP ranks (LPT)."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    buckets: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for _, row_idx in sorted(enumerate(batch_indices), key=lambda pair: (-seq_lengths[pair[1]], pair[0])):
        target = min(range(world_size), key=lambda r: (loads[r], len(buckets[r]), r))
        buckets[target].append(row_idx)
        loads[target] += seq_lengths[row_idx]
    return buckets


def partition_batch_lpt(
    batch: Sequence[dict[str, Any]],
    world_size: int,
) -> list[list[dict[str, Any]]]:
    """Balance one already-randomized B64 batch across DP ranks by total sequence length (LPT)."""
    lens = [len(r["prompt_ids"]) + len(r["response_ids"]) for r in batch]
    idx_buckets = partition_indices_lpt(list(range(len(batch))), lens, world_size)
    return [[batch[i] for i in b] for b in idx_buckets]


def pack_rank_microbatches(
    rank_records: Sequence[dict[str, Any]],
    *,
    max_token_len_per_gpu: int = 65536,
    padded: bool = False,
) -> list[list[dict[str, Any]]]:
    """First-Fit Decreasing (FFD) packing to minimize micro-batch count and dummy locksteps."""
    if max_token_len_per_gpu < 1:
        raise ValueError("max_token_len_per_gpu must be >= 1")
    if not rank_records:
        return []
    ordered = sorted(rank_records, key=lambda r: -(len(r["prompt_ids"]) + len(r["response_ids"])))
    bins: list[list[dict[str, Any]]] = []
    bin_tokens: list[int] = []
    bin_max_len: list[int] = []

    for rec in ordered:
        seq_len = len(rec["prompt_ids"]) + len(rec["response_ids"])
        if seq_len > max_token_len_per_gpu:
            raise ValueError(
                f"Sequence {rec['trajectory_id']} has length {seq_len} > max_token_len_per_gpu={max_token_len_per_gpu}"
            )
        for b_idx in range(len(bins)):
            if padded:
                next_max = max(bin_max_len[b_idx], seq_len)
                fits = next_max * (len(bins[b_idx]) + 1) <= max_token_len_per_gpu
            else:
                fits = bin_tokens[b_idx] + seq_len <= max_token_len_per_gpu
            if fits:
                bins[b_idx].append(rec)
                bin_tokens[b_idx] += seq_len
                bin_max_len[b_idx] = max(bin_max_len[b_idx], seq_len)
                break
        else:
            bins.append([rec])
            bin_tokens.append(seq_len)
            bin_max_len.append(seq_len)
    return bins
