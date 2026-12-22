# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit saved training rollouts and replay the DP/microbatch partitioner on CPU.

This models microbatch counts for full-batch AdamW, one response per prompt.
It does not predict GPU speed, peak memory, or gradient equivalence.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

TIMERS = (
    "outer_step",
    "rollout_pipeline",
    "teacher_forward",
    "teacher_transfer",
    "update_actor",
    "evaluation",
    "save_checkpoint",
    "update_weights",
)


def read_file(path: Path) -> tuple[str, int, int, int, int, str]:
    """Verify raw rollout digest, alignment, and weight-version integrity."""
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != path.name.split(".")[0]:
        raise ValueError(f"Corrupt raw record: {path}")
    data = json.loads(raw)
    response = data["response_ids"]
    count = len(response)
    if not count or len(data["response_logprobs"]) != count or len(data["response_mask"]) != count:
        raise ValueError(f"Unaligned log probabilities or masks: {path}")
    if data["max_weight_version"] != data["min_weight_version"]:
        raise ValueError(f"Partial rollout weight change: {path}")
    return (
        data["uid"],
        int(data["submission_outer"]),
        int(data["max_weight_version"]),
        len(data["prompt_ids"]),
        count,
        data["finish_reason"],
    )


def partition(lengths: Sequence[int], ranks: int) -> list[list[int]]:
    """Partition sequence lengths across ``ranks`` equal-sized DP buckets."""
    if len(lengths) % ranks:
        raise ValueError("This replay expects a full equally sized batch on all ranks")
    import torch

    from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

    workload = calculate_workload(torch.tensor(list(lengths), dtype=torch.int64))
    groups = get_seqlen_balanced_partitions(workload, k_partitions=ranks, equal_size=True)
    return [[lengths[i] for i in group] for group in groups]


def microbatches(groups: Sequence[Sequence[int]], cap: int) -> tuple[int, int]:
    """Reproduce synchronous DP microbatch counts and the post-partition hard token check."""
    if max(map(max, groups)) > cap:
        raise ValueError(f"A single sequence exceeds the candidate cap of {cap}")
    import torch

    from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

    workloads = [calculate_workload(torch.tensor(list(group), dtype=torch.int64)).tolist() for group in groups]
    lower_bound = max((sum(group) + cap - 1) // cap for group in groups)
    for count in range(lower_bound, min(map(len, groups)) + 1):
        peak = 0
        for group, work in zip(groups, workloads, strict=True):
            indices = get_seqlen_balanced_partitions(work, k_partitions=count, equal_size=False)
            peak = max(peak, max(sum(group[i] for i in ids) for ids in indices))
            if peak > cap:
                break
        else:
            return count, peak
    raise ValueError("No shared microbatch count satisfies the hard cap")


def replay(
    root: Path,
    metrics: dict[str, Any],
    pool: Any,
    *,
    ranks: int = 8,
    caps: Sequence[int] = (32768, 49152, 65536),
) -> dict[str, Any]:
    """Audit one outer step's raw rollouts and replay its DP/microbatch partitioning."""
    outer = int(metrics["step/outer"])
    directory = root / "rollouts"
    raw_paths = sorted((directory / "raw" / f"outer-{outer:06d}").glob("*.json.gz"))
    rows = list(pool.map(read_file, raw_paths, chunksize=8))
    uids = [json.loads(line)["uid"].split("_")[0] for line in (directory / f"{outer}.jsonl").read_text().splitlines()]
    selected = set(uids)
    records = {r[0]: r for r in rows if r[0] in selected}
    if len(records) != len(uids) or sum(row[0] in selected for row in rows) != len(records):
        raise ValueError(f"Lost or ambiguous rollout IDs at outer {outer}")
    if any(r[1] != outer or r[2] != outer - 1 for r in records.values()):
        raise ValueError(f"Unexpected submission or model version at outer {outer}")
    response_tokens = sum(row[4] for row in records.values())
    if response_tokens != metrics["rollout/response_tokens"] or len(records) != metrics["rollout/response_count"]:
        raise ValueError(f"Logged token counts do not match saved responses at outer {outer}")
    reasons = Counter(r[-1] for r in records.values())
    for reason, number in reasons.items():
        if number != metrics[f"rollout/finish_reason/{reason}_count"]:
            raise ValueError(f"Finish reasons differ at outer {outer}")
    lengths = [sum(records[uid][3:5]) for uid in uids]
    groups = partition(lengths, ranks)
    loads = list(map(sum, groups))
    if (
        min(loads) != metrics["perf/load_balance/balanced_min"]
        or max(loads) != metrics["perf/load_balance/balanced_max"]
    ):
        raise ValueError(f"Partition replay disagrees with recorded DP load at outer {outer}")
    record: dict[str, Any] = {
        "run": root.name,
        "outer": outer,
        "update": int(metrics["step/optimizer"]),
        "rank_count": ranks,
        "archived": len(raw_paths),
        "selected": len(uids),
        "tokens": response_tokens,
        "total_tokens": sum(lengths),
        "length": reasons["length"],
        "repetition": reasons["repetition"],
        "min_rank_tokens": min(loads),
        "max_rank_tokens": max(loads),
    }
    for key in TIMERS:
        record[key] = metrics.get(f"perf/timing/{key}_seconds", 0)
    for cap in caps:
        count, peak = microbatches(groups, cap)
        record[f"batches_{cap}"] = count
        record[f"peak_tokens_{cap}"] = peak
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    import torch

    torch.set_num_threads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open("x", newline="") as stream:
        writer = None
        for root in args.run:
            metrics = [json.loads(line)["data"] for line in (root / "metrics.jsonl").read_text().splitlines()]
            seen = set()
            for row in metrics:
                if "perf/timing/outer_step_seconds" not in row:
                    continue
                if row["step/outer"] in seen:
                    raise ValueError(f"Ambiguous metrics for {root} at {row['step/outer']}")
                seen.add(row["step/outer"])
                result = replay(root, row, pool)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()
            print(f"{root.name}: audited {len(seen)} outer steps", flush=True)


if __name__ == "__main__":
    main()
