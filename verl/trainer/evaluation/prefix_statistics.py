# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact paired-statistic artifacts and globally mergeable observations."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import torch

from verl.trainer.distillation.prefix_statistics import FIELDS

from .artifacts import ArtifactStore, identity

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("trajectory_hash", pa.string()),
        ("prompt_ids", pa.list_(pa.int32())),
        ("response_ids", pa.list_(pa.int32())),
    ]
    + [(name, pa.list_(pa.float32())) for name in FIELDS]
    + [("rollout_logprob", pa.list_(pa.float32()))],
    metadata={b"verl.prefix_statistics": b"1"},
)


class PrefixStatisticsWriter:
    """Bounded single-writer IO; worker scope must close before reporting success.

    Only detached CPU primitives are queued. Each microbatch is independently
    immutable and complete; its manifest does not claim full-outer coverage.
    """

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-statistics")
        self.pending = None

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        """Join pending IO and release the executor, including after write failure."""
        try:
            self.flush()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def submit(self, *, context, values, input_ids, response_ids, behavior, rank, keys, extras=None):
        self.flush()
        counts = [len(x) for x in response_ids]
        if sum(counts) != len(values):
            raise ValueError("Prefix artifacts require every response action")
        # One compact GPU transfer; Parquet encoding runs while backward proceeds.
        cpu_values = values.detach().float().cpu()
        cpu_extras = {name: value.detach().float().cpu() for name, value in (extras or {}).items()}
        if any(value.shape != (len(values),) for value in cpu_extras.values()):
            raise ValueError("Extra prefix diagnostics must cover every action")
        if set(cpu_extras) & set(SCHEMA.names):
            raise ValueError("Extra prefix diagnostics conflict with existing fields")
        rows, offset = [], 0
        for key, ids, response, lp, count in zip(keys, input_ids, response_ids, behavior, counts, strict=True):
            if count == 0:
                continue
            if len(ids) < count or not torch.equal(ids[-count:], response):
                raise ValueError("Prefix artifacts require a contiguous response suffix")
            tokens = ids.detach().cpu().tolist()
            row = dict(
                id=str(key),
                trajectory_hash=identity(tokens),
                prompt_ids=tokens[:-count],
                response_ids=tokens[-count:],
                rollout_logprob=lp[:count].detach().float().cpu().tolist(),
            )
            row.update({name: cpu_values[offset : offset + count, i].tolist() for i, name in enumerate(FIELDS)})
            row.update({name: value[offset : offset + count].tolist() for name, value in cpu_extras.items()})
            rows.append(row)
            offset += count
        metadata = {k: v for k, v in context.items() if k != "directory"}
        metadata.update(
            log_base="e",
            alignment="state_before_action_T",
            teacher_support="complete_native_head",
            student_support="native_head_with_generation_mask",
            rank=rank,
            extra_fields=sorted(cpu_extras),
        )
        shard = identity([row["id"] for row in rows])
        root = Path(context["directory"]) / f"outer-{context['outer']:06d}" / f"rank-{rank:03d}-{shard}"
        schema = SCHEMA
        for name in sorted(cpu_extras):
            schema = schema.append(pa.field(name, pa.list_(pa.float32())))
        self.pending = self.executor.submit(self._write, root, metadata, rows, schema)

    @staticmethod
    def _write(root, metadata, rows, schema=SCHEMA):
        store = ArtifactStore.create(root, kind="paired_prefix_statistics", metadata=metadata)
        store.write_rows("statistics.parquet", rows, schema=schema)
        store.finish(metadata={"trajectories": len(rows), "tokens": sum(len(r["response_ids"]) for r in rows)})
