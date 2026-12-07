# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU/TQ transfers at micro-batch boundaries; no KL or CUDA kernels."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import torch
from tensordict import TensorDict

from verl.trainer.distillation.profiling import full_kl_range
from verl.utils import tensordict_utils as tu


class _HiddenCache:
    def __init__(self, max_bytes):
        self.remaining = max_bytes
        self.rows = {}
        self.lock = Lock()

    def read(self, keys, partition, fields, fetch):
        identities = [(partition, key, tuple(fields)) for key in keys]
        with self.lock:
            missing = list(dict.fromkeys(identity for identity in identities if identity not in self.rows))
            fresh = {}
            if missing:
                payload = fetch([key for _, key, _ in missing])
                columns = [payload[name] for name in fields]
                layouts = tuple(col.layout if col.is_nested else None for col in columns)
                for identity, row in zip(missing, zip(*(col.unbind() for col in columns), strict=True), strict=True):
                    size = max(1, sum(t.nbytes for t in row))
                    fresh[identity] = layouts, row
                    if size <= self.remaining:
                        # Own just this sample's storage, including when TQ returned views of a larger batch.
                        self.rows[identity] = (
                            layouts,
                            tuple(
                                t.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                                for t in row
                            ),
                        )
                        self.remaining -= size
                if identities == missing:
                    return payload
            rows = [fresh[key] if key in fresh else self.rows[key] for key in identities]

        # Assemble independent batch storage in request order. Prefix slicing and model code
        # may mutate that batch without changing the full frozen rows used in later epochs.
        result = {}
        for i, field in enumerate(fields):
            values = [row[i] for _, row in rows]
            layout = next((layouts[i] for layouts, _ in rows if layouts[i] is not None), None)
            if layout or any(value.shape != values[0].shape for value in values):
                result[field] = torch.nested.as_nested_tensor(values, layout=layout or torch.jagged)
            else:
                result[field] = torch.stack(values)
        return TensorDict(result, batch_size=[len(keys)])

    def close(self):
        with self.lock:
            self.rows.clear()
            self.remaining = 0


_active_cache = ContextVar("frozen_hidden_cache", default=None)


@contextmanager
def hidden_cache_scope(max_bytes=None):
    """Reuse frozen CPU tensor storage within one actor call (4 GiB per rank by default)."""
    if max_bytes is None:
        max_bytes = int(os.environ.get("MIRROROPD_HIDDEN_CACHE_MAX_BYTES", 4 * 1024**3))
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("Hidden cache byte budget must be a nonnegative integer")
    cache = _HiddenCache(max_bytes) if max_bytes else None
    token = _active_cache.set(cache)
    try:
        yield
    finally:
        _active_cache.reset(token)
        if cache is not None:
            cache.close()


class HiddenBatchIO:
    def __init__(self, data, batches, *, get=None, put=None):
        self.batches = batches
        if "full_vocab_keys" in data or "full_vocab_partition" in data:
            raise ValueError("Hidden payloads require sample_keys/sample_partition")
        self.keys_field = "sample_keys"
        self.active = self.keys_field in data
        self.capture = tu.get_non_tensor_data(data, "full_vocab_capture", default=None)
        if tu.get_non_tensor_data(data, "full_vocab_teacher", default=False):
            self.capture = "teacher"
        if self.capture not in (None, "teacher", "anchor"):
            raise ValueError(f"Unknown hidden capture source: {self.capture}")
        self.writer = self.active and self.capture is not None
        sources = tu.get_non_tensor_data(data, "full_vocab_sources", default=("teacher",))
        if any(source not in ("teacher", "anchor") for source in sources):
            raise ValueError("Unknown frozen hidden source")
        self.fields = [field for source in sources for field in (f"{source}_hidden", f"{source}_positions")]
        if "anchor" in sources:
            self.fields.append("anchor_version")
        self.student = self.active and (
            tu.get_non_tensor_data(data, "full_vocab_train", default=False)
            or tu.get_non_tensor_data(data, "full_vocab_score", default=False)
        )
        self.partition = tu.get_non_tensor_data(data, "sample_partition", default=None)
        self.async_write = self.writer and tu.get_non_tensor_data(data, "full_vocab_async_write", default=False)
        self.prefetch = self.student and tu.get_non_tensor_data(data, "full_vocab_prefetch", default=False)
        self.pool = None
        self.pending_write = None
        if self.active and (get is None or put is None):
            from verl.utils.transferqueue_utils import tq

            get, put = tq.kv_batch_get, tq.kv_batch_put
        self.get, self.put = get, put
        self.cache = _active_cache.get() if self.student else None

    def __enter__(self):
        if self.async_write or self.prefetch:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="full-kl-hidden")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.pending_write is not None and exc_type is None:
                with full_kl_range("hidden_write_flush"):
                    self.pending_write.result()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)

    def _fetch(self, keys):
        payload = self.get(keys=keys, partition_id=self.partition, select_fields=self.fields)
        if len(payload) != len(keys) or any(field not in payload for field in self.fields):
            raise ValueError("Incomplete teacher/anchor hidden payload")
        return payload

    def _read(self, batch):
        with full_kl_range("hidden_read"):
            keys = list(batch[self.keys_field])
            if self.cache is not None and keys:
                return self.cache.read(keys, self.partition, self.fields, self._fetch)
            return self._fetch(keys)

    def __iter__(self):
        if not self.student:
            yield from self.batches
            return
        future = self.pool.submit(self._read, self.batches[0]) if self.prefetch and self.batches else None
        for i, batch in enumerate(self.batches):
            with full_kl_range("hidden_read_wait"):
                payload = future.result() if future is not None else self._read(batch)
            if self.prefetch and i + 1 < len(self.batches):
                future = self.pool.submit(self._read, self.batches[i + 1])
            else:
                future = None
            batch.update(payload)
            try:
                if "training_prefix_length" in batch and tu.get_non_tensor_data(
                    batch, "full_vocab_train", default=False
                ):
                    from verl.workers.utils.padding import prediction_positions

                    positions, _ = prediction_positions(batch["input_ids"], batch["loss_mask"])
                    for source in ("teacher", "anchor"):
                        if f"{source}_hidden" not in payload:
                            continue
                        old = batch[f"{source}_positions"].unbind()
                        if any(
                            not torch.equal(p, original[: len(p)]) for p, original in zip(positions, old, strict=True)
                        ):
                            raise ValueError("Selected prefix is not a prefix of frozen teacher prediction rows")
                        for name in (f"{source}_hidden", f"{source}_positions"):
                            batch[name] = torch.nested.as_nested_tensor(
                                [row[: len(p)] for row, p in zip(batch[name].unbind(), positions, strict=True)],
                                layout=torch.jagged,
                            )
                yield batch
            finally:
                # Release every injected source even when forward/backward raises.
                for field in self.fields:
                    batch.pop(field, None)

    def publish(self, output, batch):
        if not self.writer:
            return
        model_output = output["model_output"]
        payload = TensorDict(model_output, batch_size=[len(batch)])
        keys = list(batch[self.keys_field])

        def write():
            with full_kl_range("hidden_write"):
                self.put(keys=keys, partition_id=self.partition, fields=payload)

        if self.async_write:
            # At most one pending write owns CPU tensors; backpressure before submitting the next.
            if self.pending_write is not None:
                with full_kl_range("hidden_write_wait"):
                    self.pending_write.result()
            self.pending_write = self.pool.submit(write)
        else:
            write()
        output["model_output"] = {
            f"{self.capture}_payload_ready": torch.nested.nested_tensor(
                [torch.ones(1, dtype=torch.bool) for _ in keys], layout=torch.jagged
            )
        }
