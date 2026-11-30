# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective-safe score waves and independent replica queues."""

import concurrent.futures as cf
import queue
import threading
import time

from examples.mirroropd.benchmarks.gpu_scheduling.harness.rpc import gather


class Broker:
    """Batch FSDP ranks in waves, preserving per-trajectory KV ownership."""

    def __init__(self, clients, ranks, batch_size=1, *, tensor_parallel=False, wait_ms=0):
        self.clients, self.ranks = clients, ranks
        self.batch_size = batch_size
        self.tensor_parallel = tensor_parallel
        self.wait_seconds = wait_ms / 1000
        self.pending = queue.Queue()
        self.results = []
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def submit(self, row):
        future = cf.Future()
        self.pending.put((row, future))
        return future

    def work(self):
        waiting = [[] for _ in range(1 if self.tensor_parallel else len(self.ranks))]
        while not self.stopping.is_set() or not self.pending.empty() or any(waiting):
            try:
                row, future = self.pending.get(timeout=0.002)
                waiting[(row["slot"] // self.batch_size) % len(waiting)].append((row, future))
                while True:
                    row, future = self.pending.get_nowait()
                    waiting[(row["slot"] // self.batch_size) % len(waiting)].append((row, future))
            except queue.Empty:
                pass
            if not any(waiting):
                continue
            deadline = time.monotonic() + self.wait_seconds
            while not all(len(entries) >= self.batch_size for entries in waiting):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    row, future = self.pending.get(timeout=remaining)
                    waiting[(row["slot"] // self.batch_size) % len(waiting)].append((row, future))
                except queue.Empty:
                    break
            selected = []
            for entries in waiting:
                entries.sort(key=lambda item: item[0]["slot"])
                selected.append(entries[: self.batch_size])
                del entries[: self.batch_size]
            dispatched = selected * len(self.ranks) if self.tensor_parallel else selected
            started = time.time()
            calls = [
                self.clients.pool.submit(
                    self.clients.call,
                    rank,
                    dict(op="score_batch", rows=[item[0] for item in items])
                    if self.batch_size > 1
                    else dict(op="score", row=items[0][0] if items else None),
                )
                for rank, items in zip(self.ranks, dispatched, strict=True)
            ]
            try:
                values = gather(calls)
                if self.tensor_parallel:
                    values = values[:1]
                for items, value in zip(selected, values, strict=True):
                    batch = value if self.batch_size > 1 else [value] if items else []
                    for item, record in zip(items, batch, strict=True):
                        self.results.append(record)
                        item[1].set_result(record)
                self.results.append(
                    dict(wave_start=started, wave_end=time.time(), padding=sum(not items for items in selected))
                )
            except BaseException as error:
                for items in selected:
                    for item in items:
                        item[1].set_exception(error)
                # Propagate to waiting callers rather than silently killing the broker.
                while not self.stopping.is_set():
                    for entries in waiting:
                        for _, future in entries:
                            future.set_exception(error)
                        entries.clear()
                    try:
                        _, future = self.pending.get(timeout=0.1)
                        future.set_exception(error)
                    except queue.Empty:
                        pass
                return

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=1800)
        if self.thread.is_alive():
            raise TimeoutError("Scorer broker failed to drain")


class ReplicaBroker:
    """Complete teacher replicas own independent queues; no cross-rank wave barrier."""

    def __init__(self, clients, ranks, batch_size, wait_ms):
        self.batch_size = batch_size
        self.brokers = [Broker(clients, [rank], batch_size, wait_ms=wait_ms) for rank in ranks]

    def submit(self, row):
        return self.brokers[(row["slot"] // self.batch_size) % len(self.brokers)].submit(row)

    @property
    def results(self):
        return [item for broker in self.brokers for item in broker.results]

    def close(self):
        for broker in self.brokers:
            broker.close()
