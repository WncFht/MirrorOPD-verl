# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded launch-local control RPC; no models or processes are constructed here."""

import concurrent.futures as cf
import json
from multiprocessing.connection import Client

from examples.mirroropd.benchmarks.common.transport import authkey


def gather(futures):
    """Keep rank order, but surface a failed rank before peers time out in NCCL."""
    positions = {future: i for i, future in enumerate(futures)}
    results = [None] * len(futures)
    for future in cf.as_completed(positions):
        results[positions[future]] = future.result()
    return results


class Clients:
    def __init__(self, root):
        self.root = root
        self.pool = cf.ThreadPoolExecutor(max_workers=160)

    def call(self, rank, command):
        path = json.loads((self.root / f"worker-{rank}-ready.json").read_text())["socket"]
        with Client(path, authkey=authkey()) as connection:
            connection.send(command)
            if not connection.poll(1800):
                raise TimeoutError(f"GPU {rank} RPC exceeded 30 minutes: {command['op']}")
            response = connection.recv()
        if not response["ok"]:
            raise RuntimeError(f"GPU {rank}: {response['error']}")
        return response["result"]

    def all(self, ranks, command):
        return gather([self.pool.submit(self.call, rank, command) for rank in ranks])
