# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Barrier-free multi-checkpoint evaluation facade (protocol, coordinator, worker, CLI)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from examples.mirroropd.launchers.eval_pool_coordinator import (
    Coordinator,
    Target,
    _publish,
    _slot,
    chunk_size,
    eval_lock_path,
    lpt_slots,
    run_pool,
)
from examples.mirroropd.launchers.eval_pool_protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HEARTBEAT_TIMEOUT_S,
    DEFAULT_SCORE_TIMEOUT_S,
    DEFAULT_WORKER_IDLE_TIMEOUT_S,
    LONG_CAP,
    LONG_CHUNK,
    LONG_SEQUENCES,
    MAX_CHUNK,
    RETRIES,
    PoolClient,
    StaleAttemptError,
    _Handler,
    _Server,
)
from examples.mirroropd.launchers.eval_pool_worker import _score_entry, _worker_entry

__all__ = [
    "Coordinator",
    "DEFAULT_HEARTBEAT_INTERVAL_S",
    "DEFAULT_HEARTBEAT_TIMEOUT_S",
    "DEFAULT_SCORE_TIMEOUT_S",
    "DEFAULT_WORKER_IDLE_TIMEOUT_S",
    "LONG_CAP",
    "LONG_CHUNK",
    "LONG_SEQUENCES",
    "MAX_CHUNK",
    "PoolClient",
    "RETRIES",
    "StaleAttemptError",
    "Target",
    "_Handler",
    "_Server",
    "_publish",
    "_slot",
    "chunk_size",
    "eval_lock_path",
    "lpt_slots",
    "main",
    "run_pool",
]


def _parse_target(value: str) -> Target:
    fields = value.split(":")
    if len(fields) != 4:
        raise argparse.ArgumentTypeError("target must be name:step:model:suite")
    return Target(fields[0], fields[1], fields[2], fields[3])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--targets-json", type=Path)
    parser.add_argument("--target", action="append", type=_parse_target, default=[])
    parser.add_argument("--tmp", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--worker-idle-timeout", type=float, default=DEFAULT_WORKER_IDLE_TIMEOUT_S)
    parser.add_argument("--score-timeout", type=float, default=DEFAULT_SCORE_TIMEOUT_S)
    parser.add_argument("--worker-payload")
    parser.add_argument("--score-payload")
    args = parser.parse_args(argv)
    if args.worker_payload:
        _worker_entry()
        return 0
    if args.score_payload:
        _score_entry()
        return 0
    targets = list(args.target)
    if args.targets_json:
        payload = json.loads(args.targets_json.read_text(encoding="utf-8"))
        targets.extend(Target(**item) for item in payload)
    for target in targets:
        target.tmp = target.tmp or args.tmp
    run_pool(
        targets,
        gpus=args.gpus,
        workers=args.workers,
        worker_idle_timeout_s=args.worker_idle_timeout,
        score_timeout_s=args.score_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
