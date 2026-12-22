# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded per-device retry for independent, single-writer decode shards."""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verl.trainer.evaluation.jsonl import dump, records


def completed(path, binding, fields, expected):
    """Repair only a torn trailing line, retaining the original bytes for inspection."""
    seen = set()
    for row in records(path, repair=True):
        key = tuple(row[k] for k in fields)
        if key not in expected or key in seen or any(row[k] != v for k, v in binding.items()):
            raise ValueError(f"Duplicate, foreign or stale key in {path}: {key}")
        if not isinstance(row["ids"], list) or not row["ids"] or row["reason"] not in {"stop", "length", "repetition"}:
            raise ValueError(f"Invalid completion for {key} in {path}")
        seen.add(key)
    return seen


def progress(path, seen, expected):
    dump(path.with_suffix(".progress.json"), dict(completed=len(seen), expected=len(expected), updated=time.time()))


def dispatch(commands, retries=1, delay=15):
    """Retry only failed workers. Keep the same GPU binding and append to the same log."""
    if len({gpu for gpu, _, _ in commands}) != len(commands) or not commands:
        raise ValueError("Expected distinct GPU assignments")

    def run(job):
        gpu, cmd, log = job
        for i in range(retries + 1):
            if i:
                time.sleep(delay)
            with Path(log).open("a") as stream:
                print(time.strftime("%F %T"), "device", gpu, "attempt", i + 1, flush=True, file=stream)
                result = subprocess.run(
                    cmd,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if result.returncode == 0:
                return 0
            print("worker failed", gpu, result.returncode, "attempt", i + 1, "log", log, flush=True)
            if result.returncode in {-15, -2, 130, 143}:
                break
        return result.returncode

    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        codes = list(executor.map(run, commands))
    if any(codes):
        raise RuntimeError(f"Decode workers failed, exit codes {codes}")
