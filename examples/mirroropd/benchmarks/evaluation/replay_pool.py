# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay real saved responses through the pool on CPU, without generating or grading."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import eval_pool as pool
from examples.mirroropd.launchers.accuracy_protocols import extra_metrics
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.standalone import input_binding, summarize, validate_rows


def _replay(address, worker, directory):
    # Read by byte offset so processes do not each hold an entire token archive.
    import mmap

    with (directory / "responses.jsonl").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        offsets = json.loads((directory / "offsets.json").read_text())
        claim = {"op": "claim", "target": 0, "worker": str(worker)}
        count = 0
        while lease := pool._rpc(address, claim):
            for key in lease["slots"]:
                mm.seek(offsets[identity(key)])
                row = json.loads(mm.readline())
                pool._rpc(address, {"op": "row", "lease": lease["lease"], "row": row})
                count += 1
            pool._rpc(address, {"op": "finish", "lease": lease["lease"]})
        return count


def _workload(source, directory, target):
    q, d, p, qhash = evaluation.load_suite_questions(target.suite)
    binding = json.loads((source / "inputs.json").read_text())
    inputs = binding["inputs"]
    if inputs["questions"] != qhash or binding != json.loads(json.dumps(input_binding(inputs, d, p))):
        raise ValueError("Saved question panel or protocol does not match the requested suite")
    if not inputs["canonical"] or inputs["primary_sample0"]:
        raise ValueError("Expected a canonical evaluation with no sample-zero override")
    rows = records(source / "responses.jsonl")
    done, expected = validate_rows(rows, q, d, p)
    if done != expected:
        raise ValueError("Replay requires complete saved generation")
    target.output = directory / "replay"
    target.output.mkdir()
    target.questions, target.datasets, target.protocols = q, d, p
    target.pending = pool.lpt_slots(q, d, p, expected)
    offsets = {}
    with (directory / "responses.jsonl").open("wb") as f:
        for row in rows:
            key = pool._slot(row)
            offsets[identity(key)] = f.tell()
            if row["id"] != identity([inputs["model"], key]):
                raise ValueError(f"Response id disagrees with model and slot: {key}")
            f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    dump(directory / "offsets.json", offsets)
    return inputs


def replay(source: Path, output: Path, workers: int, suite: str) -> dict:
    """Verify RPC, serialization, slot uniqueness and score summaries using isolated files."""
    if workers < 1:
        raise ValueError("At least one replay worker is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a fresh report path outside the source evaluation")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        directory = Path(scratch)
        target = pool.Target("replay", "0", "", suite)
        inputs = _workload(source, directory, target)
        coordinator = pool.Coordinator([target], workers)
        server = pool._Server(("127.0.0.1", 0), pool._Handler)
        server.coordinator = coordinator
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with multiprocessing.get_context("spawn").Pool(workers) as clients:
                tick = time.monotonic()
                counts = clients.starmap(_replay, [(server.server_address, i, directory) for i in range(workers)])
                wall = time.monotonic() - tick
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
            coordinator.close()
        if coordinator.leases or target.pending or sum(counts) != len(target.rows):
            raise RuntimeError("Missing, duplicated or unacknowledged response slots")
        tick = time.monotonic()
        pool._publish(target)
        publish = time.monotonic() - tick
        dest = target.output
        written = records(dest / "responses.jsonl")
        if len(written) != len(target.rows) or any(r != target.rows[pool._slot(r)] for r in written):
            raise RuntimeError("Publication changed the response payload")
        with (source / "responses.jsonl").open("rb") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if target.rows[pool._slot(row)] != row:
                        raise RuntimeError("RPC changed the response payload")
        # Scores are copied into scratch; no untrusted answer is executed.
        shutil.copyfile(source / "scores.jsonl", dest / "scores.jsonl")
        complete = summarize(
            dest,
            target.questions,
            target.datasets,
            target.protocols,
            partial(extra_metrics, canonical=True, primary_sample0=[]),
            raw=written,
        )
        if not complete or json.loads((dest / "metrics.json").read_text()) != json.loads(
            (source / "summary.json").read_text()
        ):
            raise RuntimeError("Saved scores or aggregate metrics differ")
        result = dict(
            source=str(source.resolve()),
            model_sha256=inputs["model"],
            suite=suite,
            rows_by_worker=counts,
            rows=len(written),
            tokens=sum(r["response_tokens"] for r in written),
            rpc_wall_seconds=wall,
            publish_seconds=publish,
            response_equality=True,
            summary_equality=True,
        )
        dump(output, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--suite", default="all", choices=("math5_n32", "ood3", "all"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps(replay(args.source, args.output, args.workers, args.suite)))


if __name__ == "__main__":
    main()
