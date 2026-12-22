# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay real saved responses through the evaluation pool on CPU, without generating or grading."""

from __future__ import annotations

import argparse
import json
import mmap
import multiprocessing
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import eval_pool as pool
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.standalone import input_binding, summarize, validate_rows


def _extra_metrics(
    scored: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, Any],
    *,
    canonical: bool = True,
    primary_sample0: Sequence[str] = (),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name, spec in datasets.items():
        rows = [s for s in scored if s["dataset"] == name]
        if canonical and spec.verifier == "math":
            metrics[f"canonical/{name}/avg_at_n"] = sum(r["canonical_score"] for r in rows) / len(rows)
        if name in primary_sample0:
            first = [r for r in rows if r["sample_index"] == 0]
            metrics[f"four_domain_primary/{name}/avg_at_1"] = sum(r["score"] for r in first) / len(first)
    return metrics


def _replay(address: tuple[str, int], worker: int, attempt_id: int, directory: Path) -> int:
    # Read by byte offset over one persistent framed TCP connection per replay worker attempt.
    with (
        (directory / "responses.jsonl").open("rb") as fh,
        mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm,
        pool.PoolClient(address) as client,
    ):
        offsets = json.loads((directory / "offsets.json").read_text(encoding="utf-8"))
        claim = {"op": "claim", "target": 0, "worker": str(worker), "attempt_id": attempt_id}
        count = 0
        while lease := client.call(claim):
            for key in lease["slots"]:
                mm.seek(offsets[identity(key)])
                row = json.loads(mm.readline())
                client.call(
                    {"op": "row", "lease": lease["lease"], "attempt_id": attempt_id, "row": row},
                    retry_on_disconnect=True,
                )
                count += 1
            client.call(
                {"op": "finish", "lease": lease["lease"], "attempt_id": attempt_id},
                retry_on_disconnect=True,
            )
        return count


def _workload(source: Path, directory: Path, target: pool.Target) -> dict[str, Any]:
    q, d, p, qhash = evaluation.load_suite_questions(target.suite)
    binding = json.loads((source / "inputs.json").read_text(encoding="utf-8"))
    inputs = binding["inputs"]
    if inputs["questions"] != qhash or binding != json.loads(json.dumps(input_binding(inputs, d, p))):
        raise ValueError("Saved question panel or protocol does not match the requested suite")
    if not inputs["canonical"] or inputs["primary_sample0"]:
        raise ValueError("Expected a canonical evaluation with no sample-zero override")
    rows = records(source / "responses.jsonl", repair=False)
    done, expected = validate_rows(rows, q, d, p)
    if done != expected:
        raise ValueError("Replay requires complete saved generation")
    target.output = directory / "replay"
    target.output.mkdir()
    target.questions, target.datasets, target.protocols = q, d, p
    target.inputs = inputs
    target.pending = pool.lpt_slots(q, d, p, expected)
    offsets: dict[str, int] = {}
    with (directory / "responses.jsonl").open("wb") as fh:
        for row in rows:
            key = pool._slot(row)
            offsets[identity(key)] = fh.tell()
            if row["id"] != evaluation.canonical_row_id(inputs["model"], key):
                raise ValueError(f"Response id disagrees with model and slot: {key}")
            fh.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    dump(directory / "offsets.json", offsets)
    return inputs


def replay(source: Path, output: Path, workers: int, suite: str) -> dict[str, Any]:
    """Verify persistent framed RPC, attempt fencing, slot uniqueness, and score summaries."""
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
        attempts = [coordinator.register_attempt(str(i)) for i in range(workers)]
        server = pool._Server(("127.0.0.1", 0), pool._Handler)
        server.coordinator = coordinator
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with multiprocessing.get_context("spawn").Pool(workers) as clients:
                tick = time.monotonic()
                counts = clients.starmap(
                    _replay,
                    [(server.server_address, i, attempts[i], directory) for i in range(workers)],
                )
                wall = time.monotonic() - tick
            server.drain_handlers()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
            coordinator.close()
        if coordinator.leases or target.pending or sum(counts) != len(target.rows):
            raise RuntimeError("Missing, duplicated, or unacknowledged response slots")
        tick = time.monotonic()
        pool._publish(target)
        publish = time.monotonic() - tick
        dest = target.output
        assert dest is not None
        written = records(dest / "responses.jsonl", repair=False)
        if len(written) != len(target.rows) or any(r != target.rows[pool._slot(r)] for r in written):
            raise RuntimeError("Publication changed the response payload")
        with (source / "responses.jsonl").open("rb") as fh:
            for line in fh:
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
            partial(_extra_metrics, canonical=True, primary_sample0=[]),
            raw=written,
        )
        if not complete or json.loads((dest / "metrics.json").read_text(encoding="utf-8")) != json.loads(
            (source / "summary.json").read_text(encoding="utf-8")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--suite", default="all", choices=("math5_n32", "ood3", "all"))
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = replay(args.source, args.output, args.workers, args.suite)
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
