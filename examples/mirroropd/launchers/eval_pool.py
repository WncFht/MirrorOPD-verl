# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Barrier-free multi-checkpoint evaluation with resumable slot leases."""

from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import run_task
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.offline import OfflineCheckpointEngine
from verl.trainer.evaluation.standalone import _check_output_binding, input_binding, validate_rows

MAX_CHUNK = 128
LONG_CHUNK = 32
LONG_SEQUENCES = 128
LONG_CAP = 24576
RETRIES = 2


def chunk_size(remaining: int, gpus: int, max_chunk: int = MAX_CHUNK) -> int:
    return max(1, min(max_chunk, remaining // (2 * gpus)))


def _long_pool(protocols):
    return any(p.max_new_tokens >= LONG_CAP for p in protocols.values())


def _pool_generation(protocols):
    """Limit the unstealable tail on long-context runs, preserving the actual sampling protocol."""
    base = evaluation.BF16_FAST_GENERATION
    if _long_pool(protocols):
        live = min(LONG_SEQUENCES, base.max_num_seqs)
        window = min(base.request_window, live + LONG_CHUNK)
        return replace(base, max_num_seqs=live, request_window=window)
    return replace(base, request_window=min(base.request_window, max(base.max_num_seqs, 2 * MAX_CHUNK)))


def lpt_slots(questions, datasets, protocols, pending):
    prompt_len = {(q["dataset"], q["id"]): len(q["prompt_ids"]) for q in questions}

    def priority(key):
        spec = datasets[key[0]]
        protocol = protocols[spec.protocol]
        return (
            -spec.n * protocol.max_new_tokens,
            -protocol.max_new_tokens,
            -prompt_len.get(key[:2], 0),
            key[0],
            key[1],
            key[2],
        )

    return sorted(pending, key=priority)


@dataclass
class Target:
    name: str
    step: str
    model: str
    suite: str
    tmp: bool = False
    output: Path | None = None
    questions: list[dict[str, Any]] = field(default_factory=list)
    datasets: dict[str, Any] = field(default_factory=dict)
    protocols: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    rows: dict[tuple, dict[str, Any]] = field(default_factory=dict)
    pending: list[tuple] = field(default_factory=list)
    finalized: bool = False
    initial_rows: int = 0
    started_at: float | None = None
    progress_at: float = 0.0
    generated_tokens: int = 0


def _slot(row):
    return row["dataset"], row["source_id"], row["sample_index"]


class Coordinator:
    def __init__(self, targets, gpus):
        self.targets = targets
        self.gpus = gpus
        self.lock = threading.Lock()
        self.leases = {}
        self.retries = {}
        self.writers = {}
        self.server = None

    def _close_writer(self, target_index):
        stream = self.writers.pop(target_index, None)
        if stream is not None:
            stream.close()

    def close(self):
        with self.lock:
            for index in list(self.writers):
                self._close_writer(index)

    def request(self, target_index, worker_id):
        with self.lock:
            target = self.targets[target_index]
            if not target.pending:
                return None
            if target.started_at is None:
                target.started_at = time.time()
            limit = LONG_CHUNK if _long_pool(target.protocols) else MAX_CHUNK
            count = chunk_size(len(target.pending), self.gpus, limit)
            batch = target.pending[:count]
            del target.pending[:count]
            lease = f"{worker_id}:{time.monotonic_ns()}"
            self.leases[lease] = (target_index, batch)
            return {"lease": lease, "slots": batch}

    def accept_row(self, lease, row):
        key = _slot(row)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self.lock:
            target_index, batch = self.leases[lease]
            if key not in batch:
                raise ValueError("Worker returned a slot outside its lease")
            target = self.targets[target_index]
            if key in target.rows:
                if target.rows[key] != row:
                    raise ValueError("Conflicting response for an acknowledged slot")
                return
            if target.output is not None:
                # Closing a shared-filesystem file per sample serializes every GPU.
                # Keep one writer per target and flush before acknowledging the RPC.
                if target_index not in self.writers:
                    self.writers[target_index] = (target.output / "responses.jsonl").open("a", encoding="utf-8")
                stream = self.writers[target_index]
                stream.write(line)
                stream.flush()
            target.rows[key] = row
            target.generated_tokens += row["response_tokens"]
            now = time.monotonic()
            if target.output is not None and target.started_at is not None and now - target.progress_at >= 30:
                target.progress_at = now
                dump(
                    target.output / "pool-progress.json",
                    _progress(target, "generate"),
                )

    def finish(self, lease):
        with self.lock:
            target_index, batch = self.leases.pop(lease)
            self._requeue(target_index, batch)

    def _requeue(self, target_index, batch):
        for key in batch:
            if key in self.targets[target_index].rows:
                continue
            retry_key = (target_index, key)
            self.retries[retry_key] = self.retries.get(retry_key, 0) + 1
            if self.retries[retry_key] > RETRIES:
                raise RuntimeError(f"Evaluation slot exceeded retry limit: {retry_key}")
            self.targets[target_index].pending.append(key)

    def recover_worker(self, worker_id):
        with self.lock:
            for lease, (target_index, batch) in list(self.leases.items()):
                if lease.startswith(worker_id + ":"):
                    self.leases.pop(lease)
                    self._requeue(target_index, batch)

    def active(self, target_index):
        with self.lock:
            return any(index == target_index for index, _ in self.leases.values())


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            request = json.loads(self.rfile.readline())
            operation = request["op"]
            if operation == "claim":
                result = self.server.coordinator.request(request["target"], request["worker"])
            elif operation == "row":
                self.server.coordinator.accept_row(request["lease"], request["row"])
                result = {"ok": True}
            elif operation == "finish":
                self.server.coordinator.finish(request["lease"])
                result = {"ok": True}
            else:
                raise ValueError("Unknown coordinator operation")
            self.wfile.write((json.dumps(result) + "\n").encode())
            self.wfile.flush()
        except Exception as exc:
            self.wfile.write((json.dumps({"error": str(exc)}) + "\n").encode())
            self.wfile.flush()


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def _rpc(address, payload):
    with socket.create_connection(tuple(address), timeout=300) as conn:
        stream = conn.makefile("rwb")
        stream.write((json.dumps(payload) + "\n").encode())
        stream.flush()
        result = json.loads(stream.readline())
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(result["error"])
    return result


def _worker_main(target_data, address, worker_id, target_index, gpu, workers):
    target = Target(**target_data)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    resolved = evaluation.resolve_model_path(target.model)
    if not os.environ.get("VLLM_PLUGINS"):
        plugins = run_task.detect_vllm_plugins(resolved)
        if plugins:
            os.environ["VLLM_PLUGINS"] = plugins
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)
    inputs = {"model": checkpoint_identity(resolved), "questions": qhash, "canonical": True, "primary_sample0": []}
    if target.inputs and inputs != target.inputs:
        raise ValueError("Pool worker checkpoint or question inventory changed")
    lookup = {(q["dataset"], q["id"]): q for q in questions}
    tokenizer_cls = __import__("transformers", fromlist=["AutoTokenizer"]).AutoTokenizer
    tokenizer = tokenizer_cls.from_pretrained(resolved, local_files_only=True)
    generation = _pool_generation(protocols)
    runtime = generation.metadata()
    runtime_record = {"time": time.time(), "phase": "generate", **runtime}
    runtime_id = identity(runtime_record)
    engine = OfflineCheckpointEngine(resolved, tokenizer, generation)
    started = time.monotonic()
    tokens = 0
    completed = 0
    key_to_lease: dict[tuple, str] = {}
    lease_remaining: dict[str, int] = {}

    def requests():
        while lease_data := _rpc(address, {"op": "claim", "worker": worker_id, "target": target_index}):
            lease = lease_data["lease"]
            batch = [tuple(key) for key in lease_data["slots"]]
            if not batch:
                _rpc(address, {"op": "finish", "lease": lease})
                continue
            lease_remaining[lease] = len(batch)
            for key in batch:
                key_to_lease[key] = lease
                q = lookup[key[:2]]
                yield identity(key), key, q["prompt_ids"], protocols[datasets[key[0]].protocol].sampling(*key)

    stream = engine.generate(requests())
    try:
        for key, prediction in stream:
            q = lookup[key[:2]]
            protocol = protocols[datasets[q["dataset"]].protocol]
            ids = list(prediction.token_ids)
            row = dict(
                id=identity([inputs["model"], key]),
                source_id=q["id"],
                dataset=q["dataset"],
                domain=q["domain"],
                sample_index=key[2],
                seed=protocol.sample_seed(*key),
                protocol_id=protocol.protocol_id,
                runtime_id=runtime_id,
                response_ids=ids,
                response_tokens=len(ids),
                finish_reason=prediction.finish_reason,
                stop_reason=prediction.stop_reason,
                text=tokenizer.decode(ids, skip_special_tokens=False),
                terminal_tokens=[tokenizer.eos_token, tokenizer.pad_token],
            )
            lease = key_to_lease.pop(key)
            _rpc(address, {"op": "row", "lease": lease, "row": row})
            tokens += len(ids)
            completed += 1
            lease_remaining[lease] -= 1
            if lease_remaining[lease] == 0:
                lease_remaining.pop(lease)
                _rpc(address, {"op": "finish", "lease": lease})
    finally:
        try:
            stream.close()
        finally:
            engine.close()
    print(
        "[eval_pool] "
        + json.dumps(
            dict(
                name=target.name,
                step=target.step,
                worker=worker_id,
                gpu=gpu,
                runtime_id=runtime_id,
                runtime=runtime_record,
                rows=completed,
                tokens=tokens,
                stream_seconds=time.monotonic() - started,
                startup=getattr(engine, "startup_timing", {}),
                timing=getattr(engine, "timing", {}),
            )
        ),
        flush=True,
    )


def _worker_entry():
    payload = json.loads(sys.argv[2])
    _worker_main(**payload)


def _score_target(payload):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = evaluation.run_eval(**payload, phase="score", gpus=1)
    if out is not None:
        required = ("complete.json", "metrics.json", "scores.jsonl", "summary.json")
        if not all((out / name).is_file() for name in required):
            raise RuntimeError(f"Scoring did not publish all artifacts at {out}")


def _score_entry():
    _score_target(json.loads(sys.argv[2]))


def _prepare(target):
    out = paths.eval_dir(target.name, target.step, target.suite, tmp=target.tmp)
    export_dir = paths.ckpt_dir(target.name, target.step, tmp=target.tmp) / "hf"
    resolved = evaluation.resolve_model_path(target.model, export_dir=export_dir)
    questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)
    inputs = {"model": checkpoint_identity(resolved), "questions": qhash, "canonical": True, "primary_sample0": []}
    binding = input_binding(inputs, datasets, protocols)
    target.model = str(resolved)
    out.mkdir(parents=True, exist_ok=True)
    _check_output_binding(out, binding)
    target.output = out
    target.questions, target.datasets, target.protocols, target.inputs = questions, datasets, protocols, inputs
    response_path = out / "responses.jsonl"
    existing = records(response_path, repair=True)
    done, expected = validate_rows(existing, questions, datasets, protocols)
    target.rows = {_slot(row): row for row in existing}
    target.initial_rows = len(existing)
    target.pending = lpt_slots(questions, datasets, protocols, expected - done)
    dump(out / "inputs.json", binding)
    dump(
        out / "meta.json",
        {
            "name": target.name,
            "step": str(target.step),
            "suite": target.suite,
            "model_path": str(resolved),
            "model_identity": inputs["model"],
        },
    )


def _progress(target, phase):
    now = time.time()
    return {
        "phase": phase,
        "started_at": target.started_at,
        "updated_at": now,
        "elapsed": now - target.started_at if target.started_at is not None else 0.0,
        "initial_rows": target.initial_rows,
        "generated": len(target.rows),
        "new_tokens": target.generated_tokens,
        "expected": sum(target.datasets[q["dataset"]].n for q in target.questions),
    }


def _publish(target):
    observed, expected = validate_rows(list(target.rows.values()), target.questions, target.datasets, target.protocols)
    if observed != expected:
        raise RuntimeError("Target generation ended with missing response slots")
    if target.inputs:
        # Generation workers bind IDs to the content digest. Previously seeded
        # standalone rows can be bound to the same resolved HF path instead.
        for key, row in target.rows.items():
            if row["id"] not in (identity([target.inputs["model"], key]), identity([target.model, key])):
                raise ValueError(f"Evaluation response belongs to a different model or slot: {key}")
    path = target.output / "responses.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", buffering=1024 * 1024) as stream:
        for row in target.rows.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    dump(target.output / "pool-progress.json", _progress(target, "generated"))


def _scores_complete(target):
    """An old summary by itself cannot certify a resumed or partially graded target."""
    required = ("metrics.json", "summary.json", "scores.jsonl", "complete.json")
    if not all((target.output / name).is_file() for name in required):
        return False
    expected = sum(target.datasets[q["dataset"]].n for q in target.questions)
    try:
        complete = json.loads((target.output / "complete.json").read_text())
        summary = json.loads((target.output / "summary.json").read_text())
        metrics = json.loads((target.output / "metrics.json").read_text())
        if not isinstance(complete, dict) or not isinstance(summary, dict) or not summary or summary != metrics:
            return False
        if not all(complete.get(k) == expected for k in ("scores", "responses", "expected")):
            return False
        scores = records(target.output / "scores.jsonl")
        return len(scores) == expected and {_slot(r): r["id"] for r in scores} == {
            k: r["id"] for k, r in target.rows.items()
        }
    except (ValueError, KeyError, TypeError):
        return False


def run_pool(targets, *, gpus=8, workers=16, score=True):
    if gpus < 1 or workers < 1 or not targets:
        raise ValueError("Pool requires targets, GPUs, and workers")
    if len(targets) > 1:
        outputs = [paths.eval_dir(t.name, t.step, t.suite, tmp=t.tmp).resolve() for t in targets]
        if len(set(outputs)) != len(targets):
            raise ValueError("Duplicate evaluation output in pool")
    gpu_ids = evaluation._visible_gpu_ids(gpus)
    coordinator = Coordinator(targets, gpus)
    score_procs = []
    score_lock = threading.Lock()
    server = _Server(("127.0.0.1", 0), _Handler)
    server.coordinator = coordinator
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = server.server_address

    def finalize_if_ready(target_index):
        target = targets[target_index]
        with coordinator.lock:
            active = any(index == target_index for index, _ in coordinator.leases.values())
            if target.finalized or target.pending or active:
                return
            coordinator._close_writer(target_index)
            target.finalized = True
        _publish(target)
        scored = score and target.initial_rows == len(target.rows) and _scores_complete(target)
        # CPU grading consumes the published file. Free Python token lists before
        # the following checkpoints fill the host, especially for long responses.
        if len(targets) > 1:
            target.rows.clear()
        if not score:
            return
        if scored:
            return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        payload = dict(
            model=target.model, suite=target.suite, name=target.name, step=target.step, tmp=target.tmp, workers=workers
        )
        command = [
            sys.executable,
            "-m",
            "examples.mirroropd.launchers.eval_pool",
            "--score-payload",
            json.dumps(payload),
        ]
        with score_lock:
            score_procs.append(subprocess.Popen(command, env=env))

    failures = []
    failure_lock = threading.Lock()

    def supervise_guarded(index, gpu):
        try:
            supervise(index, gpu)
        except Exception as exc:
            with failure_lock:
                failures.append(exc)

    def supervise(index, gpu):
        for target_index, target in enumerate(targets):
            # One CPU lane prepares later checkpoints while GPUs decode the first.
            prepared[target_index].result()
            if not target.pending:
                finalize_if_ready(target_index)
                continue
            worker_id = f"gpu{index}-target{target_index}"
            payload = {
                "target_data": dict(
                    name=target.name,
                    step=target.step,
                    model=target.model,
                    suite=target.suite,
                    tmp=target.tmp,
                    inputs=target.inputs,
                ),
                "address": address,
                "worker_id": worker_id,
                "target_index": target_index,
                "gpu": gpu,
                "workers": workers,
            }
            failures = 0
            while True:
                command = [
                    sys.executable,
                    "-m",
                    "examples.mirroropd.launchers.eval_pool",
                    "--worker-payload",
                    json.dumps(payload),
                ]
                proc = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
                code = proc.wait()
                coordinator.recover_worker(worker_id)
                if not code:
                    break
                failures += 1
                if failures > RETRIES:
                    raise RuntimeError(f"GPU {gpu} evaluation worker exceeded retry limit")
            finalize_if_ready(target_index)

    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-prepare") as executor:
            prepared = [executor.submit(_prepare, target) for target in targets]
            threads = [threading.Thread(target=supervise_guarded, args=(i, gpu)) for i, gpu in enumerate(gpu_ids)]
            for item in threads:
                item.start()
            for item in threads:
                item.join()
        if failures:
            raise failures[0]
        for target_index in range(len(targets)):
            finalize_if_ready(target_index)
        if not all(target.finalized for target in targets):
            raise RuntimeError("Evaluation workers finished with pending requests or active leases")
    finally:
        server.shutdown()
        server.server_close()
        coordinator.close()
        score_codes = [proc.wait() for proc in score_procs]
    if any(score_codes):
        raise RuntimeError(f"CPU evaluation scoring failed with exit codes: {score_codes}")


def _parse_target(value):
    fields = value.split(":")
    if len(fields) != 4:
        raise argparse.ArgumentTypeError("target must be name:step:model:suite")
    return Target(fields[0], fields[1], fields[2], fields[3])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--targets-json", type=Path)
    parser.add_argument("--target", action="append", type=_parse_target, default=[])
    parser.add_argument("--tmp", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--worker-payload")
    parser.add_argument("--score-payload")
    args = parser.parse_args(argv)
    if args.worker_payload:
        _worker_entry()
        return
    if args.score_payload:
        _score_entry()
        return
    targets = args.target
    if args.targets_json:
        payload = json.loads(args.targets_json.read_text())
        targets.extend(Target(**item) for item in payload)
    for target in targets:
        target.tmp = target.tmp or args.tmp
    run_pool(targets, gpus=args.gpus, workers=args.workers)


if __name__ == "__main__":
    main()
