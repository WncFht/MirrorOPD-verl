# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for eval-pool scheduling, persistent framed TCP, fencing, locks, recovery, and publication."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.mirroropd.launchers import checkpoints, eval_pool, runtime
from examples.mirroropd.launchers import eval as evaluation


@pytest.fixture(autouse=True)
def _restore_worker_env_vars():
    """Keep in-process `_worker_main`/`_score_target` calls from leaking GPU env across tests."""
    keys = ("CUDA_VISIBLE_DEVICES", "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_PLUGINS")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Protocol:
    max_new_tokens = 10
    protocol_id = "p"

    def sample_seed(self, dataset, source, sample):
        return sample

    def sampling(self, *_):
        return {}


class Dataset:
    n = 3
    protocol = "math"
    domain = "math"
    verifier = "math"


def _make_hf_dir(root: Path, content: bytes = b"weights") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (root / "model.safetensors").write_bytes(content)
    return root


@contextmanager
def _readonly_dir(root: Path):
    files = [p for p in root.rglob("*") if p.is_file()]
    dirs = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    try:
        for f in files:
            os.chmod(f, 0o444)
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            os.chmod(d, 0o555)
        yield root
    finally:
        for d in sorted(dirs, key=lambda p: len(p.parts)):
            if d.exists():
                os.chmod(d, 0o755)
        for f in files:
            if f.exists():
                os.chmod(f, 0o644)


def _fixture(tmp_path: Path, *, model_dir: Path | None = None) -> eval_pool.Target:
    questions = [{"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}]
    target = eval_pool.Target(
        "n",
        "1",
        str(model_dir or tmp_path),
        "math5_n32",
        output=tmp_path,
        questions=questions,
        datasets={"D": Dataset()},
        protocols={"math": Protocol()},
    )
    return target


def _row(index: int, *, model_id: str | None = None) -> dict:
    row_id = evaluation.canonical_row_id(model_id, ("D", "q1", index)) if model_id is not None else f"row-{index}"
    return {
        "dataset": "D",
        "source_id": "q1",
        "sample_index": index,
        "id": row_id,
        "seed": index,
        "protocol_id": "p",
        "response_ids": [],
        "response_tokens": 0,
    }


def test_gss_chunk_sizing_and_lpt_order():
    assert [eval_pool.chunk_size(n, 8) for n in (0, 1, 16, 32, 256, 4096)] == [1, 1, 1, 2, 16, 128]
    questions = [
        {"id": "long", "dataset": "D", "prompt_ids": [1]},
        {"id": "short", "dataset": "E", "prompt_ids": [1]},
    ]
    datasets = {"D": SimpleNamespace(n=8, protocol="p"), "E": SimpleNamespace(n=1, protocol="p")}
    protocols = {"p": SimpleNamespace(max_new_tokens=10)}
    pending = {("D", "long", 0), ("E", "short", 0)}
    assert eval_pool.lpt_slots(questions, datasets, protocols, pending)[0][:2] == ("D", "long")


def test_dynamic_work_stealing_and_cross_checkpoint_claims(tmp_path):
    first, second = _fixture(tmp_path), _fixture(tmp_path)
    first.pending = [("D", "q1", i) for i in range(5)]
    second.pending = [("D", "q1", i) for i in range(2)]
    coordinator = eval_pool.Coordinator([first, second], 2)
    batch0 = coordinator.request(0, "gpu0-target0")
    batch1 = coordinator.request(0, "gpu1-target0")
    assert batch0["slots"] and batch1["slots"]
    # The worker that finishes its stream can claim further small chunks.
    later = coordinator.request(0, "gpu0-target0")
    assert later["slots"]
    while coordinator.request(0, "gpu0-target0") is not None:
        pass
    assert coordinator.request(0, "gpu0-target0") is None
    # It can move on while GPU 1 still owns a checkpoint-0 lease.
    next_target = coordinator.request(1, "gpu0-target1")
    assert next_target["slots"]
    assert batch1["lease"] in coordinator.leases


def test_resume_preserves_valid_rows_meta_and_only_queues_missing(monkeypatch, tmp_path):
    hf = _make_hf_dir(tmp_path / "hf_model")
    target = _fixture(tmp_path / "eval", model_dir=hf)
    out = tmp_path / "eval"
    out.mkdir()
    target.output = out
    (out / "responses.jsonl").write_text(json.dumps(_row(0, model_id="model-id")) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(
        json.dumps({"created_at": "2026-01-02T03:04:05+00:00", "name": "n"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_pool.paths, "eval_dir", lambda *args, **kwargs: out)
    monkeypatch.setattr(eval_pool.paths, "ckpt_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(
        eval_pool.evaluation,
        "load_suite_questions",
        lambda suite: (target.questions, target.datasets, target.protocols, "qh"),
    )
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda model: "model-id")
    monkeypatch.setattr(eval_pool, "input_binding", lambda *args: {"inputs": {"model": "model-id"}})
    monkeypatch.setattr(eval_pool, "_check_output_binding", lambda *args: None)

    def validate(rows, questions, datasets, protocols):
        done = {eval_pool._slot(row) for row in rows}
        expected = {("D", "q1", i) for i in range(3)}
        assert len(done) == len(rows)
        return done, expected

    monkeypatch.setattr(eval_pool, "validate_rows", validate)
    eval_pool._prepare(target)
    assert target.rows == {("D", "q1", 0): _row(0, model_id="model-id")}
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}
    saved_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert saved_meta["created_at"] == "2026-01-02T03:04:05+00:00"
    assert saved_meta["model_files"] == checkpoints.model_inventory(hf)
    assert target.model_files == [tuple(entry) for entry in checkpoints.model_inventory(hf)]
    # P0-6: writable HF dir MUST NOT be auto-marked immutable_model=True!
    assert target.immutable_model is False

    # Read-only published HF dir IS marked immutable_model=True.
    with _readonly_dir(hf):
        target_ro = _fixture(tmp_path / "eval", model_dir=hf)
        eval_pool._prepare(target_ro)
        assert target_ro.immutable_model is True


def test_atomic_publication_enforces_canonical_content_row_id(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.inputs = {"model": "model-digest-abc"}
    target.rows = {
        eval_pool._slot(_row(i, model_id="model-digest-abc")): _row(i, model_id="model-digest-abc") for i in range(3)
    }
    target.output = tmp_path
    calls = []

    def validate(rows, *_):
        calls.append(len(rows))
        return {eval_pool._slot(row) for row in rows}, {("D", "q1", i) for i in range(3)}

    monkeypatch.setattr(eval_pool, "validate_rows", validate)
    eval_pool._publish(target)
    response_file = tmp_path / "responses.jsonl"
    assert calls == [3]
    assert len(response_file.read_text(encoding="utf-8").splitlines()) == 3
    assert not (tmp_path / "responses.jsonl.tmp").exists()

    # Path-derived row ID (legacy eval_pool.py:396 defect) MUST be rejected!
    path_bound_row = dict(_row(0), id=eval_pool.identity([target.model, ("D", "q1", 0)]))
    target.rows[("D", "q1", 0)] = path_bound_row
    with pytest.raises(ValueError, match="different model or slot"):
        eval_pool._publish(target)


def test_completed_target_is_scored_once_and_writes_summary(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target.pending = []
    target.output = tmp_path
    calls = []

    def validate(rows, *_):
        return {eval_pool._slot(row) for row in rows}, {("D", "q1", i) for i in range(3)}

    class Process:
        def __init__(self, command, env):
            calls.append((command, env["CUDA_VISIBLE_DEVICES"]))
            (tmp_path / "summary.json").write_text('{"complete": true}', encoding="utf-8")

        def wait(self):
            return 0

    class Server:
        server_address = ("127.0.0.1", 1)

        def __init__(self, *_):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(eval_pool, "_prepare", lambda _: None)
    monkeypatch.setattr(eval_pool, "validate_rows", validate)
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])
    monkeypatch.setattr(eval_pool, "_Server", Server)
    monkeypatch.setattr(eval_pool.subprocess, "Popen", Process)
    eval_pool.run_pool([target], gpus=1)
    assert len(calls) == 1
    assert calls[0][1] == ""
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == {"complete": True}


def test_generate_only_publishes_without_scoring(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target.pending = []
    target.output = tmp_path

    class Server:
        server_address = ("127.0.0.1", 1)

        def __init__(self, *_):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(eval_pool, "_prepare", lambda _: None)
    monkeypatch.setattr(
        eval_pool,
        "validate_rows",
        lambda rows, *_: ({eval_pool._slot(row) for row in rows}, {("D", "q1", i) for i in range(3)}),
    )
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])
    monkeypatch.setattr(eval_pool, "_Server", Server)
    monkeypatch.setattr(eval_pool.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("score was launched"))
    eval_pool.run_pool([target], gpus=1, score=False)
    assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(("phase", "score"), [("generate", False), ("all", True)])
def test_multigpu_checkpoint_evaluation_uses_dynamic_pool(monkeypatch, tmp_path, phase, score):
    hf = _make_hf_dir(tmp_path / "hf")
    output = tmp_path / "eval"
    monkeypatch.setattr(evaluation.paths, "eval_dir", lambda *args, **kwargs: output)
    monkeypatch.setattr(evaluation.paths, "ckpt_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(evaluation, "load_suite_questions", lambda _: ([], {}, {}, "questions"))
    monkeypatch.setattr(evaluation, "_check_output_binding", lambda *_: None)
    calls = []
    monkeypatch.setattr(eval_pool, "run_pool", lambda *args, **kwargs: calls.append((args, kwargs)))

    assert evaluation.run_eval(model=str(hf), suite="all", name="test", step=80, phase=phase, gpus=8) == output
    targets = calls[0][0][0]
    assert len(targets) == 1
    assert (targets[0].name, targets[0].step, targets[0].suite) == ("test", "80", "all")
    assert calls[0][1] == {"gpus": 8, "workers": 16, "score": score}


def test_worker_crash_requeues_unacknowledged_slots(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coordinator = eval_pool.Coordinator([target], 1)
    lease = coordinator.request(0, "gpu0-target0")
    coordinator.accept_row(lease["lease"], _row(0))
    coordinator.recover_worker("gpu0-target0")
    assert target.pending == [("D", "q1", 1)]
    assert target.rows[("D", "q1", 0)] == _row(0)


def test_worker_uses_persistent_tcp_mocked_engine_and_writes_canonical_row(monkeypatch, tmp_path):
    hf = _make_hf_dir(tmp_path / "hf")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}
    protocol = Protocol()
    dataset = Dataset()
    requests = []

    class Tokenizer:
        eos_token = "eos"
        pad_token = "pad"

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def decode(self, ids, **_kwargs):
            return str(ids)

    class Engine:
        def __init__(self, *_args):
            pass

        def generate(self, stream):
            for _, key, *_ in stream:
                requests.append(key)
                yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", Engine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    suite_payload = ([question], {"D": dataset}, {"math": protocol}, "qh")
    monkeypatch.setattr(eval_pool.evaluation, "load_suite_questions", lambda _: suite_payload)
    # Must NOT call checkpoint_identity when immutable_model=True with matching manifest!
    monkeypatch.setattr(
        eval_pool,
        "checkpoint_identity",
        lambda *_: pytest.fail("checkpoint_identity should not be called for immutable manifest"),
    )
    monkeypatch.setattr(
        evaluation,
        "checkpoint_identity",
        lambda *_: pytest.fail("evaluation.checkpoint_identity should not be called for immutable manifest"),
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = _fixture(out_dir, model_dir=hf)
    target.inputs = {"model": model_id, "questions": "qh", "canonical": True, "primary_sample0": []}
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coord = eval_pool.Coordinator([target], 1)
    attempt_id = coord.register_attempt("gpu0-target0")
    server = eval_pool._Server(("127.0.0.1", 0), eval_pool._Handler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with _readonly_dir(hf):
            eval_pool._worker_main(
                {
                    "name": "n",
                    "step": "1",
                    "model": str(hf),
                    "suite": "math5_n32",
                    "tmp": False,
                    "inputs": target.inputs,
                },
                server.server_address,
                "gpu0-target0",
                0,
                "0",
                1,
                attempt_id=attempt_id,
                immutable_manifest=[model_id, [list(e) for e in file_inventory]],
                immutable_model=True,
            )
        server.drain_handlers()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()

    # Persistent TCP: multiple claims, rows, and finishes over a SINGLE accepted TCP connection!
    assert server.accepted_connections == 1
    assert server.handled_requests >= 5
    assert requests == [("D", "q1", 0), ("D", "q1", 1)]
    row0 = target.rows[("D", "q1", 0)]
    assert set(row0) == {
        "id",
        "source_id",
        "dataset",
        "domain",
        "sample_index",
        "seed",
        "protocol_id",
        "runtime_id",
        "response_ids",
        "response_tokens",
        "finish_reason",
        "stop_reason",
        "text",
        "terminal_tokens",
    }
    assert row0["id"] == evaluation.canonical_row_id(model_id, ("D", "q1", 0))
    assert row0["response_ids"] == [7]


def test_worker_detects_post_load_model_drift_under_immutable_manifest(monkeypatch, tmp_path):
    hf = _make_hf_dir(tmp_path / "hf")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}

    class Tokenizer:
        eos_token = "eos"
        pad_token = "pad"

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    class MutatingEngine:
        def __init__(self, model_dir, *_args):
            # Simulate drift right after model load!
            (Path(model_dir) / "model.safetensors").write_bytes(b"mutated-during-load")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", MutatingEngine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    monkeypatch.setattr(
        eval_pool.evaluation,
        "load_suite_questions",
        lambda _: ([question], {"D": Dataset()}, {"math": Protocol()}, "qh"),
    )
    with pytest.raises(ValueError, match="drifted"):
        eval_pool._worker_main(
            {"name": "n", "step": "1", "model": str(hf), "suite": "math5_n32", "tmp": False},
            ("127.0.0.1", 1),
            "gpu0-target0",
            0,
            "0",
            1,
            attempt_id=1,
            immutable_manifest=[model_id, [list(e) for e in file_inventory]],
            immutable_model=True,
        )


def test_score_runs_with_cuda_hidden_and_one_gpu(monkeypatch):
    captured = {}

    def run_eval(**kwargs):
        captured.update(kwargs)
        captured["visible"] = os.environ["CUDA_VISIBLE_DEVICES"]

    monkeypatch.setattr(eval_pool.evaluation, "run_eval", run_eval)
    eval_pool._score_target({"model": "m", "suite": "s", "name": "n", "step": "1", "tmp": False, "workers": 2})
    assert captured["phase"] == "score" and captured["gpus"] == 1
    assert captured["visible"] == ""


def test_worker_streams_multiple_leases_without_per_chunk_drain(monkeypatch, tmp_path):
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}
    protocol = Protocol()
    dataset = Dataset()
    generate_calls = []
    rpc_events = []

    class Tokenizer:
        eos_token = "eos"
        pad_token = "pad"

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def decode(self, ids, **_kwargs):
            return str(ids)

    class Engine:
        def __init__(self, *_args):
            pass

        def generate(self, stream):
            generate_calls.append(1)
            for _, key, *_ in stream:
                yield key, SimpleNamespace(token_ids=[key[2]], finish_reason="stop", stop_reason=None)

        def close(self):
            pass

    claims = iter(
        [
            {"lease": "lease-1", "slots": [["D", "q1", 0]]},
            {"lease": "lease-2", "slots": [["D", "q1", 1]]},
            None,
        ]
    )

    class FakeClient:
        def __init__(self, address):
            self.address = address

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def call(self, payload, *, retry_on_disconnect=False):
            rpc_events.append((payload["op"], payload.get("lease"), payload.get("attempt_id")))
            if payload["op"] == "claim":
                return next(claims)
            return {"ok": True}

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", Engine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    suite_payload = ([question], {"D": dataset}, {"math": protocol}, "qh")
    monkeypatch.setattr(eval_pool.evaluation, "load_suite_questions", lambda _: suite_payload)
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(eval_pool, "PoolClient", FakeClient)

    eval_pool._worker_main(
        {"name": "n", "step": "1", "model": str(tmp_path), "suite": "math5_n32", "tmp": False},
        ("127.0.0.1", 1),
        "gpu0-target0",
        0,
        "0",
        1,
        attempt_id=7,
    )
    assert len(generate_calls) == 1
    assert ("row", "lease-1", 7) in rpc_events and ("finish", "lease-1", 7) in rpc_events
    assert ("row", "lease-2", 7) in rpc_events and ("finish", "lease-2", 7) in rpc_events


def test_real_tcp_persistent_framed_rpc_and_durable_row_append(tmp_path):
    target = _fixture(tmp_path)
    target.pending = []
    coord = eval_pool.Coordinator([target], 1)
    attempt = coord.register_attempt("w")
    server = eval_pool._Server(("127.0.0.1", 0), eval_pool._Handler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with eval_pool.PoolClient(server.server_address) as client:
            assert client.call({"op": "claim", "worker": "w", "target": 0, "attempt_id": attempt}) is None
            target.pending = [("D", "q1", 0), ("D", "q1", 1)]
            lease = client.call({"op": "claim", "worker": "w", "target": 0, "attempt_id": attempt})
            assert lease["slots"] == [["D", "q1", 0]]
            client.call({"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": _row(0)})
            client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt})
            lease2 = client.call({"op": "claim", "worker": "w", "target": 0, "attempt_id": attempt})
            assert lease2["slots"] == [["D", "q1", 1]]
            client.call({"op": "row", "lease": lease2["lease"], "attempt_id": attempt, "row": _row(1)})
            client.call({"op": "finish", "lease": lease2["lease"], "attempt_id": attempt})
            assert client.connect_count == 1
        server.drain_handlers()
        assert server.accepted_connections == 1
        assert server.handled_requests == 7
        assert (tmp_path / "responses.jsonl").is_file()
        assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()


def test_attempt_id_fencing_rejects_stale_worker_frames_over_tcp(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coord = eval_pool.Coordinator([target], 1)
    attempt1 = coord.register_attempt("w0")
    server = eval_pool._Server(("127.0.0.1", 0), eval_pool._Handler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with eval_pool.PoolClient(server.server_address) as stale_client:
            lease1 = stale_client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt1})
            assert lease1["slots"] == [["D", "q1", 0]]

            # Supervisor supersedes attempt1 with attempt2 after timeout/restart.
            coord.recover_worker("w0", attempt_id=attempt1)
            attempt2 = coord.register_attempt("w0")
            assert attempt2 > attempt1

            # Stale attempt1 MUST be rejected on claim, row, AND finish!
            with pytest.raises(eval_pool.StaleAttemptError, match="Stale attempt_id"):
                stale_client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt1})
            with pytest.raises(eval_pool.StaleAttemptError, match="Stale attempt_id"):
                stale_client.call({"op": "row", "lease": lease1["lease"], "attempt_id": attempt1, "row": _row(0)})
            with pytest.raises(eval_pool.StaleAttemptError, match="Stale attempt_id"):
                stale_client.call({"op": "finish", "lease": lease1["lease"], "attempt_id": attempt1})

            # Nothing written by stale attempt1.
            assert not target.rows

        # Active attempt2 completes cleanly.
        with eval_pool.PoolClient(server.server_address) as fresh_client:
            lease2 = fresh_client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt2})
            assert lease2["slots"] == [["D", "q1", 1]]
            fresh_client.call({"op": "row", "lease": lease2["lease"], "attempt_id": attempt2, "row": _row(1)})
            fresh_client.call({"op": "finish", "lease": lease2["lease"], "attempt_id": attempt2})
        server.drain_handlers()
        assert set(target.rows) == {("D", "q1", 1)}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()


def test_disconnect_after_write_before_ack_is_idempotent_and_rejects_conflicts(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    attempt = coord.register_attempt("w0")

    drop_first_row_ack = {"armed": True}
    original_write_frame = eval_pool._write_frame

    class DropOnceHandler(eval_pool._Handler):
        def handle(self) -> None:
            # Intercept only the very first row ACK after coordinator already persisted it.
            server = self.server
            bound_targets: set[int] = set()
            server._enter_handler()
            try:
                while True:
                    ok, request = eval_pool._read_frame(self.rfile, allow_eof=True)
                    if not ok:
                        break
                    server._record_request()
                    op = request["op"]
                    try:
                        if op == "claim":
                            server._bind_handler_target(request["target"], bound_targets)
                            res = server.coordinator.request(
                                request["target"], request["worker"], attempt_id=request.get("attempt_id")
                            )
                        elif op == "row":
                            res = server.coordinator.accept_row(
                                request["lease"], request["row"], attempt_id=request.get("attempt_id")
                            )
                            if drop_first_row_ack["armed"]:
                                drop_first_row_ack["armed"] = False
                                # Simulate TCP drop AFTER disk write & flush, BEFORE client receives ACK!
                                break
                        elif op == "finish":
                            res = server.coordinator.finish(request["lease"], attempt_id=request.get("attempt_id"))
                        else:
                            res = {"error": "unknown"}
                    except Exception as exc:
                        res = {"error": str(exc)}
                    original_write_frame(self.wfile, res)
            except (ConnectionError, EOFError, BrokenPipeError, OSError):
                pass
            finally:
                server._exit_handler(bound_targets)

    server = eval_pool._Server(("127.0.0.1", 0), DropOnceHandler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with eval_pool.PoolClient(server.server_address) as client:
            lease = client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt})
            # First row call drops before ACK; retry_on_disconnect reconnects and gets idempotent duplicate ACK!
            ack = client.call(
                {"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": _row(0)},
                retry_on_disconnect=True,
            )
            assert ack == {"ok": True, "duplicate": True}
            assert client.connect_count == 2

            # Conflicting payload for the same acknowledged slot MUST be rejected!
            bad_row = dict(_row(0), response_ids=[99], response_tokens=1)
            with pytest.raises(RuntimeError, match="Conflicting"):
                client.call({"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": bad_row})

            # Finish and duplicate finish are both idempotent for the active attempt.
            assert client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt}) == {
                "ok": True,
                "duplicate": False,
            }
            assert client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt}) == {
                "ok": True,
                "duplicate": True,
            }
        server.drain_handlers()
        # Disk file has exactly ONE line (never duplicated by retry!).
        assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()


def test_atomic_multi_lease_requeue_and_fail_fast_retry_exhaustion(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", i) for i in range(6)]
    coord = eval_pool.Coordinator([target], 2)
    a1 = coord.register_attempt("gpu0-target0")
    lease_a = coord.request(0, "gpu0-target0", attempt_id=a1)
    lease_b = coord.request(0, "gpu0-target0", attempt_id=a1)
    assert len(coord.leases) == 2

    # Commit one slot from lease_a; leave the rest uncommitted across BOTH leases.
    committed = lease_a["slots"][0]
    uncommitted_a = list(lease_a["slots"][1:])
    uncommitted_b = list(lease_b["slots"])
    coord.accept_row(lease_a["lease"], _row(committed[2]), attempt_id=a1)

    # Worker dies while holding multiple leases: ALL uncommitted slots from BOTH leases return atomically.
    requeued = coord.recover_worker("gpu0-target0", attempt_id=a1)
    assert coord.leases == {}
    assert [slot for _, slot in requeued] == uncommitted_a + uncommitted_b
    for slot in uncommitted_a + uncommitted_b:
        assert slot in target.pending
    assert committed not in target.pending

    # Now exhaust retry limit while holding TWO active leases: fail fast WITHOUT dropping any slot!
    target2 = _fixture(tmp_path / "exhaust")
    target2.output.mkdir()
    target2.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coord2 = eval_pool.Coordinator([target2], 1)
    for _ in range(eval_pool.RETRIES):
        att = coord2.register_attempt("w")
        l1 = coord2.request(0, "w", attempt_id=att)
        l2 = coord2.request(0, "w", attempt_id=att)
        assert l1 and l2
        coord2.recover_worker("w", attempt_id=att)

    final_att = coord2.register_attempt("w")
    l1 = coord2.request(0, "w", attempt_id=final_att)
    l2 = coord2.request(0, "w", attempt_id=final_att)
    assert l1 and l2 and target2.pending == []
    with pytest.raises(RuntimeError, match="exceeded retry limit"):
        coord2.recover_worker("w", attempt_id=final_att)

    # Zero silent lease loss: BOTH slots returned to pending, leases empty, terminal_error set!
    assert coord2.leases == {}
    assert set(target2.pending) == {("D", "q1", 0), ("D", "q1", 1)}
    assert coord2.terminal_error is not None
    with pytest.raises(RuntimeError, match="exceeded retry limit"):
        coord2.request(0, "other-worker")


def test_handler_drain_waits_before_publish(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    target.output = tmp_path

    handler_in_flight = threading.Event()
    release_handler = threading.Event()
    publish_started = threading.Event()
    publish_order: list[str] = []

    class SlowExitHandler(eval_pool._Handler):
        def handle(self) -> None:
            server = self.server
            bound_targets: set[int] = set()
            server._enter_handler()
            try:
                while True:
                    ok, request = eval_pool._read_frame(self.rfile, allow_eof=True)
                    if not ok:
                        break
                    op = request["op"]
                    if op == "claim":
                        server._bind_handler_target(request["target"], bound_targets)
                        res = server.coordinator.request(
                            request["target"], request["worker"], attempt_id=request.get("attempt_id")
                        )
                    elif op == "row":
                        res = server.coordinator.accept_row(
                            request["lease"], request["row"], attempt_id=request.get("attempt_id")
                        )
                    elif op == "finish":
                        res = server.coordinator.finish(request["lease"], attempt_id=request.get("attempt_id"))
                    else:
                        res = {"error": "unknown"}
                    eval_pool._write_frame(self.wfile, res)
                handler_in_flight.set()
                release_handler.wait(timeout=10)
                publish_order.append("handler_exited")
            finally:
                server._exit_handler(bound_targets)

    orig_publish = eval_pool._publish

    def tracked_publish(t):
        publish_started.set()
        publish_order.append("publish")
        orig_publish(t)

    class Process:
        def __init__(self, command, env):
            self.payload = json.loads(command[-1])

        def wait(self):
            p = self.payload
            with eval_pool.PoolClient(p["address"]) as client:
                lease = client.call(
                    {"op": "claim", "worker": p["worker_id"], "target": 0, "attempt_id": p["attempt_id"]}
                )
                client.call({"op": "row", "lease": lease["lease"], "attempt_id": p["attempt_id"], "row": _row(0)})
                client.call({"op": "finish", "lease": lease["lease"], "attempt_id": p["attempt_id"]})
            return 0

    monkeypatch.setattr(eval_pool, "_Handler", SlowExitHandler)
    monkeypatch.setattr(eval_pool, "_publish", tracked_publish)
    monkeypatch.setattr(eval_pool, "_prepare", lambda _: None)
    monkeypatch.setattr(
        eval_pool,
        "validate_rows",
        lambda rows, *_: ({eval_pool._slot(r) for r in rows}, {("D", "q1", 0)}),
    )
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])
    monkeypatch.setattr(eval_pool.subprocess, "Popen", Process)

    pool_thread = threading.Thread(target=lambda: eval_pool.run_pool([target], gpus=1, score=False))
    pool_thread.start()
    assert handler_in_flight.wait(timeout=10)
    # Handler is still active: _publish MUST NOT have started yet!
    assert not publish_started.wait(timeout=0.2)
    release_handler.set()
    pool_thread.join(timeout=10)
    assert not pool_thread.is_alive()
    assert publish_order == ["handler_exited", "publish"]


def test_cross_process_exclusive_lock_contention(monkeypatch, tmp_path):
    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    target = _fixture(out_dir)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target.pending = []
    lock_file = eval_pool.eval_lock_path(out_dir)

    entered = threading.Event()
    release = threading.Event()

    def slow_prepare(_):
        entered.set()
        release.wait(timeout=10)

    monkeypatch.setattr(eval_pool, "_prepare", slow_prepare)
    monkeypatch.setattr(
        eval_pool,
        "validate_rows",
        lambda rows, *_: ({eval_pool._slot(r) for r in rows}, {("D", "q1", i) for i in range(3)}),
    )
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])

    t = threading.Thread(target=lambda: eval_pool.run_pool([target], gpus=1, score=False))
    t.start()
    assert entered.wait(timeout=10)
    try:
        # A separate child process attempting non-blocking flock MUST observe contention (exit code 2).
        probe = (
            "import fcntl, sys; "
            "fh = open(sys.argv[1], 'a+'); "
            "\ntry:\n"
            "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    sys.exit(0)\n"
            "except BlockingIOError:\n"
            "    sys.exit(2)\n"
        )
        res = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
        assert res.returncode == 2
    finally:
        release.set()
        t.join(timeout=10)
    assert not t.is_alive()

    # After run_pool exits, the exclusive lock is cleanly released.
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    # Verify eval_pool does NOT import Layer-2 research/runtime/worker_pool (isolated subprocess check)!
    assert runtime.exclusive_lock is not None
    iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, examples.mirroropd.launchers.eval_pool; "
                "assert 'examples.mirroropd.research.runtime.worker_pool' not in sys.modules"
            ),
        ],
        check=False,
    )
    assert iso.returncode == 0


def test_multi_target_workers_pipeline_and_score_once_per_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0", "1"])
    first, second = _fixture(tmp_path / "first"), _fixture(tmp_path / "second")
    second.step = "2"
    # The second export must not block startup of the first worker.
    first_started, next_started = threading.Event(), threading.Event()
    first_claimed = threading.Barrier(2, timeout=10)
    scored = []

    def prepare(t):
        if t is second:
            assert first_started.wait(10)
        t.output.mkdir()
        t.pending = [("D", "q1", i) for i in range(3)]

    class Process:
        def __init__(self, command, env):
            self.payload = json.loads(command[-1])
            self.kind = command[-2]
            if self.kind == "--score-payload":
                assert env["CUDA_VISIBLE_DEVICES"] == ""
                t = first if self.payload["step"] == "1" else second
                saved = eval_pool.records(t.output / "responses.jsonl")
                assert sorted(saved, key=eval_pool._slot) == [_row(i) for i in range(3)]
                scored.append(t.step)
            else:
                assert self.kind == "--worker-payload"
                assert env["CUDA_VISIBLE_DEVICES"] == self.payload["gpu"]

        def wait(self):
            if self.kind == "--score-payload":
                return 0
            p = self.payload
            index = p["target_index"]
            if index == 0:
                first_started.set()
            else:
                next_started.set()
            claim = {"op": "claim", "worker": p["worker_id"], "target": index, "attempt_id": p["attempt_id"]}
            first_batch = True
            with eval_pool.PoolClient(p["address"]) as client:
                while lease := client.call(claim):
                    if index == 0 and first_batch:
                        first_batch = False
                        first_claimed.wait()
                        if p["gpu"] == "0":
                            assert next_started.wait(10)
                    for key in lease["slots"]:
                        client.call(
                            {
                                "op": "row",
                                "lease": lease["lease"],
                                "attempt_id": p["attempt_id"],
                                "row": _row(key[2]),
                            }
                        )
                    client.call({"op": "finish", "lease": lease["lease"], "attempt_id": p["attempt_id"]})
            return 0

    monkeypatch.setattr(eval_pool, "_prepare", prepare)
    monkeypatch.setattr(eval_pool.subprocess, "Popen", Process)
    eval_pool.run_pool([first, second], gpus=2)
    assert sorted(scored) == ["1", "2"]


def test_coordinator_retries_are_scoped_and_acknowledged_rows_survive(tmp_path):
    targets = [_fixture(tmp_path / str(i)) for i in range(2)]
    coord = eval_pool.Coordinator(targets, 1)
    for i, target in enumerate(targets):
        target.output.mkdir()
        target.pending = [("D", "q1", 0)]
        for _ in range(eval_pool.RETRIES):
            att = coord.register_attempt("worker")
            assert coord.request(i, "worker", attempt_id=att) is not None
            coord.recover_worker("worker", attempt_id=att)
        att = coord.register_attempt("worker")
        lease = coord.request(i, "worker", attempt_id=att)["lease"]
        coord.accept_row(lease, _row(0), attempt_id=att)
        coord.accept_row(lease, _row(0), attempt_id=att)
        with pytest.raises(ValueError, match="Conflicting"):
            coord.accept_row(lease, dict(_row(0), id="wrong"), attempt_id=att)
        coord.recover_worker("worker", attempt_id=att)
        assert not target.pending
        assert eval_pool.records(target.output / "responses.jsonl") == [_row(0)]
    coord.close()
    assert not coord.writers


def test_resume_after_partial_final_write(monkeypatch, tmp_path):
    hf = _make_hf_dir(tmp_path / "hf")
    target = _fixture(tmp_path / "eval_unused", model_dir=hf)
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    out = eval_pool.paths.eval_dir("n", 1, "math5_n32")
    out.mkdir(parents=True)
    (out / "inputs.json").write_text("{}", encoding="utf-8")
    damaged = json.dumps(_row(0)) + '\n{"id":'
    (out / "responses.jsonl").write_text(damaged, encoding="utf-8")
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(
        evaluation, "load_suite_questions", lambda _: (target.questions, target.datasets, target.protocols, "qh")
    )
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(eval_pool, "input_binding", lambda *_: {})
    eval_pool._prepare(target)
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}
    assert eval_pool.records(out / "responses.jsonl") == [_row(0)]
    assert json.loads((out / "append-repair.json").read_text(encoding="utf-8"))["valid_records"] == 1


def test_pool_rejects_duplicate_outputs_before_export(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    targets = [_fixture(tmp_path), _fixture(tmp_path)]
    targets[1].step = "u1"
    with pytest.raises(ValueError, match="Duplicate evaluation output"):
        eval_pool.run_pool(targets, gpus=1)
    assert not list(tmp_path.iterdir())


def test_long_admission_is_bounded_without_changing_sampling(tmp_path):
    target = _fixture(tmp_path)
    target.protocols["math"] = SimpleNamespace(max_new_tokens=24576)
    target.pending = [("D", "q1", i) for i in range(10000)]
    coordinator = eval_pool.Coordinator([target], 8)
    cfg = eval_pool._pool_generation(target.protocols)
    assert len(coordinator.request(0, "w")["slots"]) == 32
    assert cfg.max_num_seqs == 128 and cfg.request_window == 160
    assert cfg.max_model_len == 32768 and cfg.kv_cache_dtype == "auto"
    assert eval_pool._pool_generation({"p": Protocol()}).request_window == 512
    assert target.protocols["math"].max_new_tokens == 24576


def test_worker_verifies_model_drift_before_sending_finish_ack(monkeypatch, tmp_path):
    """P0-6: Post-generation model drift MUST be caught BEFORE sending final lease finish ACK."""
    hf = _make_hf_dir(tmp_path / "hf")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}
    protocol = Protocol()
    dataset = Dataset()
    rpc_ops: list[str] = []

    class Tokenizer:
        eos_token = "eos"
        pad_token = "pad"

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def decode(self, ids, **_kwargs):
            return str(ids)

    class DriftDuringGenEngine:
        def __init__(self, model_dir, *_args):
            self.model_dir = Path(model_dir)

        def generate(self, stream):
            for _, key, *_ in stream:
                # Mutate weights during generation before the final row finishes!
                (self.model_dir / "model.safetensors").write_bytes(b"drifted-mid-generation")
                yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

        def close(self):
            pass

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = _fixture(out_dir, model_dir=hf)
    target.inputs = {"model": model_id, "questions": "qh", "canonical": True, "primary_sample0": []}
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    attempt_id = coord.register_attempt("gpu0-target0")

    class TrackingHandler(eval_pool._Handler):
        def handle(self) -> None:
            server = self.server
            bound_targets: set[int] = set()
            server._enter_handler()
            try:
                while True:
                    ok, request = eval_pool._read_frame(self.rfile, allow_eof=True)
                    if not ok:
                        break
                    rpc_ops.append(request["op"])
                    op = request["op"]
                    att = request.get("attempt_id")
                    if op == "claim":
                        server._bind_handler_target(request["target"], bound_targets)
                        res = server.coordinator.request(request["target"], request["worker"], attempt_id=att)
                    elif op == "row":
                        res = server.coordinator.accept_row(request["lease"], request["row"], attempt_id=att)
                    elif op == "finish":
                        res = server.coordinator.finish(request["lease"], attempt_id=att)
                    elif op == "abort":
                        res = server.coordinator.abort_attempt(
                            request["worker"], attempt_id=att, reason=request.get("reason", "abort")
                        )
                    else:
                        res = {"error": "unknown"}
                    eval_pool._write_frame(self.wfile, res)
            except (ConnectionError, EOFError, BrokenPipeError, OSError):
                pass
            finally:
                server._exit_handler(bound_targets)

    server = eval_pool._Server(("127.0.0.1", 0), TrackingHandler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", DriftDuringGenEngine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    monkeypatch.setattr(
        eval_pool.evaluation,
        "load_suite_questions",
        lambda _: ([question], {"D": dataset}, {"math": protocol}, "qh"),
    )
    try:
        with pytest.raises(ValueError, match="drifted"):
            eval_pool._worker_main(
                {
                    "name": "n",
                    "step": "1",
                    "model": str(hf),
                    "suite": "math5_n32",
                    "tmp": False,
                    "inputs": target.inputs,
                },
                server.server_address,
                "gpu0-target0",
                0,
                "0",
                1,
                attempt_id=attempt_id,
                immutable_manifest=[model_id, [list(e) for e in file_inventory]],
                immutable_model=False,
            )
        server.drain_handlers()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()

    # finish MUST NEVER have been sent; abort poisoned coordinator before publication!
    assert "finish" not in rpc_ops
    assert "abort" in rpc_ops
    assert coord.terminal_error is not None
    assert "drifted" in str(coord.terminal_error)
    assert len(coord.leases) == 1


def test_wedged_worker_timeout_kills_process_and_recovers_leases(monkeypatch, tmp_path):
    """P1-8: Bounded supervision kills a live wedged worker past worker_idle_timeout_s and recovers slots."""
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    target.output = tmp_path

    # Pure-stdlib framed client avoids slow ML library import overhead so timeout tests run fast & deterministically.
    wedged_script = tmp_path / "fake_worker.py"
    wedged_script.write_text(
        "import json, socket, struct, sys, time\n"
        "HDR = struct.Struct('!I')\n"
        "def rpc(stream, obj):\n"
        "    body = json.dumps(obj).encode('utf-8')\n"
        "    stream.write(HDR.pack(len(body)) + body)\n"
        "    stream.flush()\n"
        "    (n,) = HDR.unpack(stream.read(HDR.size))\n"
        "    return json.loads(stream.read(n).decode('utf-8'))\n"
        "p = json.loads(sys.argv[1])\n"
        "attempt = p['attempt_id']\n"
        "sock = socket.create_connection((p['address'][0], int(p['address'][1])), timeout=10)\n"
        "stream = sock.makefile('rwb')\n"
        "try:\n"
        "    if attempt == 1:\n"
        "        rpc(stream, {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': attempt})\n"
        "        time.sleep(60)\n"
        "    else:\n"
        "        claim = {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': attempt}\n"
        "        while lease := rpc(stream, claim):\n"
        "            for key in lease['slots']:\n"
        "                row = {\n"
        "                    'dataset': key[0], 'source_id': key[1], 'sample_index': key[2],\n"
        "                    'id': f'row-{key[2]}', 'seed': key[2], 'protocol_id': 'p',\n"
        "                    'response_ids': [1], 'response_tokens': 1,\n"
        "                }\n"
        "                rpc(stream, {'op': 'row', 'lease': lease['lease'], 'attempt_id': attempt, 'row': row})\n"
        "            rpc(stream, {'op': 'finish', 'lease': lease['lease'], 'attempt_id': attempt})\n"
        "finally:\n"
        "    stream.close()\n"
        "    sock.close()\n",
        encoding="utf-8",
    )

    real_popen = subprocess.Popen
    spawned_attempts: list[int] = []

    def spawn_fake_worker(command, env=None, **kwargs):
        payload_json = command[-1]
        payload = json.loads(payload_json)
        spawned_attempts.append(payload["attempt_id"])
        return real_popen([sys.executable, "-S", str(wedged_script), payload_json], env=env, **kwargs)

    monkeypatch.setattr(eval_pool, "_prepare", lambda _: None)
    monkeypatch.setattr(
        eval_pool,
        "validate_rows",
        lambda rows, *_: ({eval_pool._slot(r) for r in rows}, {("D", "q1", 0), ("D", "q1", 1)}),
    )
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])
    monkeypatch.setattr(eval_pool.subprocess, "Popen", spawn_fake_worker)

    started = time.monotonic()
    eval_pool.run_pool([target], gpus=1, score=False, worker_idle_timeout_s=0.4)
    elapsed = time.monotonic() - started

    assert elapsed < 10.0
    assert len(spawned_attempts) == 2
    assert spawned_attempts[0] == 1 and spawned_attempts[1] > spawned_attempts[0]
    saved_rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {eval_pool._slot(r) for r in saved_rows} == {("D", "q1", 0), ("D", "q1", 1)}


def test_coordinator_heartbeat_refreshes_attempt_activity(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    att = coord.register_attempt("w0")
    t0 = coord.attempt_last_activity("w0", att)
    assert t0 is not None
    time.sleep(0.05)
    assert coord.is_attempt_idle("w0", att, timeout_s=0.04) is True
    assert coord.heartbeat("w0", attempt_id=att) == {"ok": True, "attempt_id": att}
    assert coord.is_attempt_idle("w0", att, timeout_s=0.04) is False


def test_pool_rechecks_summary_and_score_ids(tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    for name in ("metrics", "summary"):
        (tmp_path / f"{name}.json").write_text('{"test":1}', encoding="utf-8")
    assert not eval_pool._scores_complete(target)
    (tmp_path / "complete.json").write_text('{"scores":3,"expected":3,"responses":3}', encoding="utf-8")
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(3)), encoding="utf-8")
    assert eval_pool._scores_complete(target)
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in [0, 0, 1]), encoding="utf-8")
    assert not eval_pool._scores_complete(target)
    scores.write_text("".join(json.dumps(dict(_row(i), id="other")) + "\n" for i in range(3)), encoding="utf-8")
    assert not eval_pool._scores_complete(target)


def test_p0c_main_module_reentrant_eval_output_lock_no_deadlock(monkeypatch, tmp_path):
    """P0-C: Direct `python -m examples.mirroropd.launchers.eval --gpus N` must not self-deadlock."""
    import importlib.util

    eval_file = Path(evaluation.__file__).resolve()
    spec = importlib.util.spec_from_file_location("__eval_main_sim__", eval_file)
    assert spec is not None and spec.loader is not None
    main_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_eval)
    assert main_eval is not evaluation

    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    lock_file = evaluation.eval_lock_path(out_dir)

    probe = (
        "import fcntl, sys; "
        "fh = open(sys.argv[1], 'a+'); "
        "\ntry:\n"
        "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    sys.exit(0)\n"
        "except BlockingIOError:\n"
        "    sys.exit(2)\n"
    )

    # Acquiring via simulated __main__ eval module and re-acquiring via canonical eval module
    # must succeed without deadlock while STILL blocking separate contender processes.
    with main_eval.eval_output_lock(out_dir):
        with evaluation.eval_output_lock(out_dir):
            res = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
            assert res.returncode == 2
        # Still held by outer __main__ lock until outer context exits.
        res_outer = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
        assert res_outer.returncode == 2

    # Released cleanly once outermost context exits.
    res_free = subprocess.run([sys.executable, "-c", probe, str(lock_file)], check=False)
    assert res_free.returncode == 0

    # End-to-end simulation of `main_eval.run_eval(..., gpus=2)` delegating into `eval_pool.run_pool`
    # which acquires `canonical_eval.eval_output_lock(out_dir)`.
    hf = _make_hf_dir(tmp_path / "hf")
    run_out = tmp_path / "eval_run_out"
    monkeypatch.setattr(main_eval.paths, "eval_dir", lambda *args, **kwargs: run_out)
    monkeypatch.setattr(main_eval.paths, "ckpt_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(main_eval, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(main_eval, "load_suite_questions", lambda _: ([], {}, {}, "questions"))
    monkeypatch.setattr(main_eval, "_check_output_binding", lambda *_: None)

    pool_entered = []

    def fake_run_pool(targets, **kwargs):
        with evaluation.eval_output_lock(run_out):
            pool_entered.append((len(targets), kwargs["gpus"]))

    monkeypatch.setattr(eval_pool, "run_pool", fake_run_pool)
    assert main_eval.run_eval(model=str(hf), suite="all", name="p0c", step=16, phase="generate", gpus=2) == run_out
    assert pool_entered == [(1, 2)]

    # Lock is cleanly released after main_eval.run_eval returns.
    res_after = subprocess.run(
        [sys.executable, "-c", probe, str(evaluation.eval_lock_path(run_out))],
        check=False,
    )
    assert res_after.returncode == 0


def test_p1_cpu_scoring_timeout_terminates_hung_subprocess_and_raises(monkeypatch, tmp_path):
    """P1: Bounded CPU scoring wait terminates hung scoring subprocesses and raises RuntimeError."""
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target.pending = []
    target.output = tmp_path

    with pytest.raises(ValueError, match="score_timeout_s must be positive"):
        eval_pool.run_pool([target], gpus=1, score=False, score_timeout_s=0.0)
    with pytest.raises(ValueError, match="score_timeout_s must be positive"):
        eval_pool.run_pool([target], gpus=1, score=False, score_timeout_s=-5.0)

    class Server:
        server_address = ("127.0.0.1", 1)

        def __init__(self, *_):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen] = []

    def spawn_hung_score(command, env=None, **kwargs):
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(eval_pool, "_prepare", lambda _: None)
    monkeypatch.setattr(
        eval_pool,
        "validate_rows",
        lambda rows, *_: ({eval_pool._slot(r) for r in rows}, {("D", "q1", i) for i in range(3)}),
    )
    monkeypatch.setattr(eval_pool.evaluation, "_visible_gpu_ids", lambda _: ["0"])
    monkeypatch.setattr(eval_pool, "_Server", Server)
    monkeypatch.setattr(eval_pool.subprocess, "Popen", spawn_hung_score)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="CPU evaluation scoring timed out"):
        eval_pool.run_pool([target], gpus=1, score=True, score_timeout_s=0.2)
    elapsed = time.monotonic() - started

    assert elapsed < 2.0
    assert len(spawned) == 1
    assert spawned[0].poll() is not None

    # Non-zero exit code error behavior is preserved under bounded wait.
    target2 = _fixture(tmp_path / "fail_score")
    target2.output.mkdir()
    target2.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target2.pending = []
    monkeypatch.setattr(
        eval_pool.subprocess,
        "Popen",
        lambda command, env=None, **kwargs: real_popen([sys.executable, "-c", "import sys; sys.exit(3)"], env=env),
    )
    with pytest.raises(RuntimeError, match="CPU evaluation scoring failed with exit codes: \\[3\\]"):
        eval_pool.run_pool([target2], gpus=1, score=True, score_timeout_s=5.0)
