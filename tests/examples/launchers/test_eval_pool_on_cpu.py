# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for eval-pool scheduling, persistent framed TCP, fencing, locks, recovery, and publication."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.mirroropd.launchers import (
    checkpoints,
    eval_pool,
    eval_pool_coordinator,
    eval_pool_protocol,
    eval_pool_worker,
    runtime,
)
from examples.mirroropd.launchers import eval as evaluation
from tests.examples._helpers import make_hf_dir, readonly_model_dir
from verl.trainer.evaluation.artifacts import identity

_REAL_SUBPROCESS_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
_FLOCK_PROBE = (
    "import fcntl, sys\n"
    "fh = open(sys.argv[1], 'a+')\n"
    "try:\n"
    "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "    sys.exit(0)\n"
    "except BlockingIOError:\n"
    "    sys.exit(2)\n"
)


@pytest.fixture(autouse=True)
def _restore_worker_env_vars():
    """Keep in-process `_worker_main`/`_score_target` calls from leaking GPU env across tests."""
    keys = ("CUDA_VISIBLE_DEVICES", "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_PLUGINS")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class Protocol:
    max_new_tokens, protocol_id = 10, "p"
    sample_seed = staticmethod(lambda dataset, source, sample: sample)
    sampling = staticmethod(lambda *_: {})


class Dataset:
    n, protocol, domain, verifier = 3, "math", "math", "math"


class _DummyServer:
    server_address = ("127.0.0.1", 1)
    __init__ = serve_forever = drain_handlers = shutdown = server_close = lambda self, *a, **kw: None


class _DummyTokenizer:
    eos_token, pad_token = "eos", "pad"
    from_pretrained = classmethod(lambda cls, *a, **kw: cls())
    decode = staticmethod(lambda ids, **kw: str(ids))


def _make_engine(*, on_init=None, on_generate=None):
    class _Engine:
        def __init__(self, *args):
            self.args = args
            if on_init is not None:
                on_init(self, *args)

        def generate(self, stream):
            if on_generate is not None:
                yield from on_generate(self, stream)
                return
            for _, key, *_ in stream:
                yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

        def close(self):
            pass

    return _Engine


def _patch_worker_mocks(monkeypatch, *, engine_cls):
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=_DummyTokenizer))
    monkeypatch.setattr(eval_pool_worker, "OfflineCheckpointEngine", engine_cls)
    monkeypatch.setattr(eval_pool_worker.evaluation, "resolve_model_path", lambda model: Path(model))
    monkeypatch.setattr(
        eval_pool_worker.evaluation,
        "load_suite_questions",
        lambda _: ([question], {"D": Dataset()}, {"math": Protocol()}, "qh"),
    )


def _patch_run_pool(monkeypatch, *, gpus=("0",), slots=None, popen=None, server_cls=None, prepare=None):
    monkeypatch.setattr(eval_pool_coordinator, "_prepare", prepare or (lambda _: None))
    monkeypatch.setattr(eval_pool_coordinator.evaluation, "_visible_gpu_ids", lambda _: list(gpus))
    if slots is not None:
        expected = set(slots)
        monkeypatch.setattr(
            eval_pool_coordinator, "validate_rows", lambda rows, *_: ({eval_pool._slot(r) for r in rows}, expected)
        )
    if popen is not None:
        monkeypatch.setattr(eval_pool_coordinator.subprocess, "Popen", popen)
    if server_cls is not None:
        monkeypatch.setattr(eval_pool_coordinator, "_Server", server_cls)


@contextmanager
def _running_pool_server(coord: eval_pool.Coordinator, handler_cls=eval_pool._Handler):
    server = eval_pool._Server(("127.0.0.1", 0), handler_cls)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        coord.close()


@contextmanager
def _watch_poll(interval_s: float, check_fn):
    stop = threading.Event()

    def loop():
        while not stop.wait(interval_s):
            check_fn()

    watcher = threading.Thread(target=loop, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join(timeout=2)


def _worker_coord(tmp_path: Path, hf: Path, model_id: str, pending: list, *, gpus: int = 1):
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    target = _fixture(out_dir, model_dir=hf)
    target.inputs = {"model": model_id, "questions": "qh", "canonical": True, "primary_sample0": []}
    target.pending = list(pending)
    coord = eval_pool.Coordinator([target], gpus)
    att = coord.register_attempt("gpu0-target0")
    return target, coord, att


def _run_worker(hf: Path, address, *, inputs=None, attempt_id: int = 1, **kw) -> None:
    payload = {"name": "n", "step": "1", "model": str(hf), "suite": "math5_n32", "tmp": False}
    if inputs is not None:
        payload["inputs"] = inputs
    eval_pool_worker._worker_main(payload, address, "gpu0-target0", 0, "0", 1, attempt_id=attempt_id, **kw)


def _completed_target(out: Path) -> eval_pool.Target:
    out.mkdir(exist_ok=True)
    target = _fixture(out)
    target.rows, target.pending = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}, []
    return target


def _sleep_proc(env=None) -> subprocess.Popen:
    return _REAL_POPEN([sys.executable, "-c", "import time; time.sleep(60)"], env=env)


def _patch_prepare_deps(monkeypatch, target: eval_pool.Target, out: Path, tmp_path: Path) -> None:
    monkeypatch.setattr(eval_pool_coordinator.paths, "eval_dir", lambda *a, **kw: out)
    monkeypatch.setattr(eval_pool_coordinator.paths, "ckpt_dir", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kw: Path(model))
    monkeypatch.setattr(
        evaluation, "load_suite_questions", lambda _: (target.questions, target.datasets, target.protocols, "qh")
    )
    monkeypatch.setattr(eval_pool_coordinator, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(eval_pool_coordinator, "input_binding", lambda *a: {"inputs": {"model": "model-id"}})
    monkeypatch.setattr(eval_pool_coordinator, "_check_output_binding", lambda *a: None)


def _write_fake_worker_script(tmp_path: Path, body: str, *, name: str = "fake_worker.py") -> Path:
    """Write a pure-stdlib framed TCP worker script with shared connection/RPC helpers."""
    preamble = (
        "import json, socket, struct, sys, time\n"
        "HDR = struct.Struct('!I')\n"
        "def rpc(stream, obj):\n"
        "    body = json.dumps(obj).encode('utf-8')\n"
        "    stream.write(HDR.pack(len(body)) + body); stream.flush()\n"
        "    (n,) = HDR.unpack(stream.read(HDR.size))\n"
        "    return json.loads(stream.read(n).decode('utf-8'))\n"
        "def make_row(key):\n"
        "    return {'dataset': key[0], 'source_id': key[1], 'sample_index': key[2], "
        "'id': f'row-{key[2]}', 'seed': key[2], 'protocol_id': 'p', 'response_ids': [1], 'response_tokens': 1}\n"
        "p = json.loads(sys.argv[1]); att = p['attempt_id']\n"
        "sock = socket.create_connection((p['address'][0], int(p['address'][1])), timeout=10)\n"
        "stream = sock.makefile('rwb')\n"
        "try:\n"
    )
    indented = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    script = tmp_path / name
    script.write_text(f"{preamble}{indented}\nfinally:\n    stream.close(); sock.close()\n", encoding="utf-8")
    return script


def _flock_is_held(lock_file: Path) -> bool:
    res = _REAL_SUBPROCESS_RUN([sys.executable, "-c", _FLOCK_PROBE, str(lock_file)], check=False)
    assert res.returncode in (0, 2)
    return res.returncode == 2


def _fixture(tmp_path: Path, *, model_dir: Path | None = None) -> eval_pool.Target:
    return eval_pool.Target(
        "n",
        "1",
        str(model_dir or tmp_path),
        "math5_n32",
        output=tmp_path,
        questions=[{"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}],
        datasets={"D": Dataset()},
        protocols={"math": Protocol()},
    )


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
    assert eval_pool.lpt_slots(questions, datasets, protocols, {("D", "long", 0), ("E", "short", 0)})[0][:2] == (
        "D",
        "long",
    )


def test_dynamic_work_stealing_and_cross_checkpoint_claims(tmp_path):
    first, second = _fixture(tmp_path), _fixture(tmp_path)
    first.pending = [("D", "q1", i) for i in range(5)]
    second.pending = [("D", "q1", i) for i in range(2)]
    coordinator = eval_pool.Coordinator([first, second], 2)
    batch0 = coordinator.request(0, "gpu0-target0")
    batch1 = coordinator.request(0, "gpu1-target0")
    assert batch0["slots"] and batch1["slots"] and coordinator.request(0, "gpu0-target0")["slots"]
    while coordinator.request(0, "gpu0-target0") is not None:
        pass
    assert coordinator.request(0, "gpu0-target0") is None
    assert coordinator.request(1, "gpu0-target1")["slots"] and batch1["lease"] in coordinator.leases


def test_resume_preserves_valid_rows_meta_and_only_queues_missing(monkeypatch, tmp_path):
    hf = make_hf_dir(tmp_path / "hf_model", weights=b"weights")
    out = tmp_path / "eval"
    out.mkdir()
    target = _fixture(out, model_dir=hf)
    (out / "responses.jsonl").write_text(json.dumps(_row(0, model_id="model-id")) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(
        json.dumps({"created_at": "2026-01-02T03:04:05+00:00", "name": "n"}), encoding="utf-8"
    )
    _patch_prepare_deps(monkeypatch, target, out, tmp_path)

    def validate(rows, *_):
        done = {eval_pool._slot(row) for row in rows}
        assert len(done) == len(rows)
        return done, {("D", "q1", i) for i in range(3)}

    monkeypatch.setattr(eval_pool_coordinator, "validate_rows", validate)
    eval_pool_coordinator._prepare(target)
    assert target.rows == {("D", "q1", 0): _row(0, model_id="model-id")}
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}
    saved_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert saved_meta["created_at"] == "2026-01-02T03:04:05+00:00"
    assert saved_meta["model_files"] == checkpoints.model_inventory(hf)
    assert target.model_files == [tuple(entry) for entry in checkpoints.model_inventory(hf)]
    assert target.immutable_model is False

    with readonly_model_dir(hf):
        target_ro = _fixture(out, model_dir=hf)
        eval_pool_coordinator._prepare(target_ro)
        assert target_ro.immutable_model is True


def test_atomic_publication_enforces_canonical_content_row_id(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.inputs = {"model": "model-digest-abc"}
    target.rows = {
        eval_pool._slot(_row(i, model_id="model-digest-abc")): _row(i, model_id="model-digest-abc") for i in range(3)
    }
    calls = []
    monkeypatch.setattr(
        eval_pool_coordinator,
        "validate_rows",
        lambda rows, *_: calls.append(len(rows))
        or ({eval_pool._slot(r) for r in rows}, {("D", "q1", i) for i in range(3)}),
    )
    eval_pool._publish(target)
    assert calls == [3] and len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert not (tmp_path / "responses.jsonl.tmp").exists()

    target.rows[("D", "q1", 0)] = dict(_row(0), id=identity([target.model, ("D", "q1", 0)]))
    with pytest.raises(ValueError, match="different model or slot"):
        eval_pool._publish(target)


def test_completed_target_is_scored_once_and_writes_summary(monkeypatch, tmp_path):
    target, calls = _completed_target(tmp_path), []

    class Process:
        def __init__(self, command, env):
            calls.append((command, env["CUDA_VISIBLE_DEVICES"]))
            (tmp_path / "summary.json").write_text('{"complete": true}', encoding="utf-8")

        poll = wait = lambda self, timeout=None: 0

    _patch_run_pool(monkeypatch, slots=[("D", "q1", i) for i in range(3)], popen=Process, server_cls=_DummyServer)
    eval_pool.run_pool([target], gpus=1)
    assert len(calls) == 1 and calls[0][1] == ""
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == {"complete": True}


def test_generate_only_publishes_without_scoring(monkeypatch, tmp_path):
    target = _completed_target(tmp_path)
    _patch_run_pool(
        monkeypatch,
        slots=[("D", "q1", i) for i in range(3)],
        popen=lambda *_a, **_kw: pytest.fail("score was launched"),
        server_cls=_DummyServer,
    )
    eval_pool.run_pool([target], gpus=1, score=False)
    assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(("phase", "score", "gpus"), [("generate", False, 8), ("all", True, 4)])
def test_multigpu_checkpoint_evaluation_uses_dynamic_pool(monkeypatch, tmp_path, phase, score, gpus):
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    output = tmp_path / "eval"
    monkeypatch.setattr(evaluation.paths, "eval_dir", lambda *args, **kwargs: output)
    monkeypatch.setattr(evaluation.paths, "ckpt_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kwargs: Path(model).resolve())
    monkeypatch.setattr(evaluation, "load_suite_questions", lambda _: ([], {}, {}, "questions"))
    monkeypatch.setattr(evaluation, "_check_output_binding", lambda *_: None)
    calls = []
    monkeypatch.setattr(eval_pool, "run_pool", lambda *args, **kwargs: calls.append((args, kwargs)))

    assert evaluation.run_eval(model=str(hf), suite="all", name="test", step=80, phase=phase, gpus=gpus) == output
    assert calls[0][0][0] == [eval_pool.Target("test", "80", str(hf.resolve()), "all")]
    assert calls[0][1] == {"gpus": gpus, "workers": 16, "score": score}


def test_worker_crash_requeues_unacknowledged_slots(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coordinator = eval_pool.Coordinator([target], 1)
    lease = coordinator.request(0, "gpu0-target0")
    coordinator.accept_row(lease["lease"], _row(0))
    coordinator.recover_worker("gpu0-target0")
    assert list(target.pending) == [("D", "q1", 1)] and target.rows[("D", "q1", 0)] == _row(0)


def test_worker_uses_persistent_tcp_mocked_engine_and_writes_canonical_row(monkeypatch, tmp_path):
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    requests = []

    def gen(_self, stream):
        for _, key, *_ in stream:
            requests.append(key)
            yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine(on_generate=gen))
    for mod in (eval_pool_worker, evaluation):
        monkeypatch.setattr(mod, "checkpoint_identity", lambda *_: pytest.fail("must not hash immutable manifest"))

    target, coord, att = _worker_coord(tmp_path, hf, model_id, [("D", "q1", 0), ("D", "q1", 1)])
    with _running_pool_server(coord) as server:
        with readonly_model_dir(hf):
            _run_worker(
                hf,
                server.server_address,
                inputs=target.inputs,
                attempt_id=att,
                immutable_manifest=[model_id, [list(e) for e in file_inventory]],
                immutable_model=True,
            )
        server.drain_handlers()
        assert server.accepted_connections == 1 and server.handled_requests >= 5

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
    assert row0["id"] == evaluation.canonical_row_id(model_id, ("D", "q1", 0)) and row0["response_ids"] == [7]


def test_worker_detects_post_load_model_drift_under_immutable_manifest(monkeypatch, tmp_path):
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    _patch_worker_mocks(
        monkeypatch,
        engine_cls=_make_engine(
            on_init=lambda _s, model_dir, *_: (Path(model_dir) / "model.safetensors").write_bytes(
                b"mutated-during-load"
            )
        ),
    )
    with pytest.raises(ValueError, match="drifted"):
        _run_worker(
            hf, ("127.0.0.1", 1), immutable_manifest=[model_id, [list(e) for e in file_inventory]], immutable_model=True
        )


def test_score_runs_with_cuda_hidden_and_one_gpu(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        eval_pool_worker.evaluation,
        "run_eval",
        lambda **kw: captured.update(kw, visible=os.environ["CUDA_VISIBLE_DEVICES"]),
    )
    eval_pool_worker._score_target({"model": "m", "suite": "s", "name": "n", "step": "1", "tmp": False, "workers": 2})
    assert captured["phase"] == "score" and captured["gpus"] == 1 and captured["visible"] == ""


def test_worker_streams_multiple_leases_without_per_chunk_drain(monkeypatch, tmp_path):
    generate_calls, rpc_events = [], []

    def gen(_self, stream):
        generate_calls.append(1)
        for _, key, *_ in stream:
            yield key, SimpleNamespace(token_ids=[key[2]], finish_reason="stop", stop_reason=None)

    claims = iter(
        [{"lease": "lease-1", "slots": [["D", "q1", 0]]}, {"lease": "lease-2", "slots": [["D", "q1", 1]]}, None]
    )

    class FakeClient:
        def __init__(self, address):
            self.address = address

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def close(self):
            pass

        def call(self, payload, *, retry_on_disconnect=False):
            rpc_events.append((payload["op"], payload.get("lease"), payload.get("attempt_id")))
            return next(claims) if payload["op"] == "claim" else {"ok": True}

    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine(on_generate=gen))
    monkeypatch.setattr(eval_pool_worker, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(eval_pool_worker, "PoolClient", FakeClient)

    _run_worker(tmp_path, ("127.0.0.1", 1), attempt_id=7)
    assert len(generate_calls) == 1
    assert ("row", "lease-1", 7) in rpc_events and ("finish", "lease-1", 7) in rpc_events
    assert ("row", "lease-2", 7) in rpc_events and ("finish", "lease-2", 7) in rpc_events


def test_real_tcp_persistent_framed_rpc_and_durable_row_append(tmp_path):
    target = _fixture(tmp_path)
    target.pending = []
    coord = eval_pool.Coordinator([target], 1)
    attempt = coord.register_attempt("w")
    with _running_pool_server(coord) as server:
        with eval_pool.PoolClient(server.server_address) as client:
            assert client.call({"op": "claim", "worker": "w", "target": 0, "attempt_id": attempt}) is None
            target.pending = [("D", "q1", 0), ("D", "q1", 1)]
            for idx in (0, 1):
                lease = client.call({"op": "claim", "worker": "w", "target": 0, "attempt_id": attempt})
                assert lease["slots"] == [["D", "q1", idx]]
                client.call({"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": _row(idx)})
                client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt})
            assert client.connect_count == 1
        server.drain_handlers()
        assert server.accepted_connections == 1 and server.handled_requests == 7
        assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_attempt_id_fencing_rejects_stale_worker_frames_over_tcp(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coord = eval_pool.Coordinator([target], 1)
    attempt1 = coord.register_attempt("w0")
    with _running_pool_server(coord) as server:
        with eval_pool.PoolClient(server.server_address) as stale_client:
            lease1 = stale_client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt1})
            assert lease1["slots"] == [["D", "q1", 0]]

            coord.recover_worker("w0", attempt_id=attempt1)
            attempt2 = coord.register_attempt("w0")
            assert attempt2 > attempt1

            for req in (
                {"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt1},
                {"op": "row", "lease": lease1["lease"], "attempt_id": attempt1, "row": _row(0)},
                {"op": "finish", "lease": lease1["lease"], "attempt_id": attempt1},
            ):
                with pytest.raises(eval_pool.StaleAttemptError, match="Stale attempt_id"):
                    stale_client.call(req)
            assert not target.rows

        with eval_pool.PoolClient(server.server_address) as fresh_client:
            lease2 = fresh_client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt2})
            assert lease2["slots"] == [["D", "q1", 0]]
            fresh_client.call({"op": "row", "lease": lease2["lease"], "attempt_id": attempt2, "row": _row(0)})
            fresh_client.call({"op": "finish", "lease": lease2["lease"], "attempt_id": attempt2})
        server.drain_handlers()
        assert set(target.rows) == {("D", "q1", 0)}


def test_disconnect_after_write_before_ack_is_idempotent_and_rejects_conflicts(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    attempt = coord.register_attempt("w0")

    orig_write = eval_pool_protocol._write_frame
    armed = {"drop": True}

    def drop_first_row_ack(stream, payload):
        if armed["drop"] and payload == {"ok": True, "duplicate": False} and target.rows:
            armed["drop"] = False
            raise ConnectionResetError("simulated drop")
        if isinstance(payload, dict) and payload.get("error") == "simulated drop":
            raise ConnectionResetError("simulated drop")
        orig_write(stream, payload)

    monkeypatch.setattr(eval_pool_protocol, "_write_frame", drop_first_row_ack)
    with _running_pool_server(coord) as server:
        with eval_pool.PoolClient(server.server_address) as client:
            lease = client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": attempt})
            ack = client.call(
                {"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": _row(0)}, retry_on_disconnect=True
            )
            assert ack == {"ok": True, "duplicate": True} and client.connect_count == 2

            bad_row = dict(_row(0), response_ids=[99], response_tokens=1)
            with pytest.raises(RuntimeError, match="Conflicting"):
                client.call({"op": "row", "lease": lease["lease"], "attempt_id": attempt, "row": bad_row})

            assert client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt}) == {
                "ok": True,
                "duplicate": False,
            }
            assert client.call({"op": "finish", "lease": lease["lease"], "attempt_id": attempt}) == {
                "ok": True,
                "duplicate": True,
            }
        server.drain_handlers()
        assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_atomic_multi_lease_requeue_and_fail_fast_retry_exhaustion(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", i) for i in range(6)]
    coord = eval_pool.Coordinator([target], 2)
    a1 = coord.register_attempt("gpu0-target0")
    lease_a = coord.request(0, "gpu0-target0", attempt_id=a1)
    lease_b = coord.request(0, "gpu0-target0", attempt_id=a1)
    assert len(coord.leases) == 2

    committed = lease_a["slots"][0]
    uncommitted = list(lease_a["slots"][1:]) + list(lease_b["slots"])
    coord.accept_row(lease_a["lease"], _row(committed[2]), attempt_id=a1)

    requeued = coord.recover_worker("gpu0-target0", attempt_id=a1)
    assert coord.leases == {} and [slot for _, slot in requeued] == uncommitted
    assert all(slot in target.pending for slot in uncommitted) and committed not in target.pending

    target2 = _fixture(tmp_path / "exhaust")
    target2.output.mkdir()
    target2.pending = [("D", "q1", 0), ("D", "q1", 1)]
    coord2 = eval_pool.Coordinator([target2], 1)
    for _ in range(eval_pool.RETRIES):
        att = coord2.register_attempt("w")
        assert coord2.request(0, "w", attempt_id=att) and coord2.request(0, "w", attempt_id=att)
        coord2.recover_worker("w", attempt_id=att)

    final_att = coord2.register_attempt("w")
    assert coord2.request(0, "w", attempt_id=final_att) and coord2.request(0, "w", attempt_id=final_att)
    assert not target2.pending
    with pytest.raises(RuntimeError, match="exceeded retry limit"):
        coord2.recover_worker("w", attempt_id=final_att)

    assert coord2.leases == {} and set(target2.pending) == {("D", "q1", 0), ("D", "q1", 1)}
    assert coord2.terminal_error is not None
    with pytest.raises(RuntimeError, match="exceeded retry limit"):
        coord2.request(0, "other-worker")


def test_handler_drain_waits_before_publish(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    handler_in_flight, release_handler, publish_started = threading.Event(), threading.Event(), threading.Event()
    publish_order: list[str] = []

    orig_finish, orig_write, orig_publish = (
        eval_pool.Coordinator.finish,
        eval_pool_protocol._write_frame,
        eval_pool_coordinator._publish,
    )
    finish_done = {"armed": False}

    def tracked_finish(self, *a, **kw):
        finish_done["armed"] = True
        return orig_finish(self, *a, **kw)

    def delayed_write(stream, payload):
        orig_write(stream, payload)
        if finish_done["armed"] and payload == {"ok": True, "duplicate": False}:
            finish_done["armed"] = False
            handler_in_flight.set()
            release_handler.wait(timeout=10)
            publish_order.append("handler_exited")

    monkeypatch.setattr(eval_pool.Coordinator, "finish", tracked_finish)
    monkeypatch.setattr(eval_pool_protocol, "_write_frame", delayed_write)
    monkeypatch.setattr(
        eval_pool_coordinator,
        "_publish",
        lambda t: (publish_started.set(), publish_order.append("publish"), orig_publish(t)),
    )

    class Process:
        def __init__(self, command, env):
            self.payload, self._rc = json.loads(command[-1]), None

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            if self._rc is None:
                p = self.payload
                with eval_pool.PoolClient(p["address"]) as client:
                    lease = client.call(
                        {"op": "claim", "worker": p["worker_id"], "target": 0, "attempt_id": p["attempt_id"]}
                    )
                    client.call({"op": "row", "lease": lease["lease"], "attempt_id": p["attempt_id"], "row": _row(0)})
                    client.call({"op": "finish", "lease": lease["lease"], "attempt_id": p["attempt_id"]})
                self._rc = 0
            return self._rc

    _patch_run_pool(monkeypatch, slots=[("D", "q1", 0)], popen=Process)
    pool_thread = threading.Thread(target=lambda: eval_pool.run_pool([target], gpus=1, score=False))
    pool_thread.start()
    assert handler_in_flight.wait(timeout=10) and not publish_started.wait(timeout=0.2)
    release_handler.set()
    pool_thread.join(timeout=10)
    assert not pool_thread.is_alive() and publish_order == ["handler_exited", "publish"]


def test_cross_process_exclusive_lock_contention(monkeypatch, tmp_path):
    out_dir = tmp_path / "eval_out"
    target = _completed_target(out_dir)
    lock_file = eval_pool.eval_lock_path(out_dir)

    entered, release = threading.Event(), threading.Event()
    _patch_run_pool(
        monkeypatch,
        slots=[("D", "q1", i) for i in range(3)],
        prepare=lambda _: (entered.set(), release.wait(timeout=10)) and None,
    )

    t = threading.Thread(target=lambda: eval_pool.run_pool([target], gpus=1, score=False))
    t.start()
    assert entered.wait(timeout=10)
    try:
        assert _flock_is_held(lock_file) is True
    finally:
        release.set()
        t.join(timeout=10)
    assert not t.is_alive()

    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    assert runtime.exclusive_lock is not None
    iso = _REAL_SUBPROCESS_RUN(
        [
            sys.executable,
            "-c",
            "import sys, examples.mirroropd.launchers.eval_pool; "
            "assert 'examples.mirroropd.research.runtime.worker_pool' not in sys.modules",
        ],
        check=False,
    )
    assert iso.returncode == 0


def test_multi_target_workers_pipeline_and_score_once_per_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    first, second = _fixture(tmp_path / "first"), _fixture(tmp_path / "second")
    second.step = "2"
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
            self.payload, self.kind, self._rc = json.loads(command[-1]), command[-2], None
            if self.kind == "--score-payload":
                assert env["CUDA_VISIBLE_DEVICES"] == ""
                t = first if self.payload["step"] == "1" else second
                assert sorted(eval_pool_coordinator.records(t.output / "responses.jsonl"), key=eval_pool._slot) == [
                    _row(i) for i in range(3)
                ]
                scored.append(t.step)
            else:
                assert self.kind == "--worker-payload" and env["CUDA_VISIBLE_DEVICES"] == self.payload["gpu"]

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            if self._rc is not None:
                return self._rc
            if self.kind == "--score-payload":
                self._rc = 0
                return 0
            p, index = self.payload, self.payload["target_index"]
            (first_started if index == 0 else next_started).set()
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
                            {"op": "row", "lease": lease["lease"], "attempt_id": p["attempt_id"], "row": _row(key[2])}
                        )
                    client.call({"op": "finish", "lease": lease["lease"], "attempt_id": p["attempt_id"]})
            self._rc = 0
            return 0

    _patch_run_pool(monkeypatch, gpus=("0", "1"), prepare=prepare, popen=Process)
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
        assert not target.pending and eval_pool_coordinator.records(target.output / "responses.jsonl") == [_row(0)]
    coord.close()
    assert not coord.writers


def test_resume_after_partial_final_write(monkeypatch, tmp_path):
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    target = _fixture(tmp_path / "eval_unused", model_dir=hf)
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    out = eval_pool_coordinator.paths.eval_dir("n", 1, "math5_n32")
    out.mkdir(parents=True)
    (out / "inputs.json").write_text("{}", encoding="utf-8")
    (out / "responses.jsonl").write_text(json.dumps(_row(0, model_id="model-id")) + '\n{"id":', encoding="utf-8")
    _patch_prepare_deps(monkeypatch, target, out, tmp_path)
    monkeypatch.setattr(eval_pool_coordinator, "input_binding", lambda *_: {})
    eval_pool_coordinator._prepare(target)
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}
    assert eval_pool_coordinator.records(out / "responses.jsonl") == [_row(0, model_id="model-id")]
    assert json.loads((out / "append-repair.json").read_text(encoding="utf-8"))["valid_records"] == 1

    bad_out = tmp_path / "bad_prepare"
    bad_out.mkdir()
    (bad_out / "inputs.json").write_text("{}", encoding="utf-8")
    (bad_out / "responses.jsonl").write_text(json.dumps(_row(0)) + "\n", encoding="utf-8")
    monkeypatch.setattr(eval_pool_coordinator.paths, "eval_dir", lambda *args, **kwargs: bad_out)
    with pytest.raises(ValueError, match="Row ID mismatch"):
        eval_pool_coordinator._prepare(_fixture(bad_out, model_dir=hf))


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
    cfg = eval_pool_coordinator._pool_generation(target.protocols)
    assert len(coordinator.request(0, "w")["slots"]) == 32
    assert cfg.max_num_seqs == 128 and cfg.request_window == 160
    assert cfg.max_model_len == 32768 and cfg.kv_cache_dtype == "auto"
    assert eval_pool_coordinator._pool_generation({"p": Protocol()}).request_window == 512
    assert target.protocols["math"].max_new_tokens == 24576


def test_worker_verifies_model_drift_before_sending_finish_ack(monkeypatch, tmp_path):
    """Post-generation model drift MUST be caught BEFORE sending final lease finish ACK."""
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    model_id, file_inventory = evaluation.compute_immutable_model_manifest(hf)
    rpc_ops: list[str] = []

    def drift_gen(self, stream):
        model_dir = Path(self.args[0])
        for _, key, *_ in stream:
            (model_dir / "model.safetensors").write_bytes(b"drifted-mid-generation")
            yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

    target, coord, att = _worker_coord(tmp_path, hf, model_id, [("D", "q1", 0)])
    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine(on_generate=drift_gen))
    orig_read = eval_pool_protocol._read_frame

    def spy_read(stream, *, allow_eof=False):
        ok, req = orig_read(stream, allow_eof=allow_eof)
        if ok and isinstance(req, dict) and "op" in req:
            rpc_ops.append(req["op"])
        return ok, req

    monkeypatch.setattr(eval_pool_protocol, "_read_frame", spy_read)
    with _running_pool_server(coord) as server:
        with pytest.raises(ValueError, match="drifted"):
            _run_worker(
                hf,
                server.server_address,
                inputs=target.inputs,
                attempt_id=att,
                immutable_manifest=[model_id, [list(e) for e in file_inventory]],
                immutable_model=False,
            )
        server.drain_handlers()

    assert "finish" not in rpc_ops and "abort" in rpc_ops
    assert coord.terminal_error is not None and "drifted" in str(coord.terminal_error) and len(coord.leases) == 1


def test_wedged_worker_timeout_kills_process_and_recovers_leases(monkeypatch, tmp_path):
    """Bounded supervision kills a live wedged worker past worker_idle_timeout_s and recovers slots."""
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0), ("D", "q1", 1)]
    script = _write_fake_worker_script(
        tmp_path,
        """
        if att == 1:
            rpc(stream, {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': att})
            time.sleep(60)
        else:
            claim = {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': att}
            while lease := rpc(stream, claim):
                for key in lease['slots']:
                    rpc(stream, {'op': 'row', 'lease': lease['lease'], 'attempt_id': att, 'row': make_row(key)})
                rpc(stream, {'op': 'finish', 'lease': lease['lease'], 'attempt_id': att})
        """,
    )

    real_popen, spawned_attempts = subprocess.Popen, []

    def spawn(command, env=None, **kwargs):
        spawned_attempts.append(json.loads(command[-1])["attempt_id"])
        return real_popen([sys.executable, "-S", str(script), command[-1]], env=env, **kwargs)

    _patch_run_pool(monkeypatch, slots=[("D", "q1", 0), ("D", "q1", 1)], popen=spawn)
    started = time.monotonic()
    eval_pool.run_pool([target], gpus=1, score=False, worker_idle_timeout_s=0.4)
    assert time.monotonic() - started < 10.0 and len(spawned_attempts) == 2
    assert spawned_attempts[0] == 1 and spawned_attempts[1] > spawned_attempts[0]
    saved_rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {eval_pool._slot(r) for r in saved_rows} == {("D", "q1", 0), ("D", "q1", 1)}


def test_coordinator_heartbeat_separates_liveness_from_progress_watchdog(tmp_path):
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    att = coord.register_attempt("w0")
    hb0, prog0 = coord.attempt_last_heartbeat("w0", att), coord.attempt_last_progress("w0", att)
    assert hb0 is not None and prog0 is not None
    time.sleep(0.05)
    assert coord.is_attempt_idle("w0", att, timeout_s=1.0, heartbeat_timeout_s=0.04) is True
    assert coord.attempt_idle_reason("w0", att, timeout_s=1.0, heartbeat_timeout_s=0.04) == ("heartbeat", 0.04)
    assert coord.heartbeat("w0", attempt_id=att) == {"ok": True, "attempt_id": att}
    assert coord.attempt_last_heartbeat("w0", att) > hb0 and coord.attempt_last_progress("w0", att) == prog0
    assert coord.is_attempt_idle("w0", att, timeout_s=1.0, heartbeat_timeout_s=0.04) is False
    assert coord.is_attempt_idle("w0", att, timeout_s=0.04, heartbeat_timeout_s=1.0) is True
    assert coord.attempt_idle_reason("w0", att, timeout_s=0.04, heartbeat_timeout_s=1.0) == ("progress", 0.04)


def test_pool_rechecks_summary_and_score_ids(tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    for name in ("metrics", "summary"):
        (tmp_path / f"{name}.json").write_text('{"test":1}', encoding="utf-8")
    assert not eval_pool_coordinator._scores_complete(target)
    (tmp_path / "complete.json").write_text('{"scores":3,"expected":3,"responses":3}', encoding="utf-8")
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(3)), encoding="utf-8")
    assert eval_pool_coordinator._scores_complete(target)
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in [0, 0, 1]), encoding="utf-8")
    assert not eval_pool_coordinator._scores_complete(target)
    scores.write_text("".join(json.dumps(dict(_row(i), id="other")) + "\n" for i in range(3)), encoding="utf-8")
    assert not eval_pool_coordinator._scores_complete(target)


def test_main_module_reentrant_eval_output_lock_no_deadlock(monkeypatch, tmp_path):
    """Direct `python -m examples.mirroropd.launchers.eval --gpus N` must not self-deadlock."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("__eval_main_sim__", Path(evaluation.__file__).resolve())
    assert spec is not None and spec.loader is not None
    main_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_eval)
    assert main_eval is not evaluation

    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    lock_file = evaluation.eval_lock_path(out_dir)

    with main_eval.eval_output_lock(out_dir):
        with evaluation.eval_output_lock(out_dir):
            assert _flock_is_held(lock_file) is True
        assert _flock_is_held(lock_file) is True
    assert _flock_is_held(lock_file) is False

    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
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
    res = main_eval.run_eval(model=str(hf), suite="all", name="reentrant", step=16, phase="generate", gpus=2)
    assert res == run_out and pool_entered == [(1, 2)]
    assert _flock_is_held(evaluation.eval_lock_path(run_out)) is False


def test_cpu_scoring_timeout_terminates_hung_subprocess_and_raises(monkeypatch, tmp_path):
    """Bounded CPU scoring wait terminates hung scoring subprocesses and raises RuntimeError."""
    target = _completed_target(tmp_path)

    for bad_timeout in (0.0, -5.0):
        with pytest.raises(ValueError, match="score_timeout_s must be positive"):
            eval_pool.run_pool([target], gpus=1, score=False, score_timeout_s=bad_timeout)

    spawned: list[subprocess.Popen] = []

    def spawn_hung(command, env=None, **kwargs):
        proc = _sleep_proc(env)
        spawned.append(proc)
        return proc

    _patch_run_pool(monkeypatch, slots=[("D", "q1", i) for i in range(3)], popen=spawn_hung, server_cls=_DummyServer)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="CPU evaluation scoring timed out"):
        eval_pool.run_pool([target], gpus=1, score=True, score_timeout_s=0.2)
    assert time.monotonic() - started < 2.0 and len(spawned) == 1 and spawned[0].poll() is not None

    target2 = _completed_target(tmp_path / "fail_score")
    monkeypatch.setattr(
        eval_pool_coordinator.subprocess,
        "Popen",
        lambda command, env=None, **kwargs: _REAL_POPEN([sys.executable, "-c", "import sys; sys.exit(3)"], env=env),
    )
    with pytest.raises(RuntimeError, match=r"CPU evaluation scoring failed with exit codes: \[3\]"):
        eval_pool.run_pool([target2], gpus=1, score=True, score_timeout_s=5.0)


def test_mutable_dir_worker_hashes_once_at_start_not_per_lease(monkeypatch, tmp_path):
    """Even for writable model dirs, worker hashes ONCE at start and uses stat inventory per lease."""
    hf = make_hf_dir(tmp_path / "writable_hf", weights=b"weights")
    model_id = evaluation.checkpoint_identity(hf)
    hash_calls: list[Path] = []
    real_cid = eval_pool_worker.checkpoint_identity

    def gen(_self, stream):
        for _, key, *_ in stream:
            yield key, SimpleNamespace(token_ids=[key[2]], finish_reason="stop", stop_reason=None)

    target, coord, att = _worker_coord(tmp_path, hf, model_id, [("D", "q1", 0), ("D", "q1", 1), ("D", "q1", 2)], gpus=4)
    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine(on_generate=gen))
    monkeypatch.setattr(eval_pool_worker, "checkpoint_identity", lambda p: hash_calls.append(Path(p)) or real_cid(p))

    with _running_pool_server(coord) as server:
        _run_worker(hf, server.server_address, inputs=target.inputs, attempt_id=att, immutable_model=False)
        server.drain_handlers()
    assert len(target.rows) == 3 and len(hash_calls) == 1


def test_drain_handlers_does_not_block_on_idle_persistent_tcp_connection(tmp_path):
    """drain_handlers tracks in-flight RPC frames, NOT persistent TCP socket lifetime."""
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    coord = eval_pool.Coordinator([target], 1)
    att = coord.register_attempt("w0")
    with _running_pool_server(coord) as server:
        with eval_pool.PoolClient(server.server_address) as client:
            lease = client.call({"op": "claim", "worker": "w0", "target": 0, "attempt_id": att})
            client.call({"op": "row", "lease": lease["lease"], "attempt_id": att, "row": _row(0)})
            client.call({"op": "finish", "lease": lease["lease"], "attempt_id": att})
            t0 = time.monotonic()
            server.drain_handlers(target_index=0, timeout=1.0)
            server.drain_handlers(timeout=1.0)
            assert time.monotonic() - t0 < 0.5


def test_worker_heartbeat_thread_prevents_false_sigkill_during_slow_compile_and_gen(monkeypatch, tmp_path):
    """Worker daemon heartbeat keeps attempt alive across long init/generation exceeding idle timeout."""
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    model_id = evaluation.checkpoint_identity(hf)

    def slow_gen(_self, stream):
        for _, key, *_ in stream:
            time.sleep(0.25)
            yield key, SimpleNamespace(token_ids=[7], finish_reason="stop", stop_reason=None)

    target, coord, att = _worker_coord(tmp_path, hf, model_id, [("D", "q1", 0)])
    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine(on_init=lambda *_: time.sleep(0.25), on_generate=slow_gen))

    idle_breached: list[bool] = []
    with _running_pool_server(coord) as server:
        with _watch_poll(
            0.03,
            lambda: coord.is_attempt_idle("gpu0-target0", att, timeout_s=2.0, heartbeat_timeout_s=0.18)
            and idle_breached.append(True),
        ):
            _run_worker(hf, server.server_address, inputs=target.inputs, attempt_id=att, heartbeat_interval_s=0.04)
            server.drain_handlers()
    assert not idle_breached and len(target.rows) == 1


def test_single_gpu_failure_propagates_terminal_error_and_terminates_score_procs_immediately(monkeypatch, tmp_path):
    """One GPU thread failure immediately aborts sibling GPUs and terminates active score processes."""
    t1 = _completed_target(tmp_path / "t1")
    t2 = _fixture(tmp_path / "t2")
    t2.output.mkdir()
    t2.step, t2.pending = "2", [("D", "q1", 0), ("D", "q1", 1)]

    spawned_score, spawned_gpu1 = [], []

    def fake_popen(command, env=None, **kwargs):
        if command[-2] == "--score-payload":
            proc = _sleep_proc(env)
            spawned_score.append(proc)
            return proc
        if json.loads(command[-1])["gpu"] == "0":
            return _REAL_POPEN([sys.executable, "-c", "import sys; sys.exit(1)"], env=env)
        proc = _sleep_proc(env)
        spawned_gpu1.append(proc)
        return proc

    _patch_run_pool(monkeypatch, gpus=("0", "1"), slots=[("D", "q1", i) for i in range(3)], popen=fake_popen)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="GPU 0 evaluation worker exceeded retry limit"):
        eval_pool.run_pool([t1, t2], gpus=2, score=True, worker_idle_timeout_s=30.0, score_timeout_s=30.0)
    assert time.monotonic() - t0 < 10.0
    assert spawned_gpu1 and all(p.poll() is not None for p in spawned_gpu1)
    assert spawned_score and all(p.poll() is not None for p in spawned_score)


def test_healthy_gpu_waits_for_active_lease_and_picks_up_requeued_crash(monkeypatch, tmp_path):
    """Healthy GPU does not exit prematurely while another GPU holds a lease that crashes."""
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    script = _write_fake_worker_script(
        tmp_path,
        """
        lease = rpc(stream, {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': att})
        if not lease:
            sys.exit(0)
        if p['gpu'] == '0':
            time.sleep(0.15)
            sys.exit(2)
        for key in lease['slots']:
            rpc(stream, {'op': 'row', 'lease': lease['lease'], 'attempt_id': att, 'row': make_row(key)})
        rpc(stream, {'op': 'finish', 'lease': lease['lease'], 'attempt_id': att})
        """,
        name="worker_script.py",
    )

    real_popen, gpu0_ran, gpu1_ran = subprocess.Popen, [], []

    def spawn(command, env=None, **kwargs):
        p = json.loads(command[-1])
        if p["gpu"] == "0":
            gpu0_ran.append(p["attempt_id"])
            if len(gpu0_ran) > 1:
                time.sleep(0.3)
        else:
            gpu1_ran.append(p["attempt_id"])
            if len(gpu1_ran) == 1:
                time.sleep(0.05)
        return real_popen([sys.executable, "-S", str(script), command[-1]], env=env, **kwargs)

    _patch_run_pool(monkeypatch, gpus=("0", "1"), slots=[("D", "q1", 0)], popen=spawn)
    eval_pool.run_pool([target], gpus=2, score=False, worker_idle_timeout_s=5.0)
    assert len(gpu1_ran) >= 2 and len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_hung_worker_with_active_heartbeats_killed_by_progress_watchdog(monkeypatch, tmp_path):
    """A worker whose main thread hangs CANNOT keep itself alive forever via daemon heartbeats."""
    target = _fixture(tmp_path)
    target.pending = [("D", "q1", 0)]
    script = _write_fake_worker_script(
        tmp_path,
        """
        lease = rpc(stream, {'op': 'claim', 'worker': p['worker_id'], 'target': 0, 'attempt_id': att})
        if att == 1:
            for _ in range(100):
                time.sleep(0.03)
                rpc(stream, {'op': 'heartbeat', 'worker': p['worker_id'], 'attempt_id': att})
        else:
            for key in lease['slots']:
                rpc(stream, {'op': 'row', 'lease': lease['lease'], 'attempt_id': att, 'row': make_row(key)})
            rpc(stream, {'op': 'finish', 'lease': lease['lease'], 'attempt_id': att})
        """,
        name="hung_hb_worker.py",
    )

    real_popen, attempts = subprocess.Popen, []

    def spawn(command, env=None, **kwargs):
        attempts.append(json.loads(command[-1])["attempt_id"])
        return real_popen([sys.executable, "-S", str(script), command[-1]], env=env)

    _patch_run_pool(monkeypatch, slots=[("D", "q1", 0)], popen=spawn)
    t0 = time.monotonic()
    eval_pool.run_pool([target], gpus=1, score=False, worker_idle_timeout_s=0.35, heartbeat_timeout_s=0.2)
    assert time.monotonic() - t0 < 5.0 and len(attempts) == 2
    assert len((tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_pool_client_closed_rejects_calls_without_reconnecting(tmp_path):
    """PoolClient.call() after close() raises immediately without reconnecting or leaking a socket."""
    coord = eval_pool.Coordinator([_fixture(tmp_path)], 1)
    att = coord.register_attempt("w0")
    with _running_pool_server(coord) as server:
        client = eval_pool.PoolClient(server.server_address)
        with client:
            assert client.call({"op": "heartbeat", "worker": "w0", "attempt_id": att})["ok"] is True
            assert client.connect_count == 1
        with pytest.raises(ConnectionError, match="closed"):
            client.call({"op": "heartbeat", "worker": "w0", "attempt_id": att}, retry_on_disconnect=True)
        assert client.connect_count == 1


def test_background_prepare_failure_fails_fast_sibling_gpus(monkeypatch, tmp_path):
    """Background _prepare() failure on target 1 immediately aborts target 0 instead of wasting GPU time."""
    t0 = _fixture(tmp_path / "t0")
    t0.output.mkdir()
    t0.pending = [("D", "q1", 0)]
    t1 = _fixture(tmp_path / "t1")
    t1.output.mkdir()
    t1.step = "2"

    t0_worker_started, spawned = threading.Event(), []

    def fake_prepare(target):
        if target is t1:
            assert t0_worker_started.wait(timeout=5.0)
            raise ValueError("corrupted target 1")

    def fake_popen(command, env=None, **kwargs):
        t0_worker_started.set()
        proc = _sleep_proc(env)
        spawned.append(proc)
        return proc

    _patch_run_pool(monkeypatch, prepare=fake_prepare, popen=fake_popen)
    started = time.monotonic()
    with pytest.raises(ValueError, match="corrupted target 1"):
        eval_pool.run_pool([t0, t1], gpus=1, score=False, worker_idle_timeout_s=30.0)
    assert time.monotonic() - started < 5.0 and spawned and spawned[0].poll() is not None


def test_publish_failure_leaves_finalized_false_and_requeue_preserves_lpt_order(monkeypatch, tmp_path):
    """Failed _publish never marks target.finalized=True; recover_worker preserves LPT front priority."""
    t_lpt = _fixture(tmp_path / "lpt")
    t_lpt.pending = [("D", "q1", i) for i in range(4)]
    coord = eval_pool.Coordinator([t_lpt], 2)
    att = coord.register_attempt("w0")
    assert coord.request(0, "w0", attempt_id=att)["slots"] == [("D", "q1", 0)]
    coord.recover_worker("w0", attempt_id=att)
    assert list(t_lpt.pending) == [("D", "q1", i) for i in range(4)]

    target = _completed_target(tmp_path / "pub_fail")
    _patch_run_pool(monkeypatch)
    monkeypatch.setattr(eval_pool_coordinator, "_publish", lambda _: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        eval_pool.run_pool([target], gpus=1, score=False)
    assert target.finalized is False and target.finalizing is False


def test_heartbeat_starts_before_startup_hashing_and_reports_exact_timeout_reason(monkeypatch, tmp_path):
    """_HeartbeatThread covers startup hashing/loading, disabled heartbeat uses idle timeout, and reason is exact."""
    hf = make_hf_dir(tmp_path / "hf", weights=b"weights")
    model_id = evaluation.checkpoint_identity(hf)

    target, coord, att = _worker_coord(tmp_path, hf, model_id, [("D", "q1", 0)])
    _patch_worker_mocks(monkeypatch, engine_cls=_make_engine())
    monkeypatch.setattr(eval_pool_worker, "checkpoint_identity", lambda _p: (time.sleep(0.22), model_id)[1])

    hb_breached: list[tuple[str, float]] = []
    with _running_pool_server(coord) as server:
        with _watch_poll(
            0.02,
            lambda: (r := coord.attempt_idle_reason("gpu0-target0", att, timeout_s=2.0, heartbeat_timeout_s=0.12))
            and hb_breached.append(r),
        ):
            _run_worker(hf, server.server_address, inputs=target.inputs, attempt_id=att, heartbeat_interval_s=0.03)
            server.drain_handlers()
    assert not hb_breached and len(target.rows) == 1

    _patch_run_pool(monkeypatch, popen=lambda command, env=None, **kw: _sleep_proc(env))

    t_disabled = _fixture(tmp_path / "hb_disabled")
    t_disabled.output.mkdir()
    t_disabled.pending = [("D", "q1", 0)]
    monkeypatch.setattr(eval_pool_coordinator, "DEFAULT_HEARTBEAT_TIMEOUT_S", 0.05)
    with pytest.raises(RuntimeError, match="progress timed out after 0.2s"):
        eval_pool.run_pool([t_disabled], gpus=1, score=False, worker_idle_timeout_s=0.2, heartbeat_interval_s=0.0)

    t_hb_only = _fixture(tmp_path / "hb_timeout")
    t_hb_only.output.mkdir()
    t_hb_only.pending = [("D", "q1", 0)]
    with pytest.raises(RuntimeError, match="heartbeat timed out after 0.12s"):
        eval_pool.run_pool([t_hb_only], gpus=1, score=False, worker_idle_timeout_s=5.0, heartbeat_timeout_s=0.12)
