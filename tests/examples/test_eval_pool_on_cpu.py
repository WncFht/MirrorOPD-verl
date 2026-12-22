# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for eval-pool scheduling, leases, resume, and publication."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import eval_pool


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


def _fixture(tmp_path):
    questions = [{"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}]
    target = eval_pool.Target(
        "n",
        "1",
        str(tmp_path),
        "math5_n32",
        output=tmp_path,
        questions=questions,
        datasets={"D": Dataset()},
        protocols={"math": Protocol()},
    )
    return target


def _row(index):
    return {
        "dataset": "D",
        "source_id": "q1",
        "sample_index": index,
        "id": f"row-{index}",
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


def test_resume_preserves_valid_rows_and_only_queues_missing(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    out = tmp_path / "eval"
    out.mkdir()
    target.output = out
    (out / "responses.jsonl").write_text(json.dumps(_row(0)) + "\n")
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
    assert target.rows == {("D", "q1", 0): _row(0)}
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}


def test_atomic_publication_validates_complete_rows(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    target.questions = []
    target.output = tmp_path
    calls = []

    def validate(rows, *_):
        calls.append(len(rows))
        return {eval_pool._slot(row) for row in rows}, {("D", "q1", i) for i in range(3)}

    monkeypatch.setattr(eval_pool, "validate_rows", validate)
    eval_pool._publish(target)
    response_file = tmp_path / "responses.jsonl"
    assert calls == [3]
    assert len(response_file.read_text().splitlines()) == 3
    assert not (tmp_path / "responses.jsonl.tmp").exists()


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
            (tmp_path / "summary.json").write_text('{"complete": true}')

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
    assert json.loads((tmp_path / "summary.json").read_text()) == {"complete": True}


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
    assert len((tmp_path / "responses.jsonl").read_text().splitlines()) == 3
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(("phase", "score"), [("generate", False), ("all", True)])
def test_multigpu_checkpoint_evaluation_uses_dynamic_pool(monkeypatch, tmp_path, phase, score):
    output = tmp_path / "eval"
    monkeypatch.setattr(evaluation.paths, "eval_dir", lambda *args, **kwargs: output)
    monkeypatch.setattr(evaluation.paths, "ckpt_dir", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(evaluation, "_has_hf_weights", lambda _: True)
    monkeypatch.setattr(evaluation, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(evaluation, "model_inventory", lambda _: {})
    monkeypatch.setattr(evaluation, "load_suite_questions", lambda _: ([], {}, {}, "questions"))
    monkeypatch.setattr(evaluation, "_check_output_binding", lambda *_: None)
    calls = []
    monkeypatch.setattr(eval_pool, "run_pool", lambda *args, **kwargs: calls.append((args, kwargs)))

    assert evaluation.run_eval(model=str(tmp_path), suite="all", name="test", step=80, phase=phase, gpus=8) == output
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


def test_worker_uses_mocked_engine_tokenizer_and_writes_protocol_row(monkeypatch, tmp_path):
    question = {"id": "q1", "dataset": "D", "domain": "math", "prompt_ids": [1]}
    protocol = Protocol()
    dataset = Dataset()
    requests = []
    rows = []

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

    import types

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", Engine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    suite_payload = ([question], {"D": dataset}, {"math": protocol}, "qh")
    monkeypatch.setattr(eval_pool.evaluation, "load_suite_questions", lambda _: suite_payload)
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda _: "model-id")
    claims = iter([{"lease": "lease", "slots": [["D", "q1", 0]]}, None])

    def rpc(_address, payload):
        if payload["op"] == "claim":
            return next(claims)
        if payload["op"] == "row":
            rows.append(payload["row"])
        return {"ok": True}

    monkeypatch.setattr(eval_pool, "_rpc", rpc)
    eval_pool._worker_main(
        {"name": "n", "step": "1", "model": str(tmp_path), "suite": "math5_n32", "tmp": False},
        ("127.0.0.1", 1),
        "gpu0-target0",
        0,
        "0",
        1,
    )
    assert requests == [("D", "q1", 0)]
    assert set(rows[0]) == {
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
    assert rows[0]["id"] == eval_pool.identity(["model-id", ("D", "q1", 0)])
    assert rows[0]["response_ids"] == [7]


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

    import types

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(eval_pool, "OfflineCheckpointEngine", Engine)
    monkeypatch.setattr(eval_pool.evaluation, "resolve_model_path", lambda model: Path(model))
    suite_payload = ([question], {"D": dataset}, {"math": protocol}, "qh")
    monkeypatch.setattr(eval_pool.evaluation, "load_suite_questions", lambda _: suite_payload)
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda _: "model-id")
    claims = iter(
        [
            {"lease": "lease-1", "slots": [["D", "q1", 0]]},
            {"lease": "lease-2", "slots": [["D", "q1", 1]]},
            None,
        ]
    )

    def rpc(_address, payload):
        rpc_events.append((payload["op"], payload.get("lease")))
        if payload["op"] == "claim":
            return next(claims)
        return {"ok": True}

    monkeypatch.setattr(eval_pool, "_rpc", rpc)
    eval_pool._worker_main(
        {"name": "n", "step": "1", "model": str(tmp_path), "suite": "math5_n32", "tmp": False},
        ("127.0.0.1", 1),
        "gpu0-target0",
        0,
        "0",
        1,
    )
    assert len(generate_calls) == 1
    assert ("row", "lease-1") in rpc_events and ("finish", "lease-1") in rpc_events
    assert ("row", "lease-2") in rpc_events and ("finish", "lease-2") in rpc_events


def test_real_tcp_rpc_handles_none_claim_and_durable_row_append(tmp_path):
    target = _fixture(tmp_path)
    target.pending = []
    coord = eval_pool.Coordinator([target], 1)
    server = eval_pool._Server(("127.0.0.1", 0), eval_pool._Handler)
    server.coordinator = coord
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert eval_pool._rpc(server.server_address, {"op": "claim", "worker": "w", "target": 0}) is None
        target.pending = [("D", "q1", 0)]
        lease = eval_pool._rpc(server.server_address, {"op": "claim", "worker": "w", "target": 0})
        assert lease["slots"] == [["D", "q1", 0]]
        eval_pool._rpc(server.server_address, {"op": "row", "lease": lease["lease"], "row": _row(0)})
        eval_pool._rpc(server.server_address, {"op": "finish", "lease": lease["lease"]})
        assert (tmp_path / "responses.jsonl").is_file()
        assert len((tmp_path / "responses.jsonl").read_text().splitlines()) == 1
    finally:
        server.shutdown()
        server.server_close()
        coord.close()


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
            claim = {"op": "claim", "worker": p["worker_id"], "target": index}
            first_batch = True
            while lease := eval_pool._rpc(p["address"], claim):
                if index == 0 and first_batch:
                    first_batch = False
                    first_claimed.wait()
                    if p["gpu"] == "0":
                        assert next_started.wait(10)
                for key in lease["slots"]:
                    eval_pool._rpc(p["address"], {"op": "row", "lease": lease["lease"], "row": _row(key[2])})
                eval_pool._rpc(p["address"], {"op": "finish", "lease": lease["lease"]})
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
            assert coord.request(i, "worker") is not None
            coord.recover_worker("worker")
        lease = coord.request(i, "worker")["lease"]
        coord.accept_row(lease, _row(0))
        coord.accept_row(lease, _row(0))
        with pytest.raises(ValueError, match="Conflicting"):
            coord.accept_row(lease, dict(_row(0), id="wrong"))
        coord.recover_worker("worker")
        assert not target.pending
        assert eval_pool.records(target.output / "responses.jsonl") == [_row(0)]
    coord.close()
    assert not coord.writers


def test_resume_after_partial_final_write(monkeypatch, tmp_path):
    target = _fixture(tmp_path)
    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path))
    out = eval_pool.paths.eval_dir("n", 1, "math5_n32")
    out.mkdir(parents=True)
    (out / "inputs.json").write_text("{}")
    damaged = json.dumps(_row(0)) + '\n{"id":'
    (out / "responses.jsonl").write_text(damaged)
    monkeypatch.setattr(evaluation, "resolve_model_path", lambda model, **kwargs: Path(model))
    monkeypatch.setattr(
        evaluation, "load_suite_questions", lambda _: (target.questions, target.datasets, target.protocols, "qh")
    )
    monkeypatch.setattr(eval_pool, "checkpoint_identity", lambda _: "model-id")
    monkeypatch.setattr(eval_pool, "input_binding", lambda *_: {})
    eval_pool._prepare(target)
    assert set(target.pending) == {("D", "q1", 1), ("D", "q1", 2)}
    assert eval_pool.records(out / "responses.jsonl") == [_row(0)]
    assert json.loads((out / "append-repair.json").read_text())["valid_records"] == 1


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


def test_pool_rechecks_summary_and_score_ids(tmp_path):
    target = _fixture(tmp_path)
    target.rows = {eval_pool._slot(_row(i)): _row(i) for i in range(3)}
    for name in ("metrics", "summary"):
        (tmp_path / f"{name}.json").write_text('{"test":1}')
    assert not eval_pool._scores_complete(target)
    (tmp_path / "complete.json").write_text('{"scores":3,"expected":3,"responses":3}')
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(3)))
    assert eval_pool._scores_complete(target)
    scores.write_text("".join(json.dumps(_row(i)) + "\n" for i in [0, 0, 1]))
    assert not eval_pool._scores_complete(target)
    scores.write_text("".join(json.dumps(dict(_row(i), id="other")) + "\n" for i in range(3)))
    assert not eval_pool._scores_complete(target)


def test_shard_resume_preserves_valid_rows_and_rejects_mismatch(tmp_path):
    from examples.mirroropd.research.studies.coherence_plateau import shard_resume

    f = tmp_path / "sample.jsonl"
    line = json.dumps(dict(slot=3, solver="R", ids=[123], reason="stop", panel="p")).encode()
    f.write_bytes(line + b'\n{"slot":')
    args = (f, {"solver": "R", "panel": "p"}, ("slot",), {(3,)})
    assert shard_resume.completed(*args) == {(3,)}
    assert f.read_bytes() == line + b"\n"
    assert next(tmp_path.glob("sample.jsonl.incomplete-*")).read_bytes() == b'{"slot":'
    f.write_bytes(line)
    assert shard_resume.completed(*args) == {(3,)}
    assert f.read_bytes() == line + b"\n"
    f.write_bytes(line + b"\n" + line + b"\n")
    with pytest.raises(ValueError, match="Duplicate"):
        shard_resume.completed(*args)
    with pytest.raises(ValueError, match="foreign"):
        shard_resume.completed(f, {"panel": "q"}, ("slot",), {(3,)})


def test_retry_is_local_to_failed_shard(tmp_path):
    from examples.mirroropd.research.studies.coherence_plateau import shard_resume

    worker = """import sys,os
from pathlib import Path
f=Path(sys.argv[1])
with f.open('a') as h: print(os.environ['CUDA_VISIBLE_DEVICES'],file=h)
sys.exit(1 if sys.argv[2]=='1' and len(f.read_text().splitlines())==1 else 0)
"""
    jobs = [
        (str(i), [sys.executable, "-c", worker, str(tmp_path / str(i)), str(i)], tmp_path / f"{i}.log")
        for i in range(2)
    ]
    shard_resume.dispatch(jobs, delay=0)
    assert (tmp_path / "0").read_text() == "0\n"
    assert (tmp_path / "1").read_text() == "1\n1\n"
