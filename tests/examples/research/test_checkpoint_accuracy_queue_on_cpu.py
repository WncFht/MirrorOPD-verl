# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check checkpoint pinning and eight-card FIFO evaluation without CUDA."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from examples.mirroropd.launchers import checkpoint_accuracy as queue
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.standalone import GradingConfig


def write_request(root, tasks):
    manifest = []
    for task in tasks:
        folder = Path(task["root"])
        folder.mkdir(parents=True)
        queue.dump(folder / "questions.json", [dict(dataset="custom", id="q")])
        output = folder / "results" / task["label"] / "math"
        config = dict(
            schema=1,
            model={},
            questions=dict(path=str(folder / "questions.json"), sha256="unused"),
            datasets={"custom": asdict(DatasetSpec("custom", "math", "prepared", "math", 3120))},
            protocols={"public": GenerationProtocol().metadata()},
            output=str(output),
            generation=OfflineGenerationConfig().metadata(),
            grading=asdict(GradingConfig()),
            canonical=True,
            primary_sample0=[],
        )
        queue.dump(folder / "evaluation.json", config)
        manifest.append(dict(label=task["label"], config=str(folder / "evaluation.json")))
    queue.dump(root / "request.json", dict(tasks=manifest))


def test_pin_validates_coordinate_and_survives_source_removal(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    actor = checkpoint / "actor"
    (actor / "huggingface").mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps(dict(actor_optimizer_step=480)))
    (actor / "fsdp_config.json").write_text("{}")
    for i in range(8):
        (actor / f"model_world_size_8_rank_{i}.pt").write_bytes(bytes([i]))
    with pytest.raises(ValueError, match="coordinate"):
        queue.pin(checkpoint, tmp_path / "wrong", 30)
    target = tmp_path / "pin"
    queue.pin(checkpoint, target, 480)
    original = actor / "model_world_size_8_rank_0.pt"
    assert original.stat().st_ino == (target / original.name).stat().st_ino
    original.unlink()
    assert (target / original.name).read_bytes() == b"\0"


def test_pin_model_snapshot_requires_saved_update_and_complete_nonempty_shards(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    actor = checkpoint / "actor"
    (actor / "huggingface").mkdir(parents=True)
    (actor / "fsdp_config.json").write_text("{}")
    for rank in range(2):
        (actor / f"model_world_size_2_rank_{rank}.pt").write_bytes(b"weight")
    snapshot = checkpoint / "snapshot.json"
    snapshot.write_text(json.dumps(dict(kind="model_only", applied_update=48)))
    with pytest.raises(ValueError, match="coordinate"):
        queue.pin(checkpoint, tmp_path / "wrong", 3)
    empty = actor / "model_world_size_2_rank_1.pt"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        queue.pin(checkpoint, tmp_path / "empty", 48)
    empty.write_bytes(b"weight")
    target = tmp_path / "pinned"
    queue.pin(checkpoint, target, 48)
    assert not (target / "trainer_state.json").exists()
    assert json.loads((target / "snapshot.json").read_text())["applied_update"] == 48
    (checkpoint / "trainer_state.json").write_text(json.dumps(dict(actor_optimizer_step=96)))
    with pytest.raises(ValueError, match="coordinate"):
        queue.pin(checkpoint, tmp_path / "inconsistent", 48)


@pytest.mark.parametrize("gated", [False, True])
def test_native_graph_separates_gpu_and_cpu_and_resumes_saved_generation(tmp_path, monkeypatch, gated):
    from gpu_guard import scheduler

    tasks = [dict(label=f"checkpoint-{i}", root=str(tmp_path / str(i))) for i in range(3)]
    write_request(tmp_path, tasks)
    # One completed model, one completed generation, and one new generation.
    for index, marker in [(0, "complete.json"), (1, "generation-complete.json")]:
        config = queue.read(tmp_path / str(index) / "evaluation.json")
        dest = Path(config["output"])
        dest.mkdir(parents=True)
        queue.dump(dest / marker, {})
    captured = {}

    def submit_graph(tasks, **kwargs):
        captured.update(tasks=tasks, **kwargs)
        return dict(job_id=7)

    monkeypatch.setattr(scheduler, "submit_graph", submit_graph)
    gate = dict(id=0, phase="gate", resources={"cpus": 1}) if gated else None
    assert queue.submit(tmp_path, gate=gate, environment={"PYTHONPATH": "frozen-source:cluster-tools"}) == dict(
        job_id=7
    )
    graph = captured["tasks"]
    offset = int(gated)
    if gated:
        assert graph[0] == gate
        assert "gpus/nvidia" not in graph[0]["resources"]
    graph = graph[offset:]
    assert [(t["label"], t["phase"]) for t in graph] == [
        ("checkpoint-1", "score"),
        ("checkpoint-2", "generate"),
        ("checkpoint-2", "score"),
    ]
    assert graph[0]["deps"] == ([0] if gated else [])
    assert graph[1]["deps"] == ([0] if gated else [])
    assert graph[2]["deps"] == [1 + offset]
    assert captured["environment"]["PYTHONPATH"] == "frozen-source:cluster-tools"
    assert graph[1]["resources"]["gpus/nvidia"] == 1
    assert "gpus/nvidia" not in graph[0]["resources"]
    assert graph[0]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert graph[0]["resources"]["graders"] == 1
    # Completed generation must release CPU scoring ahead of the GPU backlog.
    assert all(t["priority"] > graph[1].get("priority", 0) for t in graph if t["phase"] == "score")


def test_pin_supports_other_shard_counts_and_rejects_missing_rank(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    actor = checkpoint / "actor"
    (actor / "huggingface").mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps(dict(actor_optimizer_step=12)))
    (actor / "fsdp_config.json").write_text("{}")
    for rank in (0, 1):
        (actor / f"model_world_size_2_rank_{rank}.pt").write_bytes(b"model")
    queue.pin(checkpoint, tmp_path / "pinned", 12)
    (actor / "model_world_size_2_rank_1.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete model"):
        queue.pin(checkpoint, tmp_path / "incomplete", 12)


def test_refresh_preserves_failure_and_rejects_foreign_server(tmp_path, monkeypatch):
    from gpu_guard import scheduler

    write_request(tmp_path, [dict(label="failed-model", root=str(tmp_path / "model"))])
    server = tmp_path / "hq"
    queue.dump(server / "hq-current/access.json", dict(server_uid="owned-server"))
    queue.dump(
        tmp_path / "hq-job.json",
        dict(
            job_id=42,
            server_uid="owned-server",
            server_dir=str(server),
            tasks=[dict(id=0, label="failed-model", phase="generate")],
        ),
    )
    monkeypatch.setattr(scheduler, "server_dir", lambda: server)
    monkeypatch.setattr(scheduler, "hq", lambda *args: {"42": [dict(id=0, state="failed", error="worker failed")]})
    queue.refresh(tmp_path)
    result = queue.read(tmp_path / "execution.json")
    assert result["finished"]["failed-model"]["returncode"] == 1
    assert result["finished"]["failed-model"]["error"] == "worker failed"
    queue.dump(server / "hq-current/access.json", dict(server_uid="other-server"))
    with pytest.raises(RuntimeError, match="server identity changed"):
        queue.refresh(tmp_path)


@pytest.mark.parametrize("job_id,server_uid,cached", [(42, "owned", True), (43, "owned", False), (42, "new", False)])
def test_observer_terminal_receipt_survives_history_loss(tmp_path, monkeypatch, job_id, server_uid, cached):
    from examples.mirroropd.tools import checkpoint_accuracy_observer as observer

    queue.dump(tmp_path / "hq-job.json", dict(job_id=job_id, server_uid=server_uid))
    queue.dump(tmp_path / "observation-final.json", dict(job=42, server_uid="owned", state="terminal"))

    def missing_history(root):
        raise RuntimeError("HQ history unavailable")

    monkeypatch.setattr(observer, "refresh", missing_history)
    if cached:
        assert observer.inspect(tmp_path)
    else:
        with pytest.raises(RuntimeError, match="history unavailable"):
            observer.inspect(tmp_path)
