# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Handoffs cannot certify missing reclaim or silently duplicate evaluation labels."""

from pathlib import Path

import pytest

from examples.mirroropd.benchmarks.gpu_scheduling.studies import training_handoff as handoff


def test_server_binding_and_per_task_reclaim(tmp_path, monkeypatch):
    server = tmp_path / "hq"
    handoff.write(server / "hq-current/access.json", dict(server_uid="owned"))
    receipt = dict(server_uid="owned", server_dir=str(server), job_id=3)
    monkeypatch.setattr(handoff, "server_dir", lambda: server)
    status = dict(state="complete", tasks=[dict(id=0, state="finished")], executions=[])
    monkeypatch.setattr(handoff, "job_status", lambda job: status)
    assert not handoff.inspect_job(receipt)[1]
    key = "owned:3:0"
    status["executions"] = [dict(key="other", occupancy_restored=True)]
    assert not handoff.inspect_job(receipt)[1]
    status["executions"] = [dict(key=key, occupancy_restored=True)]
    assert handoff.inspect_job(receipt)[1]
    handoff.write(server / "hq-current/access.json", dict(server_uid="replacement"))
    with pytest.raises(RuntimeError, match="identity changed"):
        handoff.inspect_job(receipt)


def test_evaluation_dedup_and_label_collision(tmp_path):
    request = tmp_path / "request.json"
    first = dict(label="first", config=str(tmp_path / "evaluation.json"))
    handoff.write(request, dict(tasks=[first]))
    plan = dict(evaluation_requests=[str(request)])
    assert handoff.evaluation_request(plan, [first])["tasks"] == [first]
    with pytest.raises(ValueError, match="Duplicate evaluation label"):
        handoff.evaluation_request(plan, [dict(label="first", config=str(tmp_path / "different.json"))])


def test_training_readout_uses_actual_checkpoint_coordinate_and_pair_label(tmp_path, monkeypatch):
    from examples.mirroropd.launchers import checkpoint_accuracy

    output = tmp_path / "trained"
    handoff.write(
        output / "summary.json", dict(complete=True, weight_change_verified_all_ranks=True, applied_updates=16)
    )
    handoff.write(output / "checkpoint/snapshot.json", dict(applied_update=16))
    handoff.write(tmp_path / "training-arms.json", [dict(output=str(output), seed=42, rule="budget", budget=512)])

    def prepare(root, model, label, dataset):
        handoff.write(root / "evaluation.json", dict(model=str(model)))
        handoff.write(root / "source.json", dict(label=label, optimizer_update=0))

    monkeypatch.setattr(checkpoint_accuracy, "prepare_model", prepare)
    tasks = handoff.prepare_training_readouts(dict(dataset_root=str(tmp_path)), tmp_path, label_prefix="qwen16k")
    assert tasks[0]["label"] == "qwen16k-seed42-budget512-u16"
    source = handoff.read(Path(tasks[0]["config"]).parent / "source.json")
    assert source["optimizer_update"] == 16
    handoff.write(output / "checkpoint/snapshot.json", dict(applied_update=12))
    with pytest.raises(ValueError, match="disagree"):
        handoff.prepare_training_readouts(dict(dataset_root=str(tmp_path)), tmp_path, label_prefix="qwen16k")
