# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark module boundaries preserve residency, collective waves and snapshots."""

import importlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from examples.mirroropd.benchmarks.common.snapshot import source_hashes
from examples.mirroropd.benchmarks.gpu_scheduling.harness.batching import Broker
from examples.mirroropd.research.runtime.source import environment, freeze


def test_child_imports_frozen_helpers_outside_checkout(tmp_path):
    source = tmp_path / "source"
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    freeze(repo, source, packages=("benchmarks", "research"))
    hashes = source_hashes(source)
    module = "examples.mirroropd.benchmarks.gpu_scheduling.harness.batching"
    result = subprocess.run(
        [sys.executable, "-c", f"import {module} as m; print(m.__file__)"],
        cwd=tmp_path,
        env=environment(source, repo),
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.strip() == str(source / "examples/mirroropd/benchmarks/gpu_scheduling/harness/batching.py")
    assert "examples/mirroropd/benchmarks/common/training.py" in hashes
    assert not (source / "actor.py").exists()
    assert "verl/trainer/distillation/prefix_budget.py" in hashes
    with pytest.raises(FileExistsError):
        freeze(repo, source, packages=("benchmarks", "research"))


def test_score_waves_keep_idle_collective_ranks_and_surface_failures():
    calls = []

    def call(rank, command):
        calls.append((rank, command["row"]))
        if command["row"] is not None and command["row"].get("fail"):
            raise RuntimeError("owned scorer failed")
        return command["row"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        clients = SimpleNamespace(pool=pool, call=call)
        broker = Broker(clients, [0, 1])
        try:
            assert broker.submit(dict(slot=0)).result(timeout=5) == dict(slot=0)
            assert (1, None) in calls
            with pytest.raises(RuntimeError, match="owned scorer failed"):
                broker.submit(dict(slot=0, fail=True)).result(timeout=5)
            with pytest.raises(RuntimeError, match="owned scorer failed"):
                broker.submit(dict(slot=1)).result(timeout=5)
        finally:
            broker.close()


def test_worker_import_does_not_rebind_devices_and_reuse_preserves_owners(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    worker = importlib.import_module("examples.mirroropd.benchmarks.gpu_scheduling.harness.worker")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
    events = []
    scorer = SimpleNamespace(
        current=None,
        caches={},
        labels={},
        teacher=None,
        load=lambda: events.append("load"),
        unload=lambda: events.append("unload"),
    )

    def configure(command):
        scorer.current = command
        events.append("configure")

    scorer.configure = configure
    decoder = SimpleNamespace(
        sessions={},
        decoder_hidden=None,
        sleep=lambda: events.append("sleep"),
        wake=lambda: events.append("wake"),
    )
    lab = worker.Laboratory.__new__(worker.Laboratory)
    lab.rank, lab.scorer, lab.decoder = 0, scorer, decoder
    lab.lock, lab.stage = nullcontext(), lambda name: nullcontext()
    monkeypatch.setattr(worker.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(worker.torch.cuda, "memory_allocated", lambda: 0)
    config = dict(
        teacher="frozen-teacher",
        teacher_count=8,
        teacher_ranks=list(range(8)),
        rollout_ranks=list(range(8)),
        placement="resident_round",
        handoff="teacher_resident",
    )
    lab.configure(config)
    assert events == ["sleep", "unload", "configure", "barrier", "load", "wake", "barrier"]
    events.clear()
    assert lab.configure(config | dict(reuse_residency=True))["reused_residency"]
    assert events == ["barrier", "load", "wake", "barrier"]
    scorer.caches["live-owner"] = object()
    with pytest.raises(ValueError, match="KV to be released"):
        lab.configure(config | dict(reuse_residency=True))


def test_collection_cli_help_does_not_require_gpu(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "examples.mirroropd.benchmarks.gpu_scheduling.run", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--plan" in result.stdout and "--root" in result.stdout


def test_placement_rejects_invalid_roles_before_launch():
    from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import device_roles, validate_case

    config = dict(teacher_count=2, placement="split_pipeline", budget=1, cap=64, chunk=16, batch=8)
    validate_case(config | device_roles(2))
    with pytest.raises(ValueError, match="match teacher_count"):
        validate_case(config | device_roles(4))
    with pytest.raises(ValueError, match="paired"):
        validate_case(config | device_roles(2) | dict(stats_mode="labels"))
    with pytest.raises(KeyError):
        validate_case(config)


def test_scorer_budget_state_has_contiguous_ownership_and_excludes_crossing():
    import torch

    from examples.mirroropd.benchmarks.gpu_scheduling.harness.scorer import Scorer

    scorer = object.__new__(Scorer)
    scorer.current = dict(name="test", stats_mode="paired", budget=1)
    scorer.budgets = {}
    values = torch.zeros(3, 8)
    values[:, 6] = 0.5
    decision = scorer.decision(dict(id="owner", offset=0, response=[1, 2, 3]), values)
    assert decision["retained"] == 2 and decision["stopped"]
    with pytest.raises(ValueError, match="offset"):
        scorer.decision(dict(id="owner", offset=0, response=[1, 2, 3]), values)


def test_freeze_excludes_dependency_caches_but_keeps_runtime_inputs(tmp_path):
    repo = tmp_path / "checkout"
    (repo / "verl").mkdir(parents=True)
    (repo / "verl/__init__.py").write_text("")
    tools = repo / "examples/mirroropd/tools"
    (tools / "node_modules/dependency").mkdir(parents=True)
    (tools / "node_modules/dependency/index.js").write_text("dependency cache")
    (tools / "runner.py").write_text("input = 'preserved'\n")
    (tools / "input.json").write_text("{}")
    source = freeze(repo, tmp_path / "frozen", packages=("tools",))
    assert not (source / "examples/mirroropd/tools/node_modules").exists()
    assert (source / "examples/mirroropd/tools/input.json").read_text() == "{}"
    assert (source / "examples/mirroropd/tools/runner.py").exists()
