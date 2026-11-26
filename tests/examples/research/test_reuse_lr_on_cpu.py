# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise LR-only mutation and live priority handoff failure semantics."""

import copy
import json
from types import SimpleNamespace

import psutil
import pytest
import torch

from examples.mirroropd.research.studies.rkl_optimizers import reuse_lr


def test_lr_change_retains_adam_moments_rng_and_scheduler_progress():
    optimizer = {
        "state": {0: {"step": torch.tensor(640), "exp_avg": torch.tensor([0.2, 0.4])}},
        "param_groups": [{"lr": 1e-6, "initial_lr": 1e-6, "betas": (0.9, 0.999)}],
    }
    extra = {"rng": [42], "lr_scheduler": {"base_lrs": [1e-6], "_last_lr": [1e-6], "last_epoch": 640}}
    before = copy.deepcopy(optimizer["state"])
    reuse_lr.change_lr(optimizer, extra, 5e-6)
    assert optimizer["param_groups"][0]["lr"] == 5e-6
    assert optimizer["param_groups"][0]["initial_lr"] == 5e-6
    for key, value in before[0].items():
        assert torch.equal(value, optimizer["state"][0][key])
    assert extra["rng"] == [42]
    assert extra["lr_scheduler"] == {"base_lrs": [5e-6], "_last_lr": [5e-6], "last_epoch": 640}


@pytest.mark.parametrize("fail", [False, True])
def test_live_entry_runs_priority_before_next_arm_and_does_not_retry(tmp_path, monkeypatch, fail):
    parent = psutil.Process().parent()
    state = {
        "state": "queued",
        "after_arm": "current",
        "before_arm": "next",
        "supervisor": {"pid": parent.pid, "created": parent.create_time()},
    }
    (tmp_path / "lr-priority.json").write_text(json.dumps(state))
    (tmp_path / "current").mkdir()
    (tmp_path / "current/training-completed.json").write_text("{}")
    calls = []

    def phase(root, stage, arm):
        calls.append(arm)
        reuse_lr.run_pending(root, arm)  # Nested priority trainer must not acquire the held lock.
        if fail:
            raise RuntimeError("trainer failed")

    monkeypatch.setattr(reuse_lr, "_phase", phase)
    monkeypatch.setattr(reuse_lr, "verify", lambda *args: None)
    monkeypatch.setattr(reuse_lr, "verify_readouts", lambda *args: None)
    if fail:
        with pytest.raises(RuntimeError, match="trainer failed"):
            reuse_lr.run_pending(tmp_path, "next")
        with pytest.raises(RuntimeError, match="inspect handoff"):
            reuse_lr.run_pending(tmp_path, "next")
    else:
        reuse_lr.run_pending(tmp_path, "next")
        reuse_lr.run_pending(tmp_path, "next")
    assert calls == [reuse_lr.ARM]
    saved = json.loads((tmp_path / "lr-priority.json").read_text())
    assert saved["state"] == ("failed" if fail else "complete")


def test_branch_coordinates_are_relative_to640(monkeypatch):
    monkeypatch.setattr(reuse_lr.PerInnerReadout, "on_optimizer_update", lambda *args: {})
    readout = object.__new__(reuse_lr.LRReadout)
    for step, outer in ((641, 1), (656, 1), (657, 2), (960, 20)):
        data = readout.on_optimizer_update(SimpleNamespace(actor_optimizer_step=step))
        assert data["step/branch_update"] == step - 640
        assert data["step/branch_outer"] == outer
