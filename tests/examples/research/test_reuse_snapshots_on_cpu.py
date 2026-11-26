# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Snapshot demotion cannot invalidate the committed recovery pointer."""

import json

import pytest

from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import retain_model_snapshots


def checkpoint(root, outer, applied):
    folder = root / f"global_step_{outer}"
    (folder / "actor").mkdir(parents=True)
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (folder / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"native")
    for name in ("data.pt", "reuse_control.json"):
        (folder / name).write_bytes(b"state")
    (folder / "trainer_state.json").write_text(json.dumps({"actor_optimizer_step": applied}))
    (root / "latest_checkpointed_iteration.txt").write_text(str(outer))
    return folder


def test_only_latest_has_recovery_and_all_models_survive(tmp_path):
    old = checkpoint(tmp_path, 3, 48)
    new = checkpoint(tmp_path, 6, 96)
    retain_model_snapshots(new, 6)
    retain_model_snapshots(new, 6)
    assert len(list((old / "actor").glob("model*"))) == 8
    assert not list((old / "actor").glob("optim*"))
    assert not list((old / "actor").glob("extra_state*"))
    assert not (old / "data.pt").exists()
    assert not (old / "trainer_state.json").exists()
    assert json.loads((old / "snapshot.json").read_text()) == {"kind": "model_only", "applied_update": 48}
    assert json.loads((new / "snapshot.json").read_text())["kind"] == "full"
    assert len(list((new / "actor").glob("optim*"))) == 8
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "6"


@pytest.mark.parametrize("defect", ["missing_shard", "empty_shard", "missing_data", "wrong_pointer"])
def test_incomplete_new_point_does_not_delete_old_recovery(tmp_path, defect):
    old = checkpoint(tmp_path, 3, 48)
    new = checkpoint(tmp_path, 6, 96)
    if defect == "missing_shard":
        (new / "actor/optim_world_size_8_rank_7.pt").unlink()
    elif defect == "empty_shard":
        (new / "actor/model_world_size_8_rank_0.pt").write_bytes(b"")
    elif defect == "missing_data":
        (new / "data.pt").unlink()
    else:
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
    with pytest.raises(RuntimeError):
        retain_model_snapshots(new, 6)
    assert len(list((old / "actor").glob("optim*"))) == 8
    assert (old / "data.pt").exists()
