# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Priority queue preserves ordering and rejects accidental overlap."""

import json

import pytest

from examples.mirroropd.research.studies.rkl_optimizers import reuse_geometric


@pytest.mark.parametrize("prioritized", [False, True])
def test_priority_queue_handoff(tmp_path, monkeypatch, prioritized):
    (tmp_path / "geometric-plan.json").write_text(json.dumps({"arms": ["geometric0"], "prioritized": prioritized}))
    (tmp_path / "campaign-status.json").write_text('{"state":"training","arm":"reuse2"}')
    called = []
    monkeypatch.setattr(reuse_geometric, "initialize", lambda root, arm: called.append(("initialize", arm)))
    monkeypatch.setattr(reuse_geometric, "_phase", lambda root, stage, arm: called.append((stage, arm)))
    monkeypatch.setattr(reuse_geometric, "run_campaign", lambda root: called.append(("remaining", None)))
    if not prioritized:
        with pytest.raises(RuntimeError, match="must complete"):
            reuse_geometric.run(tmp_path)
        assert not called
    else:
        reuse_geometric.run(tmp_path)
        assert called == [("initialize", "geometric0"), ("train", "geometric0"), ("remaining", None)]
