# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""A fresh model pair measures its own source-weighted fixed-bank baseline."""

import pytest

from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import PerInnerReadout
from examples.mirroropd.research.studies.rkl_optimizers.reuse_panel import COUNTS, PREFIX


def metrics(scale):
    return {
        f"eval/rkl/{bank}/dataset/{source}/question_mean": scale * (index + 1)
        for bank in ("public_initial", "public_teacher")
        for index, source in enumerate(COUNTS)
    }


def test_fresh_pair_uses_own_weighted_inner0():
    callback = object.__new__(PerInnerReadout)
    callback.compact_panel = {"banks": {"public_initial": [], "public_teacher": []}}
    initial = callback.transform_metrics(metrics(1))
    after = callback.transform_metrics(metrics(0.8))
    for bank in callback.compact_panel["banks"]:
        stem = f"{PREFIX}/{bank}/all"
        assert initial[f"{stem}/reduction_percent"] == 0
        assert after[f"{stem}/reduction_percent"] == pytest.approx(20)
        assert callback.compact_panel["baseline"][f"{stem}/question_mean"] == initial[f"{stem}/question_mean"]
