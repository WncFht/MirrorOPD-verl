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


def test_forward_panel_is_weighted_and_published_under_its_own_prefix():
    callback = object.__new__(PerInnerReadout)
    callback.compact_panel = {"banks": {"public_initial": [], "public_teacher": []}}
    callback.baselines = {
        bank: [dict(dataset=source, tokens=10, fkl_sum=20.0 * (index + 1)) for index, source in enumerate(COUNTS)]
        for bank in callback.compact_panel["banks"]
    }
    current = metrics(1)
    current.update({key.replace("eval/rkl/", "eval/fkl/"): value for key, value in metrics(1).items()})
    output = callback.transform_metrics(current)
    for bank in callback.compact_panel["banks"]:
        fkl = f"eval/fkl_256_64/{bank}/all"
        assert output[f"{fkl}/question_mean"] == output[f"{PREFIX}/{bank}/all/question_mean"]
        assert output[f"{fkl}/reduction_percent"] == pytest.approx(50)
    assert not any(key.startswith("eval/fkl/") for key in output)
