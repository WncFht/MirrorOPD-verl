# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the Section 5 paper tables."""

import numpy as np
import pytest

from examples.mirroropd.research.studies.coherence_plateau import exp_tables as tables


def test_question_pairing_and_rollout_intervals():
    metrics = {}
    scores = {}
    baseline = {}
    for ds in tables.MATH5:
        prefix = f"eval/accuracy/{ds}/"
        metrics[prefix + "avg_at_n"] = 0.75
        metrics[prefix + "response_tokens_mean"] = 10
        metrics[prefix + "finish_reason/response_count"] = 4
        metrics[prefix + "finish_reason/length_fraction"] = 0
        metrics[prefix + "finish_reason/repetition_fraction"] = 0
        scores[ds] = {"a": [0, 100], "b": [100, 100]}
        baseline[ds] = {"b": [100, 0], "a": [0, 0]}
    clean = {ds: np.array([75.0, 25.0]) for ds in tables.MATH5}
    clean_samples = {
        ds: {
            "a": ([0.0, 100.0], [0.0, 100.0]),
            "b": ([100.0, 100.0], [0.0, 0.0]),
        }
        for ds in tables.MATH5
    }
    ev = tables.Evaluation(metrics, scores, clean, clean_samples)
    base = tables.Evaluation(metrics, baseline, clean, clean_samples)
    result = tables.summarize(ev, base, tables.MATH5)
    assert result == tables.summarize(ev, base, tables.MATH5)
    assert result.deltas == [tables.Delta(50, 0)]
    assert result.clean == (75, 25, 50)
    assert len(result.clean_ci) == 3 and all(ci >= 0 for ci in result.clean_ci)
    assert result.accuracy[0].rollout_ci == pytest.approx(49)
    assert result.accuracy[-1].rollout_ci == pytest.approx(49 / np.sqrt(5))
    assert 0 < result.accuracy[-1].question_ci < result.accuracy[0].question_ci
    assert tables.rollout_ci(np.array([[0], [100]])) == pytest.approx(98)


def test_render_and_replace():
    entries = []
    for score in (80, 90, 90):
        spec = tables.row(tables.EARLY, f"A&B @ u{score}", "test", 0, 0)
        result = tables.Result(
            [tables.Accuracy(score, 1, 3)] * 4,
            [tables.Delta(1, 0.2)] * 2,
            12,
            0,
            0,
            (12, 0, 0),
            (),
            (),
        )
        entries.append((spec, result))
    table = tables.render(entries, {"test": {"tot": 1.234}}, ood=True)
    assert "A&amp;B" in table and "1.234" in table and "&plusmn;0.20" in table
    assert table.count("opd-rk1") == 8 and table.count("opd-rk2") == 4
    assert "opd-pos" in table and "bootstrap 正差比例" not in table
    doc = "before<!-- exp-table:ood3:start -->old<!-- exp-table:ood3:end -->after"
    updated = tables.replace_table(doc, "ood3", table)
    assert updated == doc.replace("old", f"\n{table}\n")
    assert updated == tables.replace_table(updated, "ood3", table)
    with pytest.raises(ValueError):
        tables.replace_table(doc + doc, "ood3", table)


@pytest.mark.parametrize("ood", [False, True])
def test_optimizer_split(ood):
    main, other = (tables.table_rows(ood, flag) for flag in (False, True))
    a, b = ({r.theta_key for r in rows} for rows in (main, other))
    available = {r.theta_key for r in tables.ROWS if (r.ood_order if ood else r.math_order) is not None}
    assert len(a) == len(main) and len(b) == len(other)
    assert a | b == available
    assert a & b == {key for key in available if key.startswith(tables.CONTROLS)}
    assert "baseline-u160" in a & b and "fkl-to-rkl-sw80-u160" in b - a
    assert ("full-rkl-eps1e-5-u80" in b) == ood
    assert len(b - a) == (15 if ood else 12)
