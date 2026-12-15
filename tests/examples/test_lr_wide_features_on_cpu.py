# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks on geometry, sample alignment and held-out probes."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from examples.mirroropd.research.studies.teacher_transfer.plateau import lr_wide_features as wide
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_feature_cache import select
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_feature_panels import parse_model
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_success_probe import (
    compare,
    fold_auc,
    nested_oof,
    paired_draws,
    ridge_path,
)
from examples.mirroropd.research.studies.teacher_transfer.plateau.lr_weight_subspaces import right_similarity


def test_gram_cka_and_spectrum_invariants():
    rng = torch.Generator().manual_seed(7)
    base = torch.randn(125, 96, dtype=torch.float64, generator=rng)
    for multiplier in (1, 2):
        result = wide.metrics(base, base * multiplier)
        assert result["linear_cka"] == pytest.approx(1)
        assert result["relative_drift"] == pytest.approx(multiplier - 1)
        assert result["base_effective_rank"] == pytest.approx(result["model_effective_rank"])
        for rank in wide.RANKS:
            assert result[f"mpa_{rank}"] < 1e-5
    rotation = torch.linalg.qr(torch.randn(96, 96, generator=rng, dtype=torch.float64)).Q
    rotated = wide.metrics(base, base @ rotation)
    assert rotated["linear_cka"] == pytest.approx(1)
    assert rotated["mpa_16"] > 40
    assert rotated["relative_drift"] > 1
    assert "mpa_16" not in wide.metrics(base[:20, :12], base[:20, :12])
    assert "mpa_64" not in wide.metrics(base[:64], base[:64])
    with pytest.raises(ValueError, match="Degenerate"):
        wide.metrics(torch.zeros_like(base), base)


def test_sample_panel_is_stable_and_stratified(tmp_path, monkeypatch):
    monkeypatch.setattr(wide.paths, "benchmarks_root", lambda: tmp_path)
    questions = [dict(dataset=t, id=str(i), prompt_ids=[1, i]) for t in wide.TASKS for i in range(12)]
    (tmp_path / "math5_questions.json").write_text(json.dumps(questions))
    rows = [dict(dataset=q["dataset"], source_id=q["id"], response_ids=[3] * 20, sample_index=0) for q in questions]
    raw = tmp_path / "raw"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    chosen = wide.panel(raw, 5)
    full = wide.panel(raw, None)
    assert chosen == [full[i] for i in select(full, per_task=5)]
    assert wide.panel(raw, 5, order="id") == [full[i] for i in select(full, per_task=5, order="id")]
    assert all(sum(row[0] == t for row in chosen) == 5 for t in wide.TASKS)
    assert all(len(row[2]) == 17 for row in chosen)
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows[::-1]))
    assert wide.panel(raw, 5) == chosen
    with pytest.raises(ValueError, match="Requested"):
        wide.panel(raw, 13)
    raw.write_text(raw.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        wide.panel(raw, 5)


def test_prompt_pooling_respects_true_length_and_restores_order():
    def call(input_ids, attention_mask, **kwargs):
        return SimpleNamespace(hidden_states=[(input_ids * attention_mask).unsqueeze(-1)] * 29)

    inputs = [("t", "b", list(range(33))), ("t", "a", list(range(19)))]
    prompt, prefix = wide.encode(SimpleNamespace(model=call), inputs, batch_size=2, pad_id=999, return_prompt=True)
    assert prompt[27].flatten().tolist() == [17, 3]
    assert prefix[27].flatten().tolist() == [24.5, 10.5]


def test_resume_keeps_both_objectives(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"samples": 150}))
    output = tmp_path / "summary.csv"
    for name in ("fkl1e4u160", "rkl3e6u160"):
        with (tmp_path / f"{name}.csv").open("w") as f:
            f.write("model,layer,samples\n")
            for layer in wide.LAYERS:
                f.write(f"{name},{layer},150\n")
        wide.assemble(tmp_path, output)
    assert len(list(csv.DictReader(output.read_text().splitlines()))) == 10
    (tmp_path / "rkl3e6u160.csv").write_text("model,layer,samples\nrkl3e6u160,0,150\n")
    with pytest.raises(ValueError, match="Incomplete"):
        wide.assemble(tmp_path, output)


def test_identifiers_and_right_space_similarity():
    assert parse_model("fkl3e6u160") == ("fkl", "3e-6", 160)
    assert parse_model("rkl2e-6u80") == ("rkl", "2e-6", 80)
    with pytest.raises(ValueError):
        parse_model("fklinvalid")
    base = torch.eye(8)[:, :4]
    assert right_similarity(base, base.flip(1)) == pytest.approx(1)
    assert right_similarity(base, torch.eye(8)[:, 4:]) == pytest.approx(0)
    assert right_similarity(base, torch.eye(8)[:, 2:6]) == pytest.approx(0.5)


def test_paired_auc_matches_reference_exactly_and_not_self():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    folds = np.repeat([0, 1], 4)
    ref = np.array([0.8, 0.1, 0.1, 0.3, 0.2, 0.4, 0.1, 0.3])
    pred = y.astype(float)
    result = compare(y, pred, folds, (y, ref, folds))
    expected = np.mean([roc_auc_score(y[folds == i], ref[folds == i]) for i in (0, 1)])
    assert result["delta_auc"] == pytest.approx(1 - expected)
    assert result["delta_auc"] > 0
    assert fold_auc(y, ref + 100 * folds, folds) == pytest.approx(expected)
    auc, delta = paired_draws(y, pred, ref, folds, draws=500)
    assert np.all(auc == 1) and np.std(delta) > 0
    assert np.all(paired_draws(y, ref, ref, folds, draws=50)[1] == 0)
    with pytest.raises(ValueError, match="Different"):
        compare(y, pred, folds, (y, ref, 1 - folds))


def test_nested_cv_handles_three_positives_and_preserves_normalization():
    y = np.array([1] * 3 + [0] * 27)
    x = np.tile(y[:, None], (1, 6)).astype(float)
    pred, alpha, folds = nested_oof(x, y)
    assert len(np.unique(folds)) == 3 and np.isfinite(alpha).all()
    assert fold_auc(y, pred, folds) == pytest.approx(1)
    np.testing.assert_allclose(ridge_path(x, y, x[:1]), ridge_path(x, y, np.vstack([x[:1], x[:1] * 1e5]))[:1])
    with pytest.raises(ValueError, match="At least three"):
        nested_oof(x[1:], y[1:])
