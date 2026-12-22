# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Research invariants: native support, paired statistics, and cache identity."""

import pytest
import torch

from examples.mirroropd.research.backends import vocab
from examples.mirroropd.research.core.cache import HiddenCache
from examples.mirroropd.research.core.io import dump, read
from examples.mirroropd.research.core.statistics import mean_ci, ratio_ci


def test_native_teacher_extra_mass_is_not_conditioned_away():
    p = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    q = torch.tensor([[0.3, 0.2, 0.5]], dtype=torch.float64)
    got = vocab.distribution_distances(p.log(), q.log(), precision="fp64_ref")
    assert got["rkl"].item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=1e-7)
    assert got["fkl"].item() == pytest.approx(0.0, abs=1e-14)
    assert got["tv"].item() == pytest.approx(0.5)
    assert got["extra_teacher_mass"].item() == pytest.approx(0.5, abs=1e-14)
    padded = torch.cat((p, torch.zeros(1, 1, dtype=p.dtype)), dim=-1)
    mixture = 0.5 * (padded + q)
    expected_js = 0.5 * ((p * (p / mixture[:, :2]).log()).sum() + (q * (q / mixture).log()).sum())
    torch.testing.assert_close(got["js"].sum(), expected_js)


def test_rkl_gradient_matches_softmax_derivative_with_extra_teacher_rows():
    sp = torch.tensor([[0.2, -0.4, 0.8]], dtype=torch.float64)
    tq = torch.tensor([[0.6, -0.2, 0.3, 1.2]], dtype=torch.float64)
    val, gradient = vocab.stable_rkl_rows(sp, tq, precision="fp64_ref", need_grad=True)
    p = sp.softmax(-1)
    gap = sp.log_softmax(-1) - tq.log_softmax(-1)[:, :3]
    expected_val = (p * gap).sum(-1)
    expected_grad = p * (gap - (p * gap).sum(-1, keepdim=True))
    torch.testing.assert_close(val, expected_val, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(gradient, expected_grad, atol=1e-14, rtol=1e-14)


def row(seed=1):
    return dict(source="student", id=7, seed=seed, prompt_ids=[1, 2], response_ids=[3, 4])


def test_cache_separates_same_prompt_rollout_seeds(tmp_path):
    cache = HiddenCache(tmp_path, "teacher", {"checkpoint": "q0", "precision": "bf16"})
    cache.get(row(1), lambda: torch.ones(2, 3))
    cache.get(row(2), lambda: torch.zeros(2, 3))
    assert cache.path(row(1)) != cache.path(row(2))
    assert cache.load(row(1)).sum() == 6
    assert cache.load(row(2)).sum() == 0


def test_cache_rejects_same_length_changed_prefix(tmp_path):
    cache = HiddenCache(tmp_path, "teacher", {"checkpoint": "q0"})
    cache.get(row(), lambda: torch.ones(2, 3))
    changed = row() | {"response_ids": [3, 5]}
    with pytest.raises(ValueError, match="identity mismatch"):
        cache.get(changed, lambda: pytest.fail("must not silently replace mismatched evidence"))


def test_cache_rejects_changed_model_and_malformed_tensor(tmp_path):
    cache = HiddenCache(tmp_path, "teacher", {"checkpoint": "q0"})
    cache.get(row(), lambda: torch.ones(2, 3))
    with pytest.raises(ValueError, match="identity mismatch"):
        HiddenCache(tmp_path, "teacher", {"checkpoint": "q1"}).load(row())
    payload = torch.load(cache.path(row()), weights_only=True)
    payload["hidden"] = torch.ones(1, 3)
    torch.save(payload, cache.path(row()))
    with pytest.raises(ValueError, match="shape"):
        cache.load(row())


def test_cache_does_not_trust_legacy_tensor_only_files(tmp_path):
    (tmp_path / "teacher").mkdir()
    torch.save(torch.zeros(2, 3), tmp_path / "teacher/student-7.pt")
    cache = HiddenCache(tmp_path, "teacher", {"checkpoint": "q0"})
    assert cache.get(row(), lambda: torch.ones(2, 3)).sum() == 6


def test_json_nonfinite_failure_preserves_existing_artifact(tmp_path):
    target = tmp_path / "result.json"
    dump(target, {"risk": 1.0})
    with pytest.raises(ValueError):
        dump(target, {"risk": float("nan")})
    assert read(target) == {"risk": 1.0}
    assert list(tmp_path.iterdir()) == [target]


def test_paired_ratio_and_mean_bootstrap():
    assert mean_ci([3.0] * 5) == [3.0, 3.0]
    assert ratio_ci([1.0, 4.0, 9.0], [2.0, 8.0, 18.0]) == [2.0, 2.0]
    assert mean_ci([1.0, 2.0, 9.0]) == mean_ci([1.0, 2.0, 9.0])
    with pytest.raises(ValueError, match="paired"):
        ratio_ci([1.0, 2.0], [2.0])
    with pytest.raises(ValueError, match="denominator"):
        ratio_ci([0.0], [1.0])
