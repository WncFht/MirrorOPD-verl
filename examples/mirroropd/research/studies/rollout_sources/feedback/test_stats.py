# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent calculations that check the grouped estimators against direct vectors."""

from itertools import permutations

import numpy as np
from exact import autoregressive, enumeration, interference
from numpy.testing import assert_allclose
from stats import cross, grpo_stats, labels, means, opd, pair_mean, paired_cos, r1, score_metrics, stats


def gram(X):
    return np.einsum("ikd,jld->ikjl", X, X)


def test_moments():
    rng = np.random.default_rng(631)
    X = rng.normal(size=(7, 4, 31)) + 0.25
    Y = 0.3 * X + rng.normal(size=X.shape)
    K = gram(X)
    C = np.einsum("ikd,jld->ikjl", X, Y)
    est = stats(K)
    cos = paired_cos(K, gram(Y), C)
    s = score_metrics(K)
    for j in range(len(X) + 1):
        idx = np.arange(len(X)) != j - 1
        Z = X[idx]
        d = Z - Z.mean(1, keepdims=True)
        raw = np.square(Z).sum(-1).mean()
        n, k = Z.shape[:2]
        different = np.mean([a @ b for i, g in enumerate(Z) for m, h in enumerate(Z) if i != m for a in g for b in h])
        same = np.mean([a @ b for g in Z for i, a in enumerate(g) for m, b in enumerate(g) if i != m])
        assert_allclose(est["signal"][j], different)
        assert_allclose(est["rollout"][j], raw - same)
        assert_allclose(est["prompt"][j], same - different)
        assert_allclose(s["residual_fraction"][j], np.square(d).sum() / np.square(Z).sum())
        assert_allclose(
            s["residual_to_group"][j], np.linalg.norm(d, axis=2).mean() / np.linalg.norm(Z.mean(1), axis=1).mean()
        )
        u = Z.mean((0, 1))
        v = Y[idx].mean((0, 1))
        assert_allclose(cos["cos_batch"][j], u @ v / np.linalg.norm(u) / np.linalg.norm(v))
        assert_allclose(cos["mse_group"][j], np.square((Z - Y[idx]).mean(1)).sum(-1).mean())
        assert n >= 6 and k == 4


def test_grpo():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(10, 4, 13))
    R = np.array([[0, 0, 0, 0], [1, 1, 1, 1]] + [[0, 1, 1, 0], [0, 0, 0, 1]] * 4, dtype=float)
    A = (R - R.mean(1)[:, None]) / np.maximum(R.std(1)[:, None], 1.0e-6)
    M = np.einsum("ij,ijk->ik", A, X) / 4
    vals = grpo_stats(gram(X), R)
    shuffled = np.array(
        [np.mean([np.sum(np.square(np.array(p) @ x / 4)) for p in permutations(a)]) for a, x in zip(A, X, strict=False)]
    )
    assert_allclose(vals["shuf_moment"], means(shuffled))
    assert_allclose(vals["grpo_moment"], means((M * M).sum(-1)))
    assert_allclose(vals["grpo_signal"], cross(M @ M.T))
    assert_allclose(
        vals["bar_vs_grpo_cos"],
        pair_mean(M @ X.mean(1).T) / np.sqrt(pair_mean(M @ M.T) * pair_mean(X.mean(1) @ X.mean(1).T)),
    )


def test_tables():
    rng = np.random.default_rng(4523)
    meta = np.array(
        [
            (a, b, i, j, j % 2)
            for a in ("soft", "eps0", "eps1", "rkl", "score")
            for b in ("u0", "u320")
            for i in range(10)
            for j in range(4)
        ]
    )
    rng.shuffle(meta)
    data = rng.normal(size=(len(meta), 100)) + 0.2
    kl = meta[meta[:, 0] == "rkl", 1:]
    kl = np.column_stack([kl, kl[:, 3]])
    out = opd(data @ data.T, meta, "u0", kl)
    assert_allclose(out["u0_kl"]["fkl"], 0.5)
    meta = np.array(
        [
            (a, "math" if i % 2 else "science", i, j)
            for a in ("soft", "recorded", "independent")
            for i in range(10)
            for j in range(4)
        ]
    )
    rng.shuffle(meta)
    X = data[: len(meta)]
    out = labels(X @ X.T, meta)
    assert "var_ratio" in out["recorded_contrast"]
    assert "math_sci_cos" in r1(X @ X.T, meta)["soft"]


def test_exact():
    assert enumeration()["groups"] == 243
    assert autoregressive()[0]["hard_variance"] == 0
    assert abs(interference()["abs_cross_mean"]) > 0.2
